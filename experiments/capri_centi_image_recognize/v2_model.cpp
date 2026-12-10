#include "v2.hpp"
#include "records.hpp"
#include <algorithm>
#include <cmath>

namespace centi_v2 {
namespace F = torch::nn::functional;
using Vars = torch::autograd::variable_list;

namespace {
// Row r of a snake of length m.
std::vector<int64_t> snake(int64_t r, int64_t m) {
    std::vector<int64_t> out(m);
    for (int64_t i = 0; i < m; ++i)
        out[i] = r % 2 == 0 ? i : m - 1 - i;
    return out;
}
Tensor longs(const std::vector<int64_t> &v, std::vector<int64_t> shape, torch::Device dev) {
    return torch::tensor(v, torch::kInt64).view(shape).to(dev);
}
int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }
} // namespace

Canvas::Canvas(int64_t h, int64_t w, torch::Device dev) : H(h), W(w) {
    centi::require(H >= 1 && W >= 1, "An image is at least 1 x 1");
    ny = 2 * (ceil_div(H - 1, s - 1) / 2) + 1; // odd, else the snake ends at the bottom left corner
    nx = 2 * (ceil_div(W - 1, s - 1) / 2) + 1; // odd, else the snake breaks at the turns
    Hc = ny * (s - 1) + 1, Wc = nx * (s - 1) + 1;
    ay = (Hc - H) / 2, ax = (Wc - W) / 2; // padding above and left, the rest below and right
    tiles = ny * nx;
    std::vector<int64_t> at, yx, pattern, local, fresh;
    std::vector<bool> seen(Hc * Wc);
    for (int64_t gy = 0; gy < ny; ++gy)
        for (int64_t gx : snake(gy, nx)) {
            pattern.push_back(gx % 2 + 2 * (gy % 2));
            for (int64_t dy : snake(gx, s))
                for (int64_t dx : snake(gy + dy, s)) {
                    const int64_t y = gy * (s - 1) + dy, x = gx * (s - 1) + dx;
                    at.push_back(y * Wc + x);
                    yx.insert(yx.end(), {y, x});
                    fresh.push_back(ay <= y && y < ay + H && ax <= x && x < ax + W && !seen[y * Wc + x]);
                    seen[y * Wc + x] = true;
                }
        }
    // The rows of a tile run by the parity of g_x, its first row by that of g_y.
    for (int64_t py = 0; py < 2; ++py)
        for (int64_t px = 0; px < 2; ++px) {
            const int64_t y0 = snake(px, s)[0], x0 = snake(py + y0, s)[0];
            for (int64_t dy : snake(px, s))
                for (int64_t dx : snake(py + dy, s))
                    local.insert(local.end(), {dy - y0, dx - x0});
        }
    this->at = longs(at, {tiles, P}, dev);
    this->yx = longs(yx, {tiles, P, 2}, dev);
    this->pattern = longs(pattern, {tiles}, dev);
    this->local = longs(local, {4, P, 2}, dev);
    this->fresh = longs(fresh, {tiles, P}, dev).to(torch::kBool);
}

Tensor Canvas::tiles_of(const Tensor &images) const {
    const int64_t b = images.size(0);
    auto canvas = torch::full({b, Hc, Wc}, 255, images.options());
    canvas.narrow(1, ay, H).narrow(2, ax, W).copy_(images);
    return canvas.view({b, Hc * Wc}).index_select(1, at.reshape({-1})).view({b, tiles, P});
}
Tensor Canvas::image_of(const Tensor &canvases) const {
    return canvases.view({-1, Hc, Wc}).narrow(1, ay, H).narrow(2, ax, W);
}

Layout::Layout(const Canvas &c, bool draws, torch::TensorOptions floats) : drawing(draws) {
    const auto dev = floats.device();
    const int64_t T = c.tiles;
    const std::vector<int64_t> words{TEXT, Digit, END_TEXT}, image{IMAGE, MEDIUM_IMAGE};
    if (drawing)
        tokens = words;
    tokens.insert(tokens.end(), image.begin(), image.end());
    N = int64_t(tokens.size()) - 1;
    tokens.insert(tokens.end(), T, Tile);
    tokens.push_back(END_IMAGE);
    if (!drawing)
        tokens.insert(tokens.end(), words.begin(), words.end());
    L = tokens.size();
    text = std::find(tokens.begin(), tokens.end(), TEXT) - tokens.begin();
    for (int64_t j = 0; j < T; ++j)
        visible.push_back(N + 1 + j);
    // The cursor: a token sits at it and moves it by (1, 1); the canvas starts at it and moves it by
    // (Hc, Wc). So a token at row t ≤ N sits at (t, t), canvas pixel (y, x) at (N + 1 + y, N + 1 + x),
    // and the token at row N + 1 + T + i at (N + 1 + Hc + i, N + 1 + Wc + i). A tile row sits at the
    // tile's center, pixel (P − 1)/2 of its snake in every pattern, which lies in no other tile; its last
    // pixel is a corner of the tile grid where two diagonal neighbours often both end, and RoPE cannot
    // tell apart two keys at one position.
    posPix = c.yx + (N + 1);
    posMain = torch::arange(L, torch::TensorOptions().dtype(torch::kInt64).device(dev)).view({L, 1}).repeat({1, 2});
    posMain.narrow(0, N + 1, T).copy_(posPix.select(1, (P - 1) / 2));
    posMain.narrow(0, N + 1 + T, L - N - 1 - T) += longs({c.Hc - T, c.Wc - T}, {1, 2}, dev);
    auto t = torch::arange(L, floats).view({1, L});
    lamMain = (t + std::exp(1.)).log();
    countMain = t + 1;
    auto tf = torch::tensor(visible, floats).view({T, 1}) + torch::arange(P - 1, floats).view({1, P - 1});
    lamFork = (tf + std::exp(1.)).log();
    countFork = tf + 1;
    // §6: row t predicts the token of row t + 1, and before a tile its first pixel, which after a tile is
    // the tile's own last pixel, not the center where the row sits; the last row predicts nothing. The
    // rows before the tiles are N … N + T − 1.
    std::vector<int64_t> r, tok;
    for (int64_t u = 0; u + 1 < L; ++u)
        if (tokens[u + 1] != Tile)
            r.push_back(u), tok.push_back(tokens[u + 1]);
    rows = longs(r, {int64_t(r.size())}, dev);
    targets = longs(tok, {int64_t(tok.size())}, dev);
    imageTargets = std::count_if(tok.begin(), tok.end(), [](int64_t x) { return x != Digit; }) + T * P;
}

Model::Model(Config c, torch::TensorOptions floats) : cfg(c) {
    centi::require(c.d % c.heads == 0 && (c.d / c.heads) % 4 == 0, "Head width must be a multiple of four");
    const double sd = 1 / std::sqrt(double(c.d));
    emb = register_parameter("emb", torch::randn({V, c.d}, floats) * sd);
    delta = register_parameter("delta", torch::zeros({c.d / c.heads / 2}, floats));
    for (int64_t i = 0; i < c.depth; ++i) {
        auto name = [&](const char *w) { return std::string(w) + "_" + std::to_string(i); };
        wqkv.push_back(register_parameter(name("wqkv"), torch::randn({c.d, 3 * c.d}, floats) * sd));
        wo.push_back(register_parameter(name("wo"), torch::randn({c.d, c.d}, floats) * sd));
        wup.push_back(register_parameter(name("wup"), torch::randn({c.d, c.inner}, floats) * sd));
        wdown.push_back(register_parameter(name("wdown"), torch::randn({c.inner, c.d}, floats) / std::sqrt(double(c.inner))));
        gain.push_back(register_parameter(name("gain"), torch::ones({c.heads}, floats)));
    }
}

std::vector<int> Model::visits() const {
    std::vector<int> order{0};
    if (cfg.depth >= 3)
        for (int64_t turn = 0; turn < cfg.loops; ++turn)
            for (int i = 1; i < cfg.depth - 1; ++i)
                order.push_back(i);
    if (cfg.depth >= 2)
        order.push_back(int(cfg.depth) - 1);
    return order;
}
double Model::gamma() const { return 1 / std::sqrt(2.0 * visits().size()); }

Tensor Model::angles(const Tensor &pos) const {
    const int64_t bands = cfg.d / cfg.heads / 2, dh = cfg.d / cfg.heads;
    auto j = torch::arange(bands, torch::TensorOptions().dtype(torch::kInt64).device(delta.device()));
    // ω_j = e^{δ_j} 10000^(−4⌊j/2⌋/dh); even bands read p_y, odd bands p_x.
    auto base = (-(4.0 / dh) * std::log(10000.0) * j.div(2, "floor").to(delta.scalar_type()));
    auto omega = (delta + base).exp();
    return pos.index_select(-1, j.remainder(2)).to(delta.scalar_type()) * omega;
}

namespace {
// q, k, v of rows x [B, R, d] at angles theta [R, dh/2] in block l, heads first [B, H, R, dh]: q and k
// RMS-normalized together per head, then rotated.
std::array<Tensor, 3> project(Model &m, int l, const Tensor &x, const Tensor &theta) {
    const int64_t H = m.cfg.heads;
    auto p = torch::matmul(x, m.wqkv[l]).view({x.size(0), x.size(1), 3, H, m.cfg.d / H});
    return twopass::rotate_heads(p, theta);
}
// Y = X + γ rms(att W_O), OUT = Y + γ rms(silu(Y W_up) W_down).
Tensor tail(Model &m, int l, const Tensor &x, const Tensor &att) {
    const double gamma = m.gamma();
    auto y = torch::add(x, rms(torch::matmul(att, m.wo[l])), gamma);
    return torch::add(y, rms(torch::matmul(torch::silu(torch::matmul(y, m.wup[l])), m.wdown[l])), gamma);
}
Tensor attend(Model &m, int l, const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &kp, const Tensor &vp,
              const Tensor &lambda, const Tensor &count, const std::vector<int64_t> &visible) {
    if (m.referenceAttention)
        return twopass::rms_attention_reference(q, k, v, kp, vp, m.gain[l], lambda, count, visible);
    return twopass::rms_attention(q, k, v, kp, vp, m.gain[l], lambda, count, visible);
}
// [b, H, T, P, dh] → [b, T, P, d].
Tensor heads_last(const Tensor &x, int64_t d) {
    auto y = x.permute({0, 2, 3, 1, 4});
    return y.reshape({y.size(0), y.size(1), y.size(2), d});
}
// ce(o, tok) = ln Σ_u e^{z_u} − z_tok with the logits z = o·Êᵀ over the whole vocabulary: logits [..., V].
Tensor ce(const Tensor &logits, const Tensor &tok) {
    return F::cross_entropy(logits.reshape({-1, V}), tok.reshape({-1}), F::CrossEntropyFuncOptions().reduction(torch::kNone))
        .view(tok.sizes());
}
} // namespace

Tensor encode(Model &m, const Tensor &bytes, const Tensor &pos) {
    const int64_t n = bytes.size(0), d = m.cfg.d, H = m.cfg.heads;
    auto x = rms(m.emb).index_select(0, (bytes + pixel(0)).reshape({-1})).view({1, n * P, d});
    auto theta = m.angles(pos.reshape({n * P, 2}));
    // The n tiles are n groups of P rows, each reading only its own rows.
    auto k = torch::arange(P, x.options()).view({1, P}).expand({n, P});
    auto lambda = (k + std::exp(1.)).log(), count = k + 1;
    auto empty = x.new_empty({1, H, 0, d / H});
    const std::vector<int64_t> visible(n, 0);
    auto groups = [&](const Tensor &y) { return y.view({1, H, n, P, d / H}); };
    for (int l : m.visits()) {
        auto [q, kh, vh] = project(m, l, x, theta);
        auto att = attend(m, l, groups(q), groups(kh), groups(vh), empty, empty, lambda, count, visible);
        x = tail(m, l, x, heads_last(att, d).reshape({1, n * P, d}));
    }
    return rms(x.view({n, P, d}).select(1, P - 1));
}

Classes classes(const Canvas &c, const Tensor &tiles) {
    const int64_t b = tiles.size(0), T = c.tiles;
    auto patterns = c.pattern.to(torch::kUInt8).view({1, T, 1}).expand({b, T, 1});
    auto keys = torch::cat({patterns, tiles}, 2).view({b * T, P + 1});
    auto unique = at::unique_dim(keys, 0, false, true, false);
    auto distinct = std::get<0>(unique).to(torch::kInt64);
    return {distinct.narrow(1, 1, P), c.local.index_select(0, distinct.select(1, 0)), std::get<1>(unique)};
}

Tensor encode_tiles(Model &m, const Canvas &c, const Tensor &tiles, int64_t chunk) {
    auto k = classes(c, tiles);
    const int64_t n = k.bytes.size(0);
    auto rows = torch::empty({n, m.cfg.d}, m.emb.options());
    for (int64_t c0 = 0; c0 < n; c0 += chunk) {
        const int64_t cn = std::min(chunk, n - c0);
        rows.narrow(0, c0, cn).copy_(encode(m, k.bytes.narrow(0, c0, cn), k.pos.narrow(0, c0, cn)));
    }
    return rows.index_select(0, k.inverse).view({tiles.size(0), c.tiles, m.cfg.d});
}

Outputs stream(Model &m, const Layout &lay, const Tensor &tiles, const Tensor &labels, const Tensor &tileRows,
               bool forks) {
    const int64_t b = tiles.size(0), d = m.cfg.d, H = m.cfg.heads, T = lay.visible.size(), L = lay.L;
    auto table = rms(m.emb);
    std::vector<Tensor> parts;
    for (int64_t r = 0; r < L; ++r) {
        const int64_t x = lay.tokens[r];
        if (x == Tile) {
            parts.push_back(tileRows);
            r += T - 1;
        } else if (x == Digit)
            parts.push_back(table.index_select(0, labels + D(0)).unsqueeze(1));
        else
            parts.push_back(table[x].view({1, 1, d}).expand({b, 1, d}));
    }
    auto S = torch::cat(parts, 1); // [b, L, d]
    auto thetaMain = m.angles(lay.posMain);
    // A fork reads the first F = P − 1 pixels of its tile: the last one predicts nothing.
    constexpr int64_t F = P - 1;
    Tensor xp, thetaPix;
    if (forks) {
        auto first = tiles.narrow(2, 0, F).to(torch::kInt64) + pixel(0);
        xp = table.index_select(0, first.reshape({-1})).view({b, T * F, d});
        thetaPix = m.angles(lay.posPix.narrow(1, 0, F).reshape({T * F, 2}));
    }
    auto empty = S.new_empty({b, H, 0, d / H});
    for (int l : m.visits()) {
        auto [qm, km, vm] = project(m, l, S, thetaMain); // [b, H, L, dh]
        auto att = attend(m, l, qm.unsqueeze(2), km.unsqueeze(2), vm.unsqueeze(2), empty, empty, lay.lamMain,
                          lay.countMain, {0});
        if (forks) {
            // The fork of tile j: its F rows after the rows S[0 : N + 1 + j] of the main stream at this visit.
            auto [qf, kf, vf] = project(m, l, xp, thetaPix);
            auto groups = [&](const Tensor &y) { return y.view({b, H, T, F, d / H}); };
            auto attF = attend(m, l, groups(qf), groups(kf), groups(vf), km, vm, lay.lamFork, lay.countFork, lay.visible);
            xp = tail(m, l, xp, heads_last(attF, d).reshape({b, T * F, d}));
        }
        S = tail(m, l, S, heads_last(att, d).reshape({b, L, d}));
    }
    return {S, forks ? xp.view({b, T, F, d}) : Tensor()};
}

Losses losses(Model &m, const Layout &lay, const Outputs &out, const Tensor &tiles, const Tensor &labels) {
    const int64_t b = tiles.size(0), T = tiles.size(1);
    auto table = rms(m.emb).t();
    auto bytes = tiles.to(torch::kInt64);
    auto tok = lay.targets.view({1, -1}).expand({b, -1});
    tok = torch::where(tok == Digit, (labels + D(0)).view({b, 1}), tok);
    auto main = ce(torch::matmul(out.main.index_select(1, lay.rows), table), tok); // [b, M]
    auto text = (tok > TEXT).logical_and(tok < END_TEXT);
    Losses result{torch::where(text, main, 0).sum(1), torch::where(text, 0, main).sum(1)};
    // Row N + j, before tile j, predicts its first pixel.
    result.image = result.image + ce(torch::matmul(out.main.narrow(1, lay.N, T), table), bytes.select(2, 0) + pixel(0)).sum(1);
    if (out.forks.defined()) // row k of a fork predicts pixel k + 1
        result.image = result.image + ce(torch::matmul(out.forks, table), bytes.narrow(2, 1, P - 1) + pixel(0)).sum({1, 2});
    return result;
}

Tensor recognize(Model &m, const Canvas &c, const Layout &rec, const Tensor &images, int64_t chunk) {
    auto tiles = c.tiles_of(images);
    // The rows after TEXT, the digit among them, do not reach the TEXT row: any digit does.
    auto unseen = torch::zeros({images.size(0)}, torch::TensorOptions().dtype(torch::kInt64).device(images.device()));
    auto out = stream(m, rec, tiles, unseen, encode_tiles(m, c, tiles, chunk), false);
    return torch::matmul(out.main.select(1, rec.text), rms(m.emb).t()).log_softmax(-1);
}

Cache::Cache(const Model &m, int64_t b, int64_t capacity, torch::TensorOptions floats) {
    const int64_t H = m.cfg.heads, dh = m.cfg.d / H;
    for (size_t v = 0; v < m.visits().size(); ++v) {
        keys.push_back(torch::empty({b, H, capacity, dh}, floats));
        values.push_back(torch::empty({b, H, capacity, dh}, floats));
    }
}
Cache Cache::fork(int64_t extra) const {
    Cache c;
    c.n = n;
    for (size_t v = 0; v < keys.size(); ++v) {
        auto shape = keys[v].sizes().vec();
        shape[2] = n + extra;
        c.keys.push_back(torch::empty(shape, keys[v].options()));
        c.values.push_back(torch::empty(shape, keys[v].options()));
        c.keys[v].narrow(2, 0, n).copy_(keys[v].narrow(2, 0, n));
        c.values[v].narrow(2, 0, n).copy_(values[v].narrow(2, 0, n));
    }
    return c;
}
Tensor advance(Model &m, Cache &c, Tensor x, const Tensor &pos) {
    const int64_t b = x.size(0), rows = x.size(1), d = m.cfg.d, n = c.n;
    auto theta = m.angles(pos);
    auto t = torch::arange(n, n + rows, x.options()).view({1, rows});
    auto lambda = (t + std::exp(1.)).log(), count = t + 1;
    const auto order = m.visits();
    for (size_t v = 0; v < order.size(); ++v) {
        const int l = order[v];
        auto [q, kh, vh] = project(m, l, x, theta); // [b, H, rows, dh]
        auto att = attend(m, l, q.unsqueeze(2), kh.unsqueeze(2), vh.unsqueeze(2), c.keys[v].narrow(2, 0, n),
                          c.values[v].narrow(2, 0, n), lambda, count, {n});
        c.keys[v].narrow(2, n, rows).copy_(kh);
        c.values[v].narrow(2, n, rows).copy_(vh);
        x = tail(m, l, x, heads_last(att, d).reshape({b, rows, d}));
    }
    c.n += rows;
    return x;
}

namespace {
void add_into(std::vector<Tensor> &sum, const Vars &grads, size_t count) {
    for (size_t i = 0; i < count; ++i)
        if (grads[i].defined())
            sum[i].add_(grads[i]);
}
} // namespace

UpdateStats accumulate_update(Model &m, const Canvas &c, const Layout &recognition, const Layout &drawing,
                              const Tensor &images, const Tensor &labels, int64_t micro, bool modalityNorm,
                              int64_t encodeChunk) {
    const int64_t B = images.size(0), T = c.tiles, d = m.cfg.d;
    auto params = m.parameters();
    const size_t parts = modalityNorm ? 2 : 1; // ∇L_text and ∇L_img, or ∇(L_text + L_img)
    std::vector<std::vector<Tensor>> grads(parts);
    for (auto &g : grads)
        for (auto &p : params)
            g.push_back(torch::zeros_like(p));
    // Pass 1 once per class of equal tiles, without autograd.
    auto tiles = c.tiles_of(images);
    auto k = classes(c, tiles);
    const int64_t n = k.bytes.size(0);
    auto rows = torch::empty({n, d}, m.emb.options());
    {
        torch::NoGradGuard guard;
        for (int64_t c0 = 0; c0 < n; c0 += encodeChunk) {
            const int64_t cn = std::min(encodeChunk, n - c0);
            rows.narrow(0, c0, cn).copy_(encode(m, k.bytes.narrow(0, c0, cn), k.pos.narrow(0, c0, cn)));
        }
    }
    std::vector<Tensor> dRows;
    for (size_t i = 0; i < parts; ++i)
        dRows.push_back(torch::zeros_like(rows));
    auto sums = torch::zeros({6}, m.emb.options().dtype(torch::kFloat64));
    auto inverse = k.inverse.view({B, T});
    for (const Layout *lay : {&recognition, &drawing}) {
        auto order = torch::arange(lay->drawing ? 1 : 0, B, 2, labels.options());
        for (int64_t i = 0; i < order.size(0); i += micro) {
            auto ex = order.narrow(0, i, std::min(micro, order.size(0) - i));
            const int64_t b = ex.size(0);
            auto inv = inverse.index_select(0, ex).reshape({-1});
            auto leaf = rows.index_select(0, inv).view({b, T, d}).requires_grad_(true);
            auto t = tiles.index_select(0, ex), y = labels.index_select(0, ex);
            auto loss = losses(m, *lay, stream(m, *lay, t, y, leaf, true), t, y);
            auto text = loss.text.sum() / B, image = loss.image.sum() / B;
            const std::vector<Tensor> part = modalityNorm ? std::vector<Tensor>{text, image} : std::vector<Tensor>{text + image};
            Vars inputs(params.begin(), params.end());
            inputs.push_back(leaf);
            for (size_t p = 0; p < parts; ++p) {
                auto g = torch::autograd::grad({part[p]}, inputs, {}, p + 1 < parts, false, true);
                add_into(grads[p], g, params.size());
                if (g.back().defined())
                    dRows[p].index_add_(0, inv, g.back().reshape({b * T, d}));
            }
            torch::NoGradGuard guard;
            const int64_t at = lay->drawing ? 2 : 0;
            sums[at] += loss.text.detach().sum().to(torch::kFloat64);
            sums[at + 1] += loss.image.detach().sum().to(torch::kFloat64);
        }
    }
    // Pass 1 again with autograd, carrying the gradients of the tile rows into the parameters.
    for (int64_t c0 = 0; c0 < n; c0 += encodeChunk) {
        const int64_t cn = std::min(encodeChunk, n - c0);
        auto enc = encode(m, k.bytes.narrow(0, c0, cn), k.pos.narrow(0, c0, cn));
        Vars inputs(params.begin(), params.end());
        for (size_t p = 0; p < parts; ++p)
            add_into(grads[p], torch::autograd::grad({enc}, inputs, {dRows[p].narrow(0, c0, cn)}, p + 1 < parts, false, true),
                     params.size());
    }
    torch::NoGradGuard guard;
    if (modalityNorm) {
        // g = ∇L_text/max(‖∇L_text‖, 10⁻³⁰) + ∇L_img/max(‖∇L_img‖, 10⁻³⁰), the norms over all parameters together.
        for (size_t p = 0; p < 2; ++p) {
            auto total = torch::zeros({}, sums.options());
            for (const auto &g : grads[p])
                total += g.to(torch::kFloat64).square().sum();
            sums[4 + p].copy_(total.sqrt());
        }
        auto scale = sums.narrow(0, 4, 2).clamp_min(1e-30).reciprocal().to(m.emb.scalar_type());
        for (size_t i = 0; i < params.size(); ++i)
            params[i].mutable_grad() = grads[0][i] * scale[0] + grads[1][i] * scale[1];
    } else
        for (size_t i = 0; i < params.size(); ++i)
            params[i].mutable_grad() = grads[0][i];
    return {sums, n};
}
} // namespace centi_v2
