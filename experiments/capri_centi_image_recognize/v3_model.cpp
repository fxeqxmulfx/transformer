#include "v3.hpp"
#include "records.hpp"
#include <algorithm>
#include <cmath>

namespace centi_v3 {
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
    std::vector<int64_t> at, yx, fresh, corner;
    std::vector<bool> seen(Hc * Wc);
    for (int64_t gy = 0; gy < ny; ++gy)
        for (int64_t gx : snake(gy, nx)) {
            walks.push_back(2 * (gy % 2) + gx % 2);
            for (int64_t dy : snake(gx, s))
                for (int64_t dx : snake(gy + dy, s)) {
                    const int64_t y = gy * (s - 1) + dy, x = gx * (s - 1) + dx;
                    at.push_back(y * Wc + x);
                    yx.insert(yx.end(), {y, x});
                    fresh.push_back(ay <= y && y < ay + H && ax <= x && x < ax + W && !seen[y * Wc + x]);
                    seen[y * Wc + x] = true;
                }
        }
    // The rows of a tile follow its column, the pixels of a row its strip and the row: four walks.
    for (int64_t gy = 0; gy < 2; ++gy)
        for (int64_t gx = 0; gx < 2; ++gx)
            for (int64_t dy : snake(gx, s))
                for (int64_t dx : snake(gy + dy, s))
                    corner.insert(corner.end(), {dy, dx});
    this->at = longs(at, {tiles, P}, dev);
    this->yx = longs(yx, {tiles, P, 2}, dev);
    this->fresh = longs(fresh, {tiles, P}, dev).to(torch::kBool);
    this->walk = longs(walks, {tiles}, dev);
    this->local = longs(corner, {4, P, 2}, dev);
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
    // tile's center, pixel (P − 1)/2 of its snake in every walk, which lies in no other tile.
    posPix = c.yx + (N + 1);
    posMain = torch::arange(L, torch::TensorOptions().dtype(torch::kInt64).device(dev)).view({L, 1}).repeat({1, 2});
    posMain.narrow(0, N + 1, T).copy_(posPix.select(1, (P - 1) / 2));
    posMain.narrow(0, N + 1 + T, L - N - 1 - T) += longs({c.Hc - T, c.Wc - T}, {1, 2}, dev);
    auto t = torch::arange(L, floats).view({1, L});
    lamMain = (t + std::exp(1.)).log();
    countMain = t + 1;
    auto tf = torch::tensor(visible, floats).view({T, 1}) + torch::arange(P, floats).view({1, P});
    lamFork = (tf + std::exp(1.)).log();
    countFork = tf + 1;
    // §1, target: row t predicts the first token of row t + 1 and the last row EOS. The first token of a
    // tile is the pixel it starts with: after the size token the first pixel of the canvas, after a tile
    // that tile's own last pixel. Rows N … N + T − 1 stand before the tiles; losses reads their targets
    // from the bytes. Every row of every fork predicts too: T·P rows more.
    std::vector<int64_t> r, tok;
    for (int64_t u = 0; u < L; ++u)
        if (u + 1 == L)
            r.push_back(u), tok.push_back(EOS);
        else if (tokens[u + 1] != Tile)
            r.push_back(u), tok.push_back(tokens[u + 1]);
    rows = longs(r, {int64_t(r.size())}, dev);
    targets = longs(tok, {int64_t(tok.size())}, dev);
    imageTargets = std::count_if(tok.begin(), tok.end(), [](int64_t x) { return x != Digit; }) + T + T * P;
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
// RMS-normalized per head, together or from version 4 on apart, then rotated.
std::array<Tensor, 3> project(Model &m, int l, const Tensor &x, const Tensor &theta) {
    const int64_t H = m.cfg.heads;
    auto p = torch::matmul(x, m.wqkv[l]).view({x.size(0), x.size(1), 3, H, m.cfg.d / H});
    if (m.version < 4)
        return twopass::rotate_heads(p, theta);
    const int64_t bands = theta.size(1);
    auto cosine = theta.cos().unsqueeze(-2), sine = theta.sin().unsqueeze(-2); // [R, 1, bands]
    auto turn = [&](const Tensor &y) {
        auto low = y.narrow(-1, 0, bands), high = y.narrow(-1, bands, bands);
        return torch::cat({cosine * low - sine * high, sine * low + cosine * high}, -1).permute({0, 2, 1, 3});
    };
    return {turn(rms(p.select(2, 0))), turn(rms(p.select(2, 1))), p.select(2, 2).permute({0, 2, 1, 3})};
}
Tensor activation(const Model &m, const Tensor &u) {
    return m.version < 5 ? torch::silu(u) : 6 * torch::tanh(u / 6) * torch::sigmoid(u);
}
// Y = X + γ rms(att W_O), OUT = Y + γ rms(f(Y W_up) W_down).
Tensor tail(Model &m, int l, const Tensor &x, const Tensor &att) {
    const double gamma = m.gamma();
    auto y = torch::add(x, rms(torch::matmul(att, m.wo[l])), gamma);
    return torch::add(y, rms(torch::matmul(activation(m, torch::matmul(y, m.wup[l])), m.wdown[l])), gamma);
}
Tensor attend(Model &m, int l, const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &kp, const Tensor &vp,
              const Tensor &lambda, const Tensor &counts, const std::vector<int64_t> &visible) {
    const Tensor count = m.version < 4 ? counts : q.new_empty({0}); // without counts, scores over √dh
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
// The row [b, 1, d] of Ê of a token row x of b examples: for Digit, the digit D_c of each, labels [b].
Tensor token_row(const Tensor &table, int64_t x, const Tensor &labels) {
    if (x == Digit)
        return table.index_select(0, labels + D(0)).unsqueeze(1);
    return table[x].view({1, 1, table.size(1)}).expand({labels.size(0), 1, table.size(1)});
}
} // namespace

Tensor encode(Model &m, const Canvas &c, const Tensor &bytes, int64_t walk) {
    const int64_t n = bytes.size(0), d = m.cfg.d, H = m.cfg.heads;
    auto x = rms(m.emb).index_select(0, (bytes.to(torch::kInt64) + pixel(0)).reshape({-1})).view({n, P, d});
    auto theta = m.angles(c.local[walk]);
    auto k = torch::arange(P, x.options()).view({1, P});
    auto lambda = (k + std::exp(1.)).log(), count = k + 1;
    auto empty = x.new_empty({n, H, 0, d / H});
    for (int l : m.visits()) {
        auto [q, kh, vh] = project(m, l, x, theta); // [n, H, P, dh]
        auto att = attend(m, l, q.unsqueeze(2), kh.unsqueeze(2), vh.unsqueeze(2), empty, empty, lambda, count, {0});
        x = tail(m, l, x, heads_last(att, d).reshape({n, P, d}));
    }
    return rms(x.select(1, P - 1));
}

Distinct distinct(const Canvas &c, const Tensor &tiles) {
    const int64_t b = tiles.size(0), T = tiles.size(1);
    // A key per tile, its walk and then its bytes. unique_dim sorts the keys, so each walk is one block.
    auto walk = c.walk.to(tiles.device(), torch::kUInt8).view({1, T, 1}).expand({b, T, 1});
    auto keys = torch::cat({walk, tiles.to(torch::kUInt8)}, 2).view({b * T, P + 1});
    auto [unique, inverse, counts] = at::unique_dim(keys, 0, true, true, false);
    auto walks = unique.select(1, 0).to(torch::kInt64).cpu();
    std::vector<int64_t> w(walks.data_ptr<int64_t>(), walks.data_ptr<int64_t>() + walks.numel());
    Distinct u{unique.narrow(1, 1, P), inverse, {}};
    for (int64_t i = 0; i <= 4; ++i)
        u.starts.push_back(std::lower_bound(w.begin(), w.end(), i) - w.begin());
    return u;
}

Tensor encode_distinct(Model &m, const Canvas &c, const Distinct &u, int64_t chunk) {
    std::vector<Tensor> rows;
    for (int64_t w = 0; w < 4; ++w)
        for (int64_t i = u.starts[w]; i < u.starts[w + 1]; i += chunk)
            rows.push_back(encode(m, c, u.bytes.narrow(0, i, std::min(chunk, u.starts[w + 1] - i)), w));
    return torch::cat(rows, 0);
}

Tensor tile_rows(Model &m, const Canvas &c, const Tensor &tiles, int64_t chunk) {
    auto u = distinct(c, tiles);
    return encode_distinct(m, c, u, chunk).index_select(0, u.inverse).view({tiles.size(0), tiles.size(1), m.cfg.d});
}

Outputs stream(Model &m, const Layout &lay, const Tensor &tiles, const Tensor &labels, const Tensor &tileRows,
               bool forks) {
    const int64_t b = tiles.size(0), d = m.cfg.d, H = m.cfg.heads, T = lay.visible.size(), L = lay.L;
    auto table = rms(m.emb);
    std::vector<Tensor> parts;
    for (int64_t r = 0; r < L; ++r) {
        if (lay.tokens[r] == Tile) {
            parts.push_back(tileRows);
            r += T - 1;
        } else
            parts.push_back(token_row(table, lay.tokens[r], labels));
    }
    auto S = torch::cat(parts, 1); // [b, L, d]
    auto thetaMain = m.angles(lay.posMain);
    // A fork reads all P pixels of its tile.
    Tensor xp, thetaPix;
    if (forks) {
        xp = table.index_select(0, (tiles.to(torch::kInt64) + pixel(0)).reshape({-1})).view({b, T * P, d});
        thetaPix = m.angles(lay.posPix.reshape({T * P, 2}));
    }
    auto empty = S.new_empty({b, H, 0, d / H});
    for (int l : m.visits()) {
        auto [qm, km, vm] = project(m, l, S, thetaMain); // [b, H, L, dh]
        auto att = attend(m, l, qm.unsqueeze(2), km.unsqueeze(2), vm.unsqueeze(2), empty, empty, lay.lamMain,
                          lay.countMain, {0});
        if (forks) {
            // The fork of tile j: its P rows after the rows S[0 : N + 1 + j] of the main stream at this visit.
            auto [qf, kf, vf] = project(m, l, xp, thetaPix);
            auto groups = [&](const Tensor &y) { return y.view({b, H, T, P, d / H}); };
            auto attF = attend(m, l, groups(qf), groups(kf), groups(vf), km, vm, lay.lamFork, lay.countFork, lay.visible);
            xp = tail(m, l, xp, heads_last(attF, d).reshape({b, T * P, d}));
        }
        S = tail(m, l, S, heads_last(att, d).reshape({b, L, d}));
    }
    return {S, forks ? xp.view({b, T, P, d}) : Tensor()};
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
    // Row N + j, before tile j, predicts the pixel the tile starts with.
    result.image = result.image + ce(torch::matmul(out.main.narrow(1, lay.N, T), table), bytes.select(2, 0) + pixel(0)).sum(1);
    if (out.forks.defined()) {
        // Row k < P − 1 of a fork predicts pixel k + 1. The row of the last pixel predicts what the row of
        // its tile does: the pixel the next tile starts with, and after the last tile END_IMAGE.
        auto end = torch::full({b, 1}, END_IMAGE, bytes.options());
        auto next = torch::cat({bytes.select(2, 0).narrow(1, 1, T - 1) + pixel(0), end}, 1);
        auto tok = torch::cat({bytes.narrow(2, 1, P - 1) + pixel(0), next.unsqueeze(2)}, 2);
        result.image = result.image + ce(torch::matmul(out.forks, table), tok).sum({1, 2});
    }
    return result;
}

Tensor recognize(Model &m, const Canvas &c, const Layout &rec, const Tensor &images, int64_t chunk) {
    auto tiles = c.tiles_of(images);
    // The rows after TEXT, the digit among them, do not reach the TEXT row: any digit does.
    auto unseen = torch::zeros({images.size(0)}, torch::TensorOptions().dtype(torch::kInt64).device(images.device()));
    auto out = stream(m, rec, tiles, unseen, tile_rows(m, c, tiles, chunk), false);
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

Update accumulate_update(Model &m, const Canvas &c, const Layout &recognition, const Layout &drawing,
                         const Tensor &images, const Tensor &labels, int64_t micro, bool modalityNorm, int64_t chunk) {
    const int64_t B = images.size(0), T = c.tiles, d = m.cfg.d;
    auto params = m.parameters();
    Vars inputs(params.begin(), params.end());
    const size_t parts = modalityNorm ? 2 : 1; // ∇L_text and ∇L_img, or ∇(L_text + L_img)
    std::vector<std::vector<Tensor>> grads(parts);
    for (auto &g : grads)
        for (auto &p : params)
            g.push_back(torch::zeros_like(p));
    // Pass 1 once per distinct tile of the batch, without autograd.
    auto tiles = c.tiles_of(images);
    auto u = distinct(c, tiles);
    Tensor rows;
    {
        torch::NoGradGuard guard;
        rows = encode_distinct(m, c, u, chunk);
    }
    std::vector<Tensor> dRows(parts);
    for (auto &g : dRows)
        g = torch::zeros_like(rows);
    auto inverse = u.inverse.view({B, T});
    auto sums = torch::zeros({6}, m.emb.options().dtype(torch::kFloat64));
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
            auto withLeaf = inputs;
            withLeaf.push_back(leaf);
            for (size_t p = 0; p < parts; ++p) {
                auto g = torch::autograd::grad({part[p]}, withLeaf, {}, p + 1 < parts, false, true);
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
    for (int64_t w = 0; w < 4; ++w)
        for (int64_t i = u.starts[w]; i < u.starts[w + 1]; i += chunk) {
            const int64_t k = std::min(chunk, u.starts[w + 1] - i);
            auto enc = encode(m, c, u.bytes.narrow(0, i, k), w);
            for (size_t p = 0; p < parts; ++p)
                add_into(grads[p], torch::autograd::grad({enc}, inputs, {dRows[p].narrow(0, i, k)}, p + 1 < parts, false, true),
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
    return {sums, u.bytes.size(0)};
}
} // namespace centi_v3
