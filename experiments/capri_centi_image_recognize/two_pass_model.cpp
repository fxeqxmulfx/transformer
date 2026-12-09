#include "two_pass.hpp"
#include "records.hpp"
#include <cmath>
#include <iostream>
#include <optional>

namespace twopass {
namespace F = torch::nn::functional;
using Vars = torch::autograd::variable_list;

static std::vector<int64_t> snake(int64_t r, int64_t m) {
    std::vector<int64_t> out(m);
    for (int64_t i = 0; i < m; ++i)
        out[i] = r % 2 == 0 ? i : m - 1 - i;
    return out;
}
static Tensor longs(const std::vector<int64_t> &v, std::vector<int64_t> shape, torch::Device dev) {
    return torch::tensor(v, torch::kInt64).view(shape).to(dev);
}

Geometry::Geometry(int64_t s, torch::TensorOptions floats) : side(s) {
    const int64_t stride = TileSide - Overlap;
    grid = (side - Overlap + stride - 1) / stride; // n(side) = ⌈(side − o)/(s − o)⌉
    padded = grid * stride + Overlap;
    tiles = grid * grid;
    pixels = TileSide * TileSide;
    rows = tiles + 5;
    std::vector<int64_t> pix, yx, loc;
    for (int64_t dy = 0; dy < TileSide; ++dy)
        for (int64_t dx : snake(dy, TileSide))
            loc.insert(loc.end(), {dy, dx});
    for (int64_t gy = 0; gy < grid; ++gy)
        for (int64_t gx : snake(gy, grid))
            for (int64_t k = 0; k < pixels; ++k) {
                const int64_t y = gy * stride + loc[2 * k], x = gx * stride + loc[2 * k + 1];
                pix.push_back(y * padded + x);
                yx.insert(yx.end(), {y, x});
            }
    const auto dev = floats.device();
    this->pix = longs(pix, {tiles, pixels}, dev);
    imageYX = longs(yx, {tiles, pixels, 2}, dev);
    local = longs(loc, {pixels, 2}, dev);
    auto k = torch::arange(pixels, floats).view({1, pixels});
    lamEnc = (k + std::exp(1.)).log();
    countEnc = k + 1;
}

Tensor Geometry::tiles_of(const Tensor &images) const {
    const auto b = images.size(0);
    auto edge = torch::arange(padded, torch::TensorOptions().dtype(torch::kInt64).device(images.device()))
                    .clamp_max(side - 1);
    auto full = images.index_select(1, edge).index_select(2, edge).reshape({b, padded * padded});
    return full.index_select(1, pix.reshape({-1})).view({b, tiles, pixels});
}

Layout::Layout(const Geometry &g, bool first, torch::TensorOptions floats) : labelFirst(first) {
    const auto dev = floats.device();
    std::vector<int64_t> head = first ? std::vector<int64_t>{TextId, -2, EndTextId, ImageId} : std::vector<int64_t>{ImageId};
    std::vector<int64_t> tail = first ? std::vector<int64_t>{EndImageId} : std::vector<int64_t>{EndImageId, TextId, -2, EndTextId};
    N = int64_t(head.size()) - 1;
    tokens = head;
    tokens.insert(tokens.end(), g.tiles, -1);
    tokens.insert(tokens.end(), tail.begin(), tail.end());
    const int64_t L = tokens.size();
    centi::require(L == g.rows, "Layout length");
    for (int64_t j = 0; j < g.tiles; ++j)
        visible.push_back(N + 1 + j);
    // §2 pos: a token at row t sits at (t, t); a tile row at its last pixel; pixel (y, x) at (N+1+y, N+1+x).
    auto last = g.imageYX.select(1, g.pixels - 1) + (N + 1); // [T, 2]
    auto diag = torch::arange(L, torch::TensorOptions().dtype(torch::kInt64).device(dev)).view({L, 1}).repeat({1, 2});
    posMain = diag.clone();
    posMain.narrow(0, N + 1, g.tiles).copy_(last);
    posPix = g.imageYX + (N + 1);
    auto t = torch::arange(L, floats).view({1, L});
    lamMain = (t + std::exp(1.)).log();
    countMain = t + 1;
    auto tf = torch::tensor(visible, floats).view({g.tiles, 1}) + torch::arange(g.pixels, floats).view({1, g.pixels});
    lamFork = (tf + std::exp(1.)).log();
    countFork = tf + 1;
    // §4: row t predicts row t + 1.
    std::vector<int64_t> pixelRows, controlRows, controlClass;
    for (int64_t r = 0; r + 1 < L; ++r) {
        const int64_t next = tokens[r + 1];
        if (next == -1)
            pixelRows.push_back(r);
        else if (next == -2)
            digitRow = r;
        else {
            if (next == EndImageId)
                endImageRow = r;
            else {
                controlRows.push_back(r);
                controlClass.push_back(next - TextId);
            }
        }
    }
    this->pixelRows = longs(pixelRows, {g.tiles}, dev);
    this->controlRows = longs(controlRows, {int64_t(controlRows.size())}, dev);
    this->controlClass = longs(controlClass, {int64_t(controlClass.size())}, dev);
}

Model::Model(Config c, torch::TensorOptions floats) : cfg(c) {
    centi::require(c.d % c.heads == 0 && (c.d / c.heads) % 4 == 0, "Head width must be a multiple of four");
    const double sd = 1 / std::sqrt(double(c.d));
    emb = register_parameter("emb", torch::randn({Vocab, c.d}, floats) * sd);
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
struct Rotation {
    Tensor cos, sin; // [..., 1, bands]
    explicit Rotation(const Tensor &theta) : cos(theta.cos().unsqueeze(-2)), sin(theta.sin().unsqueeze(-2)) {}
};
// q, k, v of rows x [..., d] in block l: [..., H, dh], q and k RMS-normalized together and rotated.
std::array<Tensor, 3> project(Model &m, int l, const Tensor &x, const Rotation &rot) {
    const int64_t H = m.cfg.heads, dh = m.cfg.d / H, bands = dh / 2;
    auto shape = x.sizes().vec();
    shape.back() = 3;
    shape.insert(shape.end(), {H, dh});
    auto p = torch::matmul(x, m.wqkv[l]).view(shape);
    auto q = p.select(-3, 0), k = p.select(-3, 1), v = p.select(-3, 2);
    auto inv = torch::rsqrt((q.square().sum(-1, true) + k.square().sum(-1, true)) / (2 * dh) + rmsEps);
    auto turn = [&](const Tensor &y) {
        auto lo = y.narrow(-1, 0, bands), hi = y.narrow(-1, bands, bands);
        return torch::cat({rot.cos * lo - rot.sin * hi, rot.sin * lo + rot.cos * hi}, -1);
    };
    return {turn(q * inv), turn(k * inv), v};
}
// Y = X + γ rms(att W_O), U = rms(silu(Y W_up)), OUT = Y + γ rms(U W_down).
Tensor tail(Model &m, int l, const Tensor &x, const Tensor &att) {
    const double gamma = m.gamma();
    auto y = x + gamma * rms(torch::matmul(att, m.wo[l]));
    auto u = rms(torch::silu(torch::matmul(y, m.wup[l])));
    return y + gamma * rms(torch::matmul(u, m.wdown[l]));
}
Tensor attend(Model &m, int l, const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &kp, const Tensor &vp,
              const Tensor &lambda, const Tensor &count, const std::vector<int64_t> &visible) {
    if (m.referenceAttention)
        return rms_attention_reference(q, k, v, kp, vp, m.gain[l], lambda, count, visible);
    return rms_attention(q, k, v, kp, vp, m.gain[l], lambda, count, visible);
}
// [b, L, H, dh] → [b, H, 1, L, dh]; [b, T, P, H, dh] → [b, H, T, P, dh].
Tensor heads_first(const Tensor &x) {
    return x.dim() == 4 ? x.permute({0, 2, 1, 3}).unsqueeze(2) : x.permute({0, 3, 1, 2, 4});
}
Tensor heads_last(const Tensor &x, int64_t d) {
    auto y = x.permute({0, 2, 3, 1, 4}); // [b, T, P, H, dh]
    auto shape = y.sizes().vec();
    shape.resize(3);
    shape.push_back(d);
    return y.reshape(shape);
}
Tensor prediction_ce(const Tensor &logits, const Tensor &targets) {
    return F::cross_entropy(logits.reshape({-1, logits.size(-1)}), targets.reshape({-1}),
                            F::CrossEntropyFuncOptions().reduction(torch::kNone))
        .view(targets.sizes());
}
Tensor per_example_ce(const Tensor &logits, const Tensor &targets, int64_t b) {
    return prediction_ce(logits, targets).reshape({b, -1}).sum(1);
}
} // namespace

Tensor encode(Model &m, const Geometry &g, const Tensor &tiles) {
    const int64_t n = tiles.size(0), P = g.pixels, d = m.cfg.d;
    auto embn = rms(m.emb);
    auto x = embn.index_select(0, tiles.reshape({-1})).view({n, P, d});
    // RoPE is relative, so the in-tile coordinates give the scores of the image coordinates (§2).
    Rotation rot(m.angles(g.local));
    auto empty = x.new_empty({n, m.cfg.heads, 0, d / m.cfg.heads});
    for (int l : m.visits()) {
        auto [q, k, v] = project(m, l, x, rot);
        auto att = attend(m, l, q.permute({0, 2, 1, 3}).unsqueeze(2), k.permute({0, 2, 1, 3}).unsqueeze(2),
                          v.permute({0, 2, 1, 3}).unsqueeze(2), empty, empty, g.lamEnc, g.countEnc, {0});
        x = tail(m, l, x, att.squeeze(2).permute({0, 2, 1, 3}).reshape({n, P, d}));
    }
    return rms(x.select(1, P - 1));
}

StreamLoss stream(Model &m, const Geometry &g, const Layout &lay, const Tensor &tiles, const Tensor &labels,
                  const Tensor &tileRows, bool forks) {
    const int64_t b = tiles.size(0), d = m.cfg.d, T = g.tiles, P = g.pixels, L = g.rows;
    auto embn = rms(m.emb);
    std::vector<Tensor> parts;
    for (int64_t r = 0; r < L; ++r) {
        const int64_t id = lay.tokens[r];
        if (id == -1) {
            parts.push_back(tileRows);
            r += T - 1;
        } else if (id == -2)
            parts.push_back(embn.index_select(0, labels + Digit0).unsqueeze(1));
        else
            parts.push_back(embn[id].view({1, 1, d}).expand({b, 1, d}));
    }
    auto s = torch::cat(parts, 1); // S [b, L, d]
    auto bytes = tiles.to(torch::kInt64);
    Rotation rotMain(m.angles(lay.posMain));
    Tensor xp;
    std::optional<Rotation> rotPix;
    if (forks) {
        xp = embn.index_select(0, bytes.reshape({-1})).view({b, T, P, d});
        rotPix.emplace(m.angles(lay.posPix));
    }
    auto empty = s.new_empty({b, m.cfg.heads, 0, d / m.cfg.heads});
    for (int l : m.visits()) {
        auto [qm, km, vm] = project(m, l, s, rotMain);
        auto kmh = km.permute({0, 2, 1, 3}), vmh = vm.permute({0, 2, 1, 3}); // [b, H, L, dh]
        auto att = attend(m, l, heads_first(qm), kmh.unsqueeze(2), vmh.unsqueeze(2), empty, empty, lay.lamMain,
                          lay.countMain, {0});
        if (forks) {
            auto [qf, kf, vf] = project(m, l, xp, *rotPix);
            auto attF = attend(m, l, heads_first(qf), heads_first(kf), heads_first(vf), kmh, vmh, lay.lamFork,
                               lay.countFork, lay.visible);
            xp = tail(m, l, xp, heads_last(attF, d));
        }
        s = tail(m, l, s, att.squeeze(2).permute({0, 2, 1, 3}).reshape({b, L, d}));
    }
    StreamLoss out;
    auto pixelRows = embn.narrow(0, 0, Bytes).t();
    out.mainPixelCE = prediction_ce(torch::matmul(s.index_select(1, lay.pixelRows), pixelRows), bytes.select(2, 0));
    out.mainPixels = out.mainPixelCE.sum(1);
    out.digitLogits = torch::matmul(s.select(1, lay.digitRow), embn.narrow(0, Digit0, 10).t());
    out.digit = F::cross_entropy(out.digitLogits, labels, F::CrossEntropyFuncOptions().reduction(torch::kNone));
    auto controlRows = embn.narrow(0, TextId, Controls).t();
    auto end = torch::matmul(s.select(1, lay.endImageRow), controlRows);
    out.endImage = F::cross_entropy(end, torch::full({b}, EndImageId - TextId, bytes.options()),
                                    F::CrossEntropyFuncOptions().reduction(torch::kNone));
    out.controls = per_example_ce(torch::matmul(s.index_select(1, lay.controlRows), controlRows),
                                  lay.controlClass.view({1, -1}).expand({b, -1}), b);
    if (forks) {
        out.forkPixelCE = prediction_ce(torch::matmul(xp.narrow(2, 0, P - 1), pixelRows), bytes.narrow(2, 1, P - 1));
        out.forkPixels = out.forkPixelCE.sum({1, 2});
    } else
        out.forkPixels = torch::zeros_like(out.mainPixels);
    return out;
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
    Rotation rot(m.angles(pos));
    auto t = torch::arange(n, n + rows, x.options()).view({1, rows});
    auto lambda = (t + std::exp(1.)).log(), count = t + 1;
    const auto order = m.visits();
    for (size_t v = 0; v < order.size(); ++v) {
        const int l = order[v];
        auto [q, k, val] = project(m, l, x, rot);
        auto kh = k.permute({0, 2, 1, 3}), vh = val.permute({0, 2, 1, 3}); // [b, H, rows, dh]
        auto att = attend(m, l, q.permute({0, 2, 1, 3}).unsqueeze(2), kh.unsqueeze(2), vh.unsqueeze(2),
                          c.keys[v].narrow(2, 0, n), c.values[v].narrow(2, 0, n), lambda, count, {n});
        c.keys[v].narrow(2, n, rows).copy_(kh);
        c.values[v].narrow(2, n, rows).copy_(vh);
        x = tail(m, l, x, att.squeeze(2).permute({0, 2, 1, 3}).reshape({b, rows, d}));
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
Tensor squared_norm(const std::vector<Tensor> &grads) {
    auto total = torch::zeros({}, grads.front().options().dtype(torch::kFloat64));
    for (const auto &t : grads)
        total += t.to(torch::kFloat64).square().sum();
    return total;
}
} // namespace

UpdateStats accumulate_update(Model &m, const Geometry &g, const Layout &recognition, const Layout &drawing,
                              const Tensor &images, const Tensor &labels, int64_t micro, bool modalityNorm,
                              int64_t encodeChunk) {
    const int64_t B = images.size(0), T = g.tiles, d = m.cfg.d;
    auto params = m.parameters();
    std::vector<Tensor> digitGrads, imageGrads;
    for (auto &p : params) {
        digitGrads.push_back(torch::zeros_like(p));
        imageGrads.push_back(modalityNorm ? torch::zeros_like(p) : Tensor());
    }
    // Pass 1 once per distinct tile of the batch, without autograd.
    auto tiles = g.tiles_of(images);
    auto [distinct, inverse, unusedCounts] = at::unique_dim(tiles.view({B * T, g.pixels}), 0, false, true, false);
    distinct = distinct.to(torch::kInt64);
    const int64_t n = distinct.size(0);
    Tensor rows = torch::empty({n, d}, m.emb.options());
    {
        torch::NoGradGuard guard;
        for (int64_t c0 = 0; c0 < n; c0 += encodeChunk) {
            const int64_t c = std::min(encodeChunk, n - c0);
            rows.narrow(0, c0, c).copy_(encode(m, g, distinct.narrow(0, c0, c)));
        }
    }
    auto dRowsDigit = torch::zeros_like(rows), dRowsImage = modalityNorm ? torch::zeros_like(rows) : Tensor();
    auto sums = torch::zeros({12}, m.emb.options().dtype(torch::kFloat64));
    auto inverseRows = inverse.view({B, T});
    for (const Layout *lay : {&recognition, &drawing}) {
        const int64_t parity = lay->labelFirst ? 1 : 0;
        auto order = torch::arange(parity, B, 2, labels.options());
        for (int64_t i = 0; i < order.size(0); i += micro) {
            auto ex = order.narrow(0, i, std::min(micro, order.size(0) - i));
            const int64_t b = ex.size(0);
            auto inv = inverseRows.index_select(0, ex).reshape({-1});
            auto leaf = rows.index_select(0, inv).view({b, T, d}).requires_grad_(true);
            auto loss = stream(m, g, *lay, tiles.index_select(0, ex), labels.index_select(0, ex), leaf, true);
            auto digit = loss.digit.sum() / B, imageLoss = loss.image().sum() / B;
            Vars inputs(params.begin(), params.end());
            inputs.push_back(leaf);
            auto scatter = [&](Tensor &into, const Tensor &grad) {
                if (grad.defined())
                    into.index_add_(0, inv, grad.reshape({b * T, d}));
            };
            if (modalityNorm) {
                auto gd = torch::autograd::grad({digit}, inputs, {}, true, false, true);
                add_into(digitGrads, gd, params.size());
                scatter(dRowsDigit, gd.back());
                auto gi = torch::autograd::grad({imageLoss}, inputs, {}, false, false, true);
                add_into(imageGrads, gi, params.size());
                scatter(dRowsImage, gi.back());
            } else {
                auto gt = torch::autograd::grad({digit + imageLoss}, inputs, {}, false, false, true);
                add_into(digitGrads, gt, params.size());
                scatter(dRowsDigit, gt.back());
            }
            torch::NoGradGuard guard;
            const int64_t at = lay->labelFirst ? 5 : 0;
            for (auto [k, part] : std::vector<std::pair<int, Tensor>>{
                     {0, loss.digit}, {1, loss.mainPixels}, {2, loss.forkPixels}, {3, loss.endImage}, {4, loss.controls}})
                sums[at + k] += part.detach().sum().to(torch::kFloat64);
        }
    }
    // Pass 1 again with autograd, carrying the tile rows' gradients into the parameters.
    for (int64_t c0 = 0; c0 < n; c0 += encodeChunk) {
        const int64_t c = std::min(encodeChunk, n - c0);
        auto enc = encode(m, g, distinct.narrow(0, c0, c));
        Vars inputs(params.begin(), params.end());
        if (modalityNorm) {
            add_into(digitGrads, torch::autograd::grad({enc}, inputs, {dRowsDigit.narrow(0, c0, c)}, true, false, true),
                     params.size());
            add_into(imageGrads, torch::autograd::grad({enc}, inputs, {dRowsImage.narrow(0, c0, c)}, false, false, true),
                     params.size());
        } else
            add_into(digitGrads, torch::autograd::grad({enc}, inputs, {dRowsDigit.narrow(0, c0, c)}, false, false, true),
                     params.size());
    }
    torch::NoGradGuard guard;
    if (modalityNorm) {
        auto dn = squared_norm(digitGrads).sqrt(), in = squared_norm(imageGrads).sqrt();
        sums[10].copy_(dn), sums[11].copy_(in);
        auto ds = dn.clamp_min(1e-30).reciprocal().to(m.emb.scalar_type());
        auto is = in.clamp_min(1e-30).reciprocal().to(m.emb.scalar_type());
        for (size_t i = 0; i < params.size(); ++i)
            params[i].mutable_grad() = digitGrads[i] * ds + imageGrads[i] * is;
    } else
        for (size_t i = 0; i < params.size(); ++i)
            params[i].mutable_grad() = digitGrads[i];
    return {sums, n};
}

// The batch gradient against plain autograd: every tile row encoded under the same graph, the
// attention from its definition, both losses differentiated directly. FP64, a 20 × 20 image.
void check_update() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    torch::manual_seed(5);
    Config c{16, 2, 4, 24, 2};
    Model m(c, opt);
    m.delta.data().normal_(0, 0.3);
    for (auto &gn : m.gain)
        gn.data().uniform_(0.5, 1.5);
    Geometry g(20, opt);
    Layout rec(g, false, opt), draw(g, true, opt);
    const int64_t B = 6;
    auto images = torch::randint(0, 4, {B, 20, 20}, opt.dtype(torch::kUInt8)) * 85;
    images.narrow(1, 0, 17).fill_(255); // two blank tile rows exercise the deduplication
    auto labels = torch::randint(0, 10, {B}, opt.dtype(torch::kInt64));
    auto params = m.parameters();
    for (bool norm : {true, false}) {
        m.zero_grad();
        auto stats = accumulate_update(m, g, rec, draw, images, labels, 2, norm, 5);
        std::vector<Tensor> mine;
        for (auto &p : params)
            mine.push_back(p.grad().clone());
        m.referenceAttention = true;
        auto tiles = g.tiles_of(images);
        Tensor digit = torch::zeros({}, opt), image = torch::zeros({}, opt);
        for (const Layout *lay : {&rec, &draw}) {
            auto ex = torch::arange(lay->labelFirst ? 1 : 0, B, 2, labels.options());
            auto t = tiles.index_select(0, ex);
            auto rows = encode(m, g, t.reshape({-1, g.pixels}).to(torch::kInt64)).view({ex.size(0), g.tiles, c.d});
            auto loss = stream(m, g, *lay, t, labels.index_select(0, ex), rows, true);
            digit = digit + loss.digit.sum() / B;
            image = image + loss.image().sum() / B;
        }
        Vars inputs(params.begin(), params.end());
        std::vector<Tensor> ref;
        if (norm) {
            auto gd = torch::autograd::grad({digit}, inputs, {}, true, false, true);
            auto gi = torch::autograd::grad({image}, inputs, {}, false, false, true);
            auto zero = [](const Tensor &x, const Tensor &p) { return x.defined() ? x : torch::zeros_like(p); };
            std::vector<Tensor> a, b2;
            for (size_t i = 0; i < params.size(); ++i)
                a.push_back(zero(gd[i], params[i])), b2.push_back(zero(gi[i], params[i]));
            auto na = squared_norm(a).sqrt(), nb = squared_norm(b2).sqrt();
            for (size_t i = 0; i < params.size(); ++i)
                ref.push_back(a[i] / na + b2[i] / nb);
        } else {
            auto gt = torch::autograd::grad({digit + image}, inputs, {}, false, false, true);
            for (size_t i = 0; i < params.size(); ++i)
                ref.push_back(gt[i].defined() ? gt[i] : torch::zeros_like(params[i]));
        }
        m.referenceAttention = false;
        double worst = 0, scale = 0;
        for (size_t i = 0; i < params.size(); ++i) {
            worst = std::max(worst, (mine[i] - ref[i]).abs().max().item<double>());
            scale = std::max(scale, ref[i].abs().max().item<double>());
        }
        std::cout << "update modality_norm=" << norm << " distinct=" << stats.distinct << "/" << B * g.tiles
                  << " max_difference=" << worst << " max_gradient=" << scale << '\n';
        centi::require(worst < 1e-10 * std::max(1.0, scale), "Batch gradient differs from autograd");
    }
}
} // namespace twopass
