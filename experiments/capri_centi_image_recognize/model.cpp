#include "model.hpp"
#include <torch/csrc/autograd/custom_function.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>

namespace centi {
using torch::indexing::Slice;
static Tensor rms(Tensor x) {
    return x * torch::rsqrt(x.square().mean(-1, true) + 1e-5);
}
static Tensor longs(const std::vector<int64_t> &v, torch::Device dev) {
    return torch::tensor(v, torch::TensorOptions().dtype(torch::kInt64)).to(dev);
}
void Config::validate() const {
    require(d > 0 && heads > 0 && d % (2 * heads) == 0 && d / (2 * heads) >= 4,
            "Each head needs an even channel count and at least four rotary bands");
    require(depth >= 3 && passes >= 1 && inner > 0 && tile > 0, "Invalid architecture");
}
Geometry::Geometry(int width, int height, int side, torch::Device dev, int channels)
    : w(width), h(height), channels(channels), tile(side), nx((w + side - 1) / side),
      ny((h + side - 1) / side), slots(side * side * channels), count(nx * ny) {
    std::vector<int64_t> idx, local_coords, sp, tp;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            for (int c = 0; c < channels; ++c)
                local_coords.insert(local_coords.end(), {0, y, x, c});
    for (int by = 0; by < ny; ++by)
        for (int bx = 0; bx < nx; ++bx) {
            sp.insert(sp.end(), {0, by, bx, 0});
            tp.insert(tp.end(), {1, by, bx, 0});
            for (int y = by * side; y < (by + 1) * side; ++y)
                for (int x = bx * side; x < (bx + 1) * side; ++x)
                    for (int c = 0; c < channels; ++c)
                        idx.push_back(y < h && x < w ? (y * w + x) * channels + c : -1);
        }
    indices = longs(idx, dev).reshape({count, slots});
    valid = indices.ge(0);
    local = longs(local_coords, dev).reshape({slots, 4});
    source_points = longs(sp, dev).reshape({count, 4});
    target_points = longs(tp, dev).reshape({count, 4});
}
Tensor Geometry::tiles(Tensor im) const {
    return im.reshape({-1})
        .index_select(0, indices.clamp_min(0).reshape({-1}))
        .to(torch::kLong)
        .reshape_as(indices)
        .masked_fill(valid.logical_not(), Pad);
}
Tensor Geometry::join(Tensor data) const {
    auto out = torch::empty({h * w * channels}, data.options());
    out.index_copy_(0, indices.masked_select(valid), data.masked_select(valid));
    return out.reshape({h, w, channels}).to(torch::kUInt8);
}
EditModel::EditModel(Config c, int64_t chars) : cfg(c) {
    c.validate();
    auto opt = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
    table =
        register_parameter("embeddings", torch::randn({TextBase + chars, c.d}, opt) / std::sqrt(c.d));
    delta = register_parameter("log_frequency", torch::zeros({c.d / (2 * c.heads)}, opt));
    int64_t wide = 4 * c.d * c.d + c.d * c.inner, down = c.inner * c.d;
    for (int i = 0; i < c.depth; ++i) {
        auto w =
            torch::cat({torch::randn({wide}, opt) / std::sqrt(c.d),
                        torch::randn({down}, opt) / std::sqrt(c.inner), torch::ones({c.heads}, opt)});
        layers.push_back(register_parameter("block_" + std::to_string(i), w));
    }
}
Tensor EditModel::embedding(Tensor ids) {
    auto s = ids.sizes().vec();
    s.push_back(cfg.d);
    return rms(table.index_select(0, ids.reshape({-1})).reshape(s));
}
Tensor EditModel::row(int64_t id) {
    return rms(table[id]);
}
int64_t EditModel::parameter_count() const {
    int64_t total = 0;
    for (const auto &p : parameters())
        total += p.numel();
    return total;
}
} // namespace centi

bool centi_attention_supported(int n, int dh);
void centi_attention_forward(const float *, const float *, const float *, float *, int, int, int, int, int,
                             cudaStream_t);
void centi_attention_backward(const float *, const float *, const float *, const float *, float *,
                              float *, float *, int, int, int, int, int, cudaStream_t);
void centi_residual_forward(const float *, const float *, float *, long, int, float, cudaStream_t);
void centi_residual_backward(const float *, const float *, float *, long, int, float, cudaStream_t);
void centi_gate_forward(const float *, float *, long, int, cudaStream_t);
void centi_gate_backward(const float *, const float *, float *, long, int, cudaStream_t);
namespace centi {
using Ctx = torch::autograd::AutogradContext;
using Vars = torch::autograd::variable_list;
static cudaStream_t stream() {
    return c10::cuda::getCurrentCUDAStream().stream();
}
// Rotated queries and keys and the values, all [b, n, heads, dh]. Queries are the rows
// first..n-1; returns their outputs, [b, n - first, heads, dh].
static Tensor attention_reference(Tensor q, Tensor k, Tensor v, Tensor gain, int64_t first = 0) {
    const auto n = q.size(1), heads = q.size(2);
    q = q.narrow(1, first, n - first).transpose(1, 2);
    k = k.transpose(1, 2);
    v = v.transpose(1, 2);
    auto raw = q.matmul(k.transpose(-2, -1));
    auto rows = torch::arange(first, n, q.options()), cols = torch::arange(n, q.options());
    auto mask = cols.unsqueeze(0) > rows.unsqueeze(1);
    raw = raw.masked_fill(mask, 0);
    auto scores = raw * torch::rsqrt(raw.square().sum(-1, true) / (rows + 1).view({1, 1, -1, 1}) + 1e-8);
    scores = scores * gain.view({1, heads, 1, 1}) * (rows + std::exp(1.)).log().view({1, 1, -1, 1});
    return scores.masked_fill(mask, -INFINITY).softmax(-1).matmul(v).transpose(1, 2);
}
// The attention sublayer from the QKV projection [b, n, 3d] with rotary angles shared by
// every sequence ([n, dh/2]) to the concatenated head outputs [b, n, d]. See attention.cu.
class FusedAttention : public torch::autograd::Function<FusedAttention> {
  public:
    static Tensor forward(Ctx *ctx, Tensor qkv, Tensor theta, Tensor gain, int64_t heads, int64_t first) {
        qkv = qkv.contiguous();
        theta = theta.contiguous();
        gain = gain.contiguous();
        const int b = qkv.size(0), n = qkv.size(1), d = qkv.size(2) / 3, dh = d / heads;
        auto o = torch::empty({b, n - first, d}, qkv.options());
        centi_attention_forward(qkv.data_ptr<float>(), theta.data_ptr<float>(), gain.data_ptr<float>(),
                                o.data_ptr<float>(), b, n, heads, dh, first, stream());
        ctx->save_for_backward({qkv, theta, gain});
        ctx->saved_data["heads"] = heads;
        ctx->saved_data["first"] = first;
        return o;
    }
    static Vars backward(Ctx *ctx, Vars dy) {
        auto s = ctx->get_saved_variables();
        auto &qkv = s[0];
        const int heads = ctx->saved_data["heads"].toInt(), first = ctx->saved_data["first"].toInt();
        const int b = qkv.size(0), n = qkv.size(1), d = qkv.size(2) / 3, dh = d / heads;
        auto dout = dy[0].contiguous();
        auto dqkv = torch::empty_like(qkv);
        auto dtheta = torch::empty({b * heads, n, dh / 2}, qkv.options());
        auto dgain = torch::empty({b, heads}, qkv.options());
        centi_attention_backward(qkv.data_ptr<float>(), s[1].data_ptr<float>(), s[2].data_ptr<float>(),
                                 dout.data_ptr<float>(), dqkv.data_ptr<float>(), dtheta.data_ptr<float>(),
                                 dgain.data_ptr<float>(), b, n, heads, dh, first, stream());
        return {dqkv, dtheta.sum(0), dgain.sum(0), Tensor(), Tensor()};
    }
};
// out = x + gamma rms(a), row-wise over the last dimension.
class Residual : public torch::autograd::Function<Residual> {
  public:
    static Tensor forward(Ctx *ctx, Tensor x, Tensor a, double gamma) {
        x = x.contiguous();
        a = a.contiguous();
        auto out = torch::empty_like(x);
        const int cols = a.size(-1);
        centi_residual_forward(x.data_ptr<float>(), a.data_ptr<float>(), out.data_ptr<float>(),
                               a.numel() / cols, cols, gamma, stream());
        ctx->save_for_backward({a});
        ctx->saved_data["gamma"] = gamma;
        return out;
    }
    static Vars backward(Ctx *ctx, Vars dy) {
        auto a = ctx->get_saved_variables()[0];
        auto g = dy[0].contiguous();
        auto da = torch::empty_like(a);
        const int cols = a.size(-1);
        centi_residual_backward(a.data_ptr<float>(), g.data_ptr<float>(), da.data_ptr<float>(),
                                a.numel() / cols, cols, ctx->saved_data["gamma"].toDouble(), stream());
        return {g, da, Tensor()};
    }
};
// u = rms(silu(h)), row-wise over the last dimension.
class Gate : public torch::autograd::Function<Gate> {
  public:
    static Tensor forward(Ctx *ctx, Tensor h) {
        h = h.contiguous();
        auto u = torch::empty_like(h);
        const int cols = h.size(-1);
        centi_gate_forward(h.data_ptr<float>(), u.data_ptr<float>(), h.numel() / cols, cols, stream());
        ctx->save_for_backward({h});
        return u;
    }
    static Vars backward(Ctx *ctx, Vars dy) {
        auto h = ctx->get_saved_variables()[0];
        auto g = dy[0].contiguous();
        auto dh = torch::empty_like(h);
        const int cols = h.size(-1);
        centi_gate_backward(h.data_ptr<float>(), g.data_ptr<float>(), dh.data_ptr<float>(), h.numel() / cols,
                            cols, stream());
        return {dh};
    }
};
// One block. With `last`, only the final row is returned: keys and values still come from
// every row, while the query, output projection and FFN run for that row alone.
static Tensor block(Tensor x, Tensor p, Tensor delta, Tensor pos, int64_t heads, int64_t inner,
                    double gamma, Precision precision, bool fused, bool last = false) {
    const auto b = x.size(0), n = x.size(1), d = x.size(2), dh = d / heads, bands = dh / 2;
    const int64_t first = last ? n - 1 : 0;
    // The three d x d projection matrices are stored one after another; multiply once.
    auto qkvWeights = p.narrow(0, 0, 3 * d * d).view({3, d, d}).permute({1, 0, 2}).reshape({d, 3 * d});
    auto qkv = linear(x, qkvWeights, precision);
    auto j = torch::arange(bands, pos.options().dtype(torch::kInt64));
    auto freq = torch::exp(delta - j.to(torch::kFloat32) * (2 * std::log(10000.) / dh));
    auto theta = pos.index_select(-1, j.remainder(4)).to(torch::kFloat32) * freq; // [1 or b, n, bands]
    auto gain = p.narrow(0, 4 * d * d + 2 * d * inner, heads);
    Tensor att;
    if (fused && pos.size(0) == 1 && centi_attention_supported(n, dh)) {
        att = FusedAttention::apply(qkv, theta.select(0, 0), gain, heads, first);
    } else {
        auto parts = qkv.view({b, n, 3, heads, dh});
        auto q = parts.select(2, 0), k = parts.select(2, 1), v = parts.select(2, 2);
        auto inv = torch::rsqrt((q.square().sum(-1, true) + k.square().sum(-1, true)) / (2 * dh) +
                                1. / 8388608.);
        auto angle = theta.unsqueeze(-2);
        auto cs = angle.cos(), sn = angle.sin();
        auto rotate = [&](Tensor y) {
            y = y * inv;
            auto lo = y.narrow(-1, 0, bands), hi = y.narrow(-1, bands, bands);
            return torch::cat({cs * lo - sn * hi, sn * lo + cs * hi}, -1);
        };
        att = attention_reference(rotate(q), rotate(k), v, gain, first).reshape({b, n - first, d});
    }
    if (last) {
        x = x.narrow(1, first, 1);
    }
    auto out = p.narrow(0, 3 * d * d, d * d).view({d, d});
    auto up = p.narrow(0, 4 * d * d, d * inner).view({d, inner});
    auto down = p.narrow(0, 4 * d * d + d * inner, inner * d).view({inner, d});
    if (fused) {
        auto y = Residual::apply(x, linear(att, out, precision), gamma);
        auto u = Gate::apply(linear(y, up, precision));
        return Residual::apply(y, linear(u, down, precision), gamma);
    }
    auto y = x + gamma * rms(linear(att, out, precision));
    auto u = rms(torch::silu(linear(y, up, precision)));
    return y + gamma * rms(linear(u, down, precision));
}
// Save each block input, then replay only that block under autograd during backward.
// The shared layer parameters and frequency offsets stay connected to every invocation.
class BlockCheckpoint : public torch::autograd::Function<BlockCheckpoint> {
  public:
    static Tensor forward(Ctx *ctx, Tensor x, Tensor w, Tensor f, Tensor pos, int64_t heads,
                          int64_t inner, double gamma, int64_t precision, bool fused, bool last) {
        ctx->save_for_backward({x, w, f, pos});
        ctx->saved_data["last"] = last;
        ctx->saved_data["heads"] = heads;
        ctx->saved_data["inner"] = inner;
        ctx->saved_data["gamma"] = gamma;
        ctx->saved_data["precision"] = precision;
        ctx->saved_data["fused"] = fused;
        return block(x, w, f, pos, heads, inner, gamma, Precision(precision), fused, last);
    }
    static Vars backward(Ctx *ctx, Vars dy) {
        auto s = ctx->get_saved_variables();
        torch::AutoGradMode enable(true);
        Vars inputs;
        for (int i = 0; i < 3; ++i)
            inputs.push_back(s[i].detach().requires_grad_(true));
        auto y = block(inputs[0], inputs[1], inputs[2], s[3], ctx->saved_data["heads"].toInt(),
                       ctx->saved_data["inner"].toInt(), ctx->saved_data["gamma"].toDouble(),
                       Precision(ctx->saved_data["precision"].toInt()),
                       ctx->saved_data["fused"].toBool(), ctx->saved_data["last"].toBool());
        auto grads = torch::autograd::grad({y}, inputs, {dy[0]});
        grads.resize(10);
        return grads;
    }
};
Tensor EditModel::stack(Tensor x, Tensor pos) {
    return run_stack(x, pos, false);
}
// The final row of the stack, [b, d]: the last block computes only that row's output.
Tensor EditModel::stack_last(Tensor x, Tensor pos) {
    return run_stack(x, pos, true).select(1, 0);
}
Tensor EditModel::run_stack(Tensor x, Tensor pos, bool lastOnly) {
    auto gamma = 1 / std::sqrt(2. * cfg.depth);
    auto step = [&](Tensor z, int l, bool last = false) {
        if (!torch::GradMode::is_enabled() || !cfg.recompute)
            return block(z, layers[l], delta, pos, cfg.heads, cfg.inner, gamma, cfg.precision, cfg.fused, last);
        return BlockCheckpoint::apply(z, layers[l], delta, pos, cfg.heads, cfg.inner, gamma,
                                      int64_t(cfg.precision), cfg.fused, last);
    };
    auto pre = step(x, 0);
    Tensor previous;
    for (int pass = 0; pass < cfg.passes; ++pass) {
        x = pre;
        for (int l = 1; l < cfg.depth - 1; ++l) {
            if (previous.defined())
                x = x + gamma * previous;
            x = step(x, l);
        }
        previous = x;
    }
    return step(previous, cfg.depth - 1, lastOnly);
}
Tensor EditModel::encode(Tensor tiles, const Geometry &g) {
    auto tokens = torch::cat({tiles, torch::full({tiles.size(0), 1}, Summary, tiles.options())}, 1);
    auto pos = torch::cat({g.local, g.local.narrow(0, 0, 1)}).unsqueeze(0);
    // On SD19 digits, accuracy did not differ measurably with and without this RMSNorm
    // (--summary-norm raw) over five seeds; see "Toward 99% on HSF 4" in the README.
    auto summary = stack_last(embedding(tokens), pos); // row g.slots, the SUMMARY marker
    return row(Past) + (cfg.summaryNorm ? rms(summary) : summary);
}
static Tensor digit_tiles(Tensor images, const Geometry &g) {
    const int64_t batch = images.size(0);
    return images.reshape({batch, -1})
        .index_select(1, g.indices.clamp_min(0).flatten())
        .to(torch::kLong)
        .reshape({batch, g.count, g.slots})
        .masked_fill(g.valid.logical_not(), Pad)
        .reshape({batch * g.count, g.slots});
}
// The local call sees only a tile's tokens at the fixed in-tile positions, so equal
// tiles have equal summaries. Encode each distinct tile of the batch once; `inverse`
// maps every tile to its distinct row. A 64-bit hash groups the tiles and a full
// comparison confirms every group, falling back to an exact row sort on a collision.
static std::pair<Tensor, Tensor> distinct_tiles(Tensor tiles, bool enabled) {
    if (!enabled)
        return {tiles, torch::arange(tiles.size(0), tiles.options())};
    static Tensor multipliers; // fixed odd 64-bit multipliers, one per slot
    if (!multipliers.defined() || multipliers.size(0) != tiles.size(1) ||
        multipliers.device() != tiles.device()) {
        auto generator = at::detail::createCPUGenerator(0x5eed);
        multipliers = (torch::randint(1LL << 62, {tiles.size(1)}, generator,
                                      torch::TensorOptions(torch::kInt64)) * 2 + 1)
                          .to(tiles.device());
    }
    auto keys = (tiles * multipliers).sum(1);
    auto [values, inverse, counts] = at::_unique2(keys, true, true, false);
    auto first = torch::empty({values.size(0)}, inverse.options());
    first.scatter_(0, inverse, torch::arange(inverse.size(0), inverse.options()));
    auto distinct = tiles.index_select(0, first);
    if (distinct.index_select(0, inverse).equal(tiles))
        return {distinct, inverse};
    auto [rows, exact, unused] = at::unique_dim(tiles, 0, true, true, false);
    return {rows, exact};
}
DigitBatch EditModel::digit_batch(Tensor images, Tensor labels, const Geometry &g) {
    auto [distinct, inverse] = distinct_tiles(digit_tiles(images, g), cfg.distinct);
    return {distinct, inverse, labels};
}
Tensor EditModel::digit_summaries(const DigitBatch &batch, const Geometry &g) {
    lastDistinct = batch.distinct.size(0);
    std::vector<Tensor> summaries;
    for (auto &part : batch.distinct.split(cfg.chunk))
        summaries.push_back(encode(part, g));
    return torch::cat(summaries).index_select(0, batch.inverse).reshape({-1, g.count, cfg.d});
}
// Read the ten digit rows at NEXT following the source and TXT marker.
Tensor EditModel::digit_readout(Tensor summaries, const Geometry &g) {
    auto batch = summaries.size(0);
    auto device = summaries.device();
    auto markers = embedding(longs({Src, EndSrc, Txt, Next}, device)).expand({batch, 4, cfg.d});
    auto rows = torch::cat({markers.narrow(1, 0, 1), summaries, markers.slice(1, 1)}, 1);
    auto offsets = longs({-1, 0, 0, 0, -1, 1, 0, 0, -1, 2, 0, 0, -1, 3, 0, 0}, device).view({4, 4});
    auto pos = torch::cat({offsets.narrow(0, 0, 1), g.source_points, offsets.slice(0, 1)}).unsqueeze(0);
    auto hidden = stack_last(rows, pos);
    return linear(hidden, rms(table.narrow(0, TextBase, 10)).t(), cfg.precision);
}
Tensor EditModel::digit_logits(const DigitBatch &batch, const Geometry &g) {
    return digit_readout(digit_summaries(batch, g), g);
}
Tensor EditModel::digit_logits(Tensor images, const Geometry &g) {
    return digit_logits(digit_batch(images, Tensor(), g), g);
}
Tensor EditModel::caption_logits(const RegionContext &afterImage, Tensor prefix, Tensor choices) {
    auto &[rows, positions] = afterImage;
    auto reply = torch::cat({embedding(longs({EndImage, Txt}, prefix.device())), embedding(prefix)});
    auto offset = torch::arange(reply.size(0), prefix.options());
    // Source tiles have axis 0, answer tiles axis 1, and the trailing text axis 2.
    auto coords = torch::stack({torch::full_like(offset, 2), offset, torch::zeros_like(offset),
                                torch::zeros_like(offset)}, 1);
    auto x = torch::cat({rows, reply}).unsqueeze(0);
    auto pos = torch::cat({positions, coords}).unsqueeze(0);
    auto hidden = stack(x, pos).squeeze(0).narrow(0, rows.size(0) + 1, prefix.size(0) + 1);
    return linear(hidden, embedding(choices).t(), cfg.precision);
}
double EditModel::backward_digits(Tensor images, Tensor labels, const Geometry &g) {
    return backward_digits(digit_batch(images, labels, g), g).item<double>();
}
// Mean cross-entropy of the batch, left on the device; gradients accumulate in .grad().
Tensor EditModel::backward_digits(const DigitBatch &batch, const Geometry &g) {
    const auto &distinct = batch.distinct;
    lastDistinct = distinct.size(0);
    const int64_t chunk = cfg.chunk;
    auto spread = [&](Tensor local) {
        return local.index_select(0, batch.inverse).reshape({-1, g.count, cfg.d});
    };
    if (chunk >= distinct.size(0)) {
        // One local call for the whole batch: autograd runs straight through it.
        auto loss = torch::nn::functional::cross_entropy(digit_readout(spread(encode(distinct, g)), g),
                                                         batch.labels);
        loss.backward();
        return loss.detach();
    }
    Tensor local;
    {
        torch::NoGradGuard guard;
        std::vector<Tensor> parts;
        for (auto &part : distinct.split(chunk))
            parts.push_back(encode(part, g));
        local = torch::cat(parts);
    }
    // Differentiate the regional call once, then propagate the summed adjoints of each
    // distinct tile through the local encoder chunk by chunk, at the same weights.
    local.requires_grad_(true);
    auto loss = torch::nn::functional::cross_entropy(digit_readout(spread(local), g), batch.labels);
    loss.backward();
    auto adjoints = local.grad();
    for (int64_t start = 0; start < distinct.size(0); start += chunk) {
        auto end = std::min(start + chunk, distinct.size(0));
        encode(distinct.slice(0, start, end), g).backward(adjoints.slice(0, start, end));
    }
    return loss.detach();
}
RegionContext EditModel::prompt(Tensor src, Tensor text, const Geometry &g) {
    auto opt = g.indices.options();
    auto make = [&](std::initializer_list<int64_t> ids) {
        return longs(std::vector<int64_t>(ids), src.device());
    };
    auto symbols = text.defined() ? torch::cat({make({Src, EndSrc, Txt}), text, make({EndTxt, Image})})
                                  : make({Src, EndSrc, Image});
    auto e = embedding(symbols);
    auto offsets = torch::arange(symbols.numel(), opt);
    auto points = torch::stack(
        {torch::full_like(offsets, -1), offsets, torch::zeros_like(offsets), torch::zeros_like(offsets)},
        1);
    return {torch::cat({e.narrow(0, 0, 1), encode(g.tiles(src), g), e.slice(0, 1)}),
            torch::cat({points.narrow(0, 0, 1), g.source_points, points.slice(0, 1)})};
}
Tensor EditModel::cell_rows(Tensor latent, Tensor prior, const Geometry &g) {
    auto b = latent.size(0), n = prior.size(1);
    auto x = torch::cat({(latent + row(Draw)).unsqueeze(1),
                         row(Start).view({1, 1, -1}).expand({b, 1, -1}), embedding(prior)},
                        1);
    auto pos = torch::cat({g.local.narrow(0, 0, 1), g.local.narrow(0, 0, n + 1)}).unsqueeze(0);
    return stack(x, pos).slice(1, 1);
}
Tensor EditModel::pixel_logits(Tensor src, Tensor dst, Tensor text, const Geometry &g, RegionContext *afterImage) {
    auto [base, points] = prompt(src, text, g);
    auto tiles = g.tiles(dst);
    Tensor earlier;
    if (afterImage) {
        earlier = encode(tiles, g);
        *afterImage = {torch::cat({base, earlier}), torch::cat({points, g.target_points})};
    } else if (g.count > 1) {
        earlier = encode(tiles.narrow(0, 0, g.count - 1), g);
    }
    std::vector<Tensor> contexts, positions;
    for (int i = 0; i < g.count; ++i) {
        auto x = i ? torch::cat({base, earlier.narrow(0, 0, i)}) : base;
        auto q = torch::cat({x, row(Next).unsqueeze(0)});
        contexts.push_back(torch::constant_pad_nd(q, {0, 0, 0, g.count - 1 - i}, 0));
        positions.push_back(torch::constant_pad_nd(
            torch::cat({points, g.target_points.narrow(0, 0, i + 1)}), {0, 0, 0, g.count - 1 - i}, 0));
    }
    auto hidden = stack(torch::stack(contexts), torch::stack(positions));
    auto i = torch::arange(g.count, tiles.options());
    auto latent = hidden.index({i, i + base.size(0)});
    auto rows = cell_rows(latent, tiles.narrow(1, 0, g.slots - 1), g);
    return linear(rows, rms(table.narrow(0, 0, 256)).t(), cfg.precision);
}
Tensor most_likely_token(const Tensor &logits) {
    return logits.argmax(-1, true);
}
Tensor sample_token(const Tensor &logits) {
    return torch::multinomial(logits.softmax(-1), 1);
}
Tensor EditModel::generate(Tensor src, Tensor text, const Geometry &g, RegionContext *afterImage,
                           TokenSelector select) {
    torch::NoGradGuard guard;
    auto [ctx, pos] = prompt(src, text, g);
    std::vector<Tensor> output;
    const auto lookup = rms(table.narrow(0, 0, 256)).t();
    for (int i = 0; i < g.count; ++i) {
        auto query = torch::cat({ctx, row(Next).unsqueeze(0)}).unsqueeze(0);
        auto pts = torch::cat({pos, g.target_points.narrow(0, i, 1)});
        auto z = stack(query, pts.unsqueeze(0)).select(1, query.size(1) - 1);
        auto prior = torch::empty({1, 0}, g.indices.options());
        for (int j = 0; j < g.slots; ++j) {
            int y = (i / g.nx) * g.tile + (j / g.channels) / g.tile,
                x = (i % g.nx) * g.tile + (j / g.channels) % g.tile;
            auto id =
                (y < g.h && x < g.w)
                    ? select(linear(cell_rows(z, prior, g).select(1, j), lookup, cfg.precision))
                    : torch::full({1, 1}, Pad, g.indices.options());
            prior = torch::cat({prior, id}, 1);
        }
        output.push_back(prior);
        if (afterImage || i + 1 < g.count) {
            ctx = torch::cat({ctx, encode(prior, g)});
            pos = pts;
        }
    }
    if (afterImage)
        *afterImage = {ctx, pos};
    return g.join(torch::cat(output));
}
void check_digits() {
    Config c;
    c.d = 16;
    c.heads = 2;
    c.inner = 32;
    c.depth = 3;
    c.passes = 1;
    c.tile = 2;
    c.precision = Precision::Fp32;
    EditModel model(c, 10);
    Geometry g(17, 17, c.tile, torch::kCUDA, 1);
    // Bilevel pixels repeat 2 x 2 tiles, so the distinct-tile path is exercised.
    auto images = torch::randint(2, {2, g.h, g.w}, g.indices.options().dtype(torch::kUInt8)) * 255;
    auto labels = longs({0, 9}, torch::kCUDA);
    auto params = model.parameters();
    // Reference: unfused attention, autograd through one call storing every block.
    model.cfg.fused = false;
    model.cfg.recompute = false;
    model.cfg.distinct = false;
    auto scores = model.digit_logits(images, g);
    TORCH_CHECK(scores.size(0) == 2 && scores.size(1) == 10, "Unexpected digit output shape");
    auto loss = torch::nn::functional::cross_entropy(scores, labels);
    auto direct = torch::autograd::grad({loss}, params);
    for (bool fused : {false, true})
        for (bool recompute : {true, false})
            for (int64_t chunk : {int64_t(1) << 40, int64_t(5)}) {
                model.cfg.fused = fused;
                model.cfg.recompute = recompute;
                model.cfg.chunk = chunk;
                model.cfg.distinct = true;
                model.zero_grad();
                auto value = model.backward_digits(images, labels, g);
                TORCH_CHECK(std::abs(value - loss.item<double>()) < 1e-5, "Digit loss replay mismatch");
                for (size_t i = 0; i < params.size(); ++i)
                    TORCH_CHECK(torch::allclose(params[i].grad(), direct[i], 2e-4, 2e-5),
                                "Digit gradient mismatch");
            }
    // Zero residual writes preserve the NEXT embedding. Give it an RMS well below one
    // so a second normalization at the classifier would change the logits.
    torch::NoGradGuard guard;
    for (auto &weights : model.layers)
        weights.zero_();
    model.table[Next].fill_(0.001);
    model.table[TextBase].fill_(2);
    auto hidden = model.embedding(longs({Next}, torch::kCUDA));
    auto digitIds = torch::arange(TextBase, TextBase + 10, g.indices.options());
    auto expected = hidden.matmul(model.embedding(digitIds).t());
    auto actual = model.digit_logits(images, g);
    TORCH_CHECK(torch::allclose(actual, expected.expand_as(actual), 1e-5, 1e-6),
                "Digit logits must use the raw final row and normalized digit embeddings");
}
void check_edit_model() {
    torch::NoGradGuard guard;
    Config c;
    c.d = 16;
    c.heads = 2;
    c.inner = 32;
    c.depth = 4;
    c.passes = 2;
    c.tile = 2;
    c.precision = Precision::Fp32;
    EditModel model(c, 2);
    Geometry g(3, 1, c.tile, torch::kCUDA);
    auto image = torch::arange(9, g.indices.options()).reshape({1, 3, 3}).to(torch::kUInt8);
    TORCH_CHECK(g.join(g.tiles(image)).equal(image), "Padded tile round trip failed");
    auto text = longs({TextBase, TextBase + 1}, torch::kCUDA);
    auto out = model.generate(image, text, g);
    auto replay = model.pixel_logits(image, out, text, g);
    // Compute the first RGB prediction directly from the planner's final NEXT row.
    auto [context, points] = model.prompt(image, text, g);
    auto next = model.embedding(longs({Next}, torch::kCUDA));
    auto regional = model.stack(torch::cat({context, next}).unsqueeze(0),
                                torch::cat({points, g.target_points.narrow(0, 0, 1)}).unsqueeze(0));
    auto decoderInput = model.embedding(longs({Draw, Start}, torch::kCUDA));
    decoderInput[0].add_(regional[0][context.size(0)]);
    auto origin = g.local.narrow(0, 0, 1);
    auto firstCell = model.stack(decoderInput.unsqueeze(0), torch::cat({origin, origin}).unsqueeze(0));
    auto rgb = model.embedding(torch::arange(256, g.indices.options()));
    auto expected = firstCell[0][1].matmul(rgb.t());
    TORCH_CHECK(torch::allclose(replay[0][0], expected, 1e-5, 1e-5),
                "RGB decoder must receive the raw regional NEXT row");
    TORCH_CHECK(replay.argmax(-1).masked_select(g.valid).equal(g.tiles(out).masked_select(g.valid)),
                "Greedy output differs from teacher forcing on the emitted image");
    auto changed = out.clone();
    changed.index_put_({0, 2, 2}, 255 - out.index({0, 2, 2}));
    auto again = model.pixel_logits(image, changed, text, g);
    auto real = g.valid.unsqueeze(-1);
    TORCH_CHECK(torch::allclose(replay.masked_select(real), again.masked_select(real), 1e-5, 1e-5),
                "The last true RGB byte changed an eligible prediction");
    {
        torch::AutoGradMode enable(true);
        auto x = torch::randn({1, 3, c.d}, model.table.options()).requires_grad_(true);
        auto w = model.layers.front(), f = model.delta;
        auto p = g.local.narrow(0, 0, 3).unsqueeze(0);
        const double gamma = 1 / std::sqrt(2. * c.depth);
        auto ref = block(x, w, f, p, c.heads, c.inner, gamma, Precision::Fp32, false);
        auto actual = BlockCheckpoint::apply(x, w, f, p, c.heads, c.inner, gamma, int64_t(0), false, false);
        auto dy = torch::randn_like(actual);
        auto direct = torch::autograd::grad({ref}, {x, w, f}, {dy});
        auto recomputed = torch::autograd::grad({actual}, {x, w, f}, {dy});
        for (size_t i = 0; i < direct.size(); ++i)
            TORCH_CHECK(torch::allclose(direct[i], recomputed[i], 1e-5, 1e-6),
                        "Block gradient mismatch");
    }
    for (auto &p : model.parameters())
        p.zero_();
    auto scores = model.pixel_logits(image, out, text, g);
    auto ce = torch::nn::functional::cross_entropy(
        scores.reshape({-1, 256}), g.tiles(out).flatten(),
        torch::nn::functional::CrossEntropyFuncOptions().ignore_index(Pad));
    TORCH_CHECK(std::abs(ce.item<double>() - std::log(256.)) < 1e-5,
                "RGB zero-checkpoint baseline failed");
}
} // namespace centi
namespace centi {
// The fused block (attention, residual and gate kernels) against the LibTorch reference.
void check_attention() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    for (auto [b, n, d, heads, inner] : {std::tuple{3, 65, 16, 2, 32}, {2, 260, 32, 2, 64}, {2, 260, 16, 2, 32},
                                         {2, 90, 48, 3, 96}, {1, 7, 64, 1, 128}, {2, 33, 32, 1, 32}}) {
        const int dh = d / heads;
        TORCH_CHECK(centi_attention_supported(n, dh), "Fused attention unavailable for a checked shape");
        auto x = torch::randn({b, n, d}, opt).requires_grad_(true);
        auto p = torch::cat({torch::randn({4 * d * d + 2 * d * inner}, opt) / std::sqrt(d),
                             torch::rand({heads}, opt) + 0.5})
                     .requires_grad_(true);
        auto delta = (0.1 * torch::randn({dh / 2}, opt)).requires_grad_(true);
        auto pos = torch::randint(-3, 9, {1, n, 4}, opt.dtype(torch::kInt64));
        const double gamma = 0.3;
        auto full = block(x, p, delta, pos, heads, inner, gamma, Precision::Fp32, false);
        for (bool last : {false, true}) {
        auto dy = torch::randn({b, last ? 1 : n, d}, opt);
        auto ref = block(x, p, delta, pos, heads, inner, gamma, Precision::Fp32, false, last);
        auto got = block(x, p, delta, pos, heads, inner, gamma, Precision::Fp32, true, last);
        TORCH_CHECK(torch::allclose(ref, full.narrow(1, last ? n - 1 : 0, last ? 1 : n), 1e-5, 1e-6),
                    "The last-row block differs from the last row of the full block");
        TORCH_CHECK((got - ref).norm().item<double>() <= 1e-5 * ref.norm().item<double>(),
                    "Fused block forward mismatch");
        auto refGrad = torch::autograd::grad({ref}, {x, p, delta}, {dy});
        auto gotGrad = torch::autograd::grad({got}, {x, p, delta}, {dy});
        for (size_t i = 0; i < refGrad.size(); ++i) {
            auto err = (gotGrad[i] - refGrad[i]).norm().item<double>();
            TORCH_CHECK(err <= 1e-4 * refGrad[i].norm().item<double>() + 1e-6,
                        "Fused block gradient mismatch in input " + std::to_string(i) + ": " +
                            std::to_string(err / refGrad[i].norm().item<double>()));
        }
        }
    }
}
} // namespace centi
namespace centi {
// Milliseconds per fused attention forward and backward call on random data.
void bench_attention(int sequences, int n, int heads, int dh, int first, int repeat) {
    TORCH_CHECK(centi_attention_supported(n, dh), "Fused attention unavailable for this shape");
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto qkv = torch::randn({sequences, n, 3 * heads * dh}, opt);
    auto theta = torch::randn({n, dh / 2}, opt);
    auto gain = torch::rand({heads}, opt) + 0.5;
    auto o = torch::empty({sequences, n - first, heads * dh}, opt);
    auto dout = torch::randn_like(o), dqkv = torch::empty_like(qkv);
    auto dtheta = torch::empty({sequences * heads, n, dh / 2}, opt), dgain = torch::empty({sequences, heads}, opt);
    auto time = [&](auto call) {
        for (int i = 0; i < 3; ++i)
            call();
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start, stream());
        for (int i = 0; i < repeat; ++i)
            call();
        cudaEventRecord(stop, stream());
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return ms / repeat;
    };
    const float forward = time([&] {
        centi_attention_forward(qkv.data_ptr<float>(), theta.data_ptr<float>(), gain.data_ptr<float>(),
                                o.data_ptr<float>(), sequences, n, heads, dh, first, stream());
    });
    const float backward = time([&] {
        centi_attention_backward(qkv.data_ptr<float>(), theta.data_ptr<float>(), gain.data_ptr<float>(),
                                 dout.data_ptr<float>(), dqkv.data_ptr<float>(), dtheta.data_ptr<float>(),
                                 dgain.data_ptr<float>(), sequences, n, heads, dh, first, stream());
    });
    std::cout << "sequences=" << sequences << " n=" << n << " heads=" << heads << " dh=" << dh
              << " first=" << first << " forward_ms=" << forward << " backward_ms=" << backward << std::endl;
}
} // namespace centi
