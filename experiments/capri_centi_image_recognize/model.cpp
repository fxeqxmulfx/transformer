#include "model.hpp"
#include <torch/csrc/autograd/custom_function.h>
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

static Tensor block(Tensor x, Tensor p, Tensor delta, Tensor pos, int64_t heads, int64_t inner,
                    double gamma, bool mixed) {
    const auto b = x.size(0), n = x.size(1), d = x.size(2), dh = d / heads, bands = dh / 2;
    int64_t offset = 0;
    auto matrix = [&](int64_t rows, int64_t cols) {
        auto w = p.narrow(0, offset, rows * cols).view({rows, cols});
        offset += rows * cols;
        return w;
    };
    auto project_head = [&]() {
        return linear(x, matrix(d, d), mixed).view({b, n, heads, dh}).transpose(1, 2);
    };
    auto q = project_head(), k = project_head(), v = project_head();
    auto inv =
        torch::rsqrt((q.square().sum(-1, true) + k.square().sum(-1, true)) / (2 * dh) + 1. / 8388608.);
    auto j = torch::arange(bands, pos.options().dtype(torch::kInt64));
    auto freq = torch::exp(delta - j.to(torch::kFloat32) * (2 * std::log(10000.) / dh));
    auto theta = pos.index_select(-1, j.remainder(4)).to(torch::kFloat32).unsqueeze(1) * freq;
    auto cs = theta.cos(), sn = theta.sin();
    auto rotate = [&](Tensor y) {
        y = y * inv;
        auto lo = y.narrow(-1, 0, bands), hi = y.narrow(-1, bands, bands);
        return torch::cat({cs * lo - sn * hi, sn * lo + cs * hi}, -1);
    };
    auto raw = rotate(q).matmul(rotate(k).transpose(-2, -1));
    auto rows = torch::arange(n, x.options());
    auto mask = rows.unsqueeze(0) > rows.unsqueeze(1);
    raw = raw.masked_fill(mask, 0);
    auto scores = raw * torch::rsqrt(raw.square().sum(-1, true) / (rows + 1).view({1, 1, n, 1}) + 1e-8);
    auto gain = p.narrow(0, 4 * d * d + 2 * d * inner, heads).view({1, heads, 1, 1});
    scores = scores * gain * (rows + std::exp(1.)).log().view({1, 1, n, 1});
    auto att =
        scores.masked_fill(mask, -INFINITY).softmax(-1).matmul(v).transpose(1, 2).reshape({b, n, d});
    auto y = x + gamma * rms(linear(att, matrix(d, d), mixed));
    auto u = rms(torch::silu(linear(y, matrix(d, inner), mixed)));
    return y + gamma * rms(linear(u, matrix(inner, d), mixed));
}
// Save each block input, then replay only that block under autograd during backward.
// The shared layer parameters and frequency offsets stay connected to every invocation.
class BlockCheckpoint : public torch::autograd::Function<BlockCheckpoint> {
    using Ctx = torch::autograd::AutogradContext;
    using Vars = torch::autograd::variable_list;

  public:
    static Tensor forward(Ctx *ctx, Tensor x, Tensor w, Tensor f, Tensor pos, int64_t heads,
                          int64_t inner, double gamma, bool mixed) {
        ctx->save_for_backward({x, w, f, pos});
        ctx->saved_data["heads"] = heads;
        ctx->saved_data["inner"] = inner;
        ctx->saved_data["gamma"] = gamma;
        ctx->saved_data["mixed"] = mixed;
        return block(x, w, f, pos, heads, inner, gamma, mixed);
    }
    static Vars backward(Ctx *ctx, Vars dy) {
        auto s = ctx->get_saved_variables();
        torch::AutoGradMode enable(true);
        Vars inputs;
        for (int i = 0; i < 3; ++i)
            inputs.push_back(s[i].detach().requires_grad_(true));
        auto y = block(inputs[0], inputs[1], inputs[2], s[3], ctx->saved_data["heads"].toInt(),
                       ctx->saved_data["inner"].toInt(), ctx->saved_data["gamma"].toDouble(),
                       ctx->saved_data["mixed"].toBool());
        auto grads = torch::autograd::grad({y}, inputs, {dy[0]});
        grads.resize(8);
        return grads;
    }
};
Tensor EditModel::stack(Tensor x, Tensor pos) {
    auto gamma = 1 / std::sqrt(2. * cfg.depth);
    auto step = [&](Tensor z, int l) {
        if (!torch::GradMode::is_enabled())
            return block(z, layers[l], delta, pos, cfg.heads, cfg.inner, gamma, cfg.mixed);
        return BlockCheckpoint::apply(z, layers[l], delta, pos, cfg.heads, cfg.inner, gamma, cfg.mixed);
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
    return step(previous, cfg.depth - 1);
}
Tensor EditModel::encode(Tensor tiles, const Geometry &g) {
    auto tokens = torch::cat({tiles, torch::full({tiles.size(0), 1}, Summary, tiles.options())}, 1);
    auto pos = torch::cat({g.local, g.local.narrow(0, 0, 1)}).unsqueeze(0);
    // TODO: Compare SD19 validation accuracy with and without RMSNorm on the SUMMARY row.
    return row(Past) + rms(stack(embedding(tokens), pos).select(1, g.slots));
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
Tensor EditModel::digit_summaries(Tensor tiles, const Geometry &g, int64_t chunk) {
    std::vector<Tensor> summaries;
    for (auto &part : tiles.split(chunk))
        summaries.push_back(encode(part, g));
    return torch::cat(summaries).reshape({-1, g.count, cfg.d});
}
// The host opens a one-character text answer. Only the ten digit rows are eligible.
Tensor EditModel::digit_readout(Tensor summaries, const Geometry &g) {
    auto batch = summaries.size(0);
    auto device = summaries.device();
    auto markers = embedding(longs({Src, EndSrc, Txt, Next}, device)).expand({batch, 4, cfg.d});
    auto rows = torch::cat({markers.narrow(1, 0, 1), summaries, markers.slice(1, 1)}, 1);
    auto offsets = longs({-1, 0, 0, 0, -1, 1, 0, 0, -1, 2, 0, 0, -1, 3, 0, 0}, device).view({4, 4});
    auto pos = torch::cat({offsets.narrow(0, 0, 1), g.source_points, offsets.slice(0, 1)}).unsqueeze(0);
    auto hidden = stack(rows, pos).select(1, rows.size(1) - 1);
    return linear(hidden, rms(table.narrow(0, TextBase, 10)).t(), cfg.mixed);
}
Tensor EditModel::digit_logits(Tensor images, const Geometry &g) {
    return digit_readout(digit_summaries(digit_tiles(images, g), g, 128), g);
}
double EditModel::backward_digits(Tensor images, Tensor labels, const Geometry &g) {
    auto tiles = digit_tiles(images, g);
    const int64_t chunk = cfg.passes > 1 && cfg.d >= 256 ? 32 : 128;
    Tensor summaries;
    {
        torch::NoGradGuard guard;
        summaries = digit_summaries(tiles, g, chunk);
    }
    // Differentiate the regional call once, then propagate its adjoints through
    // each local encoder chunk at the same weights before the optimizer update.
    summaries.requires_grad_(true);
    auto loss = torch::nn::functional::cross_entropy(digit_readout(summaries, g), labels);
    loss.backward();
    auto adjoints = summaries.grad().reshape({-1, cfg.d});
    for (int64_t start = 0; start < tiles.size(0); start += chunk) {
        auto end = std::min(start + chunk, tiles.size(0));
        encode(tiles.slice(0, start, end), g).backward(adjoints.slice(0, start, end));
    }
    return loss.item<double>();
}
std::pair<Tensor, Tensor> EditModel::prompt(Tensor src, Tensor text, const Geometry &g) {
    auto opt = text.options();
    auto make = [&](std::initializer_list<int64_t> ids) {
        return longs(std::vector<int64_t>(ids), text.device());
    };
    auto symbols = torch::cat({make({Src, EndSrc, Txt}), text, make({EndTxt, Image})});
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
Tensor EditModel::pixel_logits(Tensor src, Tensor dst, Tensor text, const Geometry &g) {
    auto [base, points] = prompt(src, text, g);
    auto tiles = g.tiles(dst);
    Tensor earlier;
    if (g.count > 1)
        earlier = encode(tiles.narrow(0, 0, g.count - 1), g);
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
    return linear(rows, rms(table.narrow(0, 0, 256)).t(), cfg.mixed);
}
Tensor EditModel::generate(Tensor src, Tensor text, const Geometry &g) {
    torch::NoGradGuard guard;
    auto [ctx, pos] = prompt(src, text, g);
    std::vector<Tensor> output;
    const auto lookup = rms(table.narrow(0, 0, 256)).t();
    for (int i = 0; i < g.count; ++i) {
        auto query = torch::cat({ctx, row(Next).unsqueeze(0)}).unsqueeze(0);
        auto pts = torch::cat({pos, g.target_points.narrow(0, i, 1)});
        auto z = stack(query, pts.unsqueeze(0)).select(1, query.size(1) - 1);
        auto prior = torch::empty({1, 0}, text.options());
        for (int j = 0; j < g.slots; ++j) {
            int y = (i / g.nx) * g.tile + (j / g.channels) / g.tile,
                x = (i % g.nx) * g.tile + (j / g.channels) % g.tile;
            auto id =
                (y < g.h && x < g.w)
                    ? linear(cell_rows(z, prior, g).select(1, j), lookup, cfg.mixed).argmax(-1, true)
                    : torch::full({1, 1}, Pad, text.options());
            prior = torch::cat({prior, id}, 1);
        }
        output.push_back(prior);
        if (i + 1 < g.count) {
            ctx = torch::cat({ctx, encode(prior, g)});
            pos = pts;
        }
    }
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
    c.mixed = false;
    EditModel model(c, 10);
    Geometry g(17, 17, c.tile, torch::kCUDA, 1);
    auto images = torch::randint(256, {2, g.h, g.w}, g.indices.options().dtype(torch::kUInt8));
    auto labels = longs({0, 9}, torch::kCUDA);
    auto scores = model.digit_logits(images, g);
    TORCH_CHECK(scores.size(0) == 2 && scores.size(1) == 10, "Unexpected digit output shape");
    auto loss = torch::nn::functional::cross_entropy(scores, labels);
    auto params = model.parameters();
    auto direct = torch::autograd::grad({loss}, params);
    auto value = model.backward_digits(images, labels, g);
    TORCH_CHECK(std::abs(value - loss.item<double>()) < 1e-5, "Digit loss replay mismatch");
    for (size_t i = 0; i < params.size(); ++i)
        TORCH_CHECK(torch::allclose(params[i].grad(), direct[i], 2e-4, 2e-5), "Digit gradient mismatch");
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
    c.mixed = false;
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
        auto ref = block(x, w, f, p, c.heads, c.inner, gamma, false);
        auto actual = BlockCheckpoint::apply(x, w, f, p, c.heads, c.inner, gamma, false);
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
