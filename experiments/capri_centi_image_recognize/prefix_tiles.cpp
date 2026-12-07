#include "model.hpp"
#include <cmath>
#include <limits>

namespace centi {
// Global text and control rows use their causal ordinal on both rotary axes.
static Tensor global_points(int64_t first, int64_t count, torch::TensorOptions options) {
    return torch::arange(first, first + count, options).unsqueeze(1).expand({count, 2});
}

// A supplied opener conditions the first prediction and occupies just row zero.
RegionContext EditModel::seed_stream(int64_t opener, int64_t batch, KVCache *cache) {
    TORCH_CHECK(opener == Text || opener == Image, "A stream must start with a supplied TEXT or IMAGE opener");
    TORCH_CHECK(!cache || cache->length == 0, "A new stream requires an empty KV cache");
    auto ids = torch::full({1}, opener, table.options().dtype(torch::kLong));
    RegionContext ctx{embedding(ids).reshape({1, 1, cfg.d}).expand({batch, 1, cfg.d}),
                      global_points(0, 1, ids.options())};
    if (cache)
        cached_rows(*cache, ctx.first, ctx.second);
    return ctx;
}

// The rows after TEXT that name each given digit [b] and open its image: the digit, END_TEXT, IMAGE.
static Tensor given_opening(const Tensor &given) {
    auto marker = [&](int64_t id) { return torch::full_like(given, id); };
    return torch::stack({given + TextBase, marker(EndText), marker(Image)}, 1);
}

// IMAGE alone, or with given digits TEXT, the digit, END_TEXT and IMAGE.
static RegionContext open_image(EditModel &model, int64_t b, const Tensor &given, KVCache *cache) {
    if (!given.defined())
        return model.seed_stream(Image, b, cache);
    TORCH_CHECK(given.dim() == 1 && given.size(0) == b, "Give one digit per image");
    auto ctx = model.seed_stream(Text, b, cache);
    model.append_tokens(ctx, given_opening(given), false, cache);
    return ctx;
}

static void require_stream_prefix(const RegionContext &ctx, const KVCache *cache) {
    TORCH_CHECK(ctx.first.defined() && ctx.first.dim() == 3 && ctx.first.size(1) > 0,
                "Empty stream prefix: supply TEXT or IMAGE before predicting an event");
    TORCH_CHECK(!cache || (cache->last.defined() && cache->length == ctx.first.size(1)),
                "The KV cache must be prefilled with the stream prefix");
}

Tensor EditModel::append_tokens(RegionContext &ctx, Tensor ids, bool predict, KVCache *cache) {
    require_stream_prefix(ctx, cache);
    const int64_t predecessor = ctx.first.size(1) - 1;
    auto rows = embedding(ids);
    auto points = global_points(predecessor + 1, ids.size(1), ids.options());
    ctx.first = torch::cat({ctx.first, rows}, 1);
    ctx.second = torch::cat({ctx.second, points});
    if (cache) {
        auto previous = cache->last;
        auto next = cached_rows(*cache, rows, points);
        return predict ? torch::cat({previous.unsqueeze(1), next}, 1).narrow(1, 0, ids.size(1)) : Tensor();
    }
    if (!predict)
        return {};
    return stack(ctx.first, ctx.second.unsqueeze(0)).narrow(1, predecessor, ids.size(1));
}

Tensor EditModel::boundary_logits(const RegionContext &ctx, const KVCache *cache) {
    require_stream_prefix(ctx, cache);
    auto hidden = cache ? cache->last : stack_last(ctx.first, ctx.second.unsqueeze(0));
    auto rows =
        typeTable.defined() ? type_rows() : embedding(torch::arange(Text, EndAnswer + 1, ctx.second.options()));
    return linear(hidden, rows.t(), cfg.precision);
}

Tensor EditModel::close_image_loss(const RegionContext &ctx, const KVCache *cache) {
    int index = typeTable.defined() ? int(ReplyType::ImageEnd) : EndImage - Text;
    return -boundary_logits(ctx, cache).log_softmax(-1).select(1, index);
}

static Tensor tile_points(const RegionContext &global, const Geometry &g, Tensor slots) {
    return g.tileXY.index_select(0, slots) + global.first.size(1);
}

static void finish_tile(EditModel &model, RegionContext &ctx, Tensor last, const Tensor &imageGrid, int tile, KVCache *global) {
    auto summary = rms(last.unsqueeze(1));
    auto point = imageGrid.narrow(0, tile, 1);
    if (global)
        model.cached_rows(*global, summary, point);
    ctx.first = torch::cat({ctx.first, summary}, 1);
    ctx.second = torch::cat({ctx.second, point});
}

Tensor EditModel::tile_logits(Tensor predictors) {
    return linear(predictors, image_rows().t(), cfg.precision);
}

Tensor EditModel::byte_losses(Tensor scores, Tensor bytes) {
    namespace F = torch::nn::functional;
    auto opts = F::CrossEntropyFuncOptions().ignore_index(Pad).reduction(torch::kNone);
    return F::cross_entropy(scores.reshape({-1, 256}), bytes.flatten(), opts).view_as(bytes);
}

// A local branch reads the supplied border before the fresh sites. Only its final state persists.
Tensor EditModel::read_tile(RegionContext &ctx, Tensor ids, const Geometry &g, const Tensor &imageGrid, int tile,
                            bool predictors, KVCache *cache) {
    require_stream_prefix(ctx, cache);
    const auto &fresh = g.newSlots[tile];
    const auto &known = g.knownSlots[tile];
    auto slots = torch::cat({known, fresh});
    auto local = embedding(ids.index_select(1, slots));
    auto points = tile_points(ctx, g, slots);
    Tensor hidden;
    auto start = known.numel();
    if (cache) {
        auto branch = *cache;
        auto states = cached_rows(branch, local, points);
        hidden = predictors ? torch::cat({cache->last.unsqueeze(1), states}, 1) : states;
    } else {
        auto rows = torch::cat({ctx.first, local}, 1);
        auto pos = torch::cat({ctx.second, points}).unsqueeze(0);
        hidden = predictors ? stack(rows, pos) : stack_last(rows, pos).unsqueeze(1);
        start += ctx.first.size(1) - 1;
    }
    finish_tile(*this, ctx, hidden.select(1, hidden.size(1) - 1), imageGrid, tile, cache);
    if (!predictors)
        return {};
    auto predecessors = hidden.narrow(1, start, fresh.numel());
    if (fresh.numel() == g.slots)
        return predecessors;
    return torch::zeros({ids.size(0), g.slots, cfg.d}, hidden.options()).index_copy(1, fresh, predecessors);
}

Tensor EditModel::sample_tile(RegionContext &ctx, Tensor canvas, const Geometry &g, const Tensor &imageGrid, int tile,
                              const std::function<Tensor(const Tensor &)> &emit, Tensor *byteLoss, KVCache *cache) {
    require_stream_prefix(ctx, cache);
    auto rows = ctx.first, points = ctx.second;
    auto branch = cache ? *cache : KVCache{};
    auto append = [&](Tensor ids, Tensor pos) {
        if (cache) {
            cached_rows(branch, embedding(ids), pos);
        } else {
            rows = torch::cat({rows, embedding(ids)}, 1);
            points = torch::cat({points, pos});
        }
    };
    auto last = [&] { return cache ? branch.last : stack_last(rows, points.unsqueeze(0)); };
    const auto &known = g.knownSlots[tile], &slots = g.newSlots[tile];
    if (known.numel()) {
        auto border = canvas.index_select(1, g.indices[tile].index_select(0, known));
        append(border, tile_points(ctx, g, known));
    }
    if (slots.numel() == 0) {
        finish_tile(*this, ctx, last(), imageGrid, tile, cache);
        if (byteLoss)
            *byteLoss = torch::empty({canvas.size(0), 0}, table.options());
        return canvas.narrow(1, 0, 0);
    }
    auto local = tile_points(ctx, g, slots);
    auto lookup = image_rows().t();
    std::vector<Tensor> bytes, costs;
    for (int64_t i = 0; i < slots.numel(); ++i) {
        auto logits = linear(last(), lookup, cfg.precision);
        auto id = emit(logits);
        if (byteLoss)
            costs.push_back(-logits.log_softmax(-1).gather(1, id));
        bytes.push_back(id);
        append(id, local.narrow(0, i, 1));
    }
    finish_tile(*this, ctx, last(), imageGrid, tile, cache);
    if (byteLoss)
        *byteLoss = torch::cat(costs, 1);
    auto emitted = torch::cat(bytes, 1);
    canvas.index_copy_(1, g.indices[tile].index_select(0, slots), emitted);
    return emitted;
}

DrawnImages EditModel::draw_images(int64_t b, const Geometry &g, TokenSelector select, Tensor given) {
    TORCH_CHECK(cfg.prefixTiles, "Only the prefix stream draws an image from an empty stream");
    torch::NoGradGuard guard;
    KVCache global;
    auto cache = cfg.kvCache ? &global : nullptr;
    auto ctx = open_image(*this, b, given, cache);
    const auto imageGrid = g.image_grid(ctx);
    auto canvas = torch::zeros({b, int64_t(g.h) * g.w * g.channels}, g.indices.options());
    auto bytes = torch::zeros({b}, table.options());
    for (int i = 0; i < g.count; ++i) {
        Tensor costs;
        sample_tile(ctx, canvas, g, imageGrid, i, select, &costs, cache);
        bytes += costs.sum(1);
    }
    auto closure = close_image_loss(ctx, cache);
    if (given.defined())
        return {canvas, bytes, closure, Tensor()};
    const auto opt = g.indices.options();
    append_tokens(ctx, torch::tensor({int64_t(EndImage), int64_t(Text)}, opt).expand({b, 2}), false, cache);
    auto asked = cache ? cache->last : stack_last(ctx.first, ctx.second.unsqueeze(0));
    auto digits = linear(asked, embedding(torch::arange(TextBase, TextBase + 10, opt)).t(), cfg.precision);
    return {canvas, bytes, closure, digits};
}

RegionContext EditModel::source_context(Tensor tiles, const Geometry &g, SourceLoss *sourceLoss, KVCache *cache,
                                        Tensor given) {
    const auto b = tiles.size(0);
    auto ctx = open_image(*this, b, given, cache);
    const auto imageGrid = g.image_grid(ctx);
    auto total = sourceLoss ? torch::zeros({b}, table.options()) : Tensor();
    for (int i = 0; i < g.count; ++i) {
        auto ids = tiles.select(1, i);
        auto predictors = read_tile(ctx, ids, g, imageGrid, i, sourceLoss != nullptr, cache);
        if (sourceLoss) {
            auto ce = byte_losses(tile_logits(predictors), ids.masked_fill(~g.targets[i], Pad));
            total = total + ce.sum(1);
        }
    }
    if (sourceLoss)
        *sourceLoss = {total, close_image_loss(ctx, cache)};
    return ctx;
}

// Global rows of a digit stream. Recognition opens with IMAGE at row 0, puts the summary of tile i
// at row 1 + i, then END_IMAGE and TEXT. A label-first stream opens with TEXT, the digit, END_TEXT
// and IMAGE, puts the summary of tile i at row 4 + i, and ends with that of the last tile. A tile
// entering after N global rows reads exactly rows 0 .. N - 1, so a pass in stream order computes
// each global row once. The rows keep their inputs, final states and rotated keys and values per
// visit, and with gradients the sums of those keys' and values' gradients during a reverse sweep.
namespace {
struct DigitSweep {
    struct Tile {
        Tensor ids, theta; // [b, L] stream bytes (border, then fresh) and [L, bands] their angles
        int64_t known, fresh;
    };
    EditModel &model;
    const Geometry &g;
    Tensor tiles, labels, positions, inputs, finals;
    // Marker ids of the rows before the first summary and after the last: one id for every
    // image, or one per image [b].
    std::vector<Tensor> opening, closing;
    int64_t b, head, lastSummary, rows, text; // text < 0 when the stream asks for no digit
    std::vector<int> visits;
    std::vector<Tensor> keys, values, dKeys, dValues; // per visit, [b, heads, rows, dh]

    DigitSweep(EditModel &m, const DigitBatch &batch, const Geometry &geometry, bool gradients, bool labelFirst = false)
        : model(m), g(geometry), labels(batch.labels), visits(m.visit_order()) {
        tiles = batch.distinct.index_select(0, batch.inverse.reshape({-1})).reshape({-1, g.count, g.slots});
        model.lastDistinct = batch.distinct.size(0);
        b = tiles.size(0);
        const auto longOpt = g.indices.options();
        auto id = [&](int64_t value) { return torch::full({1}, value, longOpt); };
        if (labelFirst) {
            TORCH_CHECK(labels.defined() && labels.numel() == b, "A label-first stream needs every label");
            opening = {id(Text), labels + TextBase, id(EndText), id(Image)};
        } else {
            opening = {id(Image)};
            closing = {id(EndImage), id(Text)};
        }
        head = opening.size();
        lastSummary = head + g.count - 1;
        rows = lastSummary + 1 + int64_t(closing.size());
        text = labelFirst ? -1 : rows - 1;
        positions = torch::cat({global_points(0, head, longOpt), g.gridYX + head,
                                global_points(lastSummary + 1, closing.size(), longOpt)});
        const auto &cfg = model.cfg;
        for (size_t v = 0; v < visits.size(); ++v)
            for (auto *buffers : {&keys, &values, &dKeys, &dValues})
                if (gradients || buffers == &keys || buffers == &values)
                    buffers->push_back(torch::zeros({b, cfg.heads, rows, cfg.d / cfg.heads}, model.table.options()));
        inputs = torch::empty({b, rows, cfg.d}, model.table.options());
        finals = torch::empty_like(inputs);
    }
    Tensor marker(const Tensor &ids) const {
        const auto d = model.cfg.d;
        if (ids.numel() == 1)
            return model.embedding(ids).reshape({1, 1, d}).expand({b, 1, d});
        return model.embedding(ids).unsqueeze(1);
    }
    // The input of row r when a marker holds it.
    Tensor marker_row(int64_t r) const {
        return marker(r < head ? opening[r] : closing[r - lastSummary - 1]);
    }
    Tile tile(int i) const {
        const auto &known = g.knownSlots[i], &fresh = g.newSlots[i];
        auto slots = torch::cat({known, fresh});
        return Tile{tiles.select(1, i).index_select(1, slots),
                    model.angles(g.tileXY.index_select(0, slots) + (head + i)), known.numel(), fresh.numel()};
    }
    PrefixRows read(size_t v, int64_t n, bool gradients) const {
        return PrefixRows{keys[v], values[v], gradients ? dKeys[v] : Tensor(), gradients ? dValues[v] : Tensor(), n};
    }
    // Global row r from its input x; returns its final state and its keys and values per visit.
    std::tuple<Tensor, std::vector<Tensor>, std::vector<Tensor>> run_row(int64_t r, Tensor x, bool gradients) {
        auto theta = model.angles(positions.narrow(0, r, 1));
        std::vector<Tensor> ownK, ownV;
        for (size_t v = 0; v < visits.size(); ++v) {
            auto [next, k, value] = model.prefix_visit(visits[v], x, read(v, r, gradients), theta);
            x = next;
            ownK.push_back(k);
            ownV.push_back(value);
        }
        return {x, ownK, ownV};
    }
    Tensor run_tile(const Tile &t, int64_t n, bool gradients) {
        auto y = model.embedding(t.ids);
        for (size_t v = 0; v < visits.size(); ++v)
            y = model.prefix_visit(visits[v], y, read(v, n, gradients), t.theta)[0];
        return y;
    }
    // The pass in stream order without autograd. After tile i it calls each_tile(t, y, before)
    // with the tile's final stream states and the final state of the global row before it.
    void forward(const std::function<void(const Tile &, Tensor, Tensor)> &each_tile = {}) {
        torch::NoGradGuard guard;
        auto put = [&](int64_t r, Tensor x) {
            inputs.narrow(1, r, 1).copy_(x);
            auto [last, ownK, ownV] = run_row(r, x, false);
            for (size_t v = 0; v < visits.size(); ++v) {
                keys[v].narrow(2, r, 1).copy_(ownK[v]);
                values[v].narrow(2, r, 1).copy_(ownV[v]);
            }
            finals.narrow(1, r, 1).copy_(last);
        };
        for (int64_t r = 0; r < head; ++r)
            put(r, marker_row(r));
        for (int i = 0; i < g.count; ++i) {
            const auto t = tile(i);
            auto y = run_tile(t, head + i, false);
            if (each_tile)
                each_tile(t, y, finals.narrow(1, head + i - 1, 1));
            put(head + i, rms(y.narrow(1, t.known + t.fresh - 1, 1)));
        }
        for (int64_t r = lastSummary + 1; r < rows; ++r)
            put(r, marker_row(r));
    }
    // The END_IMAGE decision after the last summary, from that row's final state.
    Tensor closure(Tensor closed) const {
        auto controls = model.embedding(torch::arange(Text, EndAnswer + 1, g.indices.options()));
        return -linear(closed, controls.t(), model.cfg.precision).log_softmax(-1).select(1, EndImage - Text);
    }
    // The digit logits at TEXT, from its final state.
    Tensor digits(Tensor asked) const {
        auto ids = torch::arange(TextBase, TextBase + 10, g.indices.options());
        return linear(asked, model.embedding(ids).t(), model.cfg.precision);
    }
    // Per-image sums of the fresh bytes' cross-entropy of tile t: the state before each fresh
    // byte predicts it, which is the last global row for a tile without a border.
    Tensor bytes(const Tile &t, Tensor y, Tensor before) const {
        auto predictors = torch::cat({before, y}, 1).narrow(1, t.known, t.fresh);
        return torch::nn::functional::cross_entropy(
                   model.tile_logits(predictors).reshape({-1, 256}), t.ids.narrow(1, t.known, t.fresh).reshape({-1}),
                   torch::nn::functional::CrossEntropyFuncOptions().reduction(torch::kNone))
            .view({b, t.fresh})
            .sum(1);
    }
    // One reverse sweep after forward() from the digit's loss, the image's or both, adding its
    // parameter gradients to .grad(), each image's byte and closure losses at weight perImage.
    // Returns the digit CE (undefined in a label-first stream), the per-image byte sums (zero
    // without the image) and the per-image closure CE.
    std::array<Tensor, 3> reverse(bool digit, bool image, double perImage) {
        TORCH_CHECK(!digit || text >= 0, "A label-first stream asks for no digit");
        auto dFinals = torch::zeros_like(finals);
        // The two readouts: the closing control after the last summary and the digit at TEXT.
        auto closed = finals.select(1, lastSummary).detach().requires_grad_(true);
        auto closure = this->closure(closed);
        Tensor asked, classification;
        if (text >= 0) {
            asked = finals.select(1, text).detach().requires_grad_(true);
            classification = torch::nn::functional::cross_entropy(digits(asked), labels);
        }
        if (digit && image)
            (classification + closure.sum() * perImage).backward();
        else
            (digit ? classification : closure.sum() * perImage).backward();
        if (closed.grad().defined())
            dFinals.select(1, lastSummary).copy_(closed.grad());
        if (asked.defined() && asked.grad().defined())
            dFinals.select(1, text).copy_(asked.grad());
        // Recompute global row r from its input x under autograd. Its final state and its keys and
        // values at each visit receive the gradients that every later reader has left.
        auto backRow = [&](int64_t r, Tensor x) {
            auto [last, ownK, ownV] = run_row(r, x, true);
            std::vector<Tensor> outputs{last}, grads{dFinals.narrow(1, r, 1)};
            for (size_t v = 0; v < visits.size(); ++v) {
                outputs.insert(outputs.end(), {ownK[v], ownV[v]});
                grads.insert(grads.end(), {dKeys[v].narrow(2, r, 1), dValues[v].narrow(2, r, 1)});
            }
            torch::autograd::backward(outputs, grads);
        };
        auto bytes = torch::zeros({b}, model.table.options());
        for (int64_t r = rows - 1; r > lastSummary; --r)
            backRow(r, marker_row(r));
        for (int i = g.count - 1; i >= 0; --i) {
            const int64_t n = head + i;
            auto summary = inputs.narrow(1, n, 1).detach().requires_grad_(true);
            backRow(n, summary);
            const auto t = tile(i);
            auto y = run_tile(t, n, true);
            auto state = rms(y.narrow(1, t.known + t.fresh - 1, 1));
            if (!image) {
                (state * summary.grad()).sum().backward();
                continue;
            }
            auto before = finals.narrow(1, n - 1, 1).detach().requires_grad_(true);
            auto ce = this->bytes(t, y, before);
            (ce.sum() * perImage + (state * summary.grad()).sum()).backward();
            if (before.grad().defined())
                dFinals.narrow(1, n - 1, 1).add_(before.grad());
            bytes += ce.detach();
        }
        for (int64_t r = head - 1; r >= 0; --r)
            backRow(r, marker_row(r));
        return {classification.defined() ? classification.detach() : Tensor(), bytes, closure.detach()};
    }
    // A second reverse sweep after the first starts from fresh key and value sums.
    void clear_sums() {
        for (auto *buffers : {&dKeys, &dValues})
            for (auto &d : *buffers)
                d.zero_();
    }
};

// The examples `index` of a batch; every distinct tile row stays.
DigitBatch members(const DigitBatch &batch, const Geometry &g, const Tensor &index) {
    return {batch.distinct, batch.inverse.reshape({-1, g.count}).index_select(0, index).reshape({-1}),
            batch.labels.index_select(0, index)};
}
} // namespace

Tensor EditModel::prefix_digits(const DigitBatch &batch, const Geometry &g, SourceLoss *source) {
    if (cfg.kvCache && !torch::GradMode::is_enabled()) {
        DigitSweep sweep(*this, batch, g, false);
        auto bytes = source ? torch::zeros({sweep.b}, table.options()) : Tensor();
        if (source)
            sweep.forward([&](const DigitSweep::Tile &t, Tensor y, Tensor before) { bytes += sweep.bytes(t, y, before); });
        else
            sweep.forward();
        if (source)
            *source = {bytes, sweep.closure(sweep.finals.select(1, sweep.lastSummary))};
        return sweep.digits(sweep.finals.select(1, sweep.text));
    }
    auto tiles = batch.distinct.index_select(0, batch.inverse.reshape({-1})).reshape({-1, g.count, g.slots});
    lastDistinct = batch.distinct.size(0);
    auto [rows, pos] = source_context(tiles, g, source);
    auto markers = torch::tensor({EndImage, Text}, g.indices.options());
    RegionContext ctx{rows, pos};
    append_tokens(ctx, markers.expand({tiles.size(0), 2}), false);
    auto hidden = stack_last(ctx.first, ctx.second.unsqueeze(0));
    auto digits = torch::arange(TextBase, TextBase + 10, g.indices.options());
    return linear(hidden, embedding(digits).t(), cfg.precision);
}
SourceLoss EditModel::prefix_given_digits(const DigitBatch &batch, const Geometry &g) {
    TORCH_CHECK(cfg.prefixTiles, "Only the prefix stream reads a label before its image");
    if (cfg.kvCache && !torch::GradMode::is_enabled()) {
        DigitSweep sweep(*this, batch, g, false, true);
        auto bytes = torch::zeros({sweep.b}, table.options());
        sweep.forward([&](const DigitSweep::Tile &t, Tensor y, Tensor before) { bytes += sweep.bytes(t, y, before); });
        return {bytes, sweep.closure(sweep.finals.select(1, sweep.lastSummary))};
    }
    auto tiles = batch.distinct.index_select(0, batch.inverse.reshape({-1})).reshape({-1, g.count, g.slots});
    lastDistinct = batch.distinct.size(0);
    SourceLoss source;
    source_context(tiles, g, &source, nullptr, batch.labels);
    return source;
}
Tensor EditModel::backward_prefix_digits(const DigitBatch &batch, const Geometry &g, Tensor *streamMeans) {
    TORCH_CHECK(cfg.prefixTiles && torch::GradMode::is_enabled(), "The digit sweep trains the prefix stream");
    const int64_t total = batch.labels.size(0);
    const double perImage = 1.0 / total;
    // Under bothOrders the even examples recognize their digit and the odd ones name it first.
    DigitBatch recognized = batch, drawn;
    if (cfg.bothOrders) {
        const auto opt = batch.labels.options();
        recognized = members(batch, g, torch::arange(0, total, 2, opt));
        drawn = members(batch, g, torch::arange(1, total, 2, opt));
    }
    // The reverse sweep of the label-first examples, adding image gradients only; returns their
    // per-image byte sums and closure CE, or nothing without such examples.
    auto labelFirst = [&]() -> std::array<Tensor, 2> {
        if (!drawn.labels.defined() || drawn.labels.numel() == 0)
            return {};
        DigitSweep sweep(*this, drawn, g, true, true);
        sweep.forward();
        auto [unused, bytes, closure] = sweep.reverse(false, true, perImage);
        return {bytes, closure};
    };
    // The loss of backward_digits and the means of streamMeans from both orders' parts.
    auto finish = [&](Tensor classification, Tensor bytes, Tensor closure, const std::array<Tensor, 2> &given,
                      std::vector<Tensor> norms) {
        if (streamMeans) {
            std::vector<Tensor> means{classification.to(torch::kFloat64), bytes.mean(torch::kFloat64),
                                      closure.mean(torch::kFloat64)};
            means.insert(means.end(), norms.begin(), norms.end());
            if (cfg.bothOrders) {
                const bool any = given[0].defined();
                auto zero = torch::zeros({}, means.front().options());
                means.push_back(any ? given[0].mean(torch::kFloat64) : zero);
                means.push_back(any ? given[1].mean(torch::kFloat64) : zero);
            }
            *streamMeans = torch::stack(means);
        }
        if (!cfg.bothOrders)
            return (classification + (bytes + closure).mean()).detach();
        auto image = (bytes + closure).sum();
        if (given[0].defined())
            image = image + (given[0] + given[1]).sum();
        return (classification + image * perImage).detach();
    };
    if (!cfg.modalityNorm) {
        std::array<Tensor, 3> parts;
        {
            DigitSweep sweep(*this, recognized, g, true);
            sweep.forward();
            parts = sweep.reverse(true, true, perImage);
        }
        auto given = labelFirst();
        return finish(parts[0], parts[1], parts[2], given, {});
    }
    // Per-modality normalization: each objective's gradient over all parameters at unit L2 norm.
    auto params = parameters();
    auto taken = [&] {
        std::vector<Tensor> grads;
        for (auto &p : params) {
            grads.push_back(p.grad().defined() ? p.grad().detach().clone() : torch::zeros_like(p));
            p.mutable_grad() = Tensor();
        }
        return grads;
    };
    auto norm = [](const std::vector<Tensor> &grads) {
        auto squares = torch::zeros({}, grads.front().options().dtype(torch::kFloat64));
        for (auto &d : grads)
            squares += d.to(torch::kFloat64).square().sum();
        return squares.sqrt();
    };
    const auto prior = taken();
    Tensor classification, bytes, closure;
    std::vector<Tensor> digitGrads;
    {
        DigitSweep sweep(*this, recognized, g, true);
        sweep.forward();
        classification = sweep.reverse(true, false, perImage)[0];
        digitGrads = taken();
        sweep.clear_sums();
        auto imageSweep = sweep.reverse(false, true, perImage);
        bytes = imageSweep[1], closure = imageSweep[2];
    }
    auto given = labelFirst();
    const auto imageGrads = taken();
    const auto digitNorm = norm(digitGrads), imageNorm = norm(imageGrads);
    auto digitScale = digitNorm.clamp_min(1e-30).reciprocal().to(torch::kFloat32);
    auto imageScale = imageNorm.clamp_min(1e-30).reciprocal().to(torch::kFloat32);
    for (size_t i = 0; i < params.size(); ++i)
        params[i].mutable_grad() = prior[i] + digitGrads[i] * digitScale + imageGrads[i] * imageScale;
    return finish(classification, bytes, closure, given, {digitNorm, imageNorm});
}
ReplyLogits EditModel::prefix_reply(Tensor tiles, Tensor dst, Tensor answers, const Geometry &g) {
    const int64_t b = tiles.size(0);
    SourceLoss sourceLoss;
    auto ctx = source_context(tiles, g, &sourceLoss);
    append_tokens(ctx, torch::full({b, 1}, EndImage, g.indices.options()));
    ReplyOrder order(cfg.textFirst);
    auto tokens = order.tokens(answers);
    auto read = [&](Tensor ids) {
        return append_tokens(ctx, ids, true);
    };
    const int64_t head = order.head.size();
    auto first = read(tokens.narrow(1, 0, head));
    auto regional = first;
    Tensor pixels;
    if (cfg.imageWeight > 0) {
        const auto imageGrid = g.image_grid(ctx);
        auto target = batch_tiles(dst, g);
        std::vector<Tensor> byteRows;
        for (int i = 0; i < g.count; ++i)
            byteRows.push_back(read_tile(ctx, target.select(1, i), g, imageGrid, i));
        pixels = tile_logits(torch::stack(byteRows, 1));
        regional = torch::cat({first, read(tokens.slice(1, head))}, 1);
    }
    auto types = linear(regional, type_rows().t(), cfg.precision);
    auto numbers = linear(regional.select(1, order.quotient_position()), number_rows().t(), cfg.precision);
    return {pixels, numbers, Tensor(), types.narrow(1, 0, head), types.slice(1, head), Tensor(), sourceLoss.total()};
}

// Dispatch on the emitted opening delimiter. The division task asks for two
// completed segments; either order goes through the same image and text paths.
Tensor EditModel::sample_prefix_reply(Tensor src, const Geometry &g,
                                      const std::function<Tensor(const Tensor &)> &select) {
    auto opt = g.indices.options();
    const ReplyOrder order(cfg.textFirst);
    const int64_t limit = g.h * g.w * g.channels + order.head.size() + order.tail.size();
    auto result = torch::full({src.size(0), limit}, Pad, opt);
    auto inputTiles = batch_tiles(src, g);
    for (int64_t b = 0; b < src.size(0); ++b) {
        KVCache global;
        auto cache = cfg.kvCache ? &global : nullptr;
        auto ctx = source_context(inputTiles.narrow(0, b, 1), g, nullptr, cache);
        int closed = 0;
        int64_t used = 0;
        bool textOpen = false, imageOpen = false;
        auto append = [&](Tensor id) { append_tokens(ctx, id, false, cache); };
        append(torch::full({1, 1}, EndImage, opt));
        while (used < limit && closed < 2) {
            auto h = cache ? cache->last : stack_last(ctx.first, ctx.second.unsqueeze(0));
            auto kind = ReplyType(select(linear(h, type_rows().t(), cfg.precision)).item<int64_t>());
            int64_t wire = kind == ReplyType::ImageBegin  ? Image
                           : kind == ReplyType::ImageEnd  ? EndImage
                           : kind == ReplyType::TextBegin ? Text
                           : kind == ReplyType::TextEnd   ? EndText
                                                          : BareContent;
            if (kind == ReplyType::Content && textOpen)
                wire = TextBase + select(linear(h, number_rows().t(), cfg.precision)).item<int64_t>();
            result[b][used++].fill_(wire);
            if (wire == BareContent || (imageOpen && wire != EndImage) ||
                (textOpen && wire < TextBase && wire != EndText) ||
                (!imageOpen && !textOpen && wire != Image && wire != Text))
                break;
            append(torch::full({1, 1}, wire, opt));
            if (wire == EndImage || wire == EndText) {
                ++closed;
                imageOpen = textOpen = false;
            } else if (wire == Text) {
                textOpen = true;
            } else if (wire == Image) {
                imageOpen = true;
                if (cfg.imageWeight == 0 || limit - used < g.h * g.w * g.channels)
                    break;
                const auto imageGrid = g.image_grid(ctx);
                auto canvas = torch::empty({1, int64_t(g.h) * g.w * g.channels}, opt);
                for (int i = 0; i < g.count; ++i) {
                    auto tile =
                        sample_tile(ctx, canvas, g, imageGrid, i, select, nullptr, cache).flatten();
                    result[b].narrow(0, used, tile.numel()).copy_(tile);
                    used += tile.numel();
                }
            }
        }
    }
    return result;
}

// Compare batched teacher forcing to cached replay across four overlapping
// tiles, two images and an intervening text segment. Check byte causality independently.
static void check_prefix_tiles(int channels) {
    torch::NoGradGuard guard;
    Config c;
    c.d = 16;
    c.heads = 2;
    c.depth = 4;
    c.middleLoops = 2;
    c.inner = 32;
    c.tile = 2;
    c.precision = Precision::Fp32;
    EditModel model(c, 10);
    Geometry g(3, 3, c, torch::kCUDA, channels);
    auto opt = g.indices.options();
    auto xy = torch::tensor({0,0, 0,1, 1,1, 1,0}, opt).view({4, 2}).repeat_interleave(channels, 0);
    TORCH_CHECK(g.tileXY.equal(xy), "Channels must share tile-local (y,x)");
    auto markers = torch::tensor({Text, TextBase, EndText, Image}, opt);
    auto prefix = model.embedding(markers).unsqueeze(0);
    auto pos = global_points(0, markers.numel(), opt);
    KVCache global;
    auto teacher = model.seed_stream(Text, 1);
    auto sampled = model.seed_stream(Text, 1, &global);
    auto continuation = markers.slice(0, 1).unsqueeze(0);
    auto initial = model.stack_last(teacher.first, teacher.second.unsqueeze(0));
    auto predictors = model.append_tokens(teacher, continuation, true);
    auto cached = model.append_tokens(sampled, continuation, true, &global);
    TORCH_CHECK(teacher.first.equal(prefix) && teacher.second.equal(pos) && sampled.second.equal(pos) &&
                torch::allclose(predictors.select(1, 0), initial, 1e-4, 1e-4) &&
                torch::allclose(cached, predictors, 1e-4, 1e-4), "Text-first seed or predecessor mismatch");
    RegionContext empty{prefix.narrow(1, 0, 0), pos.narrow(0, 0, 0)};
    KVCache unseeded;
    for (KVCache *cache : {static_cast<KVCache *>(nullptr), &unseeded}) {
        bool rejected = false;
        try {
            model.append_tokens(empty, continuation, true, cache);
        } catch (const c10::Error &e) {
            rejected = std::string(e.what()).find("Empty stream prefix") != std::string::npos;
        }
        TORCH_CHECK(rejected && empty.first.size(1) == 0 && unseeded.length == 0,
                    "An empty prefix must fail before appending or looking up the first predictor");
    }
    auto pixels = (torch::arange(9 * channels, opt) * 19).remainder(256).reshape({3, 3, channels});
    auto tiles = g.tiles(pixels);
    TORCH_CHECK(g.count == 4 && g.knownSlots[3].numel() == 3 * channels &&
                g.targets.sum().item<int>() == pixels.numel(), "The last tile reuses three pixels and owns one");
    auto expectedPrefix = pos;
    auto grid = torch::tensor({0,0, 1,1, 0,1, 1,0}, opt).view({4, 2});
    auto canvas = torch::full({1, pixels.numel()}, -1, opt);
    for (int image = 0; image < 2; ++image) {
        const auto teacherGrid = g.image_grid(teacher), sampledGrid = g.image_grid(sampled);
        // Four prefix markers, then four summaries and five intervening markers before image two.
        const int64_t expectedOrigin = image == 0 ? 4 : 13;
        for (int i = 0; i < g.count; ++i) {
            auto ids = tiles[i].unsqueeze(0);
            auto values = ids.index_select(1, g.newSlots[i]);
            const int64_t n = teacher.first.size(1);
            const auto &known = g.knownSlots[i], &fresh = g.newSlots[i];
            auto border = ids.index_select(1, known);
            auto allValues = torch::cat({border, values}, 1);
            auto slots = torch::cat({known, fresh});
            const auto expectedPoints = xy.index_select(0, slots) + n;
            TORCH_CHECK(expectedPoints.min().item<int64_t>() == n, "Local coordinates must include the tile origin");
            auto raw =
                model.stack(torch::cat({teacher.first, model.embedding(allValues)}, 1),
                            torch::cat({teacher.second, expectedPoints}).unsqueeze(0));
            auto hidden = model.read_tile(teacher, ids, g, teacherGrid, i).index_select(1, g.newSlots[i]);
            auto scores = model.tile_logits(hidden);
            auto expected = raw.narrow(1, n + known.numel() - 1, fresh.numel()).matmul(model.image_rows().t());
            TORCH_CHECK(scores.sizes() == expected.sizes() && scores.size(-1) == 256 &&
                        torch::allclose(scores, expected, 1e-4, 1e-4),
                        "Each channel byte must be scored once by all 256 tied rows at its predecessor");
            auto loss = -scores.log_softmax(-1).gather(-1, values.unsqueeze(-1)).squeeze(-1);
            int64_t j = 0;
            auto replay = [&](const Tensor &actual) {
                TORCH_CHECK(j < fresh.numel() && torch::allclose(actual, scores.select(1, j), 1e-4, 1e-4),
                            "Cached and teacher-forced byte logits differ");
                return values.narrow(1, j++, 1);
            };
            Tensor replayLoss;
            auto emitted = model.sample_tile(sampled, canvas, g, sampledGrid, i, replay, &replayLoss, &global);
            TORCH_CHECK(j == fresh.numel() && emitted.equal(values) && torch::allclose(replayLoss, loss, 1e-4, 1e-4), "Prefix byte losses");
            auto last = raw.select(1, raw.size(1) - 1);
            auto normalized = last / (last.square().mean(-1, true) + 1e-5).sqrt();
            expectedPrefix = torch::cat({expectedPrefix, grid.narrow(0, i, 1) + expectedOrigin});
            TORCH_CHECK(torch::allclose(teacher.first.select(1, teacher.first.size(1) - 1), normalized) &&
                            torch::allclose(sampled.first, teacher.first, 1e-4, 1e-4) &&
                            sampled.second.equal(expectedPrefix) && teacher.second.equal(expectedPrefix),
                        "Every summary must use its grid coordinates plus the prefix length after this image opener");
        }
        TORCH_CHECK(canvas.equal(pixels.reshape({1, -1})), "Replay must fill every pixel once");
        auto suffix = torch::tensor({EndImage, Text, TextBase + 1, EndText, Image}, opt).unsqueeze(0);
        expectedPrefix = torch::cat({expectedPrefix, global_points(expectedPrefix.size(0), suffix.size(1), opt)});
        model.append_tokens(teacher, suffix);
        model.append_tokens(sampled, suffix, false, &global);
        TORCH_CHECK(global.length == teacher.second.size(0) &&
                        torch::allclose(global.last, model.stack_last(teacher.first, teacher.second.unsqueeze(0)), 1e-4, 1e-4),
                    "The global KV cursor must discard tile-local rows and preserve the suffix logits");
        TORCH_CHECK(teacher.second.equal(expectedPrefix) && sampled.second.equal(expectedPrefix),
                    "Text and controls must resume at their causal ordinals after each image");
    }
    // Fixed RGB entry points must capture distinct origins for the source and drawing.
    RegionContext afterTeacher, afterDrawing;
    auto instruction = markers.narrow(0, 1, 1);
    model.pixel_logits(pixels, pixels, instruction, g, &afterTeacher);
    model.generate(pixels, instruction, g, &afterDrawing);
    auto expectedEdit = torch::cat({global_points(0, 1, opt), grid + 1, global_points(5, 5, opt),
                                    grid + 10, global_points(14, 1, opt)});
    TORCH_CHECK(afterTeacher.second.equal(expectedEdit) && afterDrawing.second.equal(expectedEdit),
                "Source and drawing must each start after their own IMAGE marker");
    // Distinguish grid indices from pixel origins on both axes with a non-square grid.
    Geometry rect(8, 5, 4, torch::kCUDA, 1, 1, 2, 3, true);
    auto raster = torch::arange(40, opt).view({1, 5, 8, 1});
    auto rectContext = model.source_context(batch_tiles(raster, rect), rect);
    auto rectPositions = torch::tensor({0,0, 1,1, 1,3, 2,2, 1,2, 2,1, 2,3}, opt).view({7, 2});
    TORCH_CHECK(rectContext.second.equal(rectPositions), "Source summaries must count tile rows and columns");
    // Changing the second supplied byte must first affect the third prediction.
    auto scoreFirst = [&](Tensor ids) {
        RegionContext ctx{prefix, pos};
        return model.tile_logits(model.read_tile(ctx, ids, g, g.image_grid(ctx), 0));
    };
    auto original = tiles[0].unsqueeze(0);
    auto scores = scoreFirst(original);
    auto other = original.clone();
    other[0][1].bitwise_xor_(128);
    auto changed = scoreFirst(other);
    TORCH_CHECK(scores.narrow(1, 0, 2).equal(changed.narrow(1, 0, 2)) &&
                !torch::allclose(scores[0][2], changed[0][2]), "Channel byte order must be causal");
    RegionContext a{prefix, pos}, b{prefix * -1, pos};
    model.read_tile(a, tiles[0].unsqueeze(0), g, g.image_grid(a), 0);
    model.read_tile(b, tiles[0].unsqueeze(0), g, g.image_grid(b), 0);
    TORCH_CHECK(!torch::allclose(a.first.slice(1, -1), b.first.slice(1, -1)), "Tile ignored its global prefix");
    // A final closing loss can reach byte 0 only through the first tile's
    // persistent row. Compare the full gradient through both tile traversals.
    torch::AutoGradMode enable(true);
    auto objective = [&](bool sequential) {
        RegionContext ctx{model.embedding(markers).unsqueeze(0), pos};
        const auto imageGrid = g.image_grid(ctx);
        auto replayCanvas = torch::full_like(canvas, -1);
        for (int i = 0; i < g.count; ++i) {
            auto ids = tiles[i].unsqueeze(0);
            if (sequential) {
                auto values = ids.index_select(1, g.newSlots[i]);
                int j = 0;
                model.sample_tile(ctx, replayCanvas, g, imageGrid, i,
                                  [&](const Tensor &) { return values.narrow(1, j++, 1); });
            } else {
                model.read_tile(ctx, ids, g, imageGrid, i);
            }
        }
        return model.close_image_loss(ctx).sum();
    };
    auto params = model.parameters();
    auto direct = torch::autograd::grad({objective(false)}, params);
    auto replayed = torch::autograd::grad({objective(true)}, params);
    TORCH_CHECK(direct[0][0].norm().item<double>() > 0, "First byte lost the closing gradient");
    for (size_t i = 0; i < params.size(); ++i) {
        // Shared-weight reductions sum the four windows and repeated visits in different
        // orders. Entries near cancellation inherit roundoff at the tensor's gradient scale.
        auto diff = direct[i] - replayed[i];
        double refNorm = direct[i].norm().item<double>();
        double absTol = 2e-5 + 32 * std::numeric_limits<float>::epsilon() * direct[i].abs().max().item<double>();
        TORCH_CHECK(diff.norm().item<double>() <= 1e-5 * refNorm + 2e-5 &&
                        torch::allclose(direct[i], replayed[i], 3e-4, absTol),
                    "Prefix replay gradient mismatch for parameter ", i,
                    ", L2 error ", diff.norm().item<double>(), " of ", refNorm);
    }
}
// Independently reconstruct each physical window. A border address must already have exactly
// its teacher value on the canvas. Every fresh channel must still contain the sentinel.
static void check_checkerboard_seams(int h, int w, int rows, int cols, int overlap, int channels) {
    Geometry g(w, h, 4, torch::kCPU, channels, overlap, rows, cols, true);
    auto opt = g.indices.options();
    auto image = torch::arange(h * w * channels, opt).view({h, w, channels}).remainder(256);
    auto tiles = g.tiles(image);
    auto canvas = torch::full({h * w * channels}, -1, opt);
    auto seen = torch::zeros_like(canvas);
    auto inputs = image.flatten();
    int bordersOnly = 0;
    for (int i = 0; i < g.count; ++i) {
        const int ty = g.gridYX[i][0].item<int>(), tx = g.gridYX[i][1].item<int>();
        const int y0 = ty * (h - overlap) / rows, x0 = tx * (w - overlap) / cols;
        const int y1 = ty + 1 == rows ? h : (ty + 1) * (h - overlap) / rows + overlap;
        const int x1 = tx + 1 == cols ? w : (tx + 1) * (w - overlap) / cols + overlap;
        auto y = g.tileXY.select(1, 0) + y0, x = g.tileXY.select(1, 1) + x0;
        auto real = (y < y1) & (x < x1);
        auto addresses = (y * w + x) * channels + torch::arange(g.slots, opt).remainder(channels);
        TORCH_CHECK(g.indices[i].equal(addresses.masked_fill(~real, -1)) &&
                    real.sum().item<int>() == (y1 - y0) * (x1 - x0) * channels, "Window shifted at a seam");
        auto prior = seen.index_select(0, addresses.masked_fill(~real, 0)).ne(0);
        auto known = (real & prior).nonzero().flatten(), fresh = (real & ~prior).nonzero().flatten();
        TORCH_CHECK(std::get<0>(g.knownSlots[i].sort()).equal(known) && std::get<0>(g.newSlots[i].sort()).equal(fresh) && g.targets[i].equal(real & ~prior),
                    "Ownership differs from the union of earlier checkerboard windows");
        auto fixed = addresses.index_select(0, g.knownSlots[i]), next = addresses.index_select(0, g.newSlots[i]);
        TORCH_CHECK(canvas.index_select(0, fixed).equal(tiles[i].index_select(0, g.knownSlots[i])), "Shared border value mismatch");
        if (h == 5 && w == 7 && rows == 3 && cols == 3 && ty == 2 && tx == 2) {
            // The top row and the two left pixels in row one form one connected path.
            std::vector<int64_t> path;
            for (int offset : {3, 2, 1, 0, w, w + 1})
                for (int c = 0; c < channels; ++c)
                    path.push_back(((y0 * w + x0) + offset) * channels + c);
            TORCH_CHECK(g.mixedBorder && fixed.equal(torch::tensor(path, opt)), "Detour at a partial side");
        }
        // Build the expected fresh byte stream directly in physical image coordinates.
        std::vector<int64_t> expectedFresh;
        int shortest = INT_MAX;
        for (int direction : {1, -1}) {
            for (bool reflected : {false, true}) {
                std::vector<int64_t> bytes;
                for (int row = direction == 1 ? y0 : y1 - 1; y0 <= row && row < y1; row += direction) {
                    bool rightward = ((row - y0) % 2 == 0) != reflected;
                    for (int col = rightward ? x0 : x1 - 1; x0 <= col && col < x1; col += rightward ? 1 : -1) {
                        int address = (row * w + col) * channels;
                        if (!seen[address].item<int64_t>())
                            for (int c = 0; c < channels; ++c) bytes.push_back(address + c);
                    }
                }
                int distance = 0;
                if (fixed.numel() && !bytes.empty()) {
                    int a = fixed[-1].item<int>() / channels, b = bytes.front() / channels;
                    distance = std::abs(a / w - b / w) + std::abs(a % w - b % w);
                }
                if (distance < shortest) {
                    expectedFresh = std::move(bytes);
                    shortest = distance;
                }
            }
        }
        TORCH_CHECK(next.equal(torch::tensor(expectedFresh, opt)), "Fresh scan must enter at its nearest serpentine start");
        if ((rows == 2 && cols == 2 && ty + tx == 1) ||
            (rows == 4 && cols == 4 && ty == 1 && tx == 2 && h >= 17)) {
            TORCH_CHECK(shortest == 1, "Expected one edge from the last shared byte to the new region");
            for (int n = channels; n < fixed.numel(); n += channels) {
                int a = fixed[n].item<int>() / channels, b = fixed[n - channels].item<int>() / channels;
                TORCH_CHECK(std::abs(a / w - b / w) + std::abs(a % w - b % w) == 1,
                            "Jump between connected border layers");
            }
        }
        if ((h == 16 && w == 16 && ty + tx == 1) ||
            ((h == 17 || h == 18) && w == h && ty == 1 && tx == 2)) {
            // Two adjoining edges on 16x16, then one and two complete rings on 17x17 and 18x18.
            const int height = y1 - y0, width = x1 - x0;
            const int count = h == 16 ? height + width - 1 : height * width - (height - 2 * overlap) * (width - 2 * overlap);
            TORCH_CHECK(fixed.numel() == count * channels, "Unexpected frame size");
            for (int n = 0; n < fixed.numel(); n += channels) {
                int a = fixed[n].item<int>() / channels;
                for (int c = 1; c < channels; ++c)
                    TORCH_CHECK(fixed[n + c].item<int>() == a * channels + c, "Split border pixel");
                if (n > 0) {
                    int b = fixed[n - channels].item<int>() / channels;
                    TORCH_CHECK(std::abs(a / w - b / w) + std::abs(a % w - b % w) == 1, "Jump in border arc");
                }
            }
            if (h != 16) {
                int offset = 0;
                for (int layer = 0; layer < overlap; ++layer) {
                    int corner = ((y0 + layer) * w + x0 + layer) * channels;
                    TORCH_CHECK(fixed[offset].item<int>() == corner && fixed[offset + channels].item<int>() == corner + channels,
                                "Each complete ring starts clockwise at its top-left corner");
                    offset += (2 * (height + width - 4 * layer) - 4) * channels;
                }
            }
        }
        canvas.index_copy_(0, next, inputs.index_select(0, next));
        seen.index_add_(0, next, torch::ones_like(next));
        bordersOnly += fresh.numel() == 0;
    }
    TORCH_CHECK(seen.eq(1).all().item<bool>() && canvas.equal(inputs) && g.join(tiles).equal(image),
                "The stitched image must contain every real byte exactly once");
    if (h == 6 && w == 6 && rows == 4 && cols == 4 && overlap == 2) {
        auto grid = torch::tensor({0,0, 0,2, 1,1, 1,3, 2,0, 2,2, 3,1, 3,3,
                                   0,1, 0,3, 1,0, 1,2, 2,1, 2,3, 3,0, 3,2}, opt).view({16, 2});
        auto local = torch::tensor({0,0, 0,1, 0,2, 1,2, 1,1, 1,0, 2,0, 2,1, 2,2}, opt).view({9, 2});
        TORCH_CHECK(g.tileXY.equal(local.repeat_interleave(channels, 0)), "Expected serpentine pixel positions");
        TORCH_CHECK(g.gridYX.equal(grid) && bordersOnly == 6, "Expected six fully supplied windows on the 4x4 checkerboard");
    }
}

// The reverse sweep against autograd through prefix_digits, which recomputes every global row
// in each tile's call: the same loss and every parameter gradient, with and without the fused
// attention, on windows with shared borders and two turns through the middle blocks.
static void check_prefix_sweep() {
    check_prefix_attention();
    Config c;
    c.d = 16;
    c.heads = 2;
    c.inner = 32;
    c.depth = 4;
    c.middleLoops = 2;
    c.tile = 4;
    c.precision = Precision::Fp32;
    EditModel model(c, 10);
    Geometry g(9, 10, c, torch::kCUDA, 1);
    TORCH_CHECK(g.count == 9, "Expected a 3 x 3 window grid");
    bool bordered = false, open = false;
    for (int i = 0; i < g.count; ++i)
        (g.knownSlots[i].numel() ? bordered : open) = true;
    TORCH_CHECK(bordered && open, "The fixture needs tiles with and without a border");
    torch::manual_seed(3);
    auto images = torch::randint(2, {3, g.h, g.w}, g.indices.options().dtype(torch::kUInt8)) * 255;
    images[0].fill_(255);
    auto batch = model.digit_batch(images, torch::tensor({3, 7, 0}, g.indices.options()), g);
    auto params = model.parameters();
    for (bool fused : {false, true}) {
        model.cfg.fused = fused;
        SourceLoss source;
        auto logits = model.prefix_digits(batch, g, &source);
        auto loss = torch::nn::functional::cross_entropy(logits, batch.labels) + source.total().mean();
        auto direct = torch::autograd::grad({loss}, params);
        model.zero_grad();
        Tensor means;
        auto swept = model.backward_prefix_digits(batch, g, &means);
        TORCH_CHECK(std::abs(swept.item<double>() - loss.item<double>()) < 1e-5 * (1 + std::abs(loss.item<double>())),
                    "Digit sweep loss mismatch");
        TORCH_CHECK(std::abs(means[1].item<double>() - source.bytes.mean().item<double>()) < 1e-4 &&
                        std::abs(means[2].item<double>() - source.closure.mean().item<double>()) < 1e-5,
                    "Digit sweep stream means mismatch");
        for (size_t i = 0; i < params.size(); ++i) {
            // The two passes sum the same terms in different orders; the loss adds the byte
            // losses of every pixel, so roundoff follows each tensor's gradient scale.
            auto diff = params[i].grad() - direct[i];
            const double refNorm = direct[i].norm().item<double>();
            const double absTol = 2e-5 + 32 * std::numeric_limits<float>::epsilon() * direct[i].abs().max().item<double>();
            TORCH_CHECK(diff.norm().item<double>() <= 1e-5 * refNorm + 2e-5 &&
                            torch::allclose(params[i].grad(), direct[i], 3e-4, absTol),
                        "Digit sweep gradient mismatch for parameter ", i, ", L2 error ", diff.norm().item<double>(),
                        " of ", refNorm);
        }
        // Per-modality normalization: autograd's gradients of the digit CE and of the image's
        // byte and closure losses, each divided by its L2 norm over all parameters, then added.
        {
            model.cfg.modalityNorm = true;
            SourceLoss parts;
            auto scored = model.prefix_digits(batch, g, &parts);
            auto digitLoss = torch::nn::functional::cross_entropy(scored, batch.labels);
            auto byDigit = torch::autograd::grad({digitLoss}, params, {}, true, false, true);
            auto byImage = torch::autograd::grad({parts.total().mean()}, params, {}, false, false, true);
            auto norm = [&](std::vector<Tensor> &grads) {
                double squares = 0;
                for (size_t i = 0; i < grads.size(); ++i) {
                    if (!grads[i].defined())
                        grads[i] = torch::zeros_like(params[i]);
                    squares += grads[i].to(torch::kFloat64).square().sum().item<double>();
                }
                return std::sqrt(squares);
            };
            const double digitNorm = norm(byDigit), imageNorm = norm(byImage);
            model.zero_grad();
            Tensor split;
            auto splitLoss = model.backward_prefix_digits(batch, g, &split);
            TORCH_CHECK(std::abs(splitLoss.item<double>() - loss.item<double>()) <
                            1e-5 * (1 + std::abs(loss.item<double>())),
                        "Split digit sweep loss mismatch");
            TORCH_CHECK(split.numel() == 5 && std::abs(split[3].item<double>() - digitNorm) <= 1e-5 * digitNorm &&
                            std::abs(split[4].item<double>() - imageNorm) <= 1e-5 * imageNorm,
                        "Split digit sweep norms ", split, " differ from ", digitNorm, " and ", imageNorm);
            for (size_t i = 0; i < params.size(); ++i) {
                auto expected = byDigit[i] / digitNorm + byImage[i] / imageNorm;
                const double error = (params[i].grad() - expected).norm().item<double>();
                TORCH_CHECK(error <= 1e-5 * expected.norm().item<double>() + 1e-7,
                            "Split digit sweep gradient mismatch for parameter ", i, ", L2 error ", error, " of ",
                            expected.norm().item<double>());
            }
            model.cfg.modalityNorm = false;
        }
        // Both orders: images 0 and 2 recognize their digit, image 1 names it first. Autograd
        // through the paths that recompute every global row, against the sweep alone and under
        // per-modality normalization.
        SourceLoss given;
        {
            const auto opt = batch.labels.options();
            auto even = members(batch, g, torch::tensor({0, 2}, opt)), odd = members(batch, g, torch::tensor({1}, opt));
            SourceLoss read;
            auto evenLogits = model.prefix_digits(even, g, &read);
            given = model.prefix_given_digits(odd, g);
            auto digitLoss = torch::nn::functional::cross_entropy(evenLogits, even.labels);
            auto imageLoss = (read.total().sum() + given.total().sum()) / 3;
            auto byDigit = torch::autograd::grad({digitLoss}, params, {}, true, false, true);
            auto byImage = torch::autograd::grad({imageLoss}, params, {}, true, false, true);
            double digitNorm = 0, imageNorm = 0;
            for (size_t i = 0; i < params.size(); ++i) {
                for (auto *grads : {&byDigit, &byImage})
                    if (!(*grads)[i].defined())
                        (*grads)[i] = torch::zeros_like(params[i]);
                digitNorm += byDigit[i].to(torch::kFloat64).square().sum().item<double>();
                imageNorm += byImage[i].to(torch::kFloat64).square().sum().item<double>();
            }
            digitNorm = std::sqrt(digitNorm), imageNorm = std::sqrt(imageNorm);
            const double expectedLoss = (digitLoss + imageLoss).item<double>();
            model.cfg.bothOrders = true;
            for (bool normalized : {false, true}) {
                model.cfg.modalityNorm = normalized;
                model.zero_grad();
                Tensor means;
                auto both = model.backward_prefix_digits(batch, g, &means);
                TORCH_CHECK(std::abs(both.item<double>() - expectedLoss) < 1e-5 * (1 + std::abs(expectedLoss)),
                            "Two-order sweep loss mismatch");
                const int64_t n = means.numel();
                TORCH_CHECK(n == (normalized ? 7 : 5) &&
                                std::abs(means[1].item<double>() - read.bytes.mean().item<double>()) < 1e-4 &&
                                std::abs(means[n - 2].item<double>() - given.bytes.mean().item<double>()) < 1e-4 &&
                                std::abs(means[n - 1].item<double>() - given.closure.mean().item<double>()) < 1e-5,
                            "Two-order sweep means ", means, " differ");
                TORCH_CHECK(!normalized || (std::abs(means[3].item<double>() - digitNorm) <= 1e-5 * digitNorm &&
                                            std::abs(means[4].item<double>() - imageNorm) <= 1e-5 * imageNorm),
                            "Two-order sweep norms ", means, " differ from ", digitNorm, " and ", imageNorm);
                for (size_t i = 0; i < params.size(); ++i) {
                    auto expected = normalized ? byDigit[i] / digitNorm + byImage[i] / imageNorm : byDigit[i] + byImage[i];
                    const double error = (params[i].grad() - expected).norm().item<double>();
                    const double scale = normalized ? 1e-5 * expected.norm().item<double>() + 1e-7
                                                    : 1e-5 * expected.norm().item<double>() + 2e-5;
                    TORCH_CHECK(error <= scale, "Two-order sweep gradient mismatch for parameter ", i, ", L2 error ",
                                error, " of ", expected.norm().item<double>(), normalized ? " normalized" : "");
                }
            }
            model.cfg.bothOrders = model.cfg.modalityNorm = false;
        }
        // Evaluation runs the sweep's forward pass alone.
        torch::NoGradGuard guard;
        {
            const auto opt = batch.labels.options();
            auto evaluatedGiven = model.prefix_given_digits(members(batch, g, torch::tensor({1}, opt)), g);
            TORCH_CHECK(torch::allclose(evaluatedGiven.bytes, given.bytes.detach(), 1e-5, 1e-4) &&
                            torch::allclose(evaluatedGiven.closure, given.closure.detach(), 1e-5, 1e-5),
                        "Label-first evaluation mismatch");
        }
        // Drawing, with and without given digits, and the sweep reading the drawings back must
        // follow one stream: the reader's losses equal the drawer's.
        for (bool labelled : {false, true}) {
            auto digits = labelled ? torch::tensor({3, 7}, batch.labels.options()) : Tensor();
            auto drawn = model.draw_images(2, g, most_likely_token, digits);
            auto images = model.digit_batch(drawn.canvas.reshape({2, g.h, g.w}).to(torch::kUInt8), digits, g);
            SourceLoss reread;
            if (labelled)
                reread = model.prefix_given_digits(images, g);
            else
                TORCH_CHECK(torch::allclose(model.prefix_digits(images, g, &reread), drawn.digits, 1e-4, 1e-5),
                            "Drawn digit logits differ from the reader's");
            TORCH_CHECK(!labelled || !drawn.digits.defined(), "A drawing of a given digit asks for none");
            TORCH_CHECK(torch::allclose(reread.bytes, drawn.bytes, 1e-5, 1e-4) &&
                            torch::allclose(reread.closure, drawn.closure, 1e-5, 1e-5),
                        labelled ? "Label-first" : "Image-first", " drawing and reading differ: ", drawn.bytes, " ",
                        reread.bytes);
        }
        SourceLoss evaluated;
        auto scores = model.prefix_digits(batch, g, &evaluated);
        TORCH_CHECK(torch::allclose(scores, logits.detach(), 1e-4, 1e-5) &&
                        torch::allclose(evaluated.bytes, source.bytes.detach(), 1e-5, 1e-4) &&
                        torch::allclose(evaluated.closure, source.closure.detach(), 1e-5, 1e-5),
                    "Digit sweep evaluation mismatch");
    }
}

void check_prefix_tiles() {
    check_prefix_sweep();
    for (int channels : {1, 3})
        check_checkerboard_seams(5, 7, 3, 3, 2, channels);
    check_checkerboard_seams(6, 6, 4, 4, 2, 3);
    check_checkerboard_seams(16, 16, 2, 2, 1, 3);
    check_checkerboard_seams(17, 17, 4, 4, 1, 1);
    check_checkerboard_seams(19, 19, 2, 2, 2, 3);
    check_checkerboard_seams(20, 23, 2, 2, 3, 1);
    check_checkerboard_seams(27, 27, 4, 4, 3, 3);
    check_checkerboard_seams(18, 18, 4, 4, 2, 3);
    check_checkerboard_seams(1, 11, 1, 5, 2, 1);
    check_checkerboard_seams(11, 1, 5, 1, 2, 1);
    check_checkerboard_seams(5, 8, 2, 3, 1, 1);
    check_checkerboard_seams(7, 11, 3, 5, 0, 3);
    check_checkerboard_seams(1, 11, 1, 5, 0, 3);
    check_prefix_tiles(3);
    check_prefix_tiles(1);
}
} // namespace centi
