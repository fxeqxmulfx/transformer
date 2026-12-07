#include "model.hpp"
#include <cmath>
#include <limits>

namespace centi {
// Global text and control rows use their causal ordinal on both rotary axes.
static Tensor global_points(int64_t first, int64_t count, torch::TensorOptions options) {
    return torch::arange(first, first + count, options).unsqueeze(1).expand({count, 2});
}

Tensor EditModel::append_tokens(RegionContext &ctx, Tensor ids, bool predict, KVCache *cache) {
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

// RGB uses one row per byte. Grayscale stores the complete high plane before the low plane.
static Tensor tile_ids(Tensor bytes, int channels) {
    if (channels == 3)
        return bytes;
    return torch::cat({bytes.bitwise_right_shift(4), bytes.bitwise_and(15) + 16}, 1);
}

Tensor EditModel::tile_logits(Tensor predictors, const Geometry &g) {
    if (g.channels == 3)
        return linear(predictors.squeeze(-2), image_rows().t(), cfg.precision);
    std::vector<Tensor> scores;
    for (int phase = 0; phase < 2; ++phase)
        scores.push_back(linear(predictors.select(-2, phase), rms(table.narrow(0, phase * 16, 16)).t(), cfg.precision));
    return torch::stack(scores, -2);
}

Tensor EditModel::byte_losses(Tensor scores, Tensor bytes) {
    namespace F = torch::nn::functional;
    auto opts = F::CrossEntropyFuncOptions().ignore_index(Pad).reduction(torch::kNone);
    if (scores.size(-1) == 256)
        return F::cross_entropy(scores.reshape({-1, 256}), bytes.flatten(), opts).view_as(bytes);
    auto targets = torch::stack({bytes.bitwise_right_shift(4), bytes.bitwise_and(15)}, -1);
    targets = targets.masked_fill(bytes.eq(Pad).unsqueeze(-1), Pad);
    return F::cross_entropy(scores.reshape({-1, 16}), targets.flatten(), opts).view_as(targets).sum(-1);
}

// A local branch reads the supplied border before the fresh sites. Only its final state persists.
Tensor EditModel::read_tile(RegionContext &ctx, Tensor ids, const Geometry &g, const Tensor &imageGrid, int tile,
                            bool predictors, KVCache *cache) {
    const auto &fresh = g.newSlots[tile];
    const auto &known = g.knownSlots[tile];
    const int phases = g.channels == 3 ? 1 : 2;
    auto local = embedding(torch::cat({tile_ids(ids.index_select(1, known), g.channels),
                                       tile_ids(ids.index_select(1, fresh), g.channels)}, 1));
    auto slots = phases == 1 ? torch::cat({known, fresh}) : torch::cat({known, known, fresh, fresh});
    auto points = tile_points(ctx, g, slots);
    Tensor hidden;
    auto start = phases * known.numel();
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
    auto predecessors = hidden.narrow(1, start, phases * fresh.numel())
                            .reshape({ids.size(0), phases, fresh.numel(), cfg.d}).transpose(1, 2);
    if (fresh.numel() == g.slots)
        return predecessors;
    return torch::zeros({ids.size(0), g.slots, phases, cfg.d}, hidden.options()).index_copy(1, fresh, predecessors);
}

Tensor EditModel::sample_tile(RegionContext &ctx, Tensor canvas, const Geometry &g, const Tensor &imageGrid, int tile,
                              const std::function<Tensor(const Tensor &)> &emit, Tensor *byteLoss, KVCache *cache) {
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
        append(tile_ids(border, g.channels), tile_points(ctx, g, g.channels == 3 ? known : torch::cat({known, known})));
    }
    if (slots.numel() == 0) {
        finish_tile(*this, ctx, last(), imageGrid, tile, cache);
        if (byteLoss)
            *byteLoss = torch::empty({canvas.size(0), 0}, table.options());
        return canvas.narrow(1, 0, 0);
    }
    auto local = tile_points(ctx, g, slots);
    Tensor planes[2], losses[2];
    const bool rgb = g.channels == 3;
    for (int phase = 0; phase < (rgb ? 1 : 2); ++phase) {
        auto lookup = rgb ? image_rows().t() : rms(table.narrow(0, phase * 16, 16)).t();
        std::vector<Tensor> digits, costs;
        for (int64_t i = 0; i < slots.numel(); ++i) {
            auto logits = linear(last(), lookup, cfg.precision);
            auto id = emit(logits);
            if (byteLoss)
                costs.push_back(-logits.log_softmax(-1).gather(1, id));
            digits.push_back(id);
            append(phase == 0 ? id : id + 16, local.narrow(0, i, 1));
        }
        planes[phase] = torch::cat(digits, 1);
        if (byteLoss)
            losses[phase] = torch::cat(costs, 1);
    }
    finish_tile(*this, ctx, last(), imageGrid, tile, cache);
    if (byteLoss)
        *byteLoss = rgb ? losses[0] : losses[0] + losses[1];
    auto emitted = rgb ? planes[0] : planes[0].bitwise_left_shift(4).bitwise_or(planes[1]);
    canvas.index_copy_(1, g.indices[tile].index_select(0, slots), emitted);
    return emitted;
}

RegionContext EditModel::source_context(Tensor tiles, const Geometry &g, Tensor *sourceLoss, KVCache *cache) {
    const auto b = tiles.size(0);
    RegionContext ctx{
        embedding(torch::full({1}, Image, g.indices.options())).reshape({1, 1, cfg.d}).expand({b, 1, cfg.d}),
        global_points(0, 1, g.indices.options())};
    if (cache)
        cached_rows(*cache, ctx.first, ctx.second);
    const auto imageGrid = g.image_grid(ctx);
    auto total = sourceLoss ? torch::zeros({b}, table.options()) : Tensor();
    for (int i = 0; i < g.count; ++i) {
        auto ids = tiles.select(1, i);
        auto predictors = read_tile(ctx, ids, g, imageGrid, i, sourceLoss != nullptr, cache);
        if (sourceLoss) {
            auto ce = byte_losses(tile_logits(predictors, g), ids.masked_fill(~g.targets[i], Pad));
            total = total + ce.sum(1);
        }
    }
    if (sourceLoss)
        *sourceLoss = total + close_image_loss(ctx, cache);
    return ctx;
}

std::pair<Tensor, Tensor> EditModel::prefix_digits(const DigitBatch &batch, const Geometry &g, bool supervise) {
    auto tiles = batch.distinct.index_select(0, batch.inverse.reshape({-1})).reshape({-1, g.count, g.slots});
    lastDistinct = batch.distinct.size(0);
    Tensor source;
    KVCache global;
    auto cache = cfg.kvCache && !torch::GradMode::is_enabled() ? &global : nullptr;
    auto [rows, pos] = source_context(tiles, g, supervise ? &source : nullptr, cache);
    auto markers = torch::tensor({EndImage, Text}, g.indices.options());
    RegionContext ctx{rows, pos};
    append_tokens(ctx, markers.expand({tiles.size(0), 2}), false, cache);
    auto hidden = cache ? cache->last : stack_last(ctx.first, ctx.second.unsqueeze(0));
    auto digits = torch::arange(TextBase, TextBase + 10, g.indices.options());
    return {linear(hidden, embedding(digits).t(), cfg.precision), source};
}
ReplyLogits EditModel::prefix_reply(Tensor tiles, Tensor dst, Tensor answers, const Geometry &g) {
    const int64_t b = tiles.size(0);
    Tensor sourceLoss;
    auto ctx = source_context(tiles, g, &sourceLoss);
    append_tokens(ctx, torch::full({b, 1}, EndImage, g.indices.options()));
    ReplyOrder order(cfg.textFirst, cfg.operands);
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
        pixels = tile_logits(torch::stack(byteRows, 1), g);
        regional = torch::cat({first, read(tokens.slice(1, head))}, 1);
    }
    auto types = linear(regional, type_rows().t(), cfg.precision);
    auto at = order.numbers();
    auto numbers = linear(regional.narrow(1, at.front(), at.size()), number_rows().t(), cfg.precision);
    return {pixels, numbers, Tensor(), types.narrow(1, 0, head), types.slice(1, head), Tensor(), sourceLoss};
}

// Dispatch on the emitted opening delimiter. The division task asks for two
// completed segments; either order goes through the same image and text paths.
Tensor EditModel::sample_prefix_reply(Tensor src, const Geometry &g,
                                      const std::function<Tensor(const Tensor &)> &select) {
    auto opt = g.indices.options();
    const ReplyOrder order(cfg.textFirst, cfg.operands);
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
// tiles, two images and an intervening text segment. Check the phase boundary independently.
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
    const bool rgb = channels == 3;
    auto opt = g.indices.options();
    auto xy = torch::tensor({0,0, 1,1, 0,1, 1,0}, opt).view({4, 2}).repeat_interleave(channels, 0);
    TORCH_CHECK(g.tileXY.equal(xy), "RGB channels must share tile-local (y,x)");
    auto markers = torch::tensor({Text, TextBase, EndText, Image}, opt);
    auto prefix = model.embedding(markers).unsqueeze(0);
    auto pos = global_points(0, markers.numel(), opt);
    RegionContext teacher{prefix, pos}, sampled = teacher;
    KVCache global;
    model.cached_rows(global, prefix, pos);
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
            auto allValues = rgb ? torch::cat({border, values}, 1)
                                 : torch::cat({border.floor_divide(16), 16 + border.remainder(16),
                                               values.floor_divide(16), 16 + values.remainder(16)}, 1);
            auto slots = rgb ? torch::cat({known, fresh}) : torch::cat({known, known, fresh, fresh});
            const auto expectedPoints = xy.index_select(0, slots) + n;
            TORCH_CHECK(expectedPoints.min().item<int64_t>() == n, "Local coordinates must include the tile origin");
            auto raw =
                model.stack(torch::cat({teacher.first, model.embedding(allValues)}, 1),
                            torch::cat({teacher.second, expectedPoints}).unsqueeze(0));
            auto hidden = model.read_tile(teacher, ids, g, teacherGrid, i).index_select(1, g.newSlots[i]);
            auto scores = model.tile_logits(hidden, g);
            if (rgb) {
                auto expected = raw.narrow(1, n + known.numel() - 1, fresh.numel()).matmul(model.image_rows().t());
                TORCH_CHECK(scores.size(-1) == 256 && torch::allclose(scores, expected, 1e-4, 1e-4),
                            "Every RGB byte must be scored by all 256 tied rows at its predecessor");
                scores = scores.unsqueeze(-2);
            }
            auto targets = rgb ? values.unsqueeze(-1) : torch::stack({values.floor_divide(16), values.remainder(16)}, -1);
            auto loss = -scores.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(-1);
            int64_t j = 0;
            auto replay = [&](const Tensor &actual) {
                const auto phase = j / fresh.numel(), slot = j++ % fresh.numel();
                TORCH_CHECK(torch::allclose(actual, scores.select(1, slot).select(1, phase), 1e-4, 1e-4),
                            "Cached and teacher-forced tile logits differ");
                return targets.select(2, phase).narrow(1, slot, 1);
            };
            Tensor replayLoss;
            auto emitted = model.sample_tile(sampled, canvas, g, sampledGrid, i, replay, &replayLoss, &global);
            TORCH_CHECK(j == targets.numel() && emitted.equal(values) && torch::allclose(replayLoss, loss, 1e-4, 1e-4), "Prefix byte losses");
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
    // Flip all low bits. High predictors and the very first low predictor have
    // seen exactly the same inputs. The next low predictor sees the changed first low.
    auto scoreFirst = [&](Tensor ids) {
        RegionContext ctx{prefix, pos};
        return model.tile_logits(model.read_tile(ctx, ids, g, g.image_grid(ctx), 0), g);
    };
    auto original = tiles[0].unsqueeze(0);
    auto scores = scoreFirst(original);
    if (rgb) {
        auto other = original.clone();
        other[0][1].bitwise_xor_(128);
        auto changed = scoreFirst(other);
        TORCH_CHECK(scores.narrow(1, 0, 2).equal(changed.narrow(1, 0, 2)) &&
                    !torch::allclose(scores[0][2], changed[0][2]), "RGB channel order must be causal");
    } else {
        auto otherLow = scoreFirst(original.bitwise_xor(15));
        TORCH_CHECK(scores.select(2, 0).equal(otherLow.select(2, 0)) &&
                    scores[0][0][1].equal(otherLow[0][0][1]) && !torch::allclose(scores[0][1][1], otherLow[0][1][1]),
                    "A low target leaked across a causal boundary");
        auto otherHigh = original.clone();
        otherHigh.select(1, original.size(1) - 1).bitwise_xor_(16);
        auto changed = scoreFirst(otherHigh);
        TORCH_CHECK(scores.select(2, 0).equal(changed.select(2, 0)) && !torch::allclose(scores[0][0][1], changed[0][0][1]),
                    "First refinement must condition on even the last coarse value");
    }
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
                auto targets = rgb ? values : torch::cat({values.floor_divide(16), values.remainder(16)}, 1);
                int j = 0;
                model.sample_tile(ctx, replayCanvas, g, imageGrid, i,
                                  [&](const Tensor &) { return targets.narrow(1, j++, 1); });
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
        TORCH_CHECK(g.knownSlots[i].equal(known) && g.newSlots[i].equal(fresh) && g.targets[i].equal(real & ~prior),
                    "Ownership differs from the union of earlier checkerboard windows");
        auto fixed = addresses.index_select(0, known), next = addresses.index_select(0, fresh);
        TORCH_CHECK(canvas.index_select(0, fixed).equal(tiles[i].index_select(0, known)), "Shared border value mismatch");
        canvas.index_copy_(0, next, inputs.index_select(0, next));
        seen.index_add_(0, next, torch::ones_like(next));
        bordersOnly += fresh.numel() == 0;
    }
    TORCH_CHECK(seen.eq(1).all().item<bool>() && canvas.equal(inputs) && g.join(tiles).equal(image),
                "The stitched image must contain every real byte exactly once");
    if (rows == 4 && cols == 4 && overlap == 2) {
        auto grid = torch::tensor({0,0, 0,2, 1,1, 1,3, 2,0, 2,2, 3,1, 3,3,
                                   0,1, 0,3, 1,0, 1,2, 2,1, 2,3, 3,0, 3,2}, opt).view({16, 2});
        auto local = torch::tensor({0,0, 0,2, 1,1, 2,0, 2,2, 0,1, 1,0, 1,2, 2,1}, opt).view({9, 2});
        TORCH_CHECK(g.tileXY.equal(local.repeat_interleave(channels, 0)), "Each 3x3 window must start its own checkerboard");
        TORCH_CHECK(g.gridYX.equal(grid) && bordersOnly == 6, "Expected six fully supplied windows on the 4x4 checkerboard");
    }
}

void check_prefix_tiles() {
    check_checkerboard_seams(6, 6, 4, 4, 2, 3);
    check_checkerboard_seams(5, 8, 2, 3, 1, 1);
    check_checkerboard_seams(7, 11, 3, 5, 0, 3);
    check_checkerboard_seams(1, 11, 1, 5, 0, 3);
    check_prefix_tiles(3);
    check_prefix_tiles(1);
}
} // namespace centi
