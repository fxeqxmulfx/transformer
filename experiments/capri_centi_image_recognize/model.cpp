#include "norm_eps.hpp"
#include "model.hpp"
#include <torch/csrc/autograd/custom_function.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>

namespace centi {
using torch::indexing::Slice;
Tensor rms(Tensor x) { return x * torch::rsqrt(x.square().mean(-1, true) + rmsEpsilon); }
static Tensor longs(const std::vector<int64_t> &v, torch::Device dev) {
    return torch::tensor(v, torch::TensorOptions().dtype(torch::kInt64)).to(dev);
}
void Config::validate() const {
    require(d > 0 && heads > 0 && d % (2 * heads) == 0 && d / (2 * heads) >= 4,
            "Head width must be even and at least eight channels");
    require(!prefixTiles || (d / heads) % 4 == 0, "2D LeRoPE needs a multiple of four channels per head");
    require(overlap() >= 0 && (tileRows && tileCols || overlap() < tile),
            "Overlap must be smaller than the automatic tile side");
    require(prefixTiles || (!overlap() && !tileRows && !tileCols), "Historical SUMMARY uses its fixed disjoint grid");
    require(depth >= 1 && middleLoops >= 1 && inner > 0 && tile > 0, "Invalid architecture");
}
// Fit adjacent windows to one image axis. A requested count fixes the grid;
// otherwise side is the maximum window. Disjoint automatic tiling keeps its padded edge.
struct AxisWindows {
    int length, count, overlap, span;
    bool fixed;
    AxisWindows(int extent, int side, int border, int requested)
        : length(extent), overlap(border), fixed(!requested && !border) {
        require(extent > 0 && side > 0 && border >= 0, "Invalid tile extent");
        require(requested || border < side, "Automatic tile stride must be positive");
        count = requested ? requested : (extent <= side ? 1 : 1 + (extent - side + side - border - 1) / (side - border));
        require(count == 1 || count <= extent - border, "Each tile must contribute a new pixel on this axis");
        span = fixed ? side : count == 1 ? extent : border + (extent - border + count - 1) / count;
    }
    int start(int i) const {
        return fixed ? i * span : int(int64_t(i) * (length - overlap) / count);
    }
    int stop(int i) const { return i + 1 == count ? length : start(i + 1) + overlap; }
};
// Visit the even squares first, then the odd squares, in row-major order within each color.
static std::vector<std::pair<int, int>> grid_order(int rows, int cols, bool checkerboard) {
    std::vector<std::pair<int, int>> cells;
    cells.reserve(size_t(rows) * cols);
    const int stride = checkerboard ? 2 : 1;
    for (int color = 0; color < stride; ++color)
        for (int y = 0; y < rows; ++y)
            for (int x = (y + color) % stride; x < cols; x += stride)
                cells.emplace_back(y, x);
    return cells;
}

using Pixel = std::pair<int, int>;

// One clockwise lap around the real rectangle, with each corner visited once.
static std::vector<Pixel> window_ring(int top, int left, int bottom, int right) {
    std::vector<Pixel> ring;
    for (int x = left; x <= right; ++x) ring.emplace_back(top, x);
    for (int y = top + 1; y <= bottom; ++y) ring.emplace_back(y, right);
    if (bottom > top)
        for (int x = right - 1; x >= left; --x) ring.emplace_back(bottom, x);
    if (right > left)
        for (int y = bottom - 1; y > top; --y) ring.emplace_back(y, left);
    return ring;
}

static int pixel_distance(Pixel a, Pixel b) {
    return std::abs(a.first - b.first) + std::abs(a.second - b.second);
}

// Connect consecutive ring fragments, then enter the closest of the four row snakes.
// Ties keep the canonical clockwise or top-down, unreflected traversal.
template <class Shared>
static std::pair<std::vector<Pixel>, std::vector<Pixel>>
window_path(int height, int width, Shared shared, bool &mixedBorder) {
    auto scanFresh = [&](int variant) {
        std::vector<Pixel> path;
        for (int row = 0; row < height; ++row) {
            int y = variant & 2 ? height - 1 - row : row;
            for (int col = 0; col < width; ++col) {
                int x = (y % 2) != (variant & 1) ? width - 1 - col : col;
                if (!shared({y, x})) path.emplace_back(y, x);
            }
        }
        return path;
    };
    auto fresh = scanFresh(0);
    std::vector<Pixel> border;
    if (fresh.size() == size_t(height) * width)
        return {std::move(border), std::move(fresh)};
    // A shared pixel on two incomplete lines is a fragment, rather than the end of a solid strip.
    std::vector<bool> rowHasFresh(height), colHasFresh(width);
    for (auto [y, x] : fresh) {
        rowHasFresh[y] = true;
        colHasFresh[x] = true;
    }
    int top = 0, left = 0, bottom = height - 1, right = width - 1;
    while (top <= bottom && left <= right) {
        auto lap = window_ring(top, left, bottom, right);
        bool closed = top < bottom && left < right;
        bool north = true, east = true, south = true, west = true;
        for (auto p : lap) {
            if (shared(p)) continue;
            if (p.first == top) north = false;
            if (p.second == right) east = false;
            if (p.first == bottom) south = false;
            if (p.second == left) west = false;
        }
        auto onSide = [&](Pixel p) {
            return (north && p.first == top) || (east && p.second == right) ||
                   (south && p.first == bottom) || (west && p.second == left);
        };
        const bool hasSide = north || east || south || west;
        const bool mixed = hasSide && std::any_of(lap.begin(), lap.end(), [&](Pixel p) {
            return !onSide(p) && rowHasFresh[p.first] && colHasFresh[p.second] && shared(p);
        });
        mixedBorder |= mixed;
        const bool peelRing = !hasSide || mixed;
        auto take = [&](Pixel p) { return peelRing ? shared(p) : onSide(p); };
        auto gap = std::find_if_not(lap.rbegin(), lap.rend(), take);
        bool whole = gap == lap.rend();
        if (closed && !whole && take(lap.front()) && take(lap.back()))
            std::rotate(lap.begin(), gap.base(), lap.end());
        std::erase_if(lap, [&](Pixel p) { return !take(p); });
        top += north || peelRing;
        right -= east || peelRing;
        bottom -= south || peelRing;
        left += west || peelRing;
        if (lap.empty()) continue;
        auto distance = [&](Pixel p) { return border.empty() ? 0 : pixel_distance(border.back(), p); };
        if (closed && whole) {
            if (!border.empty()) {
                auto start = std::min_element(lap.begin(), lap.end(), [&](Pixel a, Pixel b) { return distance(a) < distance(b); });
                std::rotate(lap.begin(), start, lap.end());
            }
        } else {
            auto touchesNext = [&](Pixel p) {
                if (top > bottom || left > right) return false;
                Pixel q{std::clamp(p.first, top, bottom), std::clamp(p.second, left, right)};
                return pixel_distance(p, q) == 1 && shared(q);
            };
            const int first = distance(lap.front()), last = distance(lap.back());
            if (last < first || (mixed && last == first && touchesNext(lap.front()) && !touchesNext(lap.back())))
                std::reverse(lap.begin(), lap.end());
        }
        border.insert(border.end(), lap.begin(), lap.end());
    }
    for (int variant = 1; variant < 4 && !fresh.empty(); ++variant) {
        const int best = pixel_distance(border.back(), fresh.front());
        if (best == 1) break;
        auto candidate = scanFresh(variant);
        if (pixel_distance(border.back(), candidate.front()) < best)
            fresh = std::move(candidate);
    }
    return {std::move(border), std::move(fresh)};
}

Geometry::Geometry(int width, int height, int side, torch::Device dev, int channels, int overlap,
                   int rows, int cols, bool prefixTiles)
    : w(width), h(height), channels(channels), tile(side) {
    AxisWindows ys(h, side, overlap, rows), xs(w, side, overlap, cols);
    nx = xs.count;
    ny = ys.count;
    count = nx * ny;
    slots = ys.span * xs.span * channels;
    std::vector<int64_t> idx, owned, local_coords, sp, tp;
    // Reversing an odd row maps storage columns to physical columns and vice versa.
    auto rowColumn = [&](int y, int x) { return prefixTiles && y % 2 ? xs.span - 1 - x : x; };
    std::vector<Pixel> pixels;
    for (int y = 0; y < ys.span; ++y)
        for (int i = 0; i < xs.span; ++i) {
            int x = rowColumn(y, i);
            pixels.emplace_back(y, x);
            for (int c = 0; c < channels; ++c)
                local_coords.insert(local_coords.end(), {0, y, x, c});
        }
    std::vector<int64_t> wire;
    std::vector<bool> seen(size_t(h) * w);
    for (auto [by, bx] : grid_order(ny, nx, prefixTiles)) {
        sp.insert(sp.end(), {0, by, bx, 0});
        tp.insert(tp.end(), {1, by, bx, 0});
        std::vector<int64_t> known, fresh;
        const int y0 = ys.start(by), x0 = xs.start(bx);
        const int windowHeight = ys.stop(by) - y0, windowWidth = xs.stop(bx) - x0;
        auto sharedAt = [&](Pixel p) { return bool(seen[size_t(y0 + p.first) * w + x0 + p.second]); };
        if (prefixTiles && overlap) {
            auto [border, interior] = window_path(windowHeight, windowWidth, sharedAt, mixedBorder);
            auto append = [&](const std::vector<Pixel> &path, std::vector<int64_t> &slotsOut) {
                for (auto [y, x] : path) {
                    int slot = (y * xs.span + rowColumn(y, x)) * channels;
                    for (int c = 0; c < channels; ++c) slotsOut.push_back(slot + c);
                }
            };
            append(border, known);
            append(interior, fresh);
        }
        for (size_t pixel = 0; pixel < pixels.size(); ++pixel) {
            auto [dy, dx] = pixels[pixel];
            const int y = y0 + dy, x = x0 + dx;
            const bool real = dy < windowHeight && dx < windowWidth;
            const int64_t address = int64_t(y) * w + x;
            const bool shared = real && seen[address];
            for (int c = 0; c < channels; ++c) {
                idx.push_back(real ? address * channels + c : -1);
                owned.push_back(real && !shared);
                if (real && !(prefixTiles && overlap))
                    (shared ? known : fresh).push_back(pixel * channels + c);
            }
            if (real)
                seen[address] = true;
        }
        const int64_t base = int64_t(newSlots.size()) * slots;
        for (auto slot : fresh) wire.push_back(base + slot);
        knownSlots.push_back(longs(known, dev));
        newSlots.push_back(longs(fresh, dev));
    }
    wireSlots = longs(wire, dev);
    targets = longs(owned, dev).reshape({count, slots}).to(torch::kBool);
    indices = longs(idx, dev).reshape({count, slots});
    valid = indices.ge(0);
    local = longs(local_coords, dev).reshape({slots, 4});
    tileXY = local.narrow(1, 1, 2); // All channels of a pixel have the same tile-local position.
    source_points = longs(sp, dev).reshape({count, 4});
    gridYX = source_points.narrow(1, 1, 2); // The spatial axes are shared by source and generated images.
    target_points = longs(tp, dev).reshape({count, 4});
    auto marks = longs({-1, 0, 0, 0, -1, 1, 0, 0, -1, 2, 0, 0, -1, 3, 0, 0}, dev).view({4, 4});
    prompt_points = torch::cat({marks.narrow(0, 0, 1), source_points, marks.slice(0, 1)});
}
Tensor Geometry::tiles(Tensor im) const {
    return batch_tiles(im.unsqueeze(0), *this).squeeze(0);
}
Tensor Geometry::join(Tensor data) const {
    auto out = torch::empty({h * w * channels}, data.options());
    out.index_copy_(0, indices.masked_select(targets), data.masked_select(targets));
    return out.reshape({h, w, channels}).to(torch::kUInt8);
}
EditModel::EditModel(Config c, int64_t chars, Vocabulary vocabulary) : cfg(c) {
    c.validate();
    auto opt = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
    const int64_t imageRows = vocabulary == Vocabulary::TypedDivision ? EndSrc + 1 : TextBase + chars;
    table = register_parameter("embeddings", torch::randn({imageRows, c.d}, opt) / std::sqrt(c.d));
    delta = register_parameter("log_frequency", torch::zeros({c.d / (2 * c.heads)}, opt));
    if (vocabulary == Vocabulary::TypedDivision) {
        TORCH_CHECK(chars == 0, "Typed division uses a fixed numeric vocabulary");
        numberTable =
            register_parameter("number_embeddings", torch::randn({Quotients, c.d}, opt) / std::sqrt(c.d));
        typeTable = register_parameter("type_embeddings", torch::randn({5, c.d}, opt) / std::sqrt(c.d));
        replyIds = longs({Src, EndSrc, Next, Image}, torch::kCUDA);
    }
    int64_t wide = 4 * c.d * c.d + c.d * c.inner, down = c.inner * c.d;
    for (int i = 0; i < c.depth; ++i) {
        auto w =
            torch::cat({torch::randn({wide}, opt) / std::sqrt(c.d),
                        torch::randn({down}, opt) / std::sqrt(c.inner), torch::ones({c.heads}, opt)});
        layers.push_back(register_parameter("block_" + std::to_string(i), w));
    }
}
Tensor EditModel::image_rows() {
    return rms(table.narrow(0, 0, 256));
}
Tensor EditModel::number_rows() { return rms(numberTable); }
Tensor EditModel::type_rows() { return rms(typeTable); }
// See GatherRows.
static Tensor gather_rows(Tensor rows, Tensor ids);
Tensor EditModel::embedding(Tensor ids) {
    auto s = ids.sizes().vec();
    s.push_back(cfg.d);
    if (typeTable.defined()) {
        // Packed IDs are used only on the wire. Delimiters look up their type embeddings.
        auto kind = [&](ReplyType k) { return rms(typeTable[int64_t(k)]).unsqueeze(0); };
        auto rows = torch::cat({image_rows(), rms(table.slice(0, 256, Text)), kind(ReplyType::TextBegin),
                                kind(ReplyType::TextEnd), kind(ReplyType::ImageBegin), kind(ReplyType::ImageEnd),
                                kind(ReplyType::Content), number_rows()});
        return gather_rows(rows, ids);
    }
    return rms(gather_rows(table, ids));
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
                             cudaStream_t, bool isolated);
void centi_attention_backward(const float *, const float *, const float *, const float *, float *,
                              float *, float *, float *, int, int, int, int, int, cudaStream_t, bool isolated);
bool centi_attention_split(int n, int dh);
bool centi_prefix_supported(int m, int dh);
void centi_prefix_forward(const float *, const float *, int, int, const float *, const float *, const float *, float *,
                          float *, float *, float *, int, int, int, int, cudaStream_t);
void centi_prefix_backward(const float *, const float *, int, int, const float *, const float *, const float *,
                           const float *, const float *, const float *, const float *, float *, float *, float *,
                           float *, float *, int, int, int, int, cudaStream_t);
void centi_residual_forward(const float *, const float *, float *, long, int, float, cudaStream_t);
void centi_residual_backward(const float *, const float *, float *, long, int, float, cudaStream_t);
void centi_gate_forward(const float *, float *, long, int, cudaStream_t);
void centi_gate_backward(const float *, const float *, float *, long, int, cudaStream_t);
bool centi_block_supported(int n, int d, int inner, int heads);
int centi_block_partials(int sequences, int n, int d, int inner, int heads, bool tf32);
void centi_block_forward(const float *, const float *, const float *, const float *, float *, int, int, int, int, int,
                         int, float, bool, cudaStream_t, bool isolated);
void centi_block_backward(const float *, const float *, const float *, const float *, const float *, const float *,
                          float *, float *, int, int, int, int, int, int, float, bool, cudaStream_t, bool isolated);
bool centi_gather_supported(int V, int d);
int centi_gather_partials(long M, int V);
void centi_gather_backward(const float *, const int64_t *, float *, long, int, int, cudaStream_t);
bool centi_cell_loss_supported(int d);
int centi_cell_loss_partials(long M, bool tf32);
void centi_cell_loss_forward(const float *, const float *, const float *, const int64_t *, float *, long, int, bool,
                             cudaStream_t);
void centi_cell_loss_backward(const float *, const float *, const float *, const float *, const int64_t *,
                              const float *, float *, float *, long, int, bool, cudaStream_t);
bool centi_branch_supported(int, int, int);
void centi_branch_forward(const float *, const float *, const float *, const float *, const float *, float *, int,
                          int, int, int, int, int, cudaStream_t, bool isolated);
void centi_branch_backward(const float *, const float *, const float *, const float *, const float *,
                           const float *, float *, float *, float *, float *, float *, int, int, int, int, int,
                           int, cudaStream_t, bool isolated);
namespace centi {
using Ctx = torch::autograd::AutogradContext;
using Vars = torch::autograd::variable_list;
static cudaStream_t stream() {
    return c10::cuda::getCurrentCUDAStream().stream();
}
// rows[ids] for ids of any shape: [ids..., d]. The backward pass sums the row gradients per CTA
// in a fixed order (gather.cu) instead of index_select's atomic index_add.
class GatherRows : public torch::autograd::Function<GatherRows> {
  public:
    static Tensor forward(Ctx *ctx, Tensor rows, Tensor ids) {
        ids = ids.reshape({-1}).contiguous();
        ctx->save_for_backward({ids});
        ctx->saved_data["rows"] = rows.size(0);
        return rows.index_select(0, ids);
    }
    static Vars backward(Ctx *ctx, Vars dy) {
        auto ids = ctx->get_saved_variables()[0];
        const int V = ctx->saved_data["rows"].toInt();
        auto dout = dy[0].contiguous();
        const long M = ids.size(0), d = dout.size(1);
        const int blocks = centi_gather_partials(M, V);
        auto partial = torch::empty({blocks, V, d}, dout.options());
        centi_gather_backward(dout.data_ptr<float>(), ids.data_ptr<int64_t>(), partial.data_ptr<float>(), M, V, blocks,
                              stream());
        return {partial.sum(0), Tensor()};
    }
};
static Tensor gather_rows(Tensor rows, Tensor ids) {
    auto s = ids.sizes().vec();
    s.push_back(rows.size(1));
    if (rows.is_cuda() && rows.scalar_type() == torch::kFloat32 &&
        centi_gather_supported(rows.size(0), rows.size(1)))
        return GatherRows::apply(rows, ids).reshape(s);
    return rows.index_select(0, ids.reshape({-1})).reshape(s);
}
// sample_token against torch::multinomial from the same generator state: the one-sample path of
// the LibTorch in use draws the same exponentials, so the tokens agree exactly.
void check_sample_token() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto logits = 3 * torch::randn({4099, 261}, opt);
    logits.select(1, 7).fill_(-INFINITY); // a token that can never be drawn
    torch::manual_seed(23);
    auto ref = torch::multinomial(logits.softmax(-1), 1);
    torch::manual_seed(23);
    auto got = sample_token(logits);
    TORCH_CHECK(got.equal(ref), "sample_token differs from torch::multinomial");
    TORCH_CHECK(!got.eq(7).any().item<bool>(), "sample_token drew a token of probability zero");
}
// The fused gather gradient against index_select's.
void check_gather() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    for (long M : {1L, 9L, 100003L}) {
        auto rows = torch::randn({366, 32}, opt).requires_grad_(true);
        // Mostly one id, as background pixels are, and the rest spread over the table.
        auto ids = torch::where(torch::rand({M}, opt) < 0.7, torch::full({M}, 255, opt.dtype(torch::kInt64)),
                                torch::randint(0, 366, {M}, opt.dtype(torch::kInt64)));
        auto got = gather_rows(rows, ids), ref = rows.index_select(0, ids);
        TORCH_CHECK(got.equal(ref), "Gather forward mismatch at M=", M);
        auto dy = torch::randn_like(ref);
        auto a = torch::autograd::grad({got}, {rows}, {dy})[0], b = torch::autograd::grad({ref}, {rows}, {dy})[0];
        const double e = (a - b).norm().item<double>(), scale = b.norm().item<double>();
        TORCH_CHECK(e <= 1e-5 * scale, "Gather gradient mismatch ", e, " of ", scale, " at M=", M);
    }
}
// Rotated queries and keys and the values, all [b, n, heads, dh]. Queries are the rows
// first..n-1; returns their outputs, [b, n - first, heads, dh].
static Tensor attention_reference(Tensor q, Tensor k, Tensor v, Tensor gain, int64_t first, float scoreEps) {
    const auto n = k.size(1), heads = q.size(2);
    q = q.transpose(1, 2);
    k = k.transpose(1, 2);
    v = v.transpose(1, 2);
    auto raw = q.matmul(k.transpose(-2, -1));
    auto rows = torch::arange(first, n, q.options()), cols = torch::arange(n, q.options());
    auto mask = cols.unsqueeze(0) > rows.unsqueeze(1);
    raw = raw.masked_fill(mask, 0);
    auto scores = raw * torch::rsqrt(raw.square().sum(-1, true) / (rows + 1).view({1, 1, -1, 1}) + scoreEps);
    scores = scores * gain.view({1, heads, 1, 1}) * (rows + std::exp(1.)).log().view({1, 1, -1, 1});
    return scores.masked_fill(mask, -INFINITY).softmax(-1).matmul(v).transpose(1, 2);
}
// The attention sublayer from the QKV projection [b, n, 3d] with rotary angles shared by
// every sequence ([n, dh/2]) to the concatenated head outputs [b, n, d]. See attention.cu.
class FusedAttention : public torch::autograd::Function<FusedAttention> {
  public:
    static Tensor forward(Ctx *ctx, Tensor qkv, Tensor theta, Tensor gain, int64_t heads, int64_t first, bool isolated) {
        qkv = qkv.contiguous();
        theta = theta.contiguous();
        gain = gain.contiguous();
        const int b = qkv.size(0), n = qkv.size(1), d = qkv.size(2) / 3, dh = d / heads;
        auto o = torch::empty({b, n - first, d}, qkv.options());
        centi_attention_forward(qkv.data_ptr<float>(), theta.data_ptr<float>(), gain.data_ptr<float>(),
                                o.data_ptr<float>(), b, n, heads, dh, first, stream(), isolated);
        ctx->saved_data["isolated"] = isolated;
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
        Tensor scratch;
        if (centi_attention_split(n, dh))
            scratch = torch::empty({b * heads, n, 5}, qkv.options());
        centi_attention_backward(qkv.data_ptr<float>(), s[1].data_ptr<float>(), s[2].data_ptr<float>(),
                                 dout.data_ptr<float>(), dqkv.data_ptr<float>(), dtheta.data_ptr<float>(),
                                 dgain.data_ptr<float>(), scratch.defined() ? scratch.data_ptr<float>() : nullptr,
                                 b, n, heads, dh, first, stream(), ctx->saved_data["isolated"].toBool());
        return {dqkv, dtheta.sum(0), dgain.sum(0), Tensor(), Tensor(), Tensor()};
    }
};
// Attention of branch rows over main-row prefixes (branch_block) from the projections
// [b, n, 3d] and [b, m, 3d] and their rotary angles [n, dh/2] and [m, dh/2]. See attention.cu.
class BranchAttention : public torch::autograd::Function<BranchAttention> {
  public:
    static Tensor forward(Ctx *ctx, Tensor mqkv, Tensor bqkv, Tensor mtheta, Tensor btheta, Tensor gain,
                          int64_t heads, int64_t base, bool isolated) {
        mqkv = mqkv.contiguous();
        bqkv = bqkv.contiguous();
        mtheta = mtheta.contiguous();
        btheta = btheta.contiguous();
        gain = gain.contiguous();
        const int b = bqkv.size(0), n = mqkv.size(1), m = bqkv.size(1), d = bqkv.size(2) / 3;
        auto o = torch::empty({b, m, d}, bqkv.options());
        centi_branch_forward(mqkv.data_ptr<float>(), mtheta.data_ptr<float>(), bqkv.data_ptr<float>(),
                             btheta.data_ptr<float>(), gain.data_ptr<float>(), o.data_ptr<float>(), b, n, m, heads,
                             d / heads, base, stream(), isolated);
        ctx->saved_data["isolated"] = isolated;
        ctx->save_for_backward({mqkv, bqkv, mtheta, btheta, gain});
        ctx->saved_data["heads"] = heads;
        ctx->saved_data["base"] = base;
        return o;
    }
    static Vars backward(Ctx *ctx, Vars dy) {
        auto s = ctx->get_saved_variables();
        const int heads = ctx->saved_data["heads"].toInt(), base = ctx->saved_data["base"].toInt();
        auto &mqkv = s[0], &bqkv = s[1];
        const int b = bqkv.size(0), n = mqkv.size(1), m = bqkv.size(1), d = bqkv.size(2) / 3, dh = d / heads;
        auto dout = dy[0].contiguous();
        auto dm = torch::empty_like(mqkv), db = torch::empty_like(bqkv);
        auto dmtheta = torch::empty({b * heads, n, dh / 2}, bqkv.options());
        auto dbtheta = torch::empty({b * heads, m, dh / 2}, bqkv.options());
        auto dgain = torch::empty({b, heads}, bqkv.options());
        centi_branch_backward(mqkv.data_ptr<float>(), s[2].data_ptr<float>(), bqkv.data_ptr<float>(),
                              s[3].data_ptr<float>(), s[4].data_ptr<float>(), dout.data_ptr<float>(),
                              dm.data_ptr<float>(), db.data_ptr<float>(), dmtheta.data_ptr<float>(),
                              dbtheta.data_ptr<float>(), dgain.data_ptr<float>(), b, n, m, heads, dh, base, stream(), ctx->saved_data["isolated"].toBool());
        return {dm, db, dmtheta.sum(0), dbtheta.sum(0), dgain.sum(0), Tensor(), Tensor(), Tensor()};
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
// Rotary angles [1 or b, n, bands] of the axial positions.
static Tensor rotary_angles(Tensor delta, Tensor pos, int64_t dh) {
    auto j = torch::arange(dh / 2, pos.options().dtype(torch::kInt64));
    // The typed stream has two axes. Its y/x pair shares the even band's base.
    // Four-column positions belong to the archived isolated encoder.
    auto baseIndex = pos.size(-1) == 2 ? j - j.remainder(2) : j;
    auto freq = torch::exp(delta - baseIndex.to(torch::kFloat32) * (2 * std::log(10000.) / dh));
    return pos.index_select(-1, j.remainder(pos.size(-1))).to(torch::kFloat32) * freq;
}
// The QKV projection of rows [b, n, d] as [b, n, 3, heads, dh] in the stored matrix order.
static Tensor project_qkv(Tensor x, Tensor p, int64_t heads, Precision precision) {
    const auto d = x.size(-1);
    // The three d x d projection matrices are stored one after another; multiply once.
    auto w = p.narrow(0, 0, 3 * d * d).view({3, d, d}).permute({1, 0, 2}).reshape({d, 3 * d});
    return linear(x, w, precision).view({x.size(0), x.size(1), 3, heads, d / heads});
}
// Rotated queries and keys and the values of projected rows, each [b, n, heads, dh], with
// the RMS scale that a query and key of the same row share.
static std::array<Tensor, 3> rotated_qkv(Tensor parts, Tensor theta, float qkEps) {
    const auto dh = parts.size(-1), bands = dh / 2;
    auto q = parts.select(2, 0), k = parts.select(2, 1), v = parts.select(2, 2);
    auto inv = torch::rsqrt((q.square().sum(-1, true) + k.square().sum(-1, true)) / (2 * dh) + qkEps);
    auto angle = theta.unsqueeze(-2);
    auto cs = angle.cos(), sn = angle.sin();
    auto rotate = [&](Tensor y) {
        y = y * inv;
        auto lo = y.narrow(-1, 0, bands), hi = y.narrow(-1, bands, bands);
        return torch::cat({cs * lo - sn * hi, sn * lo + cs * hi}, -1);
    };
    return {rotate(q), rotate(k), v};
}
// The output projection, both residual writes and the FFN of rows x given their attention.
static Tensor block_tail(Tensor x, Tensor att, Tensor p, int64_t inner, double gamma, Precision precision,
                         bool fused) {
    const auto d = x.size(-1);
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
// Whether a block of n rows runs as one fused kernel (block.cu): short sequences of the
// instantiated shapes. Its projections and weight gradients use TF32 tensor cores under
// Precision::Tf32 and FP32 CUDA cores under Precision::Fp32, accumulating in FP32 either way.
static bool short_block(int64_t n, int64_t d, int64_t inner, int64_t heads, Precision precision, bool fused,
                        const Tensor &pos) {
    return fused && pos.size(0) == 1 && (precision == Precision::Fp32 || precision == Precision::Tf32) &&
           centi_block_supported(n, d, inner, heads);
}
// The weights of layer p as Wqkv [d][3d] | Wout [d][d] | Wup [d][inner] | Wdown [inner][d],
// or each one transposed.
static Tensor block_pack(Tensor p, int64_t d, int64_t inner, bool transposed) {
    auto qkv = p.narrow(0, 0, 3 * d * d).view({3, d, d}).permute({1, 0, 2}).reshape({d, 3 * d});
    auto out = p.narrow(0, 3 * d * d, d * d).view({d, d});
    auto up = p.narrow(0, 4 * d * d, d * inner).view({d, inner});
    auto down = p.narrow(0, 4 * d * d + d * inner, inner * d).view({inner, d});
    std::vector<Tensor> parts{qkv, out, up, down};
    for (auto &t : parts)
        t = (transposed ? t.t() : t).contiguous().view({-1});
    return torch::cat(parts);
}
// A whole block on short rows x [b, n, d] with rotary angles theta [n, dh / 2]; returns rows
// first .. n - 1 of its output, with TF32 products if tf32. Saves x, p and theta.
class ShortBlock : public torch::autograd::Function<ShortBlock> {
  public:
    static Tensor forward(Ctx *ctx, Tensor x, Tensor p, Tensor theta, int64_t heads, int64_t inner, double gamma,
                          int64_t first, bool tf32, bool isolated) {
        x = x.contiguous();
        p = p.contiguous();
        theta = theta.contiguous();
        const int b = x.size(0), n = x.size(1), d = x.size(2);
        auto out = torch::empty({b, n - first, d}, x.options());
        auto pack = block_pack(p, d, inner, false), trig = torch::cat({theta.cos(), theta.sin()});
        centi_block_forward(x.data_ptr<float>(), pack.data_ptr<float>(), trig.data_ptr<float>(),
                            p.data_ptr<float>() + 4 * d * d + 2 * d * inner, out.data_ptr<float>(), b, n, first, d,
                            inner, heads, gamma, tf32, stream(), isolated);
        ctx->saved_data["isolated"] = isolated;
        ctx->save_for_backward({x, p, theta});
        ctx->saved_data["heads"] = heads;
        ctx->saved_data["inner"] = inner;
        ctx->saved_data["gamma"] = gamma;
        ctx->saved_data["tf32"] = tf32;
        ctx->saved_data["first"] = first;
        return out;
    }
    static Vars backward(Ctx *ctx, Vars dy) {
        auto s = ctx->get_saved_variables();
        auto &x = s[0], &p = s[1], &theta = s[2];
        const int heads = ctx->saved_data["heads"].toInt(), inner = ctx->saved_data["inner"].toInt();
        const int first = ctx->saved_data["first"].toInt();
        const bool tf32 = ctx->saved_data["tf32"].toBool();
        const int b = x.size(0), n = x.size(1), d = x.size(2), bands = d / heads / 2;
        const int64_t weights = 4 * d * d + 2 * d * inner;
        auto dout = dy[0].contiguous();
        auto dx = torch::empty_like(x);
        const int blocks = centi_block_partials(b, n, d, inner, heads, tf32);
        auto partial = torch::empty({blocks, weights + n * bands + heads}, x.options());
        auto pack = block_pack(p, d, inner, false), packT = block_pack(p, d, inner, true);
        auto trig = torch::cat({theta.cos(), theta.sin()});
        centi_block_backward(x.data_ptr<float>(), dout.data_ptr<float>(), pack.data_ptr<float>(),
                             packT.data_ptr<float>(), trig.data_ptr<float>(),
                             p.data_ptr<float>() + 4 * d * d + 2 * d * inner, dx.data_ptr<float>(),
                             partial.data_ptr<float>(), b, n, first, d, inner, heads,
                             ctx->saved_data["gamma"].toDouble(), tf32, stream(), ctx->saved_data["isolated"].toBool());
        auto total = partial.sum(0);
        auto dqkv = total.narrow(0, 0, 3 * d * d).view({d, 3, d}).permute({1, 0, 2}).reshape({-1});
        auto dp = torch::cat({dqkv, total.narrow(0, 3 * d * d, weights - 3 * d * d),
                              total.narrow(0, weights + n * bands, heads)});
        return {dx, dp, total.narrow(0, weights, n * bands).view({n, bands}), Tensor(), Tensor(), Tensor(),
                Tensor(), Tensor(), Tensor()};
    }
};
// One block. With `last`, only the final row is returned: keys and values still come from
// every row, while the query, output projection and FFN run for that row alone.
static Tensor block(Tensor x, Tensor p, Tensor delta, Tensor pos, int64_t heads, int64_t inner,
                    double gamma, Precision precision, bool fused, bool last = false, bool isolated = false) {
    const auto b = x.size(0), n = x.size(1), d = x.size(2), dh = d / heads;
    const int64_t first = last ? n - 1 : 0;
    if (short_block(n, d, inner, heads, precision, fused, pos))
        return ShortBlock::apply(x, p, rotary_angles(delta, pos, dh).select(0, 0), heads, inner, gamma, first,
                                 precision == Precision::Tf32, isolated);
    const auto eps = attention_epsilon(isolated);
    auto qkv = project_qkv(x, p, heads, precision);
    auto theta = rotary_angles(delta, pos, dh); // [1 or b, n, bands]
    auto gain = p.narrow(0, 4 * d * d + 2 * d * inner, heads);
    Tensor att;
    if (fused && pos.size(0) == 1 && centi_attention_supported(n, dh)) {
        att = FusedAttention::apply(qkv.view({b, n, 3 * d}), theta.select(0, 0), gain, heads, first, isolated);
    } else {
        auto [q, k, v] = rotated_qkv(qkv, theta, eps.qk);
        att = attention_reference(q.narrow(1, first, n - first), k, v, gain, first, eps.scores).reshape({b, n - first, d});
    }
    if (last) {
        x = x.narrow(1, first, 1);
    }
    return block_tail(x, att, p, inner, gamma, precision, fused);
}
// Rows y [b, m, d] at positions ypos [1, m, 4] that each continue a prefix of the main rows
// x [b, n, d] (positions xpos [1, n, 4]). Branch i reads main rows 0 .. base + i - 1 and
// itself, exactly as the row after them in one causal sequence would: its score scale counts
// base + i + 1 visible rows and its index is base + i. Main rows are not changed.
static Tensor branch_block(Tensor y, Tensor x, Tensor p, Tensor delta, Tensor xpos, Tensor ypos, int64_t base,
                           int64_t heads, int64_t inner, double gamma, Precision precision, bool fused, bool isolated = false) {
    const auto b = y.size(0), m = y.size(1), d = y.size(2), dh = d / heads;
    const auto n = base + m - 1;
    auto mainQkv = project_qkv(x.narrow(1, 0, n), p, heads, precision);
    auto branchQkv = project_qkv(y, p, heads, precision);
    auto mainTheta = rotary_angles(delta, xpos.narrow(1, 0, n), dh);
    auto branchTheta = rotary_angles(delta, ypos, dh);
    if (fused && xpos.size(0) == 1 && ypos.size(0) == 1 && centi_branch_supported(n, m, dh)) {
        auto gain = p.narrow(0, 4 * d * d + 2 * d * inner, heads);
        auto att = BranchAttention::apply(mainQkv.view({b, n, 3 * d}), branchQkv.view({b, m, 3 * d}),
                                          mainTheta.select(0, 0), branchTheta.select(0, 0), gain, heads, base, isolated);
        return block_tail(y, att, p, inner, gamma, precision, fused);
    }
    const auto eps = attention_epsilon(isolated);
    auto [qm, km, vm] = rotated_qkv(mainQkv, mainTheta, eps.qk);
    auto [qb, kb, vb] = rotated_qkv(branchQkv, branchTheta, eps.qk);
    qb = qb.transpose(1, 2); // [b, heads, m, dh]
    auto rawMain = qb.matmul(km.permute({0, 2, 3, 1}));
    auto rawSelf = (qb * kb.transpose(1, 2)).sum(-1, true);
    auto index = torch::arange(base, base + m, y.options()); // each branch's row index
    auto hidden = torch::arange(n, y.options()).unsqueeze(0) >= index.unsqueeze(1);
    auto raw = torch::cat({rawMain.masked_fill(hidden, 0), rawSelf}, -1);
    auto gain = p.narrow(0, 4 * d * d + 2 * d * inner, heads);
    auto scores = raw * torch::rsqrt(raw.square().sum(-1, true) / (index + 1).view({1, 1, -1, 1}) + eps.scores);
    scores = scores * gain.view({1, heads, 1, 1}) * (index + std::exp(1.)).log().view({1, 1, -1, 1});
    auto mask = torch::cat({hidden, torch::zeros({m, 1}, hidden.options())}, 1);
    auto weights = scores.masked_fill(mask, -INFINITY).softmax(-1);
    auto att = weights.narrow(-1, 0, n).matmul(vm.transpose(1, 2)) + weights.narrow(-1, n, 1) * vb.transpose(1, 2);
    return block_tail(y, att.transpose(1, 2).reshape({b, m, d}), p, inner, gamma, precision, fused);
}
// Save each block input, then replay only that block under autograd during backward.
// The shared layer parameters and frequency offsets stay connected to every invocation.
class BlockCheckpoint : public torch::autograd::Function<BlockCheckpoint> {
  public:
    static Tensor forward(Ctx *ctx, Tensor x, Tensor w, Tensor f, Tensor pos, int64_t heads,
                          int64_t inner, double gamma, int64_t precision, bool fused, bool last, bool isolated) {
        ctx->saved_data["isolated"] = isolated;
        ctx->save_for_backward({x, w, f, pos});
        ctx->saved_data["last"] = last;
        ctx->saved_data["heads"] = heads;
        ctx->saved_data["inner"] = inner;
        ctx->saved_data["gamma"] = gamma;
        ctx->saved_data["precision"] = precision;
        ctx->saved_data["fused"] = fused;
        return block(x, w, f, pos, heads, inner, gamma, Precision(precision), fused, last, isolated);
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
                       ctx->saved_data["fused"].toBool(), ctx->saved_data["last"].toBool(), ctx->saved_data["isolated"].toBool());
        auto grads = torch::autograd::grad({y}, inputs, {dy[0]});
        grads.resize(11);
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
double EditModel::stack_gain() const {
    if (inferenceGamma)
        return *inferenceGamma;
    const double totalExecutions = cfg.depth < 3 ? cfg.depth : 2 + double(cfg.middleLoops) * (cfg.depth - 2);
    return 1 / std::sqrt(2 * totalExecutions);
}

// A visit takes the residual left by the immediately preceding visit.
template <typename Visit>
static void visit_layers(const Config &cfg, Visit visit) {
    visit(0);
    if (cfg.depth >= 3) {
        for (int64_t turn = 0; turn < cfg.middleLoops; ++turn)
            for (int layer = 1; layer < cfg.depth - 1; ++layer)
                visit(layer);
    }
    if (cfg.depth >= 2)
        visit(cfg.depth - 1);
}
// Append only new rows. Growth copies the visible prefix; sibling tile rows past
// the cursor can be overwritten. Absolute causal indices still drive SSMax.
Tensor EditModel::cached_rows(KVCache &cache, Tensor x, Tensor positions) {
    TORCH_CHECK(!torch::GradMode::is_enabled(), "KV caching requires inference mode");
    const auto batch = x.size(0), added = x.size(1), start = cache.length, end = start + added;
    const auto dh = cfg.d / cfg.heads;
    TORCH_CHECK(added > 0 && positions.size(0) == added && positions.size(1) == 2);
    auto theta = rotary_angles(delta, positions.unsqueeze(0), dh);
    const auto eps = attention_epsilon(false);
    const double gamma = stack_gain();
    size_t visit = 0;
    visit_layers(cfg, [&](int l) {
        if (visit == cache.visits->size())
            cache.visits->emplace_back();
        auto &[keys, values] = (*cache.visits)[visit++];
        if (!keys.defined() || keys.size(1) < end) {
            const auto capacity = std::max<int64_t>(end, keys.defined() ? 2 * keys.size(1) : 16);
            auto nextK = torch::empty({batch, capacity, cfg.heads, dh}, x.options());
            auto nextV = torch::empty_like(nextK);
            if (start) {
                nextK.narrow(1, 0, start).copy_(keys.narrow(1, 0, start));
                nextV.narrow(1, 0, start).copy_(values.narrow(1, 0, start));
            }
            keys = nextK;
            values = nextV;
        }
        auto &p = layers[l];
        auto [q, k, v] = rotated_qkv(project_qkv(x, p, cfg.heads, cfg.precision), theta, eps.qk);
        keys.narrow(1, start, added).copy_(k);
        values.narrow(1, start, added).copy_(v);
        auto gain = p.narrow(0, 4 * cfg.d * cfg.d + 2 * cfg.d * cfg.inner, cfg.heads);
        auto att = attention_reference(q, keys.narrow(1, 0, end), values.narrow(1, 0, end), gain, start, eps.scores);
        x = block_tail(x, att.reshape_as(x), p, cfg.inner, gamma, cfg.precision, cfg.fused);
    });
    cache.length = end;
    cache.last = x.select(1, added - 1);
    return x;
}
std::vector<int> EditModel::visit_order() const {
    std::vector<int> order;
    visit_layers(cfg, [&](int l) { order.push_back(l); });
    return order;
}
Tensor EditModel::angles(Tensor pos) {
    return rotary_angles(delta, pos.unsqueeze(0), cfg.d / cfg.heads).select(0, 0);
}
// Outputs [b, m, d] and the rotated keys and values [b, heads, m, dh] of new rows with
// projections qkv [b, m, 3d] and angles theta [m, bands] that continue the prefix `read`.
static std::array<Tensor, 3> prefix_reference(Tensor qkv, Tensor theta, Tensor gain, Tensor keys, Tensor values,
                                              int64_t heads) {
    const auto b = qkv.size(0), m = qkv.size(1), d = qkv.size(2) / 3, dh = d / heads, n = keys.size(2);
    const auto eps = attention_epsilon(false);
    auto [q, k, v] = rotated_qkv(qkv.view({b, m, 3, heads, dh}), theta.unsqueeze(0), eps.qk);
    auto allK = torch::cat({keys.permute({0, 2, 1, 3}), k}, 1), allV = torch::cat({values.permute({0, 2, 1, 3}), v}, 1);
    auto att = attention_reference(q, allK, allV, gain, n, eps.scores).reshape({b, m, d});
    return {att, k.permute({0, 2, 1, 3}), v.permute({0, 2, 1, 3})};
}
// See prefix_visit and the prefix kernels in attention.cu. The prefix tensors stay outside
// autograd's version tracking: later rows are written past n while this call awaits its
// backward pass, and its gradients are added into read.dKeys and read.dValues there.
class PrefixAttention : public torch::autograd::Function<PrefixAttention> {
  public:
    static Vars forward(Ctx *ctx, Tensor qkv, Tensor theta, Tensor gain, PrefixRows read, int64_t heads,
                        bool fused) {
        qkv = qkv.contiguous();
        theta = theta.contiguous();
        gain = gain.contiguous();
        const int b = qkv.size(0), m = qkv.size(1), d = qkv.size(2) / 3, dh = d / heads;
        Tensor o, ownK, ownV, stats;
        if (fused) {
            o = torch::empty({b, m, d}, qkv.options());
            ownK = torch::empty({b, heads, m, dh}, qkv.options());
            ownV = torch::empty_like(ownK);
            stats = torch::empty({b * heads, m, 4}, qkv.options());
            centi_prefix_forward(read.keys.data_ptr<float>(), read.values.data_ptr<float>(), read.keys.size(2),
                                 read.n, qkv.data_ptr<float>(), theta.data_ptr<float>(), gain.data_ptr<float>(),
                                 o.data_ptr<float>(), ownK.data_ptr<float>(), ownV.data_ptr<float>(),
                                 stats.data_ptr<float>(), b, m, heads, dh, stream());
        } else {
            torch::NoGradGuard guard;
            auto r = prefix_reference(qkv, theta, gain, read.keys.narrow(2, 0, read.n),
                                      read.values.narrow(2, 0, read.n), heads);
            o = r[0];
            ownK = r[1].contiguous();
            ownV = r[2].contiguous();
        }
        ctx->save_for_backward({qkv, theta, gain});
        for (auto [key, t] : {std::pair{"keys", read.keys}, {"values", read.values}, {"dKeys", read.dKeys},
                              {"dValues", read.dValues}, {"stats", stats}})
            ctx->saved_data[key] = t.defined() ? c10::IValue(t) : c10::IValue();
        ctx->saved_data["n"] = read.n;
        ctx->saved_data["heads"] = heads;
        ctx->saved_data["fused"] = fused;
        return {o, ownK, ownV};
    }
    static Vars backward(Ctx *ctx, Vars grads) {
        auto s = ctx->get_saved_variables();
        auto &qkv = s[0], &theta = s[1], &gain = s[2];
        auto saved = [&](const char *key) {
            const auto &v = ctx->saved_data[key];
            return v.isNone() ? Tensor() : v.toTensor();
        };
        auto keys = saved("keys"), values = saved("values"), dKeys = saved("dKeys"), dValues = saved("dValues");
        const int64_t n = ctx->saved_data["n"].toInt(), heads = ctx->saved_data["heads"].toInt();
        const int b = qkv.size(0), m = qkv.size(1), d = qkv.size(2) / 3, dh = d / heads;
        auto dout = grads[0].defined() ? grads[0].contiguous() : torch::zeros({b, m, d}, qkv.options());
        auto dOwnK = grads[1].defined() ? grads[1].contiguous() : Tensor();
        auto dOwnV = grads[2].defined() ? grads[2].contiguous() : Tensor();
        TORCH_CHECK(dKeys.defined() == dValues.defined(), "Prefix gradients come in pairs");
        if (ctx->saved_data["fused"].toBool()) {
            auto stats = saved("stats");
            auto dqkv = torch::empty_like(qkv);
            auto dtheta = torch::empty({b * heads, m, dh / 2}, qkv.options());
            auto dgain = torch::empty({b, heads}, qkv.options());
            auto pointer = [](const Tensor &t) { return t.defined() ? t.data_ptr<float>() : nullptr; };
            centi_prefix_backward(keys.data_ptr<float>(), values.data_ptr<float>(), keys.size(2), n,
                                  qkv.data_ptr<float>(), theta.data_ptr<float>(), gain.data_ptr<float>(),
                                  stats.data_ptr<float>(), dout.data_ptr<float>(), pointer(dOwnK), pointer(dOwnV),
                                  pointer(dKeys), pointer(dValues), dqkv.data_ptr<float>(), dtheta.data_ptr<float>(),
                                  dgain.data_ptr<float>(), b, m, heads, dh, stream());
            return {dqkv, dtheta.sum(0), dgain.sum(0), Tensor(), Tensor(), Tensor()};
        }
        torch::AutoGradMode enable(true);
        Vars inputs{qkv.detach().requires_grad_(true), theta.detach().requires_grad_(true),
                    gain.detach().requires_grad_(true), keys.narrow(2, 0, n).detach().requires_grad_(true),
                    values.narrow(2, 0, n).detach().requires_grad_(true)};
        auto [o, ownK, ownV] = prefix_reference(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], heads);
        Vars outputs{o}, seeds{dout};
        if (dOwnK.defined()) {
            outputs.push_back(ownK);
            seeds.push_back(dOwnK);
        }
        if (dOwnV.defined()) {
            outputs.push_back(ownV);
            seeds.push_back(dOwnV);
        }
        auto g = torch::autograd::grad(outputs, inputs, seeds, false, false, true);
        if (dKeys.defined()) {
            if (g[3].defined())
                dKeys.narrow(2, 0, n).add_(g[3]);
            if (g[4].defined())
                dValues.narrow(2, 0, n).add_(g[4]);
        }
        return {g[0], g[1], g[2], Tensor(), Tensor(), Tensor()};
    }
};
// The prefix kernels against the reference: outputs, the new rows' keys and values, the input
// gradients and the prefix gradient sums, which start from nonzero values. Long prefixes give
// each lane several keys and each thread of the column pass several key rows.
void check_prefix_attention() {
    torch::manual_seed(11);
    auto opt = torch::TensorOptions(torch::kFloat32).device(torch::kCUDA);
    for (auto [dh, n, m] : {std::tuple{16, 300, 70}, {16, 300, 1}, {8, 100, 1}, {16, 0, 1}, {8, 37, 5}, {8, 37, 40},
                            {32, 260, 9}, {16, 0, 3}, {16, 0, 20}}) {
        const int b = 2, heads = 3, d = heads * dh, capacity = n + 4;
        TORCH_CHECK(centi_prefix_supported(m, dh), "Prefix kernel unavailable");
        auto keys = torch::randn({b, heads, capacity, dh}, opt), values = torch::randn_like(keys);
        auto qkv = torch::randn({b, m, 3 * d}, opt), theta = torch::randn({m, dh / 2}, opt);
        auto gain = torch::rand({heads}, opt) + 0.5;
        auto dout = torch::randn({b, m, d}, opt), dOwnK = torch::randn({b, heads, m, dh}, opt);
        auto dOwnV = torch::randn_like(dOwnK);
        auto start = torch::randn_like(keys);
        std::vector<Vars> outputs, grads;
        std::vector<Tensor> sums;
        for (bool fused : {false, true}) {
            Vars in{qkv.clone().requires_grad_(true), theta.clone().requires_grad_(true),
                    gain.clone().requires_grad_(true)};
            PrefixRows read{keys, values, start.clone(), start.clone() * 2, n};
            auto out = PrefixAttention::apply(in[0], in[1], in[2], read, heads, fused);
            torch::autograd::backward(out, {dout, dOwnK, dOwnV});
            outputs.push_back(out);
            grads.push_back({in[0].grad(), in[1].grad(), in[2].grad()});
            sums.insert(sums.end(), {read.dKeys, read.dValues});
        }
        auto close = [](const Tensor &a, const Tensor &b) {
            return torch::allclose(a, b, 1e-4, 1e-5 * (1 + b.abs().max().item<double>()));
        };
        for (int i = 0; i < 3; ++i)
            TORCH_CHECK(close(outputs[1][i].detach(), outputs[0][i].detach()) && close(grads[1][i], grads[0][i]),
                        "Prefix attention mismatch at output ", i, " for dh ", dh, ", n ", n, ", m ", m);
        TORCH_CHECK(close(sums[2], sums[0]) && close(sums[3], sums[1]) &&
                        sums[2].narrow(2, n, 4).equal(start.narrow(2, n, 4)),
                    "Prefix gradient sums mismatch for dh ", dh, ", n ", n, ", m ", m);
    }
}
std::array<Tensor, 3> EditModel::prefix_visit(int l, Tensor y, const PrefixRows &read, Tensor theta) {
    const auto b = y.size(0), m = y.size(1), d = cfg.d, dh = d / cfg.heads;
    const auto &p = layers[l];
    auto qkv = project_qkv(y, p, cfg.heads, cfg.precision).reshape({b, m, 3 * d});
    auto gain = p.narrow(0, 4 * d * d + 2 * d * cfg.inner, cfg.heads);
    auto out = PrefixAttention::apply(qkv, theta, gain, read, cfg.heads, cfg.fused && centi_prefix_supported(m, dh));
    return {block_tail(y, out[0], p, cfg.inner, stack_gain(), cfg.precision, cfg.fused), out[1], out[2]};
}
Tensor EditModel::run_stack(Tensor x, Tensor pos, bool lastOnly) {
    const double gamma = stack_gain();
    auto step = [&](Tensor z, int l, bool last = false) {
        // A fused short block saves only its input, as the checkpoint would.
        if (!torch::GradMode::is_enabled() || !cfg.recompute ||
            short_block(z.size(1), cfg.d, cfg.inner, cfg.heads, cfg.precision, cfg.fused, pos))
            return block(z, layers[l], delta, pos, cfg.heads, cfg.inner, gamma, cfg.precision, cfg.fused, last, !cfg.prefixTiles);
        return BlockCheckpoint::apply(z, layers[l], delta, pos, cfg.heads, cfg.inner, gamma,
                                      int64_t(cfg.precision), cfg.fused, last, !cfg.prefixTiles);
    };
    visit_layers(cfg, [&](int l) { x = step(x, l, lastOnly && l == cfg.depth - 1); });
    return x;
}
Tensor EditModel::encode(Tensor tiles, const Geometry &g) {
    auto tokens = torch::cat({tiles, torch::full({tiles.size(0), 1}, Summary, tiles.options())}, 1);
    auto pos = torch::cat({g.local, g.local.narrow(0, 0, 1)}).unsqueeze(0);
    auto summary = stack_last(embedding(tokens), pos); // row g.slots, the SUMMARY marker
    return row(Past) + rms(summary);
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
    auto rasters = images.dim() == 3 ? images.unsqueeze(-1) : images;
    auto [distinct, inverse] = distinct_tiles(batch_tiles(rasters, g).reshape({-1, g.slots}), cfg.distinct);
    return {distinct, inverse, labels};
}
Tensor EditModel::digit_summaries(const DigitBatch &batch, const Geometry &g) {
    lastDistinct = batch.distinct.size(0);
    std::vector<Tensor> summaries;
    for (auto &part : batch.distinct.split(cfg.chunk))
        summaries.push_back(encode(part, g));
    return torch::cat(summaries).index_select(0, batch.inverse).reshape({-1, g.count, cfg.d});
}
// Read the ten digit rows at NEXT following the source and TEXT marker.
Tensor EditModel::digit_readout(Tensor summaries, const Geometry &g) {
    auto batch = summaries.size(0);
    auto device = summaries.device();
    auto markers = embedding(longs({Src, EndSrc, Text, Next}, device)).expand({batch, 4, cfg.d});
    auto rows = torch::cat({markers.narrow(1, 0, 1), summaries, markers.slice(1, 1)}, 1);
    auto offsets = longs({-1, 0, 0, 0, -1, 1, 0, 0, -1, 2, 0, 0, -1, 3, 0, 0}, device).view({4, 4});
    auto pos = torch::cat({offsets.narrow(0, 0, 1), g.source_points, offsets.slice(0, 1)}).unsqueeze(0);
    auto hidden = stack_last(rows, pos);
    return linear(hidden, rms(table.narrow(0, TextBase, 10)).t(), cfg.precision);
}
Tensor EditModel::digit_logits(const DigitBatch &batch, const Geometry &g) {
    if (cfg.prefixTiles)
        return prefix_digits(batch, g);
    return digit_readout(digit_summaries(batch, g), g);
}
Tensor EditModel::digit_logits(Tensor images, const Geometry &g) {
    return digit_logits(digit_batch(images, Tensor(), g), g);
}
double EditModel::backward_digits(Tensor images, Tensor labels, const Geometry &g) {
    return backward_digits(digit_batch(images, labels, g), g).item<double>();
}
// Mean cross-entropy of the batch, left on the device; gradients accumulate in .grad().
Tensor EditModel::backward_digits(const DigitBatch &batch, const Geometry &g, Tensor *streamMeans) {
    if (cfg.prefixTiles)
        return backward_prefix_digits(batch, g, streamMeans);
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
RegionContext EditModel::prompt(Tensor src, Tensor text, const Geometry &g, Tensor *sourceLoss, KVCache *cache) {
    auto opt = g.indices.options();
    auto make = [&](std::initializer_list<int64_t> ids) {
        return longs(std::vector<int64_t>(ids), src.device());
    };
    auto symbols = text.defined() ? torch::cat({make({Src, EndSrc, Text}), text, make({EndText, Image})})
                                  : make({Src, EndSrc, typeTable.defined() ? Next : Image});
    if (cfg.prefixTiles) {
        SourceLoss costs;
        auto ctx = source_context(g.tiles(src).unsqueeze(0), g, sourceLoss ? &costs : nullptr, cache);
        if (sourceLoss)
            *sourceLoss = costs.total();
        auto suffix = torch::cat({make({EndImage}), symbols.slice(0, 2)});
        append_tokens(ctx, suffix.unsqueeze(0), false, cache);
        return {ctx.first.squeeze(0), ctx.second};
    }
    auto offsets = torch::arange(symbols.numel(), opt);
    auto points = torch::stack(
        {torch::full_like(offsets, -1), offsets, torch::zeros_like(offsets), torch::zeros_like(offsets)},
        1);
    auto e = embedding(symbols);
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
Tensor EditModel::pixel_logits(Tensor src, Tensor dst, Tensor text, const Geometry &g, RegionContext *afterImage,
                               Tensor *auxiliaryLoss) {
    auto [base, points] = prompt(src, text, g, auxiliaryLoss);
    auto tiles = g.tiles(dst);
    if (cfg.prefixTiles) {
        RegionContext ctx{base.unsqueeze(0), points};
        const auto imageGrid = g.image_grid(ctx);
        std::vector<Tensor> rows;
        for (int i = 0; i < g.count; ++i)
            rows.push_back(read_tile(ctx, tiles[i].unsqueeze(0), g, imageGrid, i));
        if (auxiliaryLoss)
            *auxiliaryLoss = *auxiliaryLoss + close_image_loss(ctx);
        if (afterImage) {
            append_tokens(ctx, longs({EndImage}, points.device()).view({1, 1}));
            *afterImage = {ctx.first.squeeze(0), ctx.second};
        }
        return tile_logits(torch::cat(rows));
    }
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
    return linear(rows, image_rows().t(), cfg.precision);
}
Tensor most_likely_token(const Tensor &logits) {
    return logits.argmax(-1, true);
}
// One draw from softmax(logits) per row: the row's argmax of p / E with E ~ Exp(1) independent
// (the smallest of independent exponentials E_i / p_i falls on i with probability p_i). This is
// torch::multinomial's one-sample path without its input checks, which read values back to
// the host and so stall the sampler on every token.
Tensor sample_token(const Tensor &logits) {
    auto p = logits.softmax(-1);
    return p.div(torch::empty_like(p).exponential_()).argmax(-1, true);
}
Tensor EditModel::generate(Tensor src, Tensor text, const Geometry &g, RegionContext *afterImage,
                           TokenSelector select, Tensor *closingToken) {
    torch::NoGradGuard guard;
    KVCache global;
    auto cache = cfg.prefixTiles && cfg.kvCache ? &global : nullptr;
    auto [ctx, pos] = prompt(src, text, g, nullptr, cache);
    if (cfg.prefixTiles) {
        RegionContext prefix{ctx.unsqueeze(0), pos};
        const auto imageGrid = g.image_grid(prefix);
        auto canvas = torch::empty({1, int64_t(g.h) * g.w * g.channels}, g.indices.options());
        for (int i = 0; i < g.count; ++i)
            sample_tile(prefix, canvas, g, imageGrid, i, select, nullptr, cache);
        auto token = select(boundary_logits(prefix, cache)).flatten() + Text;
        if (closingToken)
            *closingToken = token;
        if (afterImage) {
            append_tokens(prefix, token.view({1, 1}), false, cache);
            *afterImage = {prefix.first.squeeze(0), prefix.second};
        }
        return canvas.reshape({g.h, g.w, g.channels}).to(torch::kUInt8);
    }
    std::vector<Tensor> output;
    const auto lookup = image_rows().t();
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
// Every block of the stack for main rows x and branch rows y (see branch_block). The
// main rows get exactly stack(x); branch i gets the last row of stack over the first
// base + i main rows followed by y_i.
std::pair<Tensor, Tensor> EditModel::run_branched(Tensor x, Tensor xpos, Tensor y, Tensor ypos, int64_t base) {
    const double gamma = stack_gain();
    auto step = [&](std::pair<Tensor, Tensor> z, int l) {
        auto branch = branch_block(z.second, z.first, layers[l], delta, xpos, ypos, base, cfg.heads, cfg.inner,
                                   gamma, cfg.precision, cfg.fused, !cfg.prefixTiles);
        if (!torch::GradMode::is_enabled() || !cfg.recompute)
            return std::pair{block(z.first, layers[l], delta, xpos, cfg.heads, cfg.inner, gamma, cfg.precision,
                                   cfg.fused, false, !cfg.prefixTiles),
                             branch};
        return std::pair{BlockCheckpoint::apply(z.first, layers[l], delta, xpos, cfg.heads, cfg.inner, gamma,
                                                int64_t(cfg.precision), cfg.fused, false, !cfg.prefixTiles),
                         branch};
    };
    std::pair<Tensor, Tensor> rows{x, y};
    visit_layers(cfg, [&](int l) { rows = step(rows, l); });
    return rows;
}
// Summaries [rows, d] of tiles [rows, slots], encoding each distinct tile once.
Tensor EditModel::encode_tiles(Tensor tiles, const Geometry &g) {
    auto [distinct, inverse] = distinct_tiles(tiles, cfg.distinct);
    std::vector<Tensor> parts;
    for (auto &part : distinct.split(cfg.chunk))
        parts.push_back(encode(part, g));
    return torch::cat(parts).index_select(0, inverse);
}
Tensor batch_tiles(Tensor images, const Geometry &g) {
    TORCH_CHECK(images.dim() == 4 && images.size(1) == g.h && images.size(2) == g.w &&
                    images.size(3) == g.channels,
                "Expected image batch [N, ", g.h, ", ", g.w, ", ", g.channels, "], got ", images.sizes());
    const int64_t b = images.size(0);
    return images.reshape({b, -1})
        .index_select(1, g.indices.clamp_min(0).flatten())
        .to(torch::kLong)
        .reshape({b, g.count, g.slots})
        .masked_fill(g.valid.logical_not(), Pad);
}
// Regional continuation positions following the raster slots.
static Tensor tail_points(int64_t first, int64_t n, torch::Device dev) {
    auto offset = torch::arange(first, first + n, torch::TensorOptions(torch::kInt64).device(dev));
    return torch::stack({torch::full_like(offset, 2), offset, torch::zeros_like(offset), torch::zeros_like(offset)},
                        1);
}
ReplyOrder::ReplyOrder(bool textFirst) {
    using R = ReplyType;
    const std::vector<R> text{R::TextBegin, R::Content, R::TextEnd};
    if (textFirst) {
        head = text;
        head.push_back(R::ImageBegin);
        tail = {R::ImageEnd};
    } else {
        head = {R::ImageBegin};
        tail = {R::ImageEnd};
        tail.insert(tail.end(), text.begin(), text.end());
    }
}
// Regional positions of the reply tokens before the raster, after the prompt's NEXT query.
static Tensor head_points(int64_t first, int64_t n, torch::Device dev) {
    auto offset = torch::arange(3 + first, 3 + first + n, torch::TensorOptions(torch::kInt64).device(dev));
    return torch::stack({torch::full_like(offset, -1), offset, torch::zeros_like(offset), torch::zeros_like(offset)},
                        1);
}
// The gold tokens of a reply's regional positions [b, head + tail]: each delimiter's wire code,
// and for the text's single CONTENT decision the quotient in answers [b].
Tensor ReplyOrder::tokens(const Tensor &answers) const {
    std::vector<Tensor> ids;
    for (size_t i = 0; i < head.size() + tail.size(); ++i) {
        const auto t = i < head.size() ? head[i] : tail[i - head.size()];
        const int64_t wire = t == ReplyType::ImageBegin ? Image
                             : t == ReplyType::ImageEnd ? EndImage
                             : t == ReplyType::TextBegin ? Text
                                                         : EndText;
        ids.push_back(t == ReplyType::Content ? answers + TextBase
                                              : torch::full({answers.size(0)}, wire, answers.options()));
    }
    return torch::stack(ids, 1);
}
Tensor EditModel::encode_rows(Tensor distinct, const Geometry &g) {
    std::vector<Tensor> parts;
    for (auto &part : distinct.split(cfg.chunk))
        parts.push_back(encode(part, g));
    return torch::cat(parts);
}
ReplyLogits EditModel::reply_logits(Tensor src, Tensor dst, Tensor answers, const Geometry &g, bool cellLogits) {
    if (cfg.prefixTiles)
        return prefix_reply(batch_tiles(src, g), dst, answers, g);
    auto [distinct, inverse] =
        distinct_tiles(torch::cat({batch_tiles(src, g), batch_tiles(dst, g)}, 1).view({-1, g.slots}), cfg.distinct);
    return reply_logits(distinct, inverse, dst, answers, g, cellLogits);
}
ReplyLogits EditModel::reply_logits(Tensor distinct, Tensor inverse, Tensor dst, Tensor answers,
                                    const Geometry &g, bool cellLogits) {
    const ReplyOrder order(cfg.textFirst);
    const int64_t b = dst.size(0), n = g.count, d = cfg.d, H = order.head.size(), T = order.tail.size();
    if (cfg.prefixTiles) {
        auto indices = inverse.reshape({b, 2 * n}).narrow(1, 0, n).reshape({-1});
        return prefix_reply(distinct.index_select(0, indices).view({b, n, g.slots}), dst, answers, g);
    }
    const int64_t base = n + 3 + H; // SRC, source tiles, /SRC, NEXT and the head tokens
    auto target = batch_tiles(dst, g);
    lastDistinct = distinct.size(0);
    auto summaries = encode_rows(distinct, g).index_select(0, inverse).view({b, 2 * n, d});
    auto marks = embedding(replyIds).unsqueeze(0);
    auto mark = [&](int64_t i, int64_t k) { return marks.narrow(1, i, k).expand({b, k, d}); };
    // The regional rows read every gold reply token except the closing control.
    auto tokens = embedding(order.tokens(answers));
    auto rows = torch::cat({mark(0, 1), summaries.narrow(1, 0, n), mark(1, 2), tokens.narrow(1, 0, H),
                            summaries.narrow(1, n, n), mark(2, 1), tokens.narrow(1, H, T - 1)},
                           1);
    auto points = torch::cat({g.prompt_points.narrow(0, 0, n + 3), head_points(0, H, dst.device()), g.target_points,
                              tail_points(0, T, dst.device())})
                      .unsqueeze(0);
    // The NEXT row of tile i continues the prompt and the first i target tiles.
    auto next = row(Next).view({1, 1, d}).expand({b, n, d});
    auto [hidden, latent] = run_branched(rows, points, next, g.target_points.unsqueeze(0), base);
    // NEXT and the head rows predict the head controls; the final NEXT and the tail rows the tail.
    auto regional = torch::cat({hidden.narrow(1, n + 2, H), hidden.narrow(1, base + n, T)}, 1);
    auto numbers = linear(regional.select(1, order.quotient_position()), number_rows().t(), cfg.precision);
    auto types = rms(typeTable).t();
    auto controls = linear(regional, types, cfg.precision);
    auto headTypes = controls.narrow(1, 0, H), tailTypes = controls.narrow(1, H, T);
    if (cfg.imageWeight == 0) // an untrained drawing: no tile decoder rows
        return {Tensor(), numbers, Tensor(), headTypes, tailTypes, Tensor()};
    auto cells = cell_rows(latent.reshape({b * n, d}), target.view({b * n, g.slots}).narrow(1, 0, g.slots - 1), g);
    if (!cellLogits)
        return {Tensor(), numbers, Tensor(), headTypes, tailTypes, cells.reshape({-1, d})};
    auto pixels = linear(cells, image_rows().t(), cfg.precision);
    return {pixels.view({b, n, g.slots, 256}), numbers, linear(cells, types, cfg.precision).view({b, n, g.slots, 5}),
            headTypes, tailTypes, cells};
}
// The last row of stack(x, pos), in calls of at most `rowsPerCall` rows.
Tensor EditModel::stack_last_chunked(Tensor x, Tensor pos, int64_t rowsPerCall) {
    const int64_t per = std::max<int64_t>(1, rowsPerCall / x.size(1));
    if (per >= x.size(0))
        return stack_last(x, pos);
    std::vector<Tensor> parts;
    for (auto &part : x.split(per))
        parts.push_back(stack_last(part, pos));
    return torch::cat(parts);
}
Tensor EditModel::sample_replies(Tensor src, const Geometry &g,
                                 const std::function<Tensor(const Tensor &)> &select, int64_t rowsPerCall) {
    torch::NoGradGuard guard;
    const int64_t b = src.size(0), d = cfg.d;
    auto dev = src.device();
    auto opt = g.indices.options();
    auto marks = embedding(replyIds).unsqueeze(0);
    auto mark = [&](int64_t i, int64_t k) { return marks.narrow(1, i, k).expand({b, k, d}); };
    if (cfg.prefixTiles)
        return sample_prefix_reply(src, g, select);
    auto source = encode_tiles(batch_tiles(src, g).view({-1, g.slots}), g).view({b, g.count, d});
    auto ctx = torch::cat({mark(0, 1), source, mark(1, 2)}, 1);
    auto pos = g.prompt_points.narrow(0, 0, g.count + 3);
    const auto rgb = image_rows().t(), numbers = number_rows().t(), types = rms(typeTable).t();
    const int64_t physical = int64_t(g.h) * g.w * 3;
    const ReplyOrder order(cfg.textFirst);
    auto stream = torch::full({b, physical + int64_t(order.head.size() + order.tail.size())}, Pad, opt);
    auto live = torch::ones({b}, opt.dtype(torch::kBool));
    // 0 = between segments, 1 = image, 2 = text.
    auto segment = torch::zeros({b}, opt);
    int64_t step = 0;
    const int64_t closing = int64_t(order.closing());
    // The type selects the payload table at every position, including the regional
    // positions. Delimiters have no payload. Finished rows stay padded.
    auto emit = [&](const Tensor &hidden) {
        auto kind = select(linear(hidden, types, cfg.precision)).squeeze(1);
        // A bare CONTENT outside a segment is recorded as a format error.
        auto id = torch::full_like(kind, BareContent);
        id.masked_fill_(kind.eq(int64_t(ReplyType::ImageEnd)), EndImage);
        id.masked_fill_(kind.eq(int64_t(ReplyType::TextEnd)), EndText);
        id.masked_fill_(kind.eq(int64_t(ReplyType::ImageBegin)), Image);
        id.masked_fill_(kind.eq(int64_t(ReplyType::TextBegin)), Text);
        id.masked_fill_(live.logical_not(), Pad);
        // Every row draws a payload from each table and keeps the one its segment asks for, so
        // that no step waits for the host.
        auto fill = [&](int64_t active, const Tensor &lookup, int64_t offset) {
            auto use = live & kind.eq(int64_t(ReplyType::Content)) & segment.eq(active);
            auto value = select(linear(hidden, lookup, cfg.precision)).squeeze(1);
            id = torch::where(use, value + offset, id);
        };
        fill(1, rgb, 0);
        fill(2, numbers, TextBase);
        segment.masked_fill_(id.eq(Image), 1);
        segment.masked_fill_(id.eq(Text), 2);
        segment.masked_fill_(id.eq(EndImage) | id.eq(EndText), 0);
        stream.select(1, step++).copy_(id);
        live = live & kind.ne(closing);
        return id.unsqueeze(1);
    };
    // The head of the reply: regional decisions, each reading the token before it.
    for (int64_t k = 0; k < int64_t(order.head.size()); ++k) {
        auto token = emit(stack_last_chunked(ctx, pos.unsqueeze(0), rowsPerCall));
        if (!live.any().item<bool>())
            return stream;
        ctx = torch::cat({ctx, embedding(token)}, 1);
        pos = torch::cat({pos, head_points(k, 1, dev)});
    }
    // Weight 0 does not train the drawing, so its reply ends before the raster.
    if (cfg.imageWeight == 0)
        return stream;
    auto valid = g.valid.cpu();
    auto next = row(Next).view({1, 1, d}).expand({b, 1, d});
    for (int i = 0; i < g.count; ++i) {
        auto pts = torch::cat({pos, g.target_points.narrow(0, i, 1)});
        auto z = stack_last_chunked(torch::cat({ctx, next}, 1), pts.unsqueeze(0), rowsPerCall);
        auto prior = torch::empty({b, 0}, opt);
        for (int j = 0; j < g.slots; ++j) {
            auto token = valid[i][j].item<bool>() ? emit(cell_rows(z, prior, g).select(1, j))
                                                  : torch::full({b, 1}, Pad, opt);
            prior = torch::cat({prior, token}, 1);
        }
        if (!live.any().item<bool>())
            return stream;
        ctx = torch::cat({ctx, encode_tiles(prior, g).unsqueeze(1)}, 1);
        pos = pts;
    }
    ctx = torch::cat({ctx, next}, 1);
    const int64_t T = order.tail.size();
    for (int64_t i = 0; i < T; ++i) {
        pos = torch::cat({pos, tail_points(i, 1, dev)});
        auto token = emit(stack_last_chunked(ctx, pos.unsqueeze(0), rowsPerCall));
        if (i + 1 < T)
            ctx = torch::cat({ctx, embedding(token)}, 1);
    }
    return stream;
}
// The branch attention kernel against the LibTorch reference, in value and gradient.
void check_branch() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    // Bases 196, 199 and 201 are the image-first, text-first and text-first operand regional calls
    // of 96 x 32 replies; width 128 with eight heads keeps the 16-channel head kernels.
    for (auto [b, base, m, d, heads] : {std::tuple{2, 7, 6, 16, 2}, {2, 196, 192, 32, 2}, {1, 199, 192, 32, 2},
                                        {1, 201, 192, 32, 2}, {1, 199, 192, 128, 8}, {1, 5, 4, 32, 4}}) {
        const int inner = 2 * d, n = base + m - 1 + 4;
        TORCH_CHECK(centi_branch_supported(base + m - 1, m, d / heads), "Branch kernel unavailable");
        auto x = torch::randn({b, n, d}, opt).requires_grad_(true);
        auto y = torch::randn({b, m, d}, opt).requires_grad_(true);
        auto p = torch::cat({torch::randn({4 * d * d + 2 * d * inner}, opt) / std::sqrt(d),
                             torch::rand({heads}, opt) + 0.5})
                     .requires_grad_(true);
        auto delta = (0.1 * torch::randn({d / heads / 2}, opt)).requires_grad_(true);
        auto xpos = torch::randint(-3, 9, {1, n, 4}, opt.dtype(torch::kInt64));
        auto ypos = torch::randint(-3, 9, {1, m, 4}, opt.dtype(torch::kInt64));
        auto ref = branch_block(y, x, p, delta, xpos, ypos, base, heads, inner, 0.3, Precision::Fp32, false);
        auto got = branch_block(y, x, p, delta, xpos, ypos, base, heads, inner, 0.3, Precision::Fp32, true);
        TORCH_CHECK((got - ref).norm().item<double>() <= 1e-5 * ref.norm().item<double>(),
                    "Branch attention forward mismatch");
        auto dy = torch::randn_like(ref);
        auto refGrad = torch::autograd::grad({ref}, {x, y, p, delta}, {dy});
        auto gotGrad = torch::autograd::grad({got}, {x, y, p, delta}, {dy});
        for (size_t i = 0; i < refGrad.size(); ++i) {
            auto err = (gotGrad[i] - refGrad[i]).norm().item<double>();
            TORCH_CHECK(err <= 1e-4 * refGrad[i].norm().item<double>() + 1e-6,
                        "Branch attention gradient mismatch in input " + std::to_string(i) + ": " +
                            std::to_string(err / refGrad[i].norm().item<double>()));
        }
    }
}
// The fused short block (block.cu) against the LibTorch block, in value and gradient.
void check_short_block() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    // TF32 cases compare the tensor-core kernels with the FP32 reference, within TF32 rounding
    // (unit roundoff 2^-11). Over 40 seeds the relative gradient errors had medians of 1e-3 to
    // 3e-3 and reached 1.0e-2 for the weights and 2.0e-2 for the angle gradient, a sum of
    // cancelling terms (700 sequences of 50 rows). The bound 5e-2 leaves 2.5 times that margin.
    for (auto [b, n, heads, last, tf32] :
         {std::tuple{3, 49, 2, false, false}, {3, 49, 2, true, false}, {2, 7, 4, false, false}, {5, 1, 2, true, false},
          {600, 49, 4, true, false}, {700, 50, 2, false, false}, {3, 49, 2, false, true}, {2, 7, 4, true, true},
          {5, 1, 2, true, true}, {600, 49, 4, true, true}, {700, 50, 2, false, true}}) {
        const int d = 32, inner = 64;
        TORCH_CHECK(centi_block_supported(n, d, inner, heads), "Fused block unavailable for n=", n);
        auto x = (2 * torch::randn({b, n, d}, opt)).requires_grad_(true);
        auto p = torch::cat({torch::randn({4 * d * d + d * inner}, opt) / std::sqrt(d),
                             torch::randn({inner * d}, opt) / std::sqrt(inner), torch::rand({heads}, opt) + 0.5})
                     .requires_grad_(true);
        auto delta = (0.1 * torch::randn({d / heads / 2}, opt)).requires_grad_(true);
        auto pos = torch::randint(-3, 9, {1, n, 4}, opt.dtype(torch::kInt64));
        auto ref = block(x, p, delta, pos, heads, inner, 0.4, Precision::Fp32, false, last);
        auto got = block(x, p, delta, pos, heads, inner, 0.4, tf32 ? Precision::Tf32 : Precision::Fp32, true, last);
        TORCH_CHECK(got.sizes() == ref.sizes(), "Fused block shape mismatch");
        const double err = (got - ref).norm().item<double>() / ref.norm().item<double>();
        TORCH_CHECK(err <= (tf32 ? 1e-3 : 1e-5), "Fused block forward mismatch ", err, " at n=", n);
        auto dy = torch::randn_like(ref);
        auto refGrad = torch::autograd::grad({ref}, {x, p, delta}, {dy});
        auto gotGrad = torch::autograd::grad({got}, {x, p, delta}, {dy});
        for (size_t i = 0; i < refGrad.size(); ++i) {
            const double e = (gotGrad[i] - refGrad[i]).norm().item<double>(), scale = refGrad[i].norm().item<double>();
            TORCH_CHECK(e <= (tf32 ? 5e-2 : 1e-4) * scale + 1e-6, "Fused block gradient mismatch in input ", i, ": ", e,
                        " of ", scale, " at n=", n);
        }
    }
}
// See cell_losses. Saves the cells and both tables; the backward pass recomputes the logits.
class CellLoss : public torch::autograd::Function<CellLoss> {
  public:
    static Tensor forward(Ctx *ctx, Tensor cells, Tensor image, Tensor types, Tensor bytes, int64_t target,
                          bool tf32) {
        cells = cells.contiguous();
        image = image.contiguous();
        types = types.contiguous();
        bytes = bytes.contiguous();
        const long M = cells.size(0);
        auto loss = torch::empty({M, 2}, cells.options());
        auto tableT = image.t().contiguous();
        centi_cell_loss_forward(cells.data_ptr<float>(), tableT.data_ptr<float>(), types.data_ptr<float>(),
                                bytes.data_ptr<int64_t>(), loss.data_ptr<float>(), M, target, tf32, stream());
        ctx->save_for_backward({cells, image, types, bytes});
        ctx->saved_data["target"] = target;
        ctx->saved_data["tf32"] = tf32;
        return loss;
    }
    static Vars backward(Ctx *ctx, Vars dy) {
        auto s = ctx->get_saved_variables();
        auto &cells = s[0], &image = s[1], &types = s[2], &bytes = s[3];
        const long M = cells.size(0), d = cells.size(1);
        auto grad = dy[0].contiguous();
        auto tableT = image.t().contiguous();
        auto all = torch::cat({image, types, torch::zeros({3, d}, image.options())});
        auto dcells = torch::empty_like(cells);
        const bool tf32 = ctx->saved_data["tf32"].toBool();
        auto partial = torch::empty({centi_cell_loss_partials(M, tf32), (256 + 5) * d}, cells.options());
        centi_cell_loss_backward(cells.data_ptr<float>(), tableT.data_ptr<float>(), all.data_ptr<float>(),
                                 types.data_ptr<float>(), bytes.data_ptr<int64_t>(), grad.data_ptr<float>(),
                                 dcells.data_ptr<float>(), partial.data_ptr<float>(), M,
                                 ctx->saved_data["target"].toInt(), tf32, stream());
        auto total = partial.sum(0);
        return {dcells, total.narrow(0, 0, 256 * d).view({256, d}), total.narrow(0, 256 * d, 5 * d).view({5, d}),
                Tensor(), Tensor(), Tensor()};
    }
};
static Tensor cell_losses_reference(Tensor cells, Tensor image, Tensor types, Tensor bytes, int64_t target) {
    namespace F = torch::nn::functional;
    auto opts = F::CrossEntropyFuncOptions().ignore_index(Pad).reduction(torch::kNone);
    auto kinds = torch::full_like(bytes, target).masked_fill(bytes.eq(Pad), Pad);
    return torch::stack({F::cross_entropy(cells.matmul(image.t()), bytes, opts),
                         F::cross_entropy(cells.matmul(types.t()), kinds, opts)},
                        1);
}
Tensor cell_losses(Tensor cells, Tensor imageRows, Tensor typeRows, Tensor bytes, int64_t target,
                   Precision precision) {
    TORCH_CHECK(imageRows.size(0) == 256 && typeRows.size(0) == 5, "cell_losses takes 256 image and 5 control rows");
    if (cells.is_cuda() && centi_cell_loss_supported(cells.size(1)))
        return CellLoss::apply(cells, imageRows, typeRows, bytes, target, precision == Precision::Tf32);
    return cell_losses_reference(cells, imageRows, typeRows, bytes, target);
}
// The fused cell losses (loss.cu) against LibTorch cross-entropies, in value and gradient. TF32
// cases stay within TF32 rounding: observed relative errors are about 1e-4 forward and 1e-3 in
// the gradients.
void check_cell_losses() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    for (auto [M, tf32] : {std::pair{1L, false}, {77L, false}, {4099L, false}, {77L, true}, {4099L, true}}) {
        auto cells = (3 * torch::randn({M, 32}, opt)).requires_grad_(true);
        auto image = torch::randn({256, 32}, opt).requires_grad_(true);
        auto types = torch::randn({5, 32}, opt).requires_grad_(true);
        auto bytes = torch::randint(0, 257, {M}, opt.dtype(torch::kInt64)); // 256 is Pad
        auto ref = cell_losses_reference(cells, image, types, bytes, 1);
        auto got = cell_losses(cells, image, types, bytes, 1, tf32 ? Precision::Tf32 : Precision::Fp32);
        const double err = (got - ref).norm().item<double>() / ref.norm().clamp_min(1e-12).item<double>();
        TORCH_CHECK(err <= (tf32 ? 1e-3 : 1e-5), "Fused cell loss forward mismatch ", err, " at M=", M);
        auto dy = torch::rand_like(ref);
        auto refGrad = torch::autograd::grad({ref}, {cells, image, types}, {dy});
        auto gotGrad = torch::autograd::grad({got}, {cells, image, types}, {dy});
        for (size_t i = 0; i < refGrad.size(); ++i) {
            const double e = (gotGrad[i] - refGrad[i]).norm().item<double>(), scale = refGrad[i].norm().item<double>();
            // A saturated softmax leaves p - 1 a few ulps from zero, an error of order ulp |cell|.
            const double floor = 1e-6 * cells.norm().item<double>();
            TORCH_CHECK(e <= (tf32 ? 1e-2 : 1e-5) * scale + floor, "Fused cell loss gradient mismatch in input ", i,
                        ": ", e, " of ", scale, " at M=", M);
        }
    }
}
void check_digits() {
    Config c;
    c.prefixTiles = false; // Legacy checkpoint replay.
    c.d = 16;
    c.heads = 2;
    c.inner = 32;
    c.depth = 3;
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
    c.prefixTiles = false; // Legacy planner and DRAW parity.
    c.d = 16;
    c.heads = 2;
    c.inner = 32;
    c.depth = 4;
    c.tile = 2;
    c.precision = Precision::Fp32;
    EditModel model(c, 2);
    Geometry g(3, 1, c.tile, torch::kCUDA);
    auto image = torch::arange(9, g.indices.options()).reshape({1, 3, 3}).to(torch::kUInt8);
    TORCH_CHECK(g.join(g.tiles(image)).equal(image), "Padded tile round trip failed");
    // Width and height are fixed individually, including for images with the same pixel count.
    bool rejected = false;
    try {
        g.tiles(image.transpose(0, 1));
    } catch (const c10::Error &e) {
        rejected = std::string_view(e.what_without_backtrace()).find("Expected image batch") != std::string_view::npos;
    }
    TORCH_CHECK(rejected, "Accepted a transposed frame in a fixed-size stream");
    // Compare every entry point and shared-weight gradients to an explicitly unrolled schedule.
    auto rows = model.embedding(longs({Text, TextBase, EndText, Image}, torch::kCUDA)).unsqueeze(0);
    auto positions = g.local.narrow(0, 0, 4).unsqueeze(0);
    struct ScheduleCase {
        int depth, turns;
        bool frozen;
        std::vector<int> order;
    };
    const ScheduleCase cases[] = {
        {1, 2, false, {0}}, {2, 2, false, {0, 1}}, {3, 2, false, {0, 1, 1, 2}},
        {4, 1, false, {0, 1, 2, 3}}, {4, 2, false, {0, 1, 2, 1, 2, 3}}, {4, 1, true, {0, 1, 2, 3}},
    };
    for (const auto &[depth, turns, frozen, order] : cases) {
        if (frozen)
            model.inferenceGamma = model.stack_gain(); // The preceding training schedule used six visits.
        model.cfg.depth = depth;
        model.cfg.middleLoops = turns;
        model.cfg.validate();
        torch::AutoGradMode grad(true);
        auto reference = rows;
        const double gamma = 1 / std::sqrt(2. * (frozen ? 6 : order.size()));
        for (int layer : order)
            reference = block(reference, model.layers[layer], model.delta, positions, c.heads, c.inner,
                              gamma, c.precision, false, false, true);
        auto actual = model.stack(rows, positions);
        auto last = reference.select(1, 3);
        auto [main, branch] = model.run_branched(rows, positions, rows.narrow(1, 3, 1), positions.narrow(1, 3, 1), 3);
        TORCH_CHECK(torch::allclose(actual, reference, 3e-4, 3e-5) &&
                        torch::allclose(model.stack_last(rows, positions), last, 3e-4, 3e-5) &&
                        torch::allclose(main, reference, 3e-4, 3e-5) &&
                        torch::allclose(branch.select(1, 0), last, 3e-4, 3e-5), "Middle ring forward mismatch");
        const std::vector<Tensor> weights(model.layers.begin(), model.layers.begin() + depth);
        auto expectedGrad = torch::autograd::grad({reference.sum()}, weights);
        auto actualGrad = torch::autograd::grad({actual.sum()}, weights);
        for (size_t l = 0; l < weights.size(); ++l)
            TORCH_CHECK(torch::allclose(actualGrad[l], expectedGrad[l], 5e-4, 1e-4), "Middle ring gradient mismatch");
    }
    model.inferenceGamma.reset();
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
        const double gamma = model.stack_gain();
        auto ref = block(x, w, f, p, c.heads, c.inner, gamma, Precision::Fp32, false);
        auto actual = BlockCheckpoint::apply(x, w, f, p, c.heads, c.inner, gamma, int64_t(0), false, false, false);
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
    // Small Q/K and scores expose either epsilon changing independently.
    {
        constexpr int dh = 8;
        constexpr double a = 1e-5;
        auto qkv = torch::zeros({1, 2, 3, 1, dh}, opt);
        qkv.select(2, 0).fill_(a);
        qkv.select(2, 1).select(1, 0).fill_(a);
        qkv.select(2, 1).select(1, 1).fill_(-a);
        qkv.select(2, 2).select(1, 0).fill_(1);
        auto theta = torch::zeros({2, dh / 2}, opt);
        auto out = FusedAttention::apply(qkv.reshape({1, 2, 3 * dh}), theta, torch::ones({1}, opt), 1, 0, false);
        const double score = dh * a * a / (a * a + 1e-5);
        const double z = std::log(1 + std::exp(1.)) * score / std::sqrt(score * score + 1e-5);
        TORCH_CHECK(std::abs(out[0][1][0].item<double>() - 1 / (1 + std::exp(-2 * z))) < 1e-6,
                    "Both attention RMS denominators must use 1e-5");
        auto pos = torch::tensor({7, 7, 8, 7, 7, 8}, opt.dtype(torch::kLong)).reshape({1, 3, 2});
        auto angles = rotary_angles(torch::zeros({dh / 2}, opt), pos, dh);
        auto expected = torch::tensor({7., 7., .07, .07, 8., 7., .08, .07, 7., 8., .07, .08}, opt).reshape_as(angles);
        TORCH_CHECK(torch::allclose(angles, expected), "Unit steps on y and x must use the same base frequencies");
        auto delta = torch::tensor({0., std::log(2.), std::log(3.), 0.}, opt).requires_grad_(true);
        auto learned = rotary_angles(delta, pos, dh);
        TORCH_CHECK(torch::allclose(learned, expected * torch::tensor({1., 2., 3., 1.}, opt)),
                    "Paired base frequencies must retain independent learned offsets");
        TORCH_CHECK(torch::allclose(torch::autograd::grad({learned.sum()}, {delta})[0], learned.sum({0, 1})),
                    "Each log-frequency gradient must use its own angles");
    }
    for (auto [b, n, d, heads, inner] : {std::tuple{3, 65, 16, 2, 32}, {2, 260, 32, 2, 64}, {2, 260, 16, 2, 32}, {2, 398, 32, 2, 64}, {2, 700, 16, 2, 32},
                                         {2, 90, 48, 3, 96}, {1, 7, 64, 1, 128}, {2, 33, 32, 1, 32}}) {
        const int dh = d / heads;
        TORCH_CHECK(centi_attention_supported(n, dh), "Fused attention unavailable for n=", n, " dh=", dh);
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
    Tensor scratch;
    if (centi_attention_split(n, dh))
        scratch = torch::empty({sequences * heads, n, 5}, opt);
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
                                o.data_ptr<float>(), sequences, n, heads, dh, first, stream(), false);
    });
    const float backward = time([&] {
        centi_attention_backward(qkv.data_ptr<float>(), theta.data_ptr<float>(), gain.data_ptr<float>(),
                                 dout.data_ptr<float>(), dqkv.data_ptr<float>(), dtheta.data_ptr<float>(),
                                 dgain.data_ptr<float>(), scratch.defined() ? scratch.data_ptr<float>() : nullptr,
                                 sequences, n, heads, dh, first, stream(), false);
    });
    std::cout << "sequences=" << sequences << " n=" << n << " heads=" << heads << " dh=" << dh
              << " first=" << first << " forward_ms=" << forward << " backward_ms=" << backward << std::endl;
}
} // namespace centi
