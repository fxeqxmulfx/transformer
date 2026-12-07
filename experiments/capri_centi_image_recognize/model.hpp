#pragma once
#include <torch/torch.h>
#include <functional>
#include <memory>
#include <optional>
#include "records.hpp"

namespace centi {
using torch::Tensor;
using TokenSelector = Tensor (*)(const Tensor &logits);
Tensor most_likely_token(const Tensor &logits);
Tensor sample_token(const Tensor &logits);
using RegionContext = std::pair<Tensor, Tensor>; // Embedded sequence rows and their axial positions.
constexpr int Pad = 256, Summary = 257, Past = 258, Next = 259, Draw = 260, Start = 261;
constexpr int Src = 262, EndSrc = 263, Text = 264, EndText = 265, Image = 266, EndImage = 267, EndAnswer = 268,
              TextBase = 269;
// Operand precision of the projection GEMMs, forward / backward. All accumulate in FP32.
// The values 0 and 1 are the former `mixed` flag, so older checkpoints keep their identity.
enum class Precision : int { Fp32 = 0, Mixed = 1, Tf32 = 2, Bf16 = 3 };
Precision parse_precision(const std::string &name);
const char *precision_name(Precision p);
struct Config {
    int64_t d = 512, heads = 8, depth = 16, inner = 2048, tile = 8;
    int tileOverlap = -1, tileRows = 0, tileCols = 0; // Auto overlap and grid counts by default.
    int overlap() const { return tileOverlap < 0 ? int(prefixTiles && tile > 1) : tileOverlap; }
    int64_t middleLoops = 1; // Number of complete traversals of the interior blocks.
    Precision precision = Precision::Mixed;
    bool prefixTiles = true; // The native reference checks also exercise isolated SUMMARY tiles.
    // Division replies name the quotient before drawing it (ReplyOrder).
    bool textFirst = false;
    // Objective only, not part of a checkpoint's identity: the factor on the gradient of a division
    // reply's drawing (RGB bytes and the controls at raster positions). At 0 the tile decoder is
    // skipped and sampling stops before the raster.
    double imageWeight = 1;
    // Objective of SD19 training, stored beside a checkpoint's identity: the digit's gradient and
    // the image's (fresh bytes and END_IMAGE) are each scaled to unit L2 norm over all parameters
    // and added with equal weight before the AdamW step.
    bool modalityNorm = false;
    // Objective of SD19 training, stored beside a checkpoint's identity: the even examples of a
    // batch read the image and then name the digit (recognition); the odd ones read the digit
    // and then draw the image (generation). The digit's loss comes from the first order alone,
    // the image's from both.
    bool bothOrders = false;
    // Execution only, not part of a checkpoint's identity.
    bool kvCache = true;         // Inference only, scoped to a single typed stream.
    bool fused = true;           // raw CUDA attention, residual and gate kernels
    int64_t chunk = 1LL << 40;   // tiles encoded per call
    bool recompute = true;       // replay each block in backward instead of storing it
    bool distinct = true;        // encode each distinct tile of a digit batch once
    void validate() const;
};
Tensor rms(Tensor x);
Tensor linear(Tensor x, Tensor w, Precision precision);
struct Geometry {
    int w, h, channels, tile, nx, ny, slots, count;
    bool mixedBorder = false; // This layout peels a partial side together with a complete side.
    Tensor indices, valid, targets, local, tileXY, source_points, target_points;
    Tensor wireSlots; // Flattened tile slots in emitted byte order.
    Tensor gridYX; // [count, 2], zero-based window row and column in this image.
    std::vector<Tensor> knownSlots, newSlots; // Stream order within each group, channels fastest.
    Tensor prompt_points; // SRC, source tiles, /SRC, neutral query and first emitted token.
    Geometry(int width, int height, int side, torch::Device device, int channels = 3, int overlap = 0,
             int rows = 0, int cols = 0, bool prefixTiles = false);
    Geometry(int width, int height, const Config &cfg, torch::Device device, int channels = 3)
        : Geometry(width, height, cfg.tile, device, channels, cfg.overlap(), cfg.tileRows, cfg.tileCols, cfg.prefixTiles) {}
    // Capture the rotary positions of every summary once after the image opener has entered G.
    Tensor image_grid(const RegionContext &opened) const { return gridYX + opened.second.size(0); }
    Tensor tiles(Tensor image) const;
    Tensor join(Tensor ids) const;
};
// Token rows [b, count, slots] of images [b, h, w, channels], Pad outside the image.
Tensor batch_tiles(Tensor images, const Geometry &g);
// A digit batch as its distinct tiles (token rows), the distinct row of every tile in
// image-major order, and the labels.
struct DigitBatch {
    Tensor distinct, inverse, labels;
};
struct SourceLoss {
    Tensor bytes, closure; // Per-image sum over fresh bytes, then one END_IMAGE decision.
    Tensor total() const { return bytes + closure; }
};
// Images drawn from an empty stream, with what the model said about them on the way.
struct DrawnImages {
    Tensor canvas;  // Byte ids [b, h * w * channels].
    Tensor bytes;   // Per-image sum of the drawn bytes' negative log probabilities [b].
    Tensor closure; // Negative log probability of END_IMAGE after the last summary [b].
    Tensor digits;  // Digit logits at TEXT [b, 10]; undefined for a drawing of a given digit.
};
enum class ReplyType : int64_t { ImageBegin, Content, ImageEnd, TextBegin, TextEnd };
// The controls at a division reply's regional positions, before the raster (head) and after it
// (tail). The raster positions between them hold CONTENT, one per RGB byte.
//   image first: IMAGE_BEGIN | IMAGE_END TEXT
//   text first:  TEXT IMAGE_BEGIN | IMAGE_END
// TEXT is TEXT_BEGIN CONTENT(q) TEXT_END. The last control closes the reply.
struct ReplyOrder {
    std::vector<ReplyType> head, tail;
    explicit ReplyOrder(bool textFirst);
    int64_t quotient_position() const { return head.front() == ReplyType::TextBegin ? 1 : 3; }
    Tensor tokens(const Tensor &answers) const;
    ReplyType closing() const { return tail.back(); }
};
// Wire code for a CONTENT decision between segments (a malformed reply).
constexpr int BareContent = EndAnswer;
constexpr int64_t Quotients = 97;
enum class Vocabulary { Shared, TypedDivision };
// Without cell logits, pixels and cellTypes stay undefined and cells holds the tile-decoder
// rows [b * count * slots, d] for cell_losses.
struct ReplyLogits {
    // headTypes [b, head, 5] and tailTypes [b, tail, 5] score the regional controls of ReplyOrder,
    // numbers [b, 97] scores the single quotient.
    Tensor pixels, numbers, cellTypes, headTypes, tailTypes, cells, sourceLoss;
};
// Per row of cells [M, d]: the pixel cross-entropy against bytes over the image rows [256, d]
// and the control cross-entropy against `target` over the control rows [5, d], both 0 where
// the byte is Pad; [M, 2]. Fused on the GPU (loss.cu) for width 32, its products in TF32 under
// Precision::Tf32 and in FP32 otherwise.
Tensor cell_losses(Tensor cells, Tensor imageRows, Tensor typeRows, Tensor bytes, int64_t target,
                   Precision precision);
// The rows a call reads at one execution visit: the rotated keys and values of a prefix,
// [b, heads, capacity, dh] with rows 0 .. n - 1 in use, and optional sums of their gradients
// in the same layout.
struct PrefixRows {
    Tensor keys, values, dKeys, dValues;
    int64_t n;
};
// One K/V buffer per execution visit. A tile borrows the parent's storage with
// its own cursor. Only one temporary tile is live, and it writes beyond the parent.
struct KVCache {
    using Buffers = std::vector<std::pair<Tensor, Tensor>>;
    std::shared_ptr<Buffers> visits = std::make_shared<Buffers>();
    int64_t length = 0;
    Tensor last; // Last hidden row for next-token readout, [batch, width].
};
struct EditModel : torch::nn::Module {
    Config cfg;
    std::optional<double> inferenceGamma; // Fixed by the checkpoint, independently of the inference schedule.
    double stack_gain() const;
    Tensor table, delta, numberTable, typeTable;
    Tensor replyIds; // Source and neutral reply markers on the device.
    std::vector<Tensor> layers;
    EditModel(Config c, int64_t chars, Vocabulary vocabulary = Vocabulary::Shared);
    int64_t parameter_count() const;
    int64_t lastDistinct = 0; // distinct tiles in the last digit batch
    Tensor embedding(Tensor ids);
    Tensor cached_rows(KVCache &cache, Tensor rows, Tensor positions);
    Tensor stack(Tensor x, Tensor pos);
    Tensor stack_last(Tensor x, Tensor pos);
    Tensor encode(Tensor tiles, const Geometry &g);
    // An undefined text tensor omits the instruction segment. Request afterImage to continue
    // the same prefix with a caption after the last teacher-forced or generated tile.
    RegionContext prompt(Tensor src, Tensor text, const Geometry &g, Tensor *sourceLoss = nullptr, KVCache *cache = nullptr);
    // Persistent normalized input rows [B,N,d] and rotary positions [N,2]. Every tile forks this prefix.
    RegionContext seed_stream(int64_t opener, int64_t batch, KVCache *cache = nullptr);
    // A defined `given` [b] of digits opens the stream with TEXT, the digit and END_TEXT before IMAGE.
    RegionContext source_context(Tensor tiles, const Geometry &g, SourceLoss *sourceLoss = nullptr, KVCache *cache = nullptr,
                                 Tensor given = {});
    Tensor boundary_logits(const RegionContext &ctx, const KVCache *cache = nullptr);
    Tensor append_tokens(RegionContext &ctx, Tensor ids, bool predict = false, KVCache *cache = nullptr);
    Tensor close_image_loss(const RegionContext &ctx, const KVCache *cache = nullptr);
    Tensor read_tile(RegionContext &ctx, Tensor ids, const Geometry &g, const Tensor &imageGrid, int tile,
                     bool predictors = true, KVCache *cache = nullptr);
    Tensor sample_tile(RegionContext &ctx, Tensor canvas, const Geometry &g, const Tensor &imageGrid, int tile,
                       const std::function<Tensor(const Tensor &)> &emit, Tensor *byteLoss = nullptr, KVCache *cache = nullptr);
    Tensor sample_prefix_reply(Tensor src, const Geometry &g, const std::function<Tensor(const Tensor &)> &select);
    // Draw b images from an empty stream: the supplied IMAGE opener, then every tile byte by byte
    // as teacher forcing reads them, then END_IMAGE and TEXT, as a digit example continues. With
    // given digits [b] the stream opens with TEXT, the digit, END_TEXT and IMAGE instead, and
    // stops at the END_IMAGE decision.
    DrawnImages draw_images(int64_t b, const Geometry &g, TokenSelector select, Tensor given = {});
    // Digit logits of the prefix stream, and with source its byte and closure losses. Without
    // autograd and with the KV cache on, the forward pass of backward_prefix_digits computes each
    // global row once; otherwise every tile's call recomputes the global rows it reads.
    Tensor prefix_digits(const DigitBatch &batch, const Geometry &g, SourceLoss *source = nullptr);
    // The byte and closure losses of the images when the stream first names each label: TEXT, the
    // digit, END_TEXT, then IMAGE and the tiles.
    SourceLoss prefix_given_digits(const DigitBatch &batch, const Geometry &g);
    // The layer of every execution visit, in order.
    std::vector<int> visit_order() const;
    // Rotary angles [n, bands] of positions [n, 2].
    Tensor angles(Tensor pos);
    // One visit of layer l for rows y [b, m, d] at angles theta [m, bands] that continue the
    // prefix `read`. Row i of y reads every prefix row and rows 0 .. i of y with the causal index
    // n + i, as rows n .. of one sequence would. Returns the block output [b, m, d] and the rotated
    // keys and values of y [b, heads, m, dh]. Under autograd, its backward pass adds the prefix
    // gradients into read.dKeys and read.dValues when they are defined.
    std::array<Tensor, 3> prefix_visit(int l, Tensor y, const PrefixRows &read, Tensor theta);
    // prefix_digits and its backward with every global row computed once: a forward pass without
    // autograd keeps each global row's input, final state and rotated keys and values per visit,
    // then a reverse sweep recomputes one row or tile at a time under autograd. Each reader adds
    // its gradients of those keys and values in place, and the row that wrote them takes the sums
    // as the gradients of its outputs. Accumulates parameter gradients and returns the loss of
    // backward_digits. With cfg.modalityNorm it sweeps back twice, once from the digit and once
    // from the image, and leaves the sum of the two unit-norm gradients; streamMeans then adds
    // the two norms after the digit, byte and closure means. With cfg.bothOrders the odd examples
    // read their label first and add only image losses: the byte and closure means are then those
    // of the even examples, and streamMeans ends with the odd ones' byte and closure means.
    Tensor backward_prefix_digits(const DigitBatch &batch, const Geometry &g, Tensor *streamMeans = nullptr);
    ReplyLogits prefix_reply(Tensor sourceTiles, Tensor dst, Tensor answers, const Geometry &g);
    Tensor pixel_logits(Tensor src, Tensor dst, Tensor text, const Geometry &g, RegionContext *afterImage = nullptr,
                        Tensor *auxiliaryLoss = nullptr);
    Tensor generate(Tensor src, Tensor text, const Geometry &g, RegionContext *afterImage = nullptr,
                    TokenSelector select = most_likely_token, Tensor *closingToken = nullptr);
    DigitBatch digit_batch(Tensor images, Tensor labels, const Geometry &g);
    Tensor digit_logits(const DigitBatch &batch, const Geometry &g);
    Tensor digit_logits(Tensor images, const Geometry &g);
    Tensor backward_digits(const DigitBatch &batch, const Geometry &g, Tensor *streamMeans = nullptr);
    double backward_digits(Tensor images, Tensor labels, const Geometry &g);
    ReplyLogits reply_logits(Tensor src, Tensor dst, Tensor answers, const Geometry &g, bool cellLogits = true);
    ReplyLogits reply_logits(Tensor distinct, Tensor inverse, Tensor dst, Tensor answers, const Geometry &g,
                             bool cellLogits = true);
    Tensor encode_rows(Tensor distinct, const Geometry &g);
    // Tagged stream in tile order, between opening and closing regional positions. Pad follows TEXT_END.
    // The prefix stream calls select with only the active vocabulary. In isolated mode select sees
    // the five control scores of every row, then the RGB and the numeric
    // scores of every row; a row keeps the payload its segment asks for and discards the other.
    Tensor sample_replies(Tensor src, const Geometry &g, const std::function<Tensor(const Tensor &)> &select,
                          int64_t rowsPerCall);
    Tensor image_rows();
    Tensor tile_logits(Tensor predictors);
    // Negative log probability per physical byte, zero for padding and fixed borders.
    Tensor byte_losses(Tensor scores, Tensor bytes);
    Tensor type_rows();
    Tensor number_rows();
    Tensor encode_tiles(Tensor tiles, const Geometry &g);

    std::pair<Tensor, Tensor> run_branched(Tensor x, Tensor xpos, Tensor y, Tensor ypos, int64_t base);
    Tensor cell_rows(Tensor latent, Tensor prior, const Geometry &g);

  private:
    Tensor stack_last_chunked(Tensor x, Tensor pos, int64_t rowsPerCall);
    Tensor digit_readout(Tensor summaries, const Geometry &g);
    Tensor digit_summaries(const DigitBatch &batch, const Geometry &g);
    Tensor row(int64_t id);
    Tensor run_stack(Tensor x, Tensor pos, bool lastOnly);
};
void check_projection(Precision precision);
void check_attention();
void check_branch();
void check_prefix_attention();
void check_short_block();
void check_cell_losses();
void check_gather();
void check_sample_token();
void check_edit_model();
void check_prefix_tiles();
void check_digits();
void bench_attention(int sequences, int n, int heads, int dh, int first, int repeat);
} // namespace centi
