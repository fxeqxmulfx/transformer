#pragma once
// Capri-Centi as the pseudocode `model_en.md` of the capri_centi notes describes it (revision 21a0a49):
// 9 x 9 tiles with overlap 1, a first pass that reads every tile alone, and a second pass in which
// the main stream reads the tile rows and each tile's fork predicts its pixels after the rows
// before it. Section numbers in comments refer to that document.
#include <torch/torch.h>
#include <array>
#include <cstdint>
#include <vector>

namespace twopass {
using torch::Tensor;

inline constexpr double rmsEps = 1e-5;
inline constexpr int64_t TileSide = 9, Overlap = 1;
// §0: bytes 0..255, digits 256..265, then the four controls.
inline constexpr int64_t Bytes = 256, Digit0 = 256, TextId = 266, EndTextId = 267, ImageId = 268,
                         EndImageId = 269, Vocab = 270, Controls = 4;

// CUDA kernels serve FP32 tensors on the GPU with heads of 8 or 16 channels (two_pass_*.cu); every
// other case, and every case while this is false, takes the LibTorch path.
extern bool fusedKernels;

// x r with r = (mean x² + ε)^(-1/2) over the last dimension.
Tensor rms(const Tensor &x);
// §2 projection's tail: p [B, R, 3, H, dh] holds q, k, v of R rows; q and k are RMS-normalized
// together per head, and band j of row r turns by theta [R, dh/2] (pairs j and j + dh/2). Returns
// q, k, v heads first, [B, H, R, dh].
std::array<Tensor, 3> rotate_heads(const Tensor &p, const Tensor &theta);

// §2 attention with RMS-normalized scores and the SSMax factor g_h ln(t + e).
// q, k, v [B, H, T, P, dh] hold T groups of P rows. Row p of group j reads rows 0..p of its own group
// and the first visible[j] rows of the prefix kp, vp [B, H, Lp, dh] (Lp may be 0). lambda and count
// [T, P] hold ln(t + e) and t + 1 for the causal index t of each row; visible is nondecreasing.
// With an empty `count` the scores are divided by √dh and not by their RMS.
// The backward pass recomputes the scores group by group and stores none of them.
Tensor rms_attention(Tensor q, Tensor k, Tensor v, Tensor kp, Tensor vp, Tensor gain, Tensor lambda,
                     Tensor count, std::vector<int64_t> visible);
// The same from the definition, differentiated by autograd.
Tensor rms_attention_reference(Tensor q, Tensor k, Tensor v, Tensor kp, Tensor vp, Tensor gain, Tensor lambda,
                               Tensor count, const std::vector<int64_t> &visible);

// §7: the image padded to n(side)·8 + 1 by repeating its last row and column, cut into tiles
// that overlap by one pixel, in snake order over the tiles and over the pixels of each tile.
struct Geometry {
    int64_t side, padded, grid, tiles, pixels, rows; // rows = L = tiles + 5
    Tensor pix;      // [T, P] index y * padded + x of pixel k of tile j
    Tensor imageYX;  // [T, P, 2] its (y, x) in the padded image
    Tensor local;    // [P, 2] its (dy, dx) in the tile
    Tensor lamEnc, countEnc; // [1, P]: ln(k + e) and k + 1 in pass 1
    Geometry(int64_t side, torch::TensorOptions floats);
    // Byte tiles [b, T, P] (uint8) of images [b, side, side] (uint8).
    Tensor tiles_of(const Tensor &images) const;
};

// §5, §12.1: the rows of one order. Recognition: IMAGE, tiles, END_IMAGE, TEXT, D_c, END_TEXT (N = 0).
// Drawing: TEXT, D_c, END_TEXT, IMAGE, tiles, END_IMAGE (N = 3).
struct Layout {
    bool labelFirst;
    int64_t N;                     // the IMAGE row
    std::vector<int64_t> tokens;   // per row: a token id, -1 for a tile row, -2 for the digit
    std::vector<int64_t> visible;  // [T]: rows of S that the fork of tile j reads, row[j] = N + 1 + j
    Tensor posMain;                // [L, 2] (p_y, p_x)
    Tensor posPix;                 // [T, P, 2]
    Tensor lamMain, countMain;     // [1, L]
    Tensor lamFork, countFork;     // [T, P]
    Tensor pixelRows;              // [T]: the row whose target is the first pixel of tile j
    int64_t digitRow, endImageRow;
    Tensor controlRows, controlClass; // rows whose target is a control, and its class in [0, 4)
    Layout(const Geometry &g, bool labelFirst, torch::TensorOptions floats);
};

struct Config {
    int64_t d = 64, heads = 4, depth = 4, inner = 128, loops = 1;
};

// §11: Emb, δ and the blocks. W_qkv = concat(W_q, W_k, W_v).
struct Model : torch::nn::Module {
    Config cfg;
    bool referenceAttention = false;
    Tensor emb, delta;
    std::vector<Tensor> wqkv, wo, wup, wdown, gain;
    Model(Config c, torch::TensorOptions floats);
    std::vector<int> visits() const; // §3
    double gamma() const;            // §2: 1/√(2E)
    Tensor angles(const Tensor &pos) const; // LeRoPE angles [..., dh/2] of positions [..., 2]
};

// Per-example losses of one order (§4), each [b].
struct StreamLoss {
    Tensor digit, digitLogits;       // CE of the digit target and its logits [b, 10]
    Tensor mainPixels, forkPixels;   // first pixels from the main stream; the rest from the forks
    Tensor mainPixelCE, forkPixelCE; // the same per prediction: [b, T] and [b, T, P - 1] (forks only)
    Tensor endImage, controls;       // END_IMAGE; the other controls
    Tensor image() const { return mainPixels + forkPixels + endImage + controls; }
};

// Pass 1 (§5 enc): the rows [n, d] of byte tiles [n, P] (int64), each read alone.
Tensor encode(Model &m, const Geometry &g, const Tensor &tiles);
// Pass 2 given the tile rows [b, T, d]: the main stream, and the forks when `forks`.
StreamLoss stream(Model &m, const Geometry &g, const Layout &lay, const Tensor &tiles, const Tensor &labels,
                  const Tensor &tileRows, bool forks);

// §6: the rotated keys and the values of rows 0..n-1 at every visit, [b, H, capacity, dh] each.
struct Cache {
    std::vector<Tensor> keys, values;
    int64_t n = 0;
    Cache(const Model &m, int64_t b, int64_t capacity, torch::TensorOptions floats);
    // A copy of the rows so far with room for `extra` more: the start of a fork.
    Cache fork(int64_t extra) const;

  private:
    Cache() = default;
};
// Rows x [b, m, d] at positions pos [m, 2] after the cached rows, causal among themselves: their
// outputs [b, m, d]. Their keys and values join the cache.
Tensor advance(Model &m, Cache &c, Tensor x, const Tensor &pos);

// §8: b images drawn at temperature 1 in the order of `lay`. Without given digits (recognition
// order) the stream continues with END_IMAGE and TEXT and names a digit.
struct Drawn {
    Tensor canvas;  // [b, padded²] bytes of the padded image
    Tensor cost;    // [b] -log p of every sampled pixel
    Tensor closure; // [b] -log p(END_IMAGE) after the last tile
    Tensor digits;  // [b, 10] logits at TEXT, recognition order only
};
Drawn draw(Model &m, const Geometry &g, const Layout &lay, const Tensor &given, int64_t b);
// Which predictions of the teacher-forced stream the sampler made: the main row before tile j
// [T] and fork row k of tile j [T, P - 1], true where pixel k + 1 had not been drawn before.
std::pair<Tensor, Tensor> fresh_predictions(const Geometry &g);

struct UpdateStats {
    Tensor sums; // see accumulate_update
    int64_t distinct = 0;
};
// §9: the gradient of one batch, left in .grad(): with modalityNorm the unit-norm digit and image
// gradients added, otherwise the gradient of L_dig + L_img. Even examples recognize, odd ones draw.
// Pass 1 runs once per distinct tile of the batch; micro-batches of `micro` examples run pass 2.
// sums: recognition digit CE, main pixels, fork pixels, END_IMAGE, controls; drawing digit CE,
// main pixels, fork pixels, END_IMAGE, controls; digit norm, image norm (FP64).
UpdateStats accumulate_update(Model &m, const Geometry &g, const Layout &recognition, const Layout &drawing,
                              const Tensor &images, const Tensor &labels, int64_t micro, bool modalityNorm,
                              int64_t encodeChunk);

void check_attention();
void check_rows();
void check_fused_update();
void check_update();
void check_draw();
} // namespace twopass
