#pragma once
// Capri-Centi as `model_v3.md` of the capri_centi notes describes it, the two-pass model. Pass 1 reads
// every 9 × 9 tile of a canvas padded with background alone. Pass 2 runs the main stream over the tile
// rows and, for each tile, a fork that reads its pixels after the rows of the stream before the tile.
// Every row predicts the first token of the next row, and the last row EOS; the row of the last pixel of
// a fork predicts what the row of its tile does. The block, LeRoPE, the KV cache and the CUDA kernels are
// those of two_pass.hpp. Section numbers in comments refer to model_v3.md.
#include "two_pass.hpp"
#include <cstdint>
#include <vector>

namespace centi_v3 {
using torch::Tensor;
using twopass::Config;
using twopass::rms;

// §0: the tile side and the vocabulary.
inline constexpr int64_t s = 9, P = s * s;
inline constexpr int64_t TEXT = 0, END_TEXT = 11, IMAGE = 12, END_IMAGE = 269, MEDIUM_IMAGE = 270, EOS = 271,
                         V = 272;
inline constexpr int64_t D(int64_t c) { return TEXT + 1 + c; }      // text token: digit c
inline constexpr int64_t pixel(int64_t v) { return IMAGE + 1 + v; } // pixel token: byte v

// §1: the canvas of background 255 around an H × W image, ny × nx tiles of s × s whose neighbours
// share a row or column, both counts odd, read in one snake from the top left corner to the bottom
// right one: strip after strip, tile after tile, each tile starting at the last pixel of the one before.
// The walk inside a tile is one of four, set by the parities of its strip g_y and its column g_x.
struct Canvas {
    int64_t H, W, ny, nx, Hc, Wc, ay, ax, tiles; // the image sits at rows ay.., columns ax..
    Tensor at;      // [T, P] y·Wc + x of pixel k of tile j, (y, x) on the canvas
    Tensor yx;      // [T, P, 2] its (y, x)
    Tensor fresh;   // [T, P] true at a pixel of the image that no earlier pixel visits: what draw samples
    Tensor walk;    // [T] the walk of tile j, 2·(g_y mod 2) + g_x mod 2
    Tensor local;   // [4, P, 2] (y, x) of pixel k from the top left corner of its tile, for each walk
    std::vector<int64_t> walks; // walk on the host
    Canvas(int64_t H, int64_t W, torch::Device dev);
    Tensor tiles_of(const Tensor &images) const;   // bytes [b, T, P] of images [b, H, W] (uint8)
    Tensor image_of(const Tensor &canvases) const; // images [b, H, W] of canvases [b, Hc·Wc]
};

// §1: the rows of one reading. Recognition: IMAGE, MEDIUM_IMAGE, tiles, END_IMAGE, TEXT, D_c,
// END_TEXT; drawing: TEXT, D_c, END_TEXT, IMAGE, MEDIUM_IMAGE, tiles, END_IMAGE.
inline constexpr int64_t Tile = -1, Digit = -2;
struct Layout {
    bool drawing;
    int64_t N, L, text;            // the rows of the size token and of TEXT, and the number of rows
    std::vector<int64_t> tokens;   // per row: a token, Tile or Digit
    std::vector<int64_t> visible;  // [T]: the fork of tile j reads S[0 : N + 1 + j]
    Tensor posMain, posPix;        // [L, 2] and [T, P, 2]: (p_y, p_x), a tile row at the center of its tile
    Tensor lamMain, countMain;     // [1, L]: ln(t + e) and t + 1
    Tensor lamFork, countFork;     // [T, P]
    Tensor rows, targets;          // [M]: the rows of the main stream that predict a token, and the
                                   // token or Digit; row N + j predicts the first pixel of tile j
    int64_t imageTargets;          // targets per example outside the text: main stream and forks
    Layout(const Canvas &c, bool drawing, torch::TensorOptions floats);
};

// §2, §3: Emb, δ and the blocks; W_qkv = concat(W_q, W_k, W_v), κ = gain.
struct Model : torch::nn::Module {
    Config cfg;
    bool referenceAttention = false;
    // 3, or the block of model_v4.md (4) or model_v5.md (5), for the check of centi-v3-cuda: q and k each over its
    // own RMS, scores over √dh, and with 5 bounded-silu.
    int version = 3;
    Tensor emb, delta;
    std::vector<Tensor> wqkv, wo, wup, wdown, gain;
    Model(Config c, torch::TensorOptions floats);
    std::vector<int> visits() const;
    double gamma() const;                   // 1/√(2E)
    Tensor angles(const Tensor &pos) const; // LeRoPE angles [..., dh/2] of positions [..., 2]
};

// §3: the rotated keys and the values of rows 0..n-1 at every visit, [b, H, capacity, dh] each.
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

// Pass 1 (§4): enc(T) = rms(step(pixels(T))[P − 1]) of n tiles of one walk, bytes [n, P]: each tile read
// alone, pixel k at row k of its sequence. RoPE is relative, so the positions from the corner of the tile
// give the scores of those on the canvas. Their rows [n, d].
Tensor encode(Model &m, const Canvas &c, const Tensor &bytes, int64_t walk);
// The distinct tiles of tiles [b, T, P]: a tile's row depends on its bytes and its walk alone, so pass 1
// runs once for each distinct pair. bytes [n, P], walk w at rows starts[w] .. starts[w + 1] − 1, and
// inverse [b·T]: the distinct tile of each tile.
struct Distinct {
    Tensor bytes, inverse;
    std::vector<int64_t> starts;
};
Distinct distinct(const Canvas &c, const Tensor &tiles);
// The rows [n, d] of the distinct tiles, about `chunk` tiles a call.
Tensor encode_distinct(Model &m, const Canvas &c, const Distinct &u, int64_t chunk);
// The rows [b, T, d] of all tiles [b, T, P].
Tensor tile_rows(Model &m, const Canvas &c, const Tensor &tiles, int64_t chunk);

// Pass 2 (§5) given the tile rows [b, T, d]: OUT of the main stream [b, L, d] and, when `forks`, of
// the forks [b, T, P, d]: row k < P − 1 predicts pixel k + 1 of its tile, the row of the last pixel what
// the row of the tile predicts.
struct Outputs {
    Tensor main, forks;
};
Outputs stream(Model &m, const Layout &lay, const Tensor &tiles, const Tensor &labels, const Tensor &tileRows,
               bool forks);
// §7: per example [b], Σ ce over the whole vocabulary of its targets, split by the target: the
// text tokens TEXT < tok < END_TEXT, and the rest.
struct Losses {
    Tensor text, image;
};
Losses losses(Model &m, const Layout &lay, const Outputs &out, const Tensor &tiles, const Tensor &labels);
// §10: ln p [b, V] of the token after the TEXT row that follows each image [b, H, W] (uint8).
Tensor recognize(Model &m, const Canvas &c, const Layout &rec, const Tensor &images, int64_t chunk);

// §13: images of digits [b] drawn in the drawing order, on canvases [b, Hc·Wc] (int64), and Σ ln p
// of their sampled pixels [b].
struct Drawn {
    Tensor canvas, logp;
};
Drawn draw(Model &m, const Canvas &c, const Layout &drawing, const Tensor &digits);

// §8: the gradient g of one batch, left in .grad(): with modalityNorm the unit-norm gradients of
// L_text and L_img added, otherwise the gradient of L_text + L_img. Even examples recognize, odd ones
// draw. Pass 1 runs once per distinct tile of the batch without autograd; micro-batches of `micro`
// examples run pass 2 with autograd, and the gradients of the tile rows then return through pass 1,
// recomputed with autograd `chunk` tiles at a time. Returns the sums [6] (FP64): recognition L_text,
// L_img; drawing L_text, L_img (over the batch); ‖∇L_text‖, ‖∇L_img‖; and the number of distinct tiles.
struct Update {
    Tensor sums;
    int64_t distinct = 0;
};
Update accumulate_update(Model &m, const Canvas &c, const Layout &recognition, const Layout &drawing,
                         const Tensor &images, const Tensor &labels, int64_t micro, bool modalityNorm, int64_t chunk);

void check_canvas();
void check_update();
void check_draw();
void check_fused_update();
} // namespace centi_v3
