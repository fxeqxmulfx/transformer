#pragma once
// Capri-Centi as `model_v2.md` of the capri_centi notes describes it: one snake over the 9 × 9 tiles
// of a canvas padded with background, a size token after IMAGE, every target over the whole
// vocabulary, and the loss split into the text tokens and the rest. The block, LeRoPE, the KV cache
// and the CUDA kernels are those of two_pass.hpp. Section numbers in comments refer to model_v2.md.
#include "two_pass.hpp"
#include <cstdint>
#include <vector>

namespace centi_v2 {
using torch::Tensor;
using twopass::Config;
using twopass::rms;

// §0: the tile side and the vocabulary.
inline constexpr int64_t s = 9, P = s * s;
inline constexpr int64_t TEXT = 0, END_TEXT = 11, IMAGE = 12, END_IMAGE = 269, MEDIUM_IMAGE = 270, V = 271;
inline constexpr int64_t D(int64_t c) { return TEXT + 1 + c; }      // text token: digit c
inline constexpr int64_t pixel(int64_t v) { return IMAGE + 1 + v; } // pixel token: byte v

// §1: the canvas of background 255 around an H × W image, ny × nx tiles of s × s whose neighbours
// share a row or column, both counts odd, read in one snake from the top left corner to the bottom
// right one: strip after strip, tile after tile, each tile starting at the last pixel of the one before.
struct Canvas {
    int64_t H, W, ny, nx, Hc, Wc, ay, ax, tiles; // the image sits at rows ay.., columns ax..
    Tensor at;      // [T, P] y·Wc + x of pixel k of tile j, (y, x) on the canvas
    Tensor yx;      // [T, P, 2] its (y, x)
    Tensor fresh;   // [T, P] true at a pixel of the image that no earlier pixel visits: what draw samples
    Canvas(int64_t H, int64_t W, torch::Device dev);
    Tensor tiles_of(const Tensor &images) const;   // bytes [b, T, P] of images [b, H, W] (uint8)
    Tensor image_of(const Tensor &canvases) const; // images [b, H, W] of canvases [b, Hc·Wc]
};

// §1, §6: the rows of one reading. Recognition: IMAGE, MEDIUM_IMAGE, tiles, END_IMAGE, TEXT, D_c,
// END_TEXT; drawing: TEXT, D_c, END_TEXT, IMAGE, MEDIUM_IMAGE, tiles, END_IMAGE.
inline constexpr int64_t Tile = -1, Digit = -2;
struct Layout {
    bool drawing;
    int64_t N, L, text;            // the rows of the size token and of TEXT, and the number of rows
    std::vector<int64_t> tokens;   // per row: a token, Tile or Digit
    std::vector<int64_t> visible;  // [T]: the fork of tile j reads S[0 : N + 1 + j]
    Tensor posMain, posPix;        // [L, 2] and [T, P, 2]: (p_y, p_x), a tile row at the center of its tile
    Tensor lamMain, countMain;     // [1, L]: ln(t + e) and t + 1
    Tensor lamFork, countFork;     // [T, P − 1]
    Tensor rows, targets;          // [M]: the rows of the main stream that predict a token, and the
                                   // token or Digit; row N + j predicts the first pixel of tile j
    int64_t imageTargets;          // targets per example outside the text: main stream and forks
    Layout(const Canvas &c, bool drawing, torch::TensorOptions floats);
};

// §2, §3: Emb, δ and the blocks; W_qkv = concat(W_q, W_k, W_v), κ = gain.
struct Model : torch::nn::Module {
    Config cfg;
    bool referenceAttention = false;
    Tensor emb, delta;
    std::vector<Tensor> wqkv, wo, wup, wdown, gain;
    Model(Config c, torch::TensorOptions floats);
    std::vector<int> visits() const;
    double gamma() const;                   // 1/√(2E)
    Tensor angles(const Tensor &pos) const; // LeRoPE angles [..., dh/2] of positions [..., 2]
};

// §3: the rotated keys and the values of rows 0..n-1 at every visit, [b, H, capacity, dh] each.
struct Prefix;
struct Cache {
    std::vector<Tensor> keys, values;
    int64_t n = 0;
    Cache(const Model &m, int64_t b, int64_t capacity, torch::TensorOptions floats);
    // A copy of the rows so far with room for `extra` more: the start of a fork.
    Cache fork(int64_t extra) const;

  private:
    Cache() = default;
    friend Prefix prefix(Model &m, const Layout &lay, const Tensor &labels);
};
// Rows x [b, m, d] at positions pos [m, 2] after the cached rows, causal among themselves: their
// outputs [b, m, d]. Their keys and values join the cache.
Tensor advance(Model &m, Cache &c, Tensor x, const Tensor &pos);

// §2, §4: step(S[0 : n], θ[0 : n], ()) over the n = N + 1 rows before the first tile, tokens with the
// digit D_c of each example [b] where it stands: their outputs [b, n, d] and their cache KV_pre, which
// every tile reads in pass 1. The cache holds the rows' own k̂ and v, not copies in a buffer as advance
// makes, so gradients reach the rows through it.
struct Prefix {
    Tensor out;
    Cache kv;
};
Prefix prefix(Model &m, const Layout &lay, const Tensor &labels);
// Pass 1 (§4): enc(T, KV_pre) = rms(step(pixels(T), θ_T, KV_pre)[P − 1]) of the tiles of b examples,
// bytes [b, T, P] at positions [T, P, 2], over the cache `pre` [b, …] of the rows before the first
// tile: pixel k of a tile is row n + k of its sequence. Their rows [b, T, d].
Tensor encode(Model &m, const Cache &pre, const Tensor &bytes, const Tensor &pos);
// The rows [b, T, d] of all tiles [b, T, P] read in the order `lay`, labels [b]: about `chunk` tiles,
// at least one per example, a call.
Tensor encode_tiles(Model &m, const Layout &lay, const Tensor &tiles, const Tensor &labels, int64_t chunk);

// Pass 2 (§5) given the tile rows [b, T, d]: OUT of the main stream [b, L, d] and, when `forks`, of
// the forks [b, T, P − 1, d]: the fork of a tile reads its first P − 1 pixels.
struct Outputs {
    Tensor main, forks;
};
Outputs stream(Model &m, const Layout &lay, const Tensor &tiles, const Tensor &labels, const Tensor &tileRows,
               bool forks);
// §6, §7: per example [b], Σ ce over the whole vocabulary of its targets, split by the target: the
// text tokens TEXT < tok < END_TEXT, and the rest.
struct Losses {
    Tensor text, image;
};
Losses losses(Model &m, const Layout &lay, const Outputs &out, const Tensor &tiles, const Tensor &labels);
// §9: ln p [b, V] of the token after the TEXT row that follows each image [b, H, W] (uint8).
Tensor recognize(Model &m, const Canvas &c, const Layout &rec, const Tensor &images, int64_t chunk);

// §12: images of digits [b] drawn in the drawing order, on canvases [b, Hc·Wc] (int64), and Σ ln p
// of their sampled pixels [b].
struct Drawn {
    Tensor canvas, logp;
};
Drawn draw(Model &m, const Canvas &c, const Layout &drawing, const Tensor &digits);

// §7: the gradient g of one batch, left in .grad(): with modalityNorm the unit-norm gradients of
// L_text and L_img added, otherwise the gradient of L_text + L_img. Even examples recognize, odd ones
// draw. Each micro-batch of `micro` examples runs both passes with autograd, so the gradient of a tile
// row reaches pass 1 and, through KV_pre, the rows before the first tile. Returns the sums [6] (FP64):
// recognition L_text, L_img; drawing L_text, L_img (over the batch); ‖∇L_text‖, ‖∇L_img‖.
Tensor accumulate_update(Model &m, const Canvas &c, const Layout &recognition, const Layout &drawing,
                         const Tensor &images, const Tensor &labels, int64_t micro, bool modalityNorm);

void check_canvas();
void check_update();
void check_draw();
void check_fused_update();
} // namespace centi_v2
