#pragma once
// centi-v5: Capri-Centi v5, the two-pass model of `model_v5.md` of the capri_centi notes, trained in plain CUDA:
// cuBLAS for the matrix products, the kernels of two_pass_attention.cu for the attention, the RMS kernels of
// two_pass_rows.cu and kernels of its own for the rest, every backward pass written out. No LibTorch. Section
// numbers in comments refer to model_v5.md, and hold in model_v3.md too. Config::version 3 or 4 takes the model of
// model_v3.md or model_v4.md, which differ in the block alone. Version 4 has SiLU in place of bounded-silu,
// 6 tanh(u / 6) σ(u); version 3 also normalizes q and k of a head together, divides the scores by their RMS in place
// of √dh, and may loop over the middle blocks.
#include <cstdint>
#include <string>
#include <vector>

namespace centi_v5 {
// §0: the tile side and the vocabulary.
inline constexpr int s = 9, P = s * s;
inline constexpr int TEXT = 0, END_TEXT = 11, IMAGE = 12, END_IMAGE = 269, MEDIUM_IMAGE = 270, EOS = 271, V = 272;
inline constexpr int D(int c) { return TEXT + 1 + c; }      // text token: digit c
inline constexpr int pixel(int v) { return IMAGE + 1 + v; } // pixel token: byte v
inline constexpr int Tile = -1, Digit = -2;

struct Config {
    int d = 1024, heads = 64, depth = 4, inner = 2048, loops = 1, version = 5;
};

// §1: the canvas of background 255 around an H × W image, ny × nx tiles of s × s in one snake. A
// tile's walk is one of four, 2·(g_y mod 2) + g_x mod 2.
struct Canvas {
    int H, W, ny, nx, Hc, Wc, ay, ax, tiles;
    std::vector<int> at;            // [T·P] y·Wc + x of pixel k of tile j
    std::vector<int> yx;            // [T·P·2] its (y, x)
    std::vector<uint8_t> fresh;     // [T·P] a pixel of the image that no earlier pixel visits
    std::vector<int> walk;          // [T]
    std::vector<int> local;         // [4·P·2] (y, x) of pixel k from the corner of its tile, per walk
    Canvas(int H, int W);
    // The bytes [T·P] of the tiles of an image [H·W].
    void tiles_of(const uint8_t *image, uint8_t *tiles) const;
};

// §1: the rows of one order. Recognition: IMAGE, MEDIUM_IMAGE, tiles, END_IMAGE, TEXT, D_c, END_TEXT;
// drawing: TEXT, D_c, END_TEXT, IMAGE, MEDIUM_IMAGE, tiles, END_IMAGE. Row t predicts the first token of
// row t + 1, the last row EOS; the first token of a tile is the pixel it starts with.
struct Order {
    bool drawing;
    int N, L, text;            // the rows of the size token and of TEXT, and the number of rows
    std::vector<int> tokens;   // per row: a token, Tile or Digit
    std::vector<int> target;   // per row: a token, Digit or Tile (the pixel the next tile starts with)
    std::vector<int> pos;      // [L·2] (p_y, p_x); a tile row at the center of its tile
    std::vector<int> posPix;   // [T·P·2]
    int imageTargets;          // targets per example outside the text
    Order(const Canvas &c, bool drawing);
};

struct Net;
// A model of width d etc. for images of the canvas c: Emb, W ~ N(0, 1/d), W_down ~ N(0, 1/I), δ = 0,
// κ = 1, drawn from a Mersenne Twister with `seed`. Pass 2 runs at most `micro` examples at a time, and
// pass 1 at most `chunk` distinct tiles. The forks of a micro-batch run forkTiles tiles of each example at a time
// (0: all at once), which bounds the memory of a wide model: the gradient is the same up to the order of its sums.
Net *create(const Config &cfg, int H, int W, int micro, int chunk, uint32_t seed, int forkTiles = 0);
void destroy(Net *net);
const Canvas &canvas(const Net *net);
const Order &order(const Net *net, bool drawing);

// The parameters in the order of centi-v3: Emb, δ, then per block W_qkv, W_O, W_up, W_down, κ.
std::vector<float> parameters(const Net *net);
void set_parameters(Net *net, const std::vector<float> &values);
// The named sizes of the parameters, in that order.
std::vector<std::pair<std::string, int64_t>> parameter_sizes(const Net *net);

// §8: the gradient g of a batch of B images [B·H·W] and their digits [B]: even examples recognize, odd
// ones draw. With modalityNorm, g adds the unit-norm gradients of L_text and L_img, otherwise it is the
// gradient of L_text + L_img. sums: recognition L_text, L_img; drawing L_text, L_img (summed over the
// examples); ‖∇L_text‖, ‖∇L_img‖ (0 without modalityNorm).
struct Update {
    double sums[6] = {};
    int distinct = 0;
};
Update gradient(Net *net, const uint8_t *images, const int *labels, int B, bool modalityNorm);
std::vector<float> gradient_values(const Net *net);
// §9: one AdamW step by g at rate lr: β1 = 0.9, β2 = 0.98, ε = 10⁻⁸, decay 0.1 but on δ and κ.
void adamw(Net *net, double lr);
int64_t adam_steps(const Net *net);
// Matrix products, the attention of the forks and of pass 1, and the fused projection (v5_qkv.cu), output
// product (v5_out.cu) and feed-forward halves (v5_ffn.cu) in TF32 (the default), or all in full FP32.
void tf32(Net *net, bool on);
// Rounds the operands of the matrix products left to cuBLAS to BF16, their sums still in FP32, as model_v5.md
// asks: about twice the speed of TF32 on tensor cores. Off by default. The fused kernels (width 64) stay in TF32.
void bf16(Net *net, bool on);

// §10: ln p [B·V] of the token after the TEXT row that follows each of B images.
std::vector<float> recognize(Net *net, const uint8_t *images, int B);
// Σ over the examples of L_text and L_img of B images read in one order, labels [B].
std::pair<double, double> losses(Net *net, const uint8_t *images, const int *labels, int B, bool drawing);

// §13: images of the digits asked for [B], drawn in the drawing order pixel by pixel over the keys and values of
// the rows before, and Σ ln p of the sampled pixels of each. The padding is given. B is at most drawable(net).
struct Drawn {
    std::vector<uint8_t> images; // [B·H·W]
    std::vector<double> logp;    // [B]
};
int drawable(const Net *net);
Drawn draw(Net *net, const std::vector<int> &digits, uint64_t seed);

// The parameters, AdamW's moments and step count, and the configuration. The file names the version of its model.
void save(const Net *net, const std::string &path, const std::vector<int64_t> &options);
void load(Net *net, const std::string &path, const std::vector<int64_t> &options, bool withAdam);
} // namespace centi_v5
