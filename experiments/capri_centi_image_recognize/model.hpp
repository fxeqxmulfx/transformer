#pragma once
#include <torch/torch.h>
#include "records.hpp"

namespace centi {
using torch::Tensor;
using TokenSelector = Tensor (*)(const Tensor &logits);
Tensor most_likely_token(const Tensor &logits);
Tensor sample_token(const Tensor &logits);
using RegionContext = std::pair<Tensor, Tensor>; // Embedded sequence rows and their axial positions.
constexpr int Pad = 256, Summary = 257, Past = 258, Next = 259, Draw = 260, Start = 261;
constexpr int Src = 262, EndSrc = 263, Txt = 264, EndTxt = 265, Image = 266, EndImage = 267,
              EndAnswer = 268, TextBase = 269;
// Operand precision of the projection GEMMs, forward / backward. All accumulate in FP32.
// The values 0 and 1 are the former `mixed` flag, so older checkpoints keep their identity.
enum class Precision : int { Fp32 = 0, Mixed = 1, Tf32 = 2, Bf16 = 3 };
Precision parse_precision(const std::string &name);
const char *precision_name(Precision p);
struct Config {
    int64_t d = 512, heads = 8, depth = 16, inner = 2048, passes = 32, tile = 8;
    Precision precision = Precision::Mixed;
    // Architecture: RMSNorm on the SUMMARY row of each encoded tile (Lean `encodeBlock`).
    bool summaryNorm = true;
    // Execution only, not part of a checkpoint's identity.
    bool fused = true;           // raw CUDA attention, residual and gate kernels
    int64_t chunk = 1LL << 40;   // tiles encoded per call
    bool recompute = true;       // replay each block in backward instead of storing it
    bool distinct = true;        // encode each distinct tile of a digit batch once
    void validate() const;
};
Tensor linear(Tensor x, Tensor w, Precision precision);
struct Geometry {
    int w, h, channels, tile, nx, ny, slots, count;
    Tensor indices, valid, local, source_points, target_points;
    Geometry(int width, int height, int side, torch::Device device, int channels = 3);
    Tensor tiles(Tensor image) const;
    Tensor join(Tensor ids) const;
};
// A digit batch as its distinct tiles (token rows), the distinct row of every tile in
// image-major order, and the labels.
struct DigitBatch {
    Tensor distinct, inverse, labels;
};
struct EditModel : torch::nn::Module {
    Config cfg;
    Tensor table, delta;
    std::vector<Tensor> layers;
    EditModel(Config c, int64_t chars);
    int64_t parameter_count() const;
    int64_t lastDistinct = 0; // distinct tiles in the last digit batch
    Tensor embedding(Tensor ids);
    Tensor stack(Tensor x, Tensor pos);
    Tensor stack_last(Tensor x, Tensor pos);
    Tensor encode(Tensor tiles, const Geometry &g);
    // An undefined text tensor omits the instruction segment. Request afterImage to continue
    // the same prefix with a caption after the last teacher-forced or generated tile.
    RegionContext prompt(Tensor src, Tensor text, const Geometry &g);
    Tensor pixel_logits(Tensor src, Tensor dst, Tensor text, const Geometry &g, RegionContext *afterImage = nullptr);
    Tensor generate(Tensor src, Tensor text, const Geometry &g, RegionContext *afterImage = nullptr,
                    TokenSelector select = most_likely_token);
    DigitBatch digit_batch(Tensor images, Tensor labels, const Geometry &g);
    Tensor digit_logits(const DigitBatch &batch, const Geometry &g);
    Tensor digit_logits(Tensor images, const Geometry &g);
    Tensor caption_logits(const RegionContext &afterImage, Tensor prefix, Tensor choices);
    Tensor backward_digits(const DigitBatch &batch, const Geometry &g);
    double backward_digits(Tensor images, Tensor labels, const Geometry &g);

  private:
    Tensor digit_readout(Tensor summaries, const Geometry &g);
    Tensor digit_summaries(const DigitBatch &batch, const Geometry &g);
    Tensor cell_rows(Tensor latent, Tensor prior, const Geometry &g);
    Tensor row(int64_t id);
    Tensor run_stack(Tensor x, Tensor pos, bool lastOnly);
};
void check_projection(Precision precision);
void check_attention();
void check_edit_model();
void check_digits();
void bench_attention(int sequences, int n, int heads, int dh, int first, int repeat);
} // namespace centi
