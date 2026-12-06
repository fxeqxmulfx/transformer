#pragma once
#include <torch/torch.h>
#include "records.hpp"

namespace centi {
using torch::Tensor;
constexpr int Pad = 256, Summary = 257, Past = 258, Next = 259, Draw = 260, Start = 261;
constexpr int Src = 262, EndSrc = 263, Txt = 264, EndTxt = 265, Image = 266, EndImage = 267,
              EndAnswer = 268, TextBase = 269;
struct Config {
    int64_t d = 512, heads = 8, depth = 16, inner = 2048, passes = 32, tile = 8;
    bool mixed = true;
    void validate() const;
};
Tensor linear(Tensor x, Tensor w, bool mixed);
struct Geometry {
    int w, h, channels, tile, nx, ny, slots, count;
    Tensor indices, valid, local, source_points, target_points;
    Geometry(int width, int height, int side, torch::Device device, int channels = 3);
    Tensor tiles(Tensor image) const;
    Tensor join(Tensor ids) const;
};
struct EditModel : torch::nn::Module {
    Config cfg;
    Tensor table, delta;
    std::vector<Tensor> layers;
    EditModel(Config c, int64_t chars);
    Tensor embedding(Tensor ids);
    Tensor stack(Tensor x, Tensor pos);
    Tensor encode(Tensor tiles, const Geometry &g);
    std::pair<Tensor, Tensor> prompt(Tensor src, Tensor text, const Geometry &g);
    Tensor pixel_logits(Tensor src, Tensor dst, Tensor text, const Geometry &g);
    Tensor generate(Tensor src, Tensor text, const Geometry &g);
    Tensor digit_logits(Tensor images, const Geometry &g);
    double backward_digits(Tensor images, Tensor labels, const Geometry &g);

  private:
    Tensor digit_readout(Tensor summaries, const Geometry &g);
    Tensor digit_summaries(Tensor tiles, const Geometry &g, int64_t chunk);
    Tensor cell_rows(Tensor latent, Tensor prior, const Geometry &g);
    Tensor row(int64_t id);
};
void check_projection(bool mixed);
void check_edit_model();
void check_digits();
} // namespace centi
