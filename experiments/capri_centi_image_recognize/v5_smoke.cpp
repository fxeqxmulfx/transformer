// centi-v5-smoke: every kernel of centi-v5 once on small images, without LibTorch, for compute-sanitizer:
// a gradient, an AdamW step, the losses of both orders, recognition and a drawing. It checks that the numbers are
// finite; centi-v5-check compares them with FP64.
#include "records.hpp"
#include "v5.hpp"
#include <cmath>
#include <iostream>
#include <random>

using centi::require;

namespace {
void finite(const std::vector<float> &values, const char *what) {
    for (float value : values)
        require(std::isfinite(value), std::string("Not finite: ") + what);
}
void run(const centi_v5::Config &config, const std::string &precision, int forkTiles) {
    constexpr int Height = 17, Width = 12, Images = 3;
    std::mt19937 random(7);
    std::vector<uint8_t> images(Images * Height * Width);
    for (auto &value : images)
        value = uint8_t(random() % 4 * 85);
    const std::vector<int> labels{3, 0, 9};
    centi_v5::Net *net = centi_v5::create(config, Height, Width, 2, 3, 1, forkTiles);
    centi_v5::tf32(net, precision != "fp32"), centi_v5::bf16(net, precision == "bf16");
    centi_v5::gradient(net, images.data(), labels.data(), Images, config.version != 5);
    finite(centi_v5::gradient_values(net), "gradient");
    centi_v5::adamw(net, 0.001);
    finite(centi_v5::parameters(net), "parameters");
    for (bool drawing : {false, true})
        require(std::isfinite(centi_v5::losses(net, images.data(), labels.data(), Images, drawing).second), "Not finite: loss");
    finite(centi_v5::recognize(net, images.data(), Images), "recognition");
    const auto drawn = centi_v5::draw(net, {1, 8}, 5);
    require(std::isfinite(drawn.logp[0]) && std::isfinite(drawn.logp[1]), "Not finite: drawing");
    centi_v5::destroy(net);
    std::cout << "version=" << config.version << " width=" << config.d << " heads=" << config.heads << ' ' << precision
              << " fork_tiles=" << forkTiles << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
    // fused: width 64, the kernels of tensor cores; wide: cuBLAS and the kernels of v5.cu; exact: all in FP32.
    const std::string only = argc > 1 ? argv[1] : "";
    require(only.empty() || only == "fused" || only == "wide" || only == "exact", "Unknown part " + only);
    if (only.empty() || only == "fused")
        for (int version : {3, 5})
            run({64, 4, 1, 128, 1, version}, "tf32", 0);
    if (only.empty() || only == "wide")
        run({144, 9, 1, 160, 1, 5}, "bf16", 2);
    if (only.empty() || only == "exact")
        for (int heads : {4, 8})
            run({64, heads, 1, 96, 1, 5}, "fp32", 2);
    return 0;
} catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
