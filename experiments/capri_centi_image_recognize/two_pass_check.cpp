#include "two_pass.hpp"
#include "records.hpp"
#include <iostream>

namespace twopass {
// A whole batch gradient in FP32 through every kernel against the same in FP64 through LibTorch: the
// kernels' layouts as the model uses them, in encode, the main stream and the forks, both orders.
void check_fused_update() {
    auto o64 = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA), o32 = o64.dtype(torch::kFloat32);
    for (Config c : {Config{64, 4, 4, 128, 1}, Config{32, 4, 3, 48, 2}}) {
        torch::manual_seed(13);
        Model m64(c, o64), m32(c, o32);
        m64.delta.data().normal_(0, 0.3);
        for (auto &gn : m64.gain)
            gn.data().uniform_(0.5, 1.5);
        auto p64 = m64.parameters(), p32 = m32.parameters();
        for (size_t i = 0; i < p64.size(); ++i)
            p32[i].data().copy_(p64[i].data());
        Geometry g64(20, o64), g32(20, o32);
        Layout rec64(g64, false, o64), draw64(g64, true, o64), rec32(g32, false, o32), draw32(g32, true, o32);
        const int64_t B = 6;
        auto images = torch::randint(0, 4, {B, 20, 20}, o64.dtype(torch::kUInt8)) * 85;
        images.narrow(1, 0, 17).fill_(255);
        auto labels = torch::randint(0, 10, {B}, o64.dtype(torch::kInt64));
        auto s64 = accumulate_update(m64, g64, rec64, draw64, images, labels, 2, true, 5);
        auto s32 = accumulate_update(m32, g32, rec32, draw32, images, labels, 2, true, 5);
        double worst = 0, scale = 0;
        for (size_t i = 0; i < p64.size(); ++i) {
            worst = std::max(worst, (p32[i].grad().to(torch::kFloat64) - p64[i].grad()).abs().max().item<double>());
            scale = std::max(scale, p64[i].grad().abs().max().item<double>());
        }
        const double losses = ((s32.sums - s64.sums).abs() / s64.sums.abs().clamp_min(1e-30)).max().item<double>();
        std::cout << "update cuda fp32 against libtorch fp64 d=" << c.d << " heads=" << c.heads
                  << " max_gradient_difference=" << worst << " max_gradient=" << scale
                  << " max_relative_loss_difference=" << losses << '\n';
        centi::require(worst < 1e-4 * scale && losses < 1e-5, "Fused batch gradient differs from FP64");
    }
}
} // namespace twopass
