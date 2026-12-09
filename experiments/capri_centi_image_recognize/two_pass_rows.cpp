#include "two_pass.hpp"
#include "records.hpp"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <iostream>

// two_pass_rows.cu
bool two_pass_rows_supported(int dh);
void two_pass_project_forward(const float *p, const float *theta, float *q, float *k, float *v, int B, int H, int R,
                              int dh, cudaStream_t stream);
void two_pass_project_backward(const float *p, const float *theta, const float *dq, const float *dk, const float *dv,
                               float *dp, float *dthetaPart, int B, int H, int R, int dh, cudaStream_t stream);
void two_pass_rms_forward(const float *x, float *y, float *inv, long rows, int d, cudaStream_t stream);
void two_pass_rms_backward(const float *x, const float *inv, const float *dy, float *dx, long rows, int d,
                           cudaStream_t stream);

namespace twopass {
bool fusedKernels = true;

namespace {
using Ctx = torch::autograd::AutogradContext;
using Vars = torch::autograd::variable_list;

bool on_kernels(const Tensor &x) { return fusedKernels && x.is_cuda() && x.scalar_type() == torch::kFloat32; }
cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
Tensor defined_or_zeros(const Tensor &g, const Tensor &like) { return g.defined() ? g.contiguous() : torch::zeros_like(like); }

class RowRms : public torch::autograd::Function<RowRms> {
  public:
    static Tensor forward(Ctx *ctx, Tensor x) {
        x = x.contiguous();
        const int64_t d = x.size(-1), rows = x.numel() / d;
        auto y = torch::empty_like(x);
        auto inv = x.new_empty({rows});
        two_pass_rms_forward(x.data_ptr<float>(), y.data_ptr<float>(), inv.data_ptr<float>(), rows, int(d), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        ctx->save_for_backward({x, inv});
        return y;
    }
    static Vars backward(Ctx *ctx, Vars grads) {
        auto s = ctx->get_saved_variables();
        auto &x = s[0], &inv = s[1];
        auto dy = defined_or_zeros(grads[0], x);
        auto dx = torch::empty_like(x);
        two_pass_rms_backward(x.data_ptr<float>(), inv.data_ptr<float>(), dy.data_ptr<float>(), dx.data_ptr<float>(),
                              inv.numel(), int(x.size(-1)), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {dx};
    }
};

class RotateHeads : public torch::autograd::Function<RotateHeads> {
  public:
    static Vars forward(Ctx *ctx, Tensor p, Tensor theta) {
        p = p.contiguous(), theta = theta.contiguous();
        const int64_t B = p.size(0), R = p.size(1), H = p.size(3), dh = p.size(4);
        auto q = p.new_empty({B, H, R, dh}), k = p.new_empty({B, H, R, dh}), v = p.new_empty({B, H, R, dh});
        two_pass_project_forward(p.data_ptr<float>(), theta.data_ptr<float>(), q.data_ptr<float>(), k.data_ptr<float>(),
                                 v.data_ptr<float>(), int(B), int(H), int(R), int(dh), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        ctx->save_for_backward({p, theta});
        return {q, k, v};
    }
    static Vars backward(Ctx *ctx, Vars grads) {
        auto s = ctx->get_saved_variables();
        auto &p = s[0], &theta = s[1];
        const int64_t B = p.size(0), R = p.size(1), H = p.size(3), dh = p.size(4);
        auto like = p.new_empty({B, H, R, dh});
        auto dq = defined_or_zeros(grads[0], like), dk = defined_or_zeros(grads[1], like),
             dv = defined_or_zeros(grads[2], like);
        auto dp = torch::empty_like(p);
        auto parts = p.new_empty({B, H, R, dh / 2});
        two_pass_project_backward(p.data_ptr<float>(), theta.data_ptr<float>(), dq.data_ptr<float>(),
                                  dk.data_ptr<float>(), dv.data_ptr<float>(), dp.data_ptr<float>(),
                                  parts.data_ptr<float>(), int(B), int(H), int(R), int(dh), stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {dp, parts.sum({0, 1})};
    }
};
} // namespace

Tensor rms(const Tensor &x) {
    if (on_kernels(x))
        return RowRms::apply(x);
    return x * torch::rsqrt(x.square().mean(-1, true) + rmsEps);
}

std::array<Tensor, 3> rotate_heads(const Tensor &p, const Tensor &theta) {
    const int64_t dh = p.size(4), bands = dh / 2;
    if (on_kernels(p) && two_pass_rows_supported(int(dh))) {
        auto out = RotateHeads::apply(p, theta);
        return {out[0], out[1], out[2]};
    }
    auto q = p.select(2, 0), k = p.select(2, 1), v = p.select(2, 2); // [B, R, H, dh]
    auto inv = torch::rsqrt((q.square().sum(-1, true) + k.square().sum(-1, true)) / (2 * dh) + rmsEps);
    auto c = theta.cos().unsqueeze(-2), s = theta.sin().unsqueeze(-2); // [R, 1, bands]
    auto turn = [&](const Tensor &y) {
        auto lo = y.narrow(-1, 0, bands), hi = y.narrow(-1, bands, bands);
        return torch::cat({c * lo - s * hi, s * lo + c * hi}, -1).permute({0, 2, 1, 3});
    };
    return {turn(q * inv), turn(k * inv), v.permute({0, 2, 1, 3})};
}

// Both kernels in FP32 against the LibTorch path in FP64, values and gradients, on rows that span
// several blocks and RMS rows wider than a warp.
void check_rows() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    torch::manual_seed(11);
    auto relative = [](const Tensor &a, const Tensor &b) {
        return (a.to(torch::kFloat64) - b).abs().max().item<double>() / std::max(1e-30, b.abs().max().item<double>());
    };
    auto pair = [](const Tensor &x64) {
        return std::pair{x64.detach().to(torch::kFloat32).requires_grad_(true), x64.detach().clone().requires_grad_(true)};
    };
    for (int64_t dh : {8, 16}) {
        const int64_t B = 3, R = 301, H = 4;
        auto [p32, p64] = pair(torch::randn({B, R, 3, H, dh}, opt) * 2);
        auto [t32, t64] = pair(torch::randn({R, dh / 2}, opt) * 40);
        auto mine = rotate_heads(p32, t32), ref = rotate_heads(p64, t64);
        double worst = 0;
        Tensor l32 = torch::zeros({}, opt.dtype(torch::kFloat32)), l64 = torch::zeros({}, opt);
        for (int i = 0; i < 3; ++i) {
            worst = std::max(worst, relative(mine[i], ref[i]));
            auto w = torch::randn(ref[i].sizes(), opt);
            l32 = l32 + (mine[i] * w.to(torch::kFloat32)).sum();
            l64 = l64 + (ref[i] * w).sum();
        }
        auto gm = torch::autograd::grad({l32}, {p32, t32}), gr = torch::autograd::grad({l64}, {p64, t64});
        worst = std::max({worst, relative(gm[0], gr[0]), relative(gm[1], gr[1])});
        std::cout << "rotate_heads cuda fp32 dh=" << dh << " max_relative_difference=" << worst << '\n';
        centi::require(worst < 2e-5, "Projection kernel differs from its definition");
    }
    for (int64_t d : {16, 64, 100}) {
        auto [x32, x64] = pair(torch::randn({5, 77, d}, opt) * 3);
        auto w = torch::randn({5, 77, d}, opt);
        auto y32 = rms(x32), y64 = rms(x64);
        auto g32 = torch::autograd::grad({(y32 * w.to(torch::kFloat32)).sum()}, {x32})[0];
        auto g64 = torch::autograd::grad({(y64 * w).sum()}, {x64})[0];
        const double worst = std::max(relative(y32, y64), relative(g32, g64));
        std::cout << "rms cuda fp32 d=" << d << " max_relative_difference=" << worst << '\n';
        centi::require(worst < 2e-5, "RMS kernel differs from its definition");
    }
}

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
