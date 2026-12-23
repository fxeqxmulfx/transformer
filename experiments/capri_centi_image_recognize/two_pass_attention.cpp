#include "two_pass.hpp"
#include "records.hpp"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <iostream>

// two_pass_attention.cu
bool two_pass_attention_supported(int dh);
int two_pass_attention_row_blocks(int P);
void two_pass_attention_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                                const float *gain, const float *lam, const float *cnt, const int *visible, int vis0,
                                float *out, float *lse, float *f, float *s2, int BH, int H, int T, int P, int Lp,
                                int dh, bool rows, cudaStream_t stream);
void two_pass_attention_backward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                                 const float *lam, const float *cnt, const int *visible, int vis0, const float *out,
                                 const float *dout, const float *lse, const float *f, const float *s2, float *dq,
                                 float *dk, float *dv, float *ds, float *D, float *dgainPart, float *dkpPart,
                                 float *dvpPart, int chunks, int BH, int H, int T, int P, int Lp, int dh,
                                 bool rows, cudaStream_t stream);

namespace twopass {
namespace {
// The CUDA kernels take FP32 rows of 8 or 16 channels; other cases use the LibTorch path below.
bool fused(const Tensor &q) {
    return fusedKernels && q.is_cuda() && q.scalar_type() == torch::kFloat32 && two_pass_attention_supported(int(q.size(4)));
}
cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
// visible[j] on the device when there are several groups; one group passes its count by value.
Tensor device_visible(const std::vector<int64_t> &visible, torch::Device dev) {
    if (visible.size() == 1)
        return {};
    std::vector<int32_t> v(visible.begin(), visible.end());
    return torch::tensor(v, torch::kInt32).to(dev);
}
} // namespace
using Ctx = torch::autograd::AutogradContext;
using Vars = torch::autograd::variable_list;

namespace {
// Groups [j0, j1) whose scores against their own rows and the visible prefix stay below `limit` numbers.
std::vector<std::pair<int64_t, int64_t>> groups(int64_t B, int64_t H, int64_t P, const std::vector<int64_t> &visible,
                                                int64_t limit) {
    std::vector<std::pair<int64_t, int64_t>> out;
    const int64_t T = visible.size();
    for (int64_t j0 = 0; j0 < T;) {
        int64_t j1 = j0 + 1;
        while (j1 < T && B * H * (j1 + 1 - j0) * P * (visible[j1] + P) <= limit)
            ++j1;
        out.emplace_back(j0, j1);
        j0 = j1;
    }
    return out;
}
// [c, 1, Lc]: true where prefix row u is hidden from group j0 + i, that is u >= visible[j0 + i].
Tensor hidden_prefix(const std::vector<int64_t> &visible, int64_t j0, int64_t c, int64_t Lc, torch::Device dev) {
    std::vector<int64_t> v(visible.begin() + j0, visible.begin() + j0 + c);
    auto counts = torch::tensor(v, torch::kInt64).to(dev).view({c, 1, 1});
    return torch::arange(Lc, torch::TensorOptions().dtype(torch::kInt64).device(dev)).view({1, 1, Lc}) >= counts;
}
constexpr int64_t scoreLimit = int64_t(1) << 24;

class RmsAttention : public torch::autograd::Function<RmsAttention> {
  public:
    static Tensor forward(Ctx *ctx, Tensor q, Tensor k, Tensor v, Tensor kp, Tensor vp, Tensor gain, Tensor lambda,
                          Tensor count, std::vector<int64_t> visible) {
        q = q.contiguous(), k = k.contiguous(), v = v.contiguous(), kp = kp.contiguous(), vp = vp.contiguous();
        const int64_t B = q.size(0), H = q.size(1), P = q.size(3), dh = q.size(4);
        auto out = torch::empty_like(q);
        auto stats = q.new_empty({3, B, H, q.size(2), P}); // lse, factor, σ²
        ctx->saved_data["visible"] = visible;
        if (fused(q)) {
            lambda = lambda.contiguous(), gain = gain.contiguous();
            if (count.numel())
                count = count.contiguous();
            auto vis = device_visible(visible, q.device());
            two_pass_attention_forward(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), kp.data_ptr<float>(),
                                       vp.data_ptr<float>(), gain.data_ptr<float>(), lambda.data_ptr<float>(),
                                       count.numel() ? count.data_ptr<float>() : nullptr, vis.defined() ? vis.data_ptr<int>() : nullptr,
                                       int(visible[0]), out.data_ptr<float>(), stats[0].data_ptr<float>(),
                                       stats[1].data_ptr<float>(), stats[2].data_ptr<float>(), int(B * H), int(H),
                                       int(q.size(2)), int(P), int(kp.size(2)), int(dh), false, stream());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            ctx->save_for_backward({q, k, v, kp, vp, gain, lambda, count, out, stats});
            return out;
        }
        auto causal = torch::ones({P, P}, q.options().dtype(torch::kBool)).triu(1);
        auto g = gain.view({1, H, 1, 1});
        for (auto [j0, j1] : groups(B, H, P, visible, scoreLimit)) {
            const int64_t c = j1 - j0, Lc = visible[j1 - 1];
            auto qc = q.narrow(2, j0, c), kc = k.narrow(2, j0, c), vc = v.narrow(2, j0, c);
            auto ro = torch::matmul(qc, kc.transpose(-1, -2)).masked_fill_(causal, 0);
            auto s = ro.square().sum(-1);
            Tensor rp, hidden;
            if (Lc > 0) {
                hidden = hidden_prefix(visible, j0, c, Lc, q.device());
                rp = torch::matmul(qc.reshape({B, H, c * P, dh}), kp.narrow(2, 0, Lc).transpose(-1, -2))
                         .view({B, H, c, P, Lc})
                         .masked_fill_(hidden, 0);
                s = s + rp.square().sum(-1);
            }
            auto s2 = count.numel() ? s / count.narrow(0, j0, c) + rmsEps : torch::full_like(s, double(dh));
            auto f = g * lambda.narrow(0, j0, c) * s2.rsqrt();
            auto zo = (ro * f.unsqueeze(-1)).masked_fill_(causal, -INFINITY);
            auto mx = zo.amax(-1);
            Tensor zp;
            if (Lc > 0) {
                zp = (rp * f.unsqueeze(-1)).masked_fill_(hidden, -INFINITY);
                mx = torch::maximum(mx, zp.amax(-1));
            }
            auto eo = (zo - mx.unsqueeze(-1)).exp_();
            auto den = eo.sum(-1);
            auto o = torch::matmul(eo, vc);
            if (Lc > 0) {
                auto ep = (zp - mx.unsqueeze(-1)).exp_();
                den = den + ep.sum(-1);
                o = o + torch::matmul(ep.view({B, H, c * P, Lc}), vp.narrow(2, 0, Lc)).view({B, H, c, P, dh});
            }
            out.narrow(2, j0, c).copy_(o / den.unsqueeze(-1));
            stats[0].narrow(2, j0, c).copy_(mx + den.log());
            stats[1].narrow(2, j0, c).copy_(f);
            stats[2].narrow(2, j0, c).copy_(s2);
        }
        ctx->save_for_backward({q, k, v, kp, vp, gain, lambda, count, out, stats});
        return out;
    }
    static Vars backward(Ctx *ctx, Vars grads) {
        auto s = ctx->get_saved_variables();
        auto &q = s[0], &k = s[1], &v = s[2], &kp = s[3], &vp = s[4], &gain = s[5], &lambda = s[6], &count = s[7],
             &out = s[8], &stats = s[9];
        const auto visible = ctx->saved_data["visible"].toIntVector();
        const int64_t B = q.size(0), H = q.size(1), P = q.size(3), dh = q.size(4);
        auto dout = grads[0].contiguous();
        auto dq = torch::empty_like(q), dk = torch::empty_like(k), dv = torch::empty_like(v);
        if (fused(q)) {
            const int64_t T = q.size(2), Lp = kp.size(2), chunks = std::min<int64_t>(T, 16);
            auto vis = device_visible(visible, q.device());
            auto rowStats = q.new_empty({2, B, H, T, P}); // ds, D
            auto dgainPart = q.new_empty({B, H, T * two_pass_attention_row_blocks(int(P))});
            auto parts = q.new_empty({2, chunks, B, H, Lp, dh});
            two_pass_attention_backward(
                q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), kp.data_ptr<float>(), vp.data_ptr<float>(),
                lambda.data_ptr<float>(), count.numel() ? count.data_ptr<float>() : nullptr, vis.defined() ? vis.data_ptr<int>() : nullptr,
                int(visible[0]), out.data_ptr<float>(), dout.data_ptr<float>(), stats[0].data_ptr<float>(),
                stats[1].data_ptr<float>(), stats[2].data_ptr<float>(), dq.data_ptr<float>(), dk.data_ptr<float>(),
                dv.data_ptr<float>(), rowStats[0].data_ptr<float>(), rowStats[1].data_ptr<float>(),
                dgainPart.data_ptr<float>(), parts[0].data_ptr<float>(), parts[1].data_ptr<float>(), int(chunks),
                int(B * H), int(H), int(T), int(P), int(Lp), int(dh), false, stream());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            auto dkp = Lp ? parts[0].sum(0) : torch::zeros_like(kp), dvp = Lp ? parts[1].sum(0) : torch::zeros_like(vp);
            return {dq, dk, dv, dkp, dvp, dgainPart.sum({0, 2}), Tensor(), Tensor(), Tensor()};
        }
        auto dkp = torch::zeros_like(kp), dvp = torch::zeros_like(vp);
        auto dgain = torch::zeros({H}, q.options());
        auto D = (dout * out).sum(-1);
        auto causal = torch::ones({P, P}, q.options().dtype(torch::kBool)).triu(1);
        for (auto [j0, j1] : groups(B, H, P, visible, scoreLimit)) {
            const int64_t c = j1 - j0, Lc = visible[j1 - 1];
            auto qc = q.narrow(2, j0, c), kc = k.narrow(2, j0, c), vc = v.narrow(2, j0, c);
            auto doc = dout.narrow(2, j0, c), Dc = D.narrow(2, j0, c).unsqueeze(-1);
            auto lse = stats[0].narrow(2, j0, c).unsqueeze(-1), f = stats[1].narrow(2, j0, c),
                 s2 = stats[2].narrow(2, j0, c);
            auto fu = f.unsqueeze(-1);
            auto ro = torch::matmul(qc, kc.transpose(-1, -2)).masked_fill_(causal, 0);
            auto ao = (ro * fu - lse).exp_().masked_fill_(causal, 0);
            dv.narrow(2, j0, c).copy_(torch::matmul(ao.transpose(-1, -2), doc));
            auto dzo = ao * (torch::matmul(doc, vc.transpose(-1, -2)) - Dc);
            auto df = (ro * dzo).sum(-1);
            Tensor rp, dzp, hidden, qflat, dflat;
            if (Lc > 0) {
                hidden = hidden_prefix(visible, j0, c, Lc, q.device());
                qflat = qc.reshape({B, H, c * P, dh});
                dflat = doc.reshape({B, H, c * P, dh});
                auto kpc = kp.narrow(2, 0, Lc), vpc = vp.narrow(2, 0, Lc);
                rp = torch::matmul(qflat, kpc.transpose(-1, -2)).view({B, H, c, P, Lc}).masked_fill_(hidden, 0);
                auto ap = (rp * fu - lse).exp_().masked_fill_(hidden, 0);
                dvp.narrow(2, 0, Lc).add_(torch::matmul(ap.view({B, H, c * P, Lc}).transpose(-1, -2), dflat));
                dzp = ap * (torch::matmul(dflat, vpc.transpose(-1, -2)).view({B, H, c, P, Lc}) - Dc);
                df = df + (rp * dzp).sum(-1);
            }
            // f = g λ (s/n + ε)^(-1/2): ∂f/∂g = λ (s/n + ε)^(-1/2), ∂f/∂s = -f / (2 n (s/n + ε)).
            auto lam = lambda.narrow(0, j0, c);
            dgain.add_((df * lam * s2.rsqrt()).sum({0, 2, 3}));
            // Without counts s2 is a constant.
            auto ds = count.numel() ? (df * (-f / (2 * count.narrow(0, j0, c) * s2))).unsqueeze(-1)
                                      : torch::zeros_like(df).unsqueeze(-1);
            auto dro = fu * dzo + 2 * ds * ro;
            auto dqc = torch::matmul(dro, kc);
            dk.narrow(2, j0, c).copy_(torch::matmul(dro.transpose(-1, -2), qc));
            if (Lc > 0) {
                auto drp = (fu * dzp + 2 * ds * rp).view({B, H, c * P, Lc});
                dqc = dqc + torch::matmul(drp, kp.narrow(2, 0, Lc)).view({B, H, c, P, dh});
                dkp.narrow(2, 0, Lc).add_(torch::matmul(drp.transpose(-1, -2), qflat));
            }
            dq.narrow(2, j0, c).copy_(dqc);
        }
        return {dq, dk, dv, dkp, dvp, dgain, Tensor(), Tensor(), Tensor()};
    }
};
} // namespace

Tensor rms_attention(Tensor q, Tensor k, Tensor v, Tensor kp, Tensor vp, Tensor gain, Tensor lambda, Tensor count,
                     std::vector<int64_t> visible) {
    return RmsAttention::apply(q, k, v, kp, vp, gain, lambda, count, std::move(visible));
}

Tensor rms_attention_reference(Tensor q, Tensor k, Tensor v, Tensor kp, Tensor vp, Tensor gain, Tensor lambda,
                               Tensor count, const std::vector<int64_t> &visible) {
    const int64_t H = q.size(1), T = q.size(2), P = q.size(3);
    std::vector<Tensor> outs;
    for (int64_t j = 0; j < T; ++j) {
        const int64_t Lv = visible[j];
        auto keys = torch::cat({kp.narrow(2, 0, Lv), k.select(2, j)}, 2);
        auto values = torch::cat({vp.narrow(2, 0, Lv), v.select(2, j)}, 2);
        auto raw = torch::matmul(q.select(2, j), keys.transpose(-1, -2)); // [B, H, P, Lv + P]
        auto row = torch::arange(P, torch::TensorOptions().dtype(torch::kInt64).device(q.device())).view({P, 1});
        auto col = torch::arange(Lv + P, torch::TensorOptions().dtype(torch::kInt64).device(q.device())).view({1, -1});
        auto hide = col >= row + Lv + 1; // v ≤ t: the whole prefix and own rows 0..p
        raw = raw.masked_fill(hide, 0);
        auto scaled = count.numel() ? raw / torch::sqrt(raw.square().sum(-1, true) / count[j].view({P, 1}) + rmsEps)
                                      : raw / std::sqrt(double(q.size(4)));
        auto z = scaled * gain.view({1, H, 1, 1}) * lambda[j].view({P, 1});
        outs.push_back(torch::matmul(z.masked_fill(hide, -INFINITY).softmax(-1), values));
    }
    return torch::stack(outs, 2);
}

// The LibTorch path in FP64 (dh 6) and the CUDA kernels in FP32 (dh 8 and 16) against the definition
// differentiated by autograd in FP64: several groups with and without a prefix, rows spanning more
// than one block, more groups than prefix chunks, one group after a prefix as the sampler has, and
// more than 65,535 sequences of heads.
void check_attention() {
    struct Case {
        int64_t T, P, Lp;
        std::vector<int64_t> visible;
        int64_t B = 2;
    };
    std::vector<int64_t> rising(37);
    for (int64_t j = 0; j < 37; ++j)
        rising[j] = std::min<int64_t>(1 + 2 * j, 50);
    const std::vector<Case> cases{{5, 4, 9, {1, 3, 3, 7, 9}}, {5, 4, 0, {0, 0, 0, 0, 0}}, {1, 130, 0, {0}},
                                  {37, 9, 50, rising}, {1, 3, 20, {20}}, {1, 2, 3, {3}, 22000}};
    auto opt = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    torch::manual_seed(3);
    const int64_t H = 3;
    std::vector<std::tuple<torch::ScalarType, int64_t, bool>> kinds; // counted: scores over their RMS
    for (bool counted : {true, false})
        for (auto [type, dh] : std::vector<std::pair<torch::ScalarType, int64_t>>{
                 {torch::kFloat64, 6}, {torch::kFloat32, 8}, {torch::kFloat32, 16}})
            kinds.emplace_back(type, dh, counted);
    for (auto [type, dh, counted] : kinds)
        for (const auto &c : cases) {
            const int64_t B = c.B;
            auto make = [&](std::vector<int64_t> shape) { return torch::randn(shape, opt).to(type).requires_grad_(true); };
            auto q = make({B, H, c.T, c.P, dh}), k = make({B, H, c.T, c.P, dh}), v = make({B, H, c.T, c.P, dh});
            auto kp = make({B, H, c.Lp, dh}), vp = make({B, H, c.Lp, dh});
            auto gain = (torch::rand({H}, opt) + 0.5).to(type).requires_grad_(true);
            auto t = torch::tensor(c.visible, opt).view({c.T, 1}) + torch::arange(c.P, opt).view({1, c.P});
            auto lambda = (t + std::exp(1.)).log(), count = counted ? t + 1 : torch::empty({0}, opt);
            auto dout = torch::randn({B, H, c.T, c.P, dh}, opt);
            Vars inputs{q, k, v, kp, vp, gain}, wide;
            for (auto &x : inputs)
                wide.push_back(x.detach().to(torch::kFloat64).requires_grad_(true));
            auto mine = rms_attention(q, k, v, kp, vp, gain, lambda.to(type), count.to(type), c.visible);
            auto ref = rms_attention_reference(wide[0], wide[1], wide[2], wide[3], wide[4], wide[5], lambda, count, c.visible);
            auto gm = torch::autograd::grad({mine}, inputs, {dout.to(type)}, true, false, true);
            auto gr = torch::autograd::grad({ref}, wide, {dout}, true, false, true);
            auto relative = [](const Tensor &a, const Tensor &b) {
                return (a.to(torch::kFloat64) - b).abs().max().item<double>() / std::max(1e-30, b.abs().max().item<double>());
            };
            double worst = relative(mine, ref);
            for (size_t i = 0; i < inputs.size(); ++i)
                if (gr[i].defined() && gr[i].numel())
                    worst = std::max(worst, relative(gm[i], gr[i]));
            const bool fp64 = type == torch::kFloat64;
            std::cout << "attention " << (fp64 ? "libtorch fp64" : "cuda fp32") << (counted ? "" : " scores over sqrt(dh)") << " dh=" << dh << " T=" << c.T
                      << " P=" << c.P << " Lp=" << c.Lp << " B=" << B << " max_relative_difference=" << worst << '\n';
            centi::require(worst < (fp64 ? 1e-12 : 2e-5), "Attention differs from its definition");
        }
}
} // namespace twopass
