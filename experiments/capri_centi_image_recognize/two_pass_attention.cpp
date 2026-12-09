#include "two_pass.hpp"
#include "records.hpp"
#include <cmath>
#include <iostream>

namespace twopass {
using Ctx = torch::autograd::AutogradContext;
using Vars = torch::autograd::variable_list;

Tensor rms(const Tensor &x) { return x * torch::rsqrt(x.square().mean(-1, true) + rmsEps); }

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
            auto s2 = s / count.narrow(0, j0, c) + rmsEps;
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
        ctx->saved_data["visible"] = visible;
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
            auto lam = lambda.narrow(0, j0, c), n = count.narrow(0, j0, c);
            dgain.add_((df * lam * s2.rsqrt()).sum({0, 2, 3}));
            auto ds = (df * (-f / (2 * n * s2))).unsqueeze(-1);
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
        auto sigma = torch::sqrt(raw.square().sum(-1, true) / count[j].view({P, 1}) + rmsEps);
        auto z = raw / sigma * gain.view({1, H, 1, 1}) * lambda[j].view({P, 1});
        outs.push_back(torch::matmul(z.masked_fill(hide, -INFINITY).softmax(-1), values));
    }
    return torch::stack(outs, 2);
}

void check_attention() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    torch::manual_seed(3);
    const int64_t B = 2, H = 3, T = 5, P = 4, dh = 6, Lp = 9;
    for (bool prefix : {false, true}) {
        std::vector<int64_t> visible = prefix ? std::vector<int64_t>{1, 3, 3, 7, 9} : std::vector<int64_t>(T, 0);
        const int64_t L = prefix ? Lp : 0;
        auto make = [&](std::vector<int64_t> shape) { return torch::randn(shape, opt).requires_grad_(true); };
        auto q = make({B, H, T, P, dh}), k = make({B, H, T, P, dh}), v = make({B, H, T, P, dh});
        auto kp = make({B, H, L, dh}), vp = make({B, H, L, dh});
        auto gain = (torch::rand({H}, opt) + 0.5).requires_grad_(true);
        auto t = torch::tensor(visible, opt).view({T, 1}) + torch::arange(P, opt).view({1, P});
        auto lambda = (t + std::exp(1.)).log(), count = t + 1;
        auto dout = torch::randn({B, H, T, P, dh}, opt);
        Vars inputs{q, k, v, kp, vp, gain};
        auto mine = rms_attention(q, k, v, kp, vp, gain, lambda, count, visible);
        auto ref = rms_attention_reference(q, k, v, kp, vp, gain, lambda, count, visible);
        auto gm = torch::autograd::grad({mine}, inputs, {dout}, true, false, true);
        auto gr = torch::autograd::grad({ref}, inputs, {dout}, true, false, true);
        double worst = (mine - ref).abs().max().item<double>();
        for (size_t i = 0; i < inputs.size(); ++i)
            if (gr[i].defined() && gr[i].numel())
                worst = std::max(worst, (gm[i] - gr[i]).abs().max().item<double>());
        std::cout << "attention prefix=" << prefix << " max_difference=" << worst << '\n';
        centi::require(worst < 1e-10, "Attention backward differs from autograd");
    }
}
} // namespace twopass
