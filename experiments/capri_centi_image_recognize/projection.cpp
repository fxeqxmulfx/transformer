#include "model.hpp"
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/autograd/custom_function.h>

void centi_gemm(const void *, const void *, float *, int, int, int, bool, bool, int, cudaStream_t);
namespace centi {
Precision parse_precision(const std::string &name) {
    if (name == "fp32")
        return Precision::Fp32;
    if (name == "mixed")
        return Precision::Mixed;
    if (name == "tf32")
        return Precision::Tf32;
    if (name == "bf16")
        return Precision::Bf16;
    throw std::runtime_error("Unknown precision: " + name + " (fp32, tf32, bf16 or mixed)");
}
const char *precision_name(Precision p) {
    switch (p) {
    case Precision::Fp32:
        return "fp32";
    case Precision::Mixed:
        return "mixed";
    case Precision::Tf32:
        return "tf32";
    case Precision::Bf16:
        return "bf16";
    }
    return "?";
}
// GEMM modes: 0 strict FP32, 1 BF16 operands, 2 TF32 operands.
static int forward_mode(Precision p) {
    return p == Precision::Fp32 ? 0 : p == Precision::Tf32 ? 2 : 1;
}
static int backward_mode(Precision p) {
    return p == Precision::Fp32 ? 0 : p == Precision::Bf16 ? 1 : 2;
}
// C = op(a) op(b) for row-major a, b; ta / tb read the stored matrix transposed.
static Tensor gemm(Tensor a, Tensor b, bool ta, bool tb, int mode) {
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.dim() == 2 && b.dim() == 2);
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32);
    const int64_t m = a.size(ta ? 1 : 0), k = a.size(ta ? 0 : 1), n = b.size(tb ? 0 : 1);
    TORCH_CHECK(b.size(tb ? 1 : 0) == k, "GEMM inner dimensions differ");
    auto c = torch::empty({m, n}, a.options());
    if (mode == 1) {
        a = a.to(torch::kBFloat16);
        b = b.to(torch::kBFloat16);
    }
    a = a.contiguous();
    b = b.contiguous();
    centi_gemm(a.data_ptr(), b.data_ptr(), c.data_ptr<float>(), m, k, n, ta, tb, mode,
               c10::cuda::getCurrentCUDAStream(a.get_device()).stream());
    return c;
}
using Context = torch::autograd::AutogradContext;
using Vars = torch::autograd::variable_list;
class Projection : public torch::autograd::Function<Projection> {
  public:
    static Tensor forward(Context *ctx, Tensor x, Tensor w, int64_t precision) {
        ctx->save_for_backward({x, w});
        ctx->saved_data["mode"] = int64_t(backward_mode(Precision(precision)));
        return gemm(x, w, false, false, forward_mode(Precision(precision)));
    }
    static Vars backward(Context *ctx, Vars dy) {
        auto saved = ctx->get_saved_variables();
        int mode = ctx->saved_data["mode"].toInt();
        return {gemm(dy[0], saved[1], false, true, mode), gemm(saved[0], dy[0], true, false, mode), Tensor()};
    }
};
Tensor linear(Tensor x, Tensor w, Precision precision) {
    auto shape = x.sizes().vec();
    shape.back() = w.size(1);
    return Projection::apply(x.reshape({-1, w.size(0)}), w, int64_t(precision)).reshape(shape);
}
void check_projection(Precision precision) {
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto a = torch::randn({17, 64}, opt).requires_grad_(true);
    auto b = torch::randn({64, 35}, opt).requires_grad_(true);
    auto dy = torch::randn({17, 35}, opt);
    auto c = linear(a, b, precision);
    c.backward(dy);
    const bool bf16 = forward_mode(precision) == 1;
    auto quant = [&](Tensor t) { return bf16 ? t.to(torch::kBFloat16).to(torch::kFloat32) : t; };
    auto check = [&](Tensor got, Tensor ref, double tol) {
        TORCH_CHECK((got - ref).norm().item<double>() <= tol * ref.norm().item<double>(),
                    "Projection parity check failed");
    };
    check(c, quant(a).matmul(quant(b)), forward_mode(precision) == 2 ? 2e-3 : 1e-5);
    const double backwardTolerance = backward_mode(precision) == 1 ? 2e-2 : 1e-3;
    check(a.grad(), dy.matmul(b.t()), backwardTolerance);
    check(b.grad(), a.t().matmul(dy), backwardTolerance);
}
} // namespace centi
