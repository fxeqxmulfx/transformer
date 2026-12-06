#include "model.hpp"
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/autograd/custom_function.h>

void centi_gemm(const void *, const void *, float *, int, int, int, int, cudaStream_t);
namespace centi {
static Tensor gemm(Tensor a, Tensor b, int mode) {
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.dim() == 2 && b.dim() == 2 &&
                a.size(1) == b.size(0));
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32);
    auto c = torch::empty({a.size(0), b.size(1)}, a.options());
    if (mode == 1) {
        a = a.to(torch::kBFloat16);
        b = b.to(torch::kBFloat16);
    }
    a = a.contiguous();
    b = b.contiguous();
    centi_gemm(a.data_ptr(), b.data_ptr(), c.data_ptr<float>(), a.size(0), a.size(1), b.size(1), mode,
               c10::cuda::getCurrentCUDAStream(a.get_device()).stream());
    return c;
}
using Context = torch::autograd::AutogradContext;
using Vars = torch::autograd::variable_list;
class Projection : public torch::autograd::Function<Projection> {
  public:
    static Tensor forward(Context *ctx, Tensor x, Tensor w, bool mixed) {
        ctx->save_for_backward({x, w});
        ctx->saved_data["mode"] = mixed ? 2 : 0;
        return gemm(x, w, mixed ? 1 : 0);
    }
    static Vars backward(Context *ctx, Vars dy) {
        auto saved = ctx->get_saved_variables();
        int mode = ctx->saved_data["mode"].toInt();
        return {gemm(dy[0], saved[1].t(), mode), gemm(saved[0].t(), dy[0], mode), Tensor()};
    }
};
Tensor linear(Tensor x, Tensor w, bool mixed) {
    auto shape = x.sizes().vec();
    shape.back() = w.size(1);
    return Projection::apply(x.reshape({-1, w.size(0)}), w, mixed).reshape(shape);
}
void check_projection(bool mixed) {
    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto a = torch::randn({17, 64}, opt).requires_grad_(true);
    auto b = torch::randn({64, 35}, opt).requires_grad_(true);
    auto dy = torch::randn({17, 35}, opt);
    auto c = linear(a, b, mixed);
    c.backward(dy);
    auto quant = [&](Tensor t) { return mixed ? t.to(torch::kBFloat16).to(torch::kFloat32) : t; };
    auto check = [&](Tensor got, Tensor ref, double tol) {
        TORCH_CHECK((got - ref).norm().item<double>() <= tol * ref.norm().item<double>(),
                    "Projection parity check failed");
    };
    check(c, quant(a).matmul(quant(b)), 1e-5);
    check(a.grad(), dy.matmul(b.t()), 1e-3);
    check(b.grad(), a.t().matmul(dy), 1e-3);
}
} // namespace centi
