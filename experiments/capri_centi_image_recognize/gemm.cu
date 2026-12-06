#include <cublas_v2.h>
#include <stdexcept>
#include <string>

static void check(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(s));
}
// C [m, n] = op(A) op(B), all row-major. A is stored [m, k], or [k, m] when ta;
// B is stored [k, n], or [n, k] when tb. A row-major buffer read as column-major is the
// transpose, so cuBLAS computes C^T = op(B)^T op(A)^T without moving any elements.
// Modes: 0 strict FP32, 1 BF16 operands, 2 TF32; all accumulate in FP32.
void centi_gemm(const void *a, const void *b, float *c, int m, int k, int n, bool ta, bool tb, int mode,
                cudaStream_t stream) {
    struct Handle {
        cublasHandle_t value;
        Handle() {
            check(cublasCreate(&value));
        }
        ~Handle() {
            cublasDestroy(value);
        }
    };
    thread_local Handle handle;
    check(cublasSetStream(handle.value, stream));
    float one = 1, zero = 0;
    auto type = mode == 1 ? CUDA_R_16BF : CUDA_R_32F;
    auto compute = mode == 1   ? CUBLAS_COMPUTE_32F
                   : mode == 2 ? CUBLAS_COMPUTE_32F_FAST_TF32
                               : CUBLAS_COMPUTE_32F_PEDANTIC;
    auto run = [&](cublasComputeType_t precision) {
        return cublasGemmEx(handle.value, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                            n, m, k, &one, b, type, tb ? k : n, a, type, ta ? m : k, &zero, c,
                            CUDA_R_32F, n, precision, CUBLAS_GEMM_DEFAULT);
    };
    auto status = run(compute);
    if (mode == 2 && status == CUBLAS_STATUS_NOT_SUPPORTED)
        status = run(CUBLAS_COMPUTE_32F_PEDANTIC);
    check(status);
}
