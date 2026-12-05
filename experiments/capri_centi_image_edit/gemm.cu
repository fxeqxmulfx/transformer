#include <cublas_v2.h>
#include <stdexcept>
#include <string>

static void check(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(s));
}
// inputs are contiguous row-major [m,k] and [k,n]. Their transposes in
// column-major memory give C^T = B^T A^T without moving any elements.
void centi_gemm(const void *a, const void *b, float *c, int m, int k, int n, int mode,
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
        return cublasGemmEx(handle.value, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, b, type, n, a, type,
                            k, &zero, c, CUDA_R_32F, n, precision, CUBLAS_GEMM_DEFAULT);
    };
    auto status = run(compute);
    if (mode == 2 && status == CUBLAS_STATUS_NOT_SUPPORTED)
        status = run(CUBLAS_COMPUTE_32F_PEDANTIC);
    check(status);
}
