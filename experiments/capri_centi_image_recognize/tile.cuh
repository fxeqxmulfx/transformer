// Device helpers shared by the fused CUDA kernels (block.cu, loss.cu): vector access to
// shared and global memory, small dot products, quad reductions and a register-tiled GEMM
// whose A operand lives in shared memory. Each including file gets its own copy.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {
constexpr float E = 2.718281828459045f;
constexpr unsigned Full = 0xffffffffu;
constexpr int Threads = 256; // threads of a CTA unless a kernel says otherwise

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}
__device__ float4 ld4(const float *p) {
    return *reinterpret_cast<const float4 *>(p);
}
__device__ float4 ldg4(const float *p) {
    return __ldg(reinterpret_cast<const float4 *>(p));
}
__device__ void st4(float *p, float4 v) {
    *reinterpret_cast<float4 *>(p) = v;
}
__device__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ float lane4(const float4 &v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
template <int N> __device__ void load(float (&v)[N], const float *p) {
#pragma unroll
    for (int e = 0; e < N; e += 4) {
        const float4 t = ld4(p + e);
        v[e] = t.x;
        v[e + 1] = t.y;
        v[e + 2] = t.z;
        v[e + 3] = t.w;
    }
}
template <int N> __device__ void store(float *p, const float (&v)[N]) {
#pragma unroll
    for (int e = 0; e < N; e += 4)
        st4(p + e, make_float4(v[e], v[e + 1], v[e + 2], v[e + 3]));
}
template <int N> __device__ float dot(const float (&v)[N], const float *p) {
    float acc[4] = {};
#pragma unroll
    for (int e = 0; e < N; e += 4) {
        const float4 t = ld4(p + e);
        acc[0] = fmaf(v[e], t.x, acc[0]);
        acc[1] = fmaf(v[e + 1], t.y, acc[1]);
        acc[2] = fmaf(v[e + 2], t.z, acc[2]);
        acc[3] = fmaf(v[e + 3], t.w, acc[3]);
    }
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}
template <int N> __device__ void axpy(float (&acc)[N], float a, const float *p) {
#pragma unroll
    for (int e = 0; e < N; e += 4) {
        const float4 t = ld4(p + e);
        acc[e] = fmaf(a, t.x, acc[e]);
        acc[e + 1] = fmaf(a, t.y, acc[e + 1]);
        acc[e + 2] = fmaf(a, t.z, acc[e + 2]);
        acc[e + 3] = fmaf(a, t.w, acc[e + 3]);
    }
}
__device__ float silu(float h, float &sigma) {
    sigma = 1.f / (1.f + __expf(-h));
    return h * sigma;
}
__device__ float quad_sum(float v) {
    v += __shfl_xor_sync(Full, v, 1);
    return v + __shfl_xor_sync(Full, v, 2);
}

// put(row, column, four values) for C = A W over rows r0 .. NP - 1 (NP - r0 a multiple of 4):
// A [rows][K] in shared memory with leading dimension lda, W [K][N] row-major in global memory.
// A thread computes R rows (R = 1, 2 or 4, RS apart) by four adjacent columns; a smaller R
// gives a narrow product more tiles, so more threads share it. Eight consecutive threads take
// eight adjacent column groups of one row, so a warp reads four rows of A and 32 columns of W
// per step: one shared-memory wavefront for A and one L1 wavefront for W.
template <int K, int N, int R = (N > 64 ? 2 : N == 64 ? 4 : 2), typename Put>
__device__ void gemm(const float *A, int lda, const float *__restrict__ W, int r0, int NP, Put put) {
    static_assert(N % 32 == 0, "gemm takes whole groups of eight column groups");
    const int RS = (NP - r0) / R, tiles = RS * (N / 4);
    for (int t = threadIdx.x; t < tiles; t += blockDim.x) {
        const int g = (t / 8) % RS, c = 4 * (8 * (t / (8 * RS)) + t % 8);
        const float *a = A + (r0 + g) * lda;
        float acc[R][4] = {};
#pragma unroll 2
        for (int k = 0; k < K; k += 4) {
            float4 av[R], wv[4];
#pragma unroll
            for (int e = 0; e < R; ++e)
                av[e] = ld4(a + e * RS * lda + k);
#pragma unroll
            for (int f = 0; f < 4; ++f)
                wv[f] = ldg4(W + (k + f) * N + c);
#pragma unroll
            for (int e = 0; e < R; ++e)
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const float x = lane4(av[e], f);
                    acc[e][0] = fmaf(x, wv[f].x, acc[e][0]);
                    acc[e][1] = fmaf(x, wv[f].y, acc[e][1]);
                    acc[e][2] = fmaf(x, wv[f].z, acc[e][2]);
                    acc[e][3] = fmaf(x, wv[f].w, acc[e][3]);
                }
        }
#pragma unroll
        for (int e = 0; e < R; ++e)
            put(r0 + g + RS * e, c, make_float4(acc[e][0], acc[e][1], acc[e][2], acc[e][3]));
    }
}
} // namespace
