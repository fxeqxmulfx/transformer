// Device helpers shared by the fused CUDA kernels (block.cu, loss.cu): vector access to
// shared and global memory, small dot products, quad reductions and a register-tiled GEMM
// whose A operand lives in shared memory. Each including file gets its own copy.
#pragma once
#include <cstdint>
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

// TF32 tensor-core tiles (mma.sync m16n8k8). With g = lane / 4 and t = lane % 4, a lane holds
//   a = A[g][t], A[g + 8][t], A[g][t + 4], A[g + 8][t + 4]   of the 16 x 8 left operand,
//   b = B[t][g], B[t + 4][g]                                   of the 8 x 8 right operand,
//   c = C[g][2t], C[g][2t + 1], C[g + 8][2t], C[g + 8][2t + 1] of the 16 x 8 product.
__device__ uint32_t tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ void mma(float *c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The warp's 16 x 8 product tile c, at rows row0 .. and columns col0 .., as one float4 per lane:
// neighbours swap halves, so that an even lane holds columns 2t .. 2t + 3 of row g and an odd
// lane columns 2t - 2 .. 2t + 1 of row g + 8. put(row, column, four values) for rows below NP.
template <typename Put> __device__ void put_tile(const float *c, int row0, int col0, int NP, Put put) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool odd = t & 1;
    const float s0 = __shfl_xor_sync(Full, odd ? c[0] : c[2], 1), s1 = __shfl_xor_sync(Full, odd ? c[1] : c[3], 1);
    const int row = row0 + g + (odd ? 8 : 0);
    if (row < NP)
        put(row, col0 + 2 * (t & ~1), odd ? make_float4(s0, s1, c[2], c[3]) : make_float4(c[0], c[1], s0, s1));
}
// gemm on tensor cores in TF32: a warp takes 16 rows from r0 by 16 columns at a time. Rows
// past NP read row NP - 1 and are not stored. Warps next to each other share columns, so they
// read the same weights.
template <int K, int N, typename Put>
__device__ void mma_gemm(const float *A, int lda, const float *__restrict__ W, int r0, int NP, Put put) {
    static_assert(K % 8 == 0 && N % 16 == 0, "mma_gemm takes whole 8 x 16 weight tiles");
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int mt = (NP - r0 + 15) / 16, units = mt * (N / 16);
    for (int u = threadIdx.x >> 5; u < units; u += blockDim.x >> 5) {
        const int row0 = r0 + 16 * (u % mt), col0 = 16 * (u / mt);
        const float *a0 = A + min(row0 + g, NP - 1) * lda + t, *a1 = A + min(row0 + g + 8, NP - 1) * lda + t;
        const float *w = W + t * N + col0 + g;
        float c[2][4] = {};
#pragma unroll
        for (int k = 0; k < K; k += 8) {
            const uint32_t a[4] = {tf32(a0[k]), tf32(a1[k]), tf32(a0[k + 4]), tf32(a1[k + 4])};
#pragma unroll
            for (int j = 0; j < 2; ++j)
                mma(c[j], a, tf32(__ldg(w + k * N + 8 * j)), tf32(__ldg(w + (k + 4) * N + 8 * j)));
        }
        put_tile(c[0], row0, col0, NP, put);
        put_tile(c[1], row0, col0 + 8, NP, put);
    }
}
} // namespace
