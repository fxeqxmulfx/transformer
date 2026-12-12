// Products of rows of 64 with small weights on tensor cores, for the fused row kernels of centi-v3-cuda
// (v3_ffn.cu, v3_qkv.cu, v3_out.cu): a warp takes 16 rows, a block keeps the weights in shared memory as
// the B fragments of its products, rounded to TF32. The products choose the order of their sums and of their
// 64-wide outputs so that no value has to change lanes (see tensor_core.cuh for g and t):
// - a row of 64 sits in lane t as the four float4 at columns 16q + 4t, q < 4;
// - k-step s of a product over 64 columns reads columns κ(s, t) = 16 (s / 2) + 4t + 2 (s % 2) and κ + 1 as
//   its columns t and t + 4: both in the lane's float4 q = s / 2;
// - a 64-wide output puts column n of n-tile m at π(m, n) = 16 (m / 2) + 4 (n / 2) + 2 (m % 2) + n % 2, so
//   that its C fragments are a row of 64 as above;
// - a wider output keeps the natural order, n-tiles in pairs, and k-step j of a product over it reads its
//   columns 8j + 2t and 8j + 2t + 1 as columns t and t + 4: the C fragment (c0, c2, c1, c3) of n-tile j.
#pragma once
#include "tensor_core.cuh"
#include <cuda_runtime.h>

namespace rowmma {
constexpr int D = 64;
constexpr float Eps = 1e-5f; // as in v3_cuda.cu

__device__ inline float rounded(float x) { return __uint_as_float(tf32(x)); }
__device__ inline int kappa(int s, int t) { return 16 * (s / 2) + 4 * t + 2 * (s % 2); }
__device__ inline int pi(int m, int n) { return 16 * (m / 2) + 4 * (n / 2) + 2 * (m % 2) + n % 2; }
__device__ inline float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}

// The B fragments of a product over 64 columns (k-steps in κ order) with an output of 16 Pairs columns in
// natural order, B(k, n) = W[k ldk + n ldn]: float4 [s][jp][lane] = (b0, b1) of n-tiles 2jp and 2jp + 1.
template <int Pairs> __device__ void stage_over64(float4 *S, const float *W, int ldk, int ldn) {
    for (int i = threadIdx.x; i < 8 * Pairs * 32; i += blockDim.x) {
        const int lane = i % 32, jp = i / 32 % Pairs, s = i / (32 * Pairs), k = kappa(s, lane % 4);
        const int n = 16 * jp + lane / 4;
        S[i] = make_float4(rounded(W[k * ldk + n * ldn]), rounded(W[(k + 1) * ldk + n * ldn]),
                           rounded(W[k * ldk + (n + 8) * ldn]), rounded(W[(k + 1) * ldk + (n + 8) * ldn]));
    }
}
// The B fragments of a product into a 64-wide output in π order: float4 [j][mp][lane] = (b0, b1) of n-tiles
// 2mp and 2mp + 1. Over 8 Steps columns of an output in natural order (k-step j: rows 8j + 2t, 8j + 2t + 1),
// or, with Rows, over a row of 64 (8 k-steps, rows κ(j, t), κ + 1).
template <int Steps, bool Rows = false> __device__ void stage_into64(float4 *S, const float *W, int ldk, int ldn) {
    for (int i = threadIdx.x; i < Steps * 4 * 32; i += blockDim.x) {
        const int lane = i % 32, mp = i / 32 % 4, j = i / 128, k = Rows ? kappa(j, lane % 4) : 8 * j + 2 * (lane % 4);
        const int n0 = pi(2 * mp, lane / 4), n1 = pi(2 * mp + 1, lane / 4);
        S[i] = make_float4(rounded(W[k * ldk + n0 * ldn]), rounded(W[(k + 1) * ldk + n0 * ldn]),
                           rounded(W[k * ldk + n1 * ldn]), rounded(W[(k + 1) * ldk + n1 * ldn]));
    }
}
// (c0, c1) (n-tiles 2jp, 2jp + 1) += a B for k-step s of a product over 64 columns.
template <int Pairs>
__device__ void pair_over64(float (&c0)[4], float (&c1)[4], const uint32_t (&a)[4], const float4 *S, int s, int jp,
                            int lane) {
    const float4 b = S[(s * Pairs + jp) * 32 + lane];
    mma(c0, a, __float_as_uint(b.x), __float_as_uint(b.y));
    mma(c1, a, __float_as_uint(b.z), __float_as_uint(b.w));
}
// acc (all 2 Pairs n-tiles) += a B for k-step s of a product over 64 columns.
template <int Pairs>
__device__ void over64(float (&acc)[2 * Pairs][4], const uint32_t (&a)[4], const float4 *S, int s, int lane) {
#pragma unroll
    for (int jp = 0; jp < Pairs; ++jp)
        pair_over64<Pairs>(acc[2 * jp], acc[2 * jp + 1], a, S, s, jp, lane);
}
// acc (8 n-tiles of a 64-wide output) += a B for k-step j of a product into 64 columns.
__device__ inline void into64(float (&acc)[8][4], const uint32_t (&a)[4], const float4 *S, int j, int lane) {
#pragma unroll
    for (int mp = 0; mp < 4; ++mp) {
        const float4 b = S[(j * 4 + mp) * 32 + lane];
        mma(acc[2 * mp], a, __float_as_uint(b.x), __float_as_uint(b.y));
        mma(acc[2 * mp + 1], a, __float_as_uint(b.z), __float_as_uint(b.w));
    }
}
// The A fragment of k-step s over a row of 64, x[i][4q + e] = row g + 8i, column 16q + 4t + e.
__device__ inline void a_row(uint32_t (&a)[4], const float (&x)[2][16], int s) {
    const int c = 4 * (s / 2) + 2 * (s % 2);
    a[0] = tf32(x[0][c]), a[1] = tf32(x[1][c]), a[2] = tf32(x[0][c + 1]), a[3] = tf32(x[1][c + 1]);
}
// A C fragment (c0, c1, c2, c3) of an output in natural order as the A fragment of a product over it.
__device__ inline void a_wide(uint32_t (&a)[4], float c0, float c1, float c2, float c3) {
    a[0] = tf32(c0), a[1] = tf32(c2), a[2] = tf32(c1), a[3] = tf32(c3);
}
// A 64-wide output in π order as rows of 64.
__device__ inline void as_rows(float (&x)[2][16], const float (&acc)[8][4]) {
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                x[i][4 * (m / 2) + 2 * (m % 2) + e] = acc[m][2 * i + e];
}
// Rows r0 + g, r0 + g + 8 of an [R, 64] array as rows of 64, zero from R on.
__device__ inline void load_rows(float (&x)[2][16], const float *X, long r0, long R, int g, int t) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const long r = r0 + g + 8 * i;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = r < R ? *reinterpret_cast<const float4 *>(X + r * D + 16 * q + 4 * t)
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
            x[i][4 * q] = v.x, x[i][4 * q + 1] = v.y, x[i][4 * q + 2] = v.z, x[i][4 * q + 3] = v.w;
        }
    }
}
__device__ inline void store_rows(float *X, const float (&x)[2][16], long r0, long R, int g, int t) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const long r = r0 + g + 8 * i;
        if (r < R)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<float4 *>(X + r * D + 16 * q + 4 * t) =
                    make_float4(x[i][4 * q], x[i][4 * q + 1], x[i][4 * q + 2], x[i][4 * q + 3]);
    }
}
// The C fragments of an output of 8 Tiles columns in natural order from and to rows r0 + g, r0 + g + 8 of
// an [R, 8 Tiles] array.
template <int Tiles> __device__ void load_wide(float (&acc)[Tiles][4], const float *X, long r0, long R, int g, int t) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const long r = r0 + g + 8 * i;
#pragma unroll
        for (int j = 0; j < Tiles; ++j) {
            const float2 v = r < R ? *reinterpret_cast<const float2 *>(X + r * 8 * Tiles + 8 * j + 2 * t)
                                   : make_float2(0.f, 0.f);
            acc[j][2 * i] = v.x, acc[j][2 * i + 1] = v.y;
        }
    }
}
template <int Tiles> __device__ void store_wide(float *X, const float (&acc)[Tiles][4], long r0, long R, int g, int t) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const long r = r0 + g + 8 * i;
        if (r < R)
#pragma unroll
            for (int j = 0; j < Tiles; ++j)
                *reinterpret_cast<float2 *>(X + r * 8 * Tiles + 8 * j + 2 * t) = make_float2(acc[j][2 * i], acc[j][2 * i + 1]);
    }
}
// The multiprocessors of the current device, read once.
inline int multiprocessors() {
    static const int n = [] {
        int device = 0, count = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
        return count;
    }();
    return n;
}
} // namespace rowmma
