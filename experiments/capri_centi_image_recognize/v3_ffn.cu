// The feed-forward half of a block of centi-v3-cuda on tensor cores, for d = 64 and an inner width of 128:
// X' = Y + γ rms(silu(Y W_up) W_down) and its backward pass, in TF32 with FP32 sums like the cuBLAS
// products it replaces. Each direction is one kernel that keeps silu(U), W_down's output and its RMS in
// registers. The forward pass writes U and X'; the backward pass recomputes W_down's output from U, writes
// ∂L/∂Y over ∂L/∂X', and writes the three arrays that the weight gradients read: silu(U), the gradient t of
// W_down's output and the gradient dU of U.
//
// A warp takes 16 rows; a block of Warps warps keeps the weights in shared memory as the B fragments of its
// products, rounded to TF32, and strides over the tiles of rows. The products choose the order of their sums
// and of their 64-wide outputs so that no value has to change lanes (see tensor_core.cuh for g and t):
// - a row of 64 (Y, X', ∂L/∂X', t) sits in lane t as the four float4 at columns 16q + 4t, q < 4;
// - k-step s of a product over 64 columns reads columns κ(s, t) = 16 (s / 2) + 4t + 2 (s % 2) and κ + 1 as
//   its columns t and t + 4: both in the lane's float4 q = s / 2;
// - a 64-wide output puts column n of n-tile m at π(m, n) = 16 (m / 2) + 4 (n / 2) + 2 (m % 2) + n % 2, so
//   that its C fragments are a row of 64 as above;
// - a 128-wide output (U, dU) keeps the natural order, and k-step j of a product over 128 columns reads
//   columns 8j + 2t and 8j + 2t + 1 as its columns t and t + 4: the C fragment (c0, c2, c1, c3) of n-tile j.
#include "tensor_core.cuh"
#include <algorithm>
#include <cuda_runtime.h>

namespace {
constexpr int D = 64, I = 128, Warps = 8, Tile = 16;
constexpr float Eps = 1e-5f;      // as in v3_cuda.cu
constexpr int Frags = 8 * 8 * 32; // float4 B fragments of a 64 × 128 or 128 × 64 weight

__device__ float rounded(float x) { return __uint_as_float(tf32(x)); }
__device__ int kappa(int s, int t) { return 16 * (s / 2) + 4 * t + 2 * (s % 2); }
__device__ int pi(int m, int n) { return 16 * (m / 2) + 4 * (n / 2) + 2 * (m % 2) + n % 2; }
__device__ float silu(float u) { return u / (1.f + expf(-u)); }
__device__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}

// The B fragments of a product over 64 columns (k-steps in κ order) with a 128-wide output in natural
// order, B(k, n) = W[k ldk + n ldn]: float4 [s][jp][lane] = (b0, b1) of n-tiles 2jp and 2jp + 1.
__device__ void stage_over64(float4 *S, const float *W, int ldk, int ldn) {
    for (int i = threadIdx.x; i < Frags; i += blockDim.x) {
        const int lane = i % 32, jp = i / 32 % 8, s = i / 256, k = kappa(s, lane % 4), n = 16 * jp + lane / 4;
        S[i] = make_float4(rounded(W[k * ldk + n * ldn]), rounded(W[(k + 1) * ldk + n * ldn]),
                           rounded(W[k * ldk + (n + 8) * ldn]), rounded(W[(k + 1) * ldk + (n + 8) * ldn]));
    }
}
// The B fragments of a product over 128 columns (k-step j: rows 8j + 2t, 8j + 2t + 1) with a 64-wide output
// in π order: float4 [j][mp][lane] = (b0, b1) of n-tiles 2mp and 2mp + 1.
__device__ void stage_over128(float4 *S, const float *W, int ldk, int ldn) {
    for (int i = threadIdx.x; i < Frags; i += blockDim.x) {
        const int lane = i % 32, mp = i / 32 % 4, j = i / 128, k = 8 * j + 2 * (lane % 4);
        const int n0 = pi(2 * mp, lane / 4), n1 = pi(2 * mp + 1, lane / 4);
        S[i] = make_float4(rounded(W[k * ldk + n0 * ldn]), rounded(W[(k + 1) * ldk + n0 * ldn]),
                           rounded(W[k * ldk + n1 * ldn]), rounded(W[(k + 1) * ldk + n1 * ldn]));
    }
}
// acc (16 n-tiles of a 128-wide output) += a B for k-step s of a product over 64 columns.
__device__ void over64(float (&acc)[16][4], const uint32_t (&a)[4], const float4 *S, int s, int lane) {
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
        const float4 b = S[(s * 8 + jp) * 32 + lane];
        mma(acc[2 * jp], a, __float_as_uint(b.x), __float_as_uint(b.y));
        mma(acc[2 * jp + 1], a, __float_as_uint(b.z), __float_as_uint(b.w));
    }
}
// acc (8 n-tiles of a 64-wide output) += a B for k-step j of a product over 128 columns.
__device__ void over128(float (&acc)[8][4], const uint32_t (&a)[4], const float4 *S, int j, int lane) {
#pragma unroll
    for (int mp = 0; mp < 4; ++mp) {
        const float4 b = S[(j * 4 + mp) * 32 + lane];
        mma(acc[2 * mp], a, __float_as_uint(b.x), __float_as_uint(b.y));
        mma(acc[2 * mp + 1], a, __float_as_uint(b.z), __float_as_uint(b.w));
    }
}
// The A fragment of k-step s over a row of 64, x[i][4q + e] = row g + 8i, column 16q + 4t + e.
__device__ void a_row(uint32_t (&a)[4], const float (&x)[2][16], int s) {
    const int c = 4 * (s / 2) + 2 * (s % 2);
    a[0] = tf32(x[0][c]), a[1] = tf32(x[1][c]), a[2] = tf32(x[0][c + 1]), a[3] = tf32(x[1][c + 1]);
}
// A C fragment (c0, c1, c2, c3) of a 128-wide output as the A fragment of a product over it.
__device__ void a_wide(uint32_t (&a)[4], float c0, float c1, float c2, float c3) {
    a[0] = tf32(c0), a[1] = tf32(c2), a[2] = tf32(c1), a[3] = tf32(c3);
}
// A 64-wide output in π order as rows of 64.
__device__ void as_rows(float (&x)[2][16], const float (&acc)[8][4]) {
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                x[i][4 * (m / 2) + 2 * (m % 2) + e] = acc[m][2 * i + e];
}
// Rows r0 + g, r0 + g + 8 of an [R, 64] array as rows of 64, zero from R on.
__device__ void load_rows(float (&x)[2][16], const float *X, long r0, long R, int g, int t) {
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
__device__ void store_rows(float *X, const float (&x)[2][16], long r0, long R, int g, int t) {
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
// The C fragments of a 128-wide output from and to rows r0 + g, r0 + g + 8 of an [R, 128] array.
__device__ void load_wide(float (&acc)[16][4], const float *X, long r0, long R, int g, int t) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const long r = r0 + g + 8 * i;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float2 v = r < R ? *reinterpret_cast<const float2 *>(X + r * I + 8 * j + 2 * t) : make_float2(0.f, 0.f);
            acc[j][2 * i] = v.x, acc[j][2 * i + 1] = v.y;
        }
    }
}
__device__ void store_wide(float *X, const float (&acc)[16][4], long r0, long R, int g, int t) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const long r = r0 + g + 8 * i;
        if (r < R)
#pragma unroll
            for (int j = 0; j < 16; ++j)
                *reinterpret_cast<float2 *>(X + r * I + 8 * j + 2 * t) = make_float2(acc[j][2 * i], acc[j][2 * i + 1]);
    }
}

// U = Y W_up and X' = Y + γ Dn r with Dn = silu(U) W_down and r = (mean Dn² + ε)^(-1/2).
__global__ void __launch_bounds__(Warps * 32, 1)
    ffn_forward(const float *__restrict__ Y, const float *__restrict__ Wup, const float *__restrict__ Wdown,
                float *__restrict__ U, float *__restrict__ Xout, long R, float gamma) {
    extern __shared__ float4 smem[];
    float4 *Bup = smem, *Bdown = smem + Frags;
    stage_over64(Bup, Wup, I, 1);
    stage_over128(Bdown, Wdown, D, 1);
    __syncthreads();
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const long stride = long(Tile) * gridDim.x * Warps;
    for (long r0 = Tile * (long(blockIdx.x) * Warps + threadIdx.x / 32); r0 < R; r0 += stride) {
        float y[2][16], u[16][4] = {}, dn[8][4] = {};
        load_rows(y, Y, r0, R, g, t);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t a[4];
            a_row(a, y, s);
            over64(u, a, Bup, s, lane);
        }
        store_wide(U, u, r0, R, g, t);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t a[4];
            a_wide(a, silu(u[j][0]), silu(u[j][1]), silu(u[j][2]), silu(u[j][3]));
            over128(dn, a, Bdown, j, lane);
        }
        float x[2][16];
        as_rows(x, dn);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float ss = 0;
#pragma unroll
            for (int c = 0; c < 16; ++c)
                ss = fmaf(x[i][c], x[i][c], ss);
            const float r = rsqrtf(quad_sum(ss) / D + Eps);
#pragma unroll
            for (int c = 0; c < 16; ++c)
                x[i][c] = y[i][c] + gamma * (x[i][c] * r);
        }
        store_rows(Xout, x, r0, R, g, t);
    }
}

// The backward pass: dX holds ∂L/∂X' and becomes ∂L/∂Y. Writes Su = silu(U), T = t = ∂L/∂Dn =
// γ (r ∂L/∂X' − Dn r³ (∂L/∂X'·Dn) / 64) and dU = (t W_downᵀ) σ(U) (1 + U (1 − σ(U))); ∂L/∂Y = ∂L/∂X' + dU W_upᵀ.
__global__ void __launch_bounds__(Warps * 32, 1)
    ffn_backward(const float *__restrict__ U, const float *__restrict__ Wup, const float *__restrict__ Wdown,
                 float *__restrict__ dX, float *__restrict__ Su, float *__restrict__ T, float *__restrict__ dU, long R,
                 float gamma) {
    extern __shared__ float4 smem[];
    float4 *Bdown = smem, *BdownT = smem + Frags, *BupT = smem + 2 * Frags;
    stage_over128(Bdown, Wdown, D, 1);
    stage_over64(BdownT, Wdown, 1, D);
    stage_over128(BupT, Wup, 1, I);
    __syncthreads();
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const long stride = long(Tile) * gridDim.x * Warps;
    for (long r0 = Tile * (long(blockIdx.x) * Warps + threadIdx.x / 32); r0 < R; r0 += stride) {
        float u[16][4], dn[8][4] = {};
        load_wide(u, U, r0, R, g, t);
        {
            float su[16][4];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    su[j][e] = silu(u[j][e]);
                uint32_t a[4];
                a_wide(a, su[j][0], su[j][1], su[j][2], su[j][3]);
                over128(dn, a, Bdown, j, lane);
            }
            store_wide(Su, su, r0, R, g, t);
        }
        float x[2][16], dx[2][16];
        as_rows(x, dn);
        load_rows(dx, dX, r0, R, g, t);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float ss = 0, dot = 0;
#pragma unroll
            for (int c = 0; c < 16; ++c)
                ss = fmaf(x[i][c], x[i][c], ss), dot = fmaf(dx[i][c], x[i][c], dot);
            const float r = rsqrtf(quad_sum(ss) / D + Eps), k = r * r * r * quad_sum(dot) / D;
#pragma unroll
            for (int c = 0; c < 16; ++c)
                x[i][c] = gamma * (r * dx[i][c] - x[i][c] * k);
        }
        store_rows(T, x, r0, R, g, t);
        float du[16][4] = {};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t a[4];
            a_row(a, x, s);
            over64(du, a, BdownT, s, lane);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float sg = 1.f / (1.f + expf(-u[j][e]));
                du[j][e] = du[j][e] * sg * (1.f + u[j][e] * (1.f - sg));
            }
        store_wide(dU, du, r0, R, g, t);
        float dy[8][4] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t a[4];
            a_wide(a, du[j][0], du[j][1], du[j][2], du[j][3]);
            over128(dy, a, BupT, j, lane);
        }
        as_rows(x, dy);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int c = 0; c < 16; ++c)
                x[i][c] += dx[i][c];
        store_rows(dX, x, r0, R, g, t);
    }
}

int multiprocessors() {
    static const int n = [] {
        int device = 0, count = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
        return count;
    }();
    return n;
}
// One block per multiprocessor, at most one warp per tile of rows.
int blocks_for(long R) { return int(std::min<long>(multiprocessors(), ((R + Tile - 1) / Tile + Warps - 1) / Warps)); }
} // namespace

bool v3_ffn_fits(int d, int inner) { return d == D && inner == I; }

void v3_ffn_forward(const float *Y, const float *Wup, const float *Wdown, float *U, float *Xout, long R, float gamma,
                    cudaStream_t stream) {
    constexpr int bytes = 2 * Frags * sizeof(float4);
    static const cudaError_t set = cudaFuncSetAttribute(ffn_forward, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    (void)set; // a failure shows at the launch
    if (R > 0)
        ffn_forward<<<blocks_for(R), Warps * 32, bytes, stream>>>(Y, Wup, Wdown, U, Xout, R, gamma);
}

void v3_ffn_backward(const float *U, const float *Wup, const float *Wdown, float *dX, float *Su, float *T, float *dU,
                     long R, float gamma, cudaStream_t stream) {
    constexpr int bytes = 3 * Frags * sizeof(float4);
    static const cudaError_t set = cudaFuncSetAttribute(ffn_backward, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    (void)set;
    if (R > 0)
        ffn_backward<<<blocks_for(R), Warps * 32, bytes, stream>>>(U, Wup, Wdown, dX, Su, T, dU, R, gamma);
}
