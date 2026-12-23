// The feed-forward half of a block of centi-v3-cuda on tensor cores, for d = 64 and an inner width of 128:
// X' = Y + γ rms(f(Y W_up) W_down), f = silu or bounded-silu (activation.cuh), and its backward pass, in TF32 with FP32 sums like the cuBLAS
// products it replaces. Each direction is one kernel that keeps f(U), W_down's output and its RMS in
// registers. The forward pass writes U and X'; the backward pass recomputes W_down's output from U, writes
// ∂L/∂Y over ∂L/∂X', and writes the three arrays that the weight gradients read: f(U), the gradient t of
// W_down's output and the gradient dU of U. The layouts of rows and fragments are those of row_products.cuh:
// Y, X', ∂L/∂X' and t as rows of 64, U and dU as 128-wide outputs in natural order.
#include "activation.cuh"
#include "row_products.cuh"
#include <algorithm>
#include <cuda_runtime.h>

namespace {
using namespace rowmma;
constexpr int I = 128, Warps = 8, Tile = 16;
constexpr int Frags = 8 * 8 * 32; // float4 B fragments of a 64 × 128 or 128 × 64 weight

// U = Y W_up and X' = Y + γ Dn r with Dn = f(U) W_down and r = (mean Dn² + ε)^(-1/2).
template <bool Bounded>
__global__ void __launch_bounds__(Warps * 32, 1)
    ffn_forward(const float *__restrict__ Y, const float *__restrict__ Wup, const float *__restrict__ Wdown,
                float *__restrict__ U, float *__restrict__ Xout, long R, float gamma) {
    extern __shared__ float4 smem[];
    float4 *Bup = smem, *Bdown = smem + Frags;
    stage_over64<8>(Bup, Wup, I, 1);
    stage_into64<16>(Bdown, Wdown, D, 1);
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
            over64<8>(u, a, Bup, s, lane);
        }
        store_wide<16>(U, u, r0, R, g, t);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t a[4];
            a_wide(a, activate<Bounded>(u[j][0]), activate<Bounded>(u[j][1]), activate<Bounded>(u[j][2]),
                   activate<Bounded>(u[j][3]));
            into64(dn, a, Bdown, j, lane);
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

// The backward pass: dX holds ∂L/∂X' and becomes ∂L/∂Y. Writes Su = f(U), T = t = ∂L/∂Dn =
// γ (r ∂L/∂X' − Dn r³ (∂L/∂X'·Dn) / 64) and dU = (t W_downᵀ) f'(U); ∂L/∂Y = ∂L/∂X' + dU W_upᵀ.
template <bool Bounded>
__global__ void __launch_bounds__(Warps * 32, 1)
    ffn_backward(const float *__restrict__ U, const float *__restrict__ Wup, const float *__restrict__ Wdown,
                 float *__restrict__ dX, float *__restrict__ Su, float *__restrict__ T, float *__restrict__ dU, long R,
                 float gamma) {
    extern __shared__ float4 smem[];
    float4 *Bdown = smem, *BdownT = smem + Frags, *BupT = smem + 2 * Frags;
    stage_into64<16>(Bdown, Wdown, D, 1);
    stage_over64<8>(BdownT, Wdown, 1, D);
    stage_into64<16>(BupT, Wup, 1, I);
    __syncthreads();
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const long stride = long(Tile) * gridDim.x * Warps;
    for (long r0 = Tile * (long(blockIdx.x) * Warps + threadIdx.x / 32); r0 < R; r0 += stride) {
        float u[16][4], dn[8][4] = {};
        load_wide<16>(u, U, r0, R, g, t);
        {
            float su[16][4];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    su[j][e] = activate<Bounded>(u[j][e]);
                uint32_t a[4];
                a_wide(a, su[j][0], su[j][1], su[j][2], su[j][3]);
                into64(dn, a, Bdown, j, lane);
            }
            store_wide<16>(Su, su, r0, R, g, t);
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
            over64<8>(du, a, BdownT, s, lane);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                du[j][e] = activate_back<Bounded>(u[j][e], du[j][e]);
        store_wide<16>(dU, du, r0, R, g, t);
        float dy[8][4] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t a[4];
            a_wide(a, du[j][0], du[j][1], du[j][2], du[j][3]);
            into64(dy, a, BupT, j, lane);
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

// One block per multiprocessor, at most one warp per tile of rows.
int blocks_for(long R) { return int(std::min<long>(multiprocessors(), ((R + Tile - 1) / Tile + Warps - 1) / Warps)); }
template <bool Bounded>
void forward(const float *Y, const float *Wup, const float *Wdown, float *U, float *Xout, long R, float gamma,
             cudaStream_t stream) {
    constexpr int bytes = 2 * Frags * sizeof(float4);
    static const cudaError_t set =
        cudaFuncSetAttribute(ffn_forward<Bounded>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    (void)set; // a failure shows at the launch
    if (R > 0)
        ffn_forward<Bounded><<<blocks_for(R), Warps * 32, bytes, stream>>>(Y, Wup, Wdown, U, Xout, R, gamma);
}
template <bool Bounded>
void backward(const float *U, const float *Wup, const float *Wdown, float *dX, float *Su, float *T, float *dU, long R,
              float gamma, cudaStream_t stream) {
    constexpr int bytes = 3 * Frags * sizeof(float4);
    static const cudaError_t set =
        cudaFuncSetAttribute(ffn_backward<Bounded>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    (void)set;
    if (R > 0)
        ffn_backward<Bounded><<<blocks_for(R), Warps * 32, bytes, stream>>>(U, Wup, Wdown, dX, Su, T, dU, R, gamma);
}
} // namespace

bool v3_ffn_fits(int d, int inner) { return d == D && inner == I; }

void v3_ffn_forward(const float *Y, const float *Wup, const float *Wdown, float *U, float *Xout, long R, float gamma,
                    bool bounded, cudaStream_t stream) {
    (bounded ? forward<true> : forward<false>)(Y, Wup, Wdown, U, Xout, R, gamma, stream);
}

void v3_ffn_backward(const float *U, const float *Wup, const float *Wdown, float *dX, float *Su, float *T, float *dU,
                     long R, float gamma, bool bounded, cudaStream_t stream) {
    (bounded ? backward<true> : backward<false>)(U, Wup, Wdown, dX, Su, T, dU, R, gamma, stream);
}
