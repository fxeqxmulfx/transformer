// The attention's output product of a block of centi-v3-cuda on tensor cores, for width 64:
// Y = X + γ rms(att W_O) and its backward pass, in TF32 with FP32 sums like the cuBLAS product it replaces.
// The forward kernel writes only Y; the backward kernel recomputes O = att W_O and writes the gradient t of
// O, which the weight gradient reads (that product stays in cuBLAS), and ∂L/∂att = t W_Oᵀ. att, X, Y, ∂L/∂Y,
// t and ∂L/∂att are rows of 64 in the layout of row_products.cuh.
#include "row_products.cuh"
#include <algorithm>
#include <cuda_runtime.h>

namespace {
using namespace rowmma;
constexpr int Warps = 8, Tile = 16, Frags = 8 * 4 * 32; // float4 B fragments of a 64 × 64 weight

// O = att W_O of rows r0 + g, r0 + g + 8 as rows of 64.
__device__ void output_rows(float (&o)[2][16], const float *att, const float4 *S, long r0, long R, int g, int t,
                            int lane) {
    float x[2][16], acc[8][4] = {};
    load_rows(x, att, r0, R, g, t);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint32_t a[4];
        a_row(a, x, s);
        into64(acc, a, S, s, lane);
    }
    as_rows(o, acc);
}

__global__ void __launch_bounds__(Warps * 32)
    out_forward(const float *__restrict__ att, const float *__restrict__ X, const float *__restrict__ W,
                float *__restrict__ Y, long R, float gamma) {
    __shared__ float4 S[Frags];
    stage_into64<8, true>(S, W, D, 1);
    __syncthreads();
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const long stride = long(Tile) * gridDim.x * Warps;
    for (long r0 = Tile * (long(blockIdx.x) * Warps + threadIdx.x / 32); r0 < R; r0 += stride) {
        float o[2][16], x[2][16];
        output_rows(o, att, S, r0, R, g, t, lane);
        load_rows(x, X, r0, R, g, t);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float ss = 0;
#pragma unroll
            for (int c = 0; c < 16; ++c)
                ss = fmaf(o[i][c], o[i][c], ss);
            const float r = rsqrtf(quad_sum(ss) / D + Eps);
#pragma unroll
            for (int c = 0; c < 16; ++c)
                o[i][c] = x[i][c] + gamma * (o[i][c] * r);
        }
        store_rows(Y, o, r0, R, g, t);
    }
}

// dY = ∂L/∂Y; T = t = γ (r dY − O r³ (dY·O) / 64), dAtt = t W_Oᵀ.
__global__ void __launch_bounds__(Warps * 32)
    out_backward(const float *__restrict__ att, const float *__restrict__ W, const float *__restrict__ dY,
                 float *__restrict__ T, float *__restrict__ dAtt, long R, float gamma) {
    __shared__ float4 S[Frags], St[Frags];
    stage_into64<8, true>(S, W, D, 1);
    stage_into64<8, true>(St, W, 1, D);
    __syncthreads();
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const long stride = long(Tile) * gridDim.x * Warps;
    for (long r0 = Tile * (long(blockIdx.x) * Warps + threadIdx.x / 32); r0 < R; r0 += stride) {
        float o[2][16], dy[2][16];
        output_rows(o, att, S, r0, R, g, t, lane);
        load_rows(dy, dY, r0, R, g, t);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float ss = 0, dot = 0;
#pragma unroll
            for (int c = 0; c < 16; ++c)
                ss = fmaf(o[i][c], o[i][c], ss), dot = fmaf(dy[i][c], o[i][c], dot);
            const float r = rsqrtf(quad_sum(ss) / D + Eps), k = r * r * r * quad_sum(dot) / D;
#pragma unroll
            for (int c = 0; c < 16; ++c)
                o[i][c] = gamma * (r * dy[i][c] - o[i][c] * k);
        }
        store_rows(T, o, r0, R, g, t);
        float acc[8][4] = {};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t a[4];
            a_row(a, o, s);
            into64(acc, a, St, s, lane);
        }
        as_rows(dy, acc);
        store_rows(dAtt, dy, r0, R, g, t);
    }
}

// As many blocks as stay resident together, at most one warp per tile of rows.
template <class Kernel> int blocks_for(Kernel kernel, long R) {
    int perSM = 1;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, Warps * 32, 0);
    return int(std::min<long>(long(std::max(perSM, 1)) * multiprocessors(), ((R + Tile - 1) / Tile + Warps - 1) / Warps));
}
} // namespace

bool v3_out_fits(int d) { return d == D; }

void v3_out_forward(const float *att, const float *X, const float *W, float *Y, long R, float gamma, cudaStream_t stream) {
    if (R > 0)
        out_forward<<<blocks_for(out_forward, R), Warps * 32, 0, stream>>>(att, X, W, Y, R, gamma);
}

void v3_out_backward(const float *att, const float *W, const float *dY, float *T, float *dAtt, long R, float gamma,
                     cudaStream_t stream) {
    if (R > 0)
        out_backward<<<blocks_for(out_backward, R), Warps * 32, 0, stream>>>(att, W, dY, T, dAtt, R, gamma);
}
