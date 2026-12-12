// The output of the forks of centi-v3-cuda on tensor cores, for width 64: the logits Z = X tableᵀ over the
// V = 272 tokens, their cross-entropy with the targets and its gradient, in one kernel. The cuBLAS product
// wrote Z and the cross-entropy kernel read it and wrote the gradient over it; here Z stays in registers, and
// only the gradient w (softmax(Z) − onehot) is written, w = wText for a text target, else wImage. A row
// without a target (−1) gets a zero gradient and no loss. The product is in TF32 with FP32 sums like cuBLAS's;
// the softmax follows the cross-entropy kernel of v3_cuda.cu. The layouts are those of row_products.cuh.
#include "row_products.cuh"
#include "v3_cuda.hpp"
#include <algorithm>
#include <cuda_runtime.h>

namespace {
using namespace rowmma;
using v3cuda::END_TEXT, v3cuda::TEXT, v3cuda::V;
constexpr int Warps = 8, Tile = 16, Pairs = V / 16;
static_assert(Pairs * 16 == V, "the tokens fill pairs of n-tiles");
constexpr int Frags = 8 * Pairs * 32; // float4 B fragments of tableᵀ

__device__ inline float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}

// dZ = w (softmax(X tableᵀ) − onehot(target)); the cross-entropies join sums[0] (text) and sums[1] (image).
__global__ void __launch_bounds__(Warps * 32, 1)
    logits_ce(const float *__restrict__ X, const float *__restrict__ table, const int *__restrict__ target,
              float *__restrict__ dZ, long R, float wText, float wImage, double *__restrict__ sums) {
    extern __shared__ float4 S[];
    __shared__ double part[2][Warps];
    stage_over64<Pairs>(S, table, 1, D);
    __syncthreads();
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const long stride = long(Tile) * gridDim.x * Warps;
    double loss[2] = {0, 0};
    for (long r0 = Tile * (long(blockIdx.x) * Warps + threadIdx.x / 32); r0 < R; r0 += stride) {
        float x[2][16], z[2 * Pairs][4] = {};
        load_rows(x, X, r0, R, g, t);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t a[4];
            a_row(a, x, s);
            over64<Pairs>(z, a, S, s, lane);
        }
        // Row g + 8i holds column 8j + 2t + e of Z in z[j][2i + e].
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const long r = r0 + g + 8 * i;
            const int goal = r < R ? target[r] : -1;
            float m = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2 * Pairs; ++j)
                m = fmaxf(m, fmaxf(z[j][2 * i], z[j][2 * i + 1]));
            m = quad_max(m);
            float e = 0, zt = 0;
#pragma unroll
            for (int j = 0; j < 2 * Pairs; ++j)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    zt = 8 * j + 2 * t + c == goal ? z[j][2 * i + c] : zt;
                    e += expf(z[j][2 * i + c] - m);
                }
            const float lse = m + logf(quad_sum(e));
            zt = quad_sum(zt);
            const bool text = TEXT < goal && goal < END_TEXT;
            const float w = goal < 0 ? 0.f : text ? wText : wImage;
#pragma unroll
            for (int j = 0; j < 2 * Pairs; ++j)
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    z[j][2 * i + c] = w * (expf(z[j][2 * i + c] - lse) - (8 * j + 2 * t + c == goal ? 1.f : 0.f));
            if (goal >= 0 && t == 0)
                loss[text ? 0 : 1] += lse - zt;
        }
        store_wide<2 * Pairs>(dZ, z, r0, R, g, t);
    }
    if (!sums)
        return;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        double v = loss[k];
        for (int o = 16; o > 0; o /= 2)
            v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0)
            part[k][threadIdx.x / 32] = v;
    }
    __syncthreads();
    if (threadIdx.x < 2) {
        double total = 0;
        for (int w = 0; w < Warps; ++w)
            total += part[threadIdx.x][w];
        if (total != 0)
            atomicAdd(sums + threadIdx.x, total);
    }
}

int blocks_for(long R) { return int(std::min<long>(multiprocessors(), ((R + Tile - 1) / Tile + Warps - 1) / Warps)); }
} // namespace

bool v3_logits_fits(int d) { return d == D; }

void v3_logits(const float *X, const float *table, const int *target, float *dZ, long R, float wText, float wImage,
               double *sums, cudaStream_t stream) {
    constexpr int bytes = Frags * sizeof(float4);
    static const cudaError_t set = cudaFuncSetAttribute(logits_ce, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    (void)set; // a failure shows at the launch
    if (R > 0)
        logits_ce<<<blocks_for(R), Warps * 32, bytes, stream>>>(X, table, target, dZ, R, wText, wImage, sums);
}
