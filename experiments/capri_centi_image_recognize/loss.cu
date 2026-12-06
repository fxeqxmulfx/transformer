// The two cross-entropies of every tile-decoder row, fused. For a row (one RGB byte position)
// with output cell c, the 256 pixel logits c . I_v (I: the normalized image rows) and the five
// control logits c . T_t (T: the normalized control rows) give
//   pixel   = lse(pixel logits) - c . I_byte
//   control = lse(control logits) - c . T_target
// both zero where the byte is Pad. No logit leaves the chip: a CTA takes 32 rows at a time,
// computes their pixel logits into shared memory, and one warp per row forms the softmaxes.
// The backward pass recomputes the logits, overwrites them with the logit gradients, and
// multiplies back: the cell gradients go out directly, and each CTA sums the table gradients
// over its rows in a fixed order into a partial row that the caller adds up.
#include "tile.cuh"
#include <cstdint>

namespace {
constexpr int D = 32, V = 256, Types = 5, Pad = 256;
constexpr int Rows = 32;                // rows per chunk
constexpr int K = V + 8;                // gradient columns: pixel, control, zero padding
constexpr int LC = D + 4, LG = K + 28;  // leading dimensions, both 4 modulo 32
constexpr int Partial = (V + Types) * D;
constexpr size_t Bytes = sizeof(float) * (Rows * LC + Rows * LG + Types * LC);

__device__ float warp_sum(float x) {
    for (int o = 16; o; o >>= 1)
        x += __shfl_xor_sync(Full, x, o);
    return x;
}
__device__ float warp_max(float x) {
    for (int o = 16; o; o >>= 1)
        x = fmaxf(x, __shfl_xor_sync(Full, x, o));
    return x;
}
// Rows first .. first + Rows - 1 of the cells into C (zero past M).
__device__ void load_cells(float *C, const float *cells, long first, long M) {
    for (int t = threadIdx.x; t < Rows * (D / 4); t += Threads) {
        const int r = t / (D / 4), c = 4 * (t % (D / 4));
        st4(C + r * LC + c, first + r < M ? ldg4(cells + (first + r) * D + c) : make_float4(0, 0, 0, 0));
    }
}
// Warp w takes rows w, w + 8, ... of the chunk: the softmax of the pixel logits in G and of the
// control logits, then either both losses or, in place of the logits in G, their gradients
// (pixel columns, then the control columns V .. V + 4 and zeros up to K).
template <bool Backward>
__device__ void softmax_rows(float *G, const float *C, const float *Ty, const int64_t *bytes, const float *grad,
                             float *loss, long first, long M, int target) {
    const int lane = threadIdx.x & 31;
    for (int r = threadIdx.x >> 5; r < Rows; r += Threads / 32) {
        const long row = first + r;
        const int y = row < M ? int(bytes[row]) : Pad;
        const bool valid = y != Pad;
        float *g = G + r * LG;
        float l[V / 32], mx = -INFINITY;
#pragma unroll
        for (int m = 0; m < V / 32; ++m) {
            l[m] = g[lane + 32 * m];
            mx = fmaxf(mx, l[m]);
        }
        mx = warp_max(mx);
        float s = 0;
#pragma unroll
        for (int m = 0; m < V / 32; ++m)
            s += __expf(l[m] - mx);
        const float lse = mx + logf(warp_sum(s));
        float lt = -INFINITY;
        if (lane < Types) {
            float acc[4] = {};
#pragma unroll
            for (int k = 0; k < D; k += 4) {
                const float4 c = ld4(C + r * LC + k), t = ld4(Ty + lane * LC + k);
                acc[0] = fmaf(c.x, t.x, acc[0]);
                acc[1] = fmaf(c.y, t.y, acc[1]);
                acc[2] = fmaf(c.z, t.z, acc[2]);
                acc[3] = fmaf(c.w, t.w, acc[3]);
            }
            lt = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        }
        const float mt = warp_max(lt);
        const float lset = mt + logf(warp_sum(lane < Types ? __expf(lt - mt) : 0.f));
        const float targetLogit = __shfl_sync(Full, lt, target);
        if (!Backward) {
            const float byteLogit = g[valid ? y : 0];
            if (lane == 0 && row < M) {
                loss[2 * row] = valid ? lse - byteLogit : 0.f;
                loss[2 * row + 1] = valid ? lset - targetLogit : 0.f;
            }
            continue;
        }
        const float gp = valid ? grad[2 * row] : 0.f, gt = valid ? grad[2 * row + 1] : 0.f;
        __syncwarp();
#pragma unroll
        for (int m = 0; m < V / 32; ++m) {
            const int v = lane + 32 * m;
            g[v] = gp * (__expf(l[m] - lse) - (v == y ? 1.f : 0.f));
        }
        if (lane < K - V)
            g[V + lane] = lane < Types ? gt * (__expf(lt - lset) - (lane == target ? 1.f : 0.f)) : 0.f;
    }
}
// Per row of `cells` [M][D]: the pixel and control losses into loss [M][2]. tableT is the
// transposed image table [D][V], types the control table [Types][D].
__global__ void __launch_bounds__(Threads)
    cell_loss_forward(const float *cells, const float *tableT, const float *types, const int64_t *bytes, float *loss,
                      long M, int target) {
    extern __shared__ float4 smem4[];
    float *C = reinterpret_cast<float *>(smem4), *G = C + Rows * LC, *Ty = G + Rows * LG;
    for (int t = threadIdx.x; t < Types * D; t += Threads)
        Ty[(t / D) * LC + t % D] = types[t];
    for (long chunk = blockIdx.x; chunk * Rows < M; chunk += gridDim.x) {
        const long first = chunk * Rows;
        load_cells(C, cells, first, M);
        __syncthreads();
        gemm<D, V, 4>(C, LC, tableT, 0, Rows, [&](int r, int c, float4 v) { st4(G + r * LG + c, v); });
        __syncthreads();
        softmax_rows<false>(G, C, Ty, bytes, nullptr, loss, first, M, target);
        __syncthreads();
    }
}
// Cell gradients dcells [M][D] and, per CTA, the partial [image rows V x D | control rows
// Types x D] of the table gradients, from the loss gradients grad [M][2]. all is [K][D]: the
// image rows, the control rows and zero rows.
__global__ void __launch_bounds__(Threads)
    cell_loss_backward(const float *cells, const float *tableT, const float *all, const float *types,
                       const int64_t *bytes, const float *grad, float *dcells, float *partial, long M, int target) {
    extern __shared__ float4 smem4[];
    float *C = reinterpret_cast<float *>(smem4), *G = C + Rows * LC, *Ty = G + Rows * LG;
    for (int t = threadIdx.x; t < Types * D; t += Threads)
        Ty[(t / D) * LC + t % D] = types[t];
    // This thread's share of the image-table gradient: values 8 cg .. 8 cg + 7, dimensions
    // 4 kg .. 4 kg + 3; threads below Types D also own one control-table entry.
    const int cg = threadIdx.x / 8, kg = threadIdx.x % 8;
    float acc[8][4] = {}, accType = 0;
    for (long chunk = blockIdx.x; chunk * Rows < M; chunk += gridDim.x) {
        const long first = chunk * Rows;
        load_cells(C, cells, first, M);
        __syncthreads();
        gemm<D, V, 4>(C, LC, tableT, 0, Rows, [&](int r, int c, float4 v) { st4(G + r * LG + c, v); });
        __syncthreads();
        softmax_rows<true>(G, C, Ty, bytes, grad, nullptr, first, M, target);
        __syncthreads();
        gemm<K, D, 1>(G, LG, all, 0, Rows, [&](int r, int c, float4 v) {
            if (first + r < M)
                st4(dcells + (first + r) * D + c, v);
        });
        for (int r = 0; r < Rows; ++r) {
            const float4 g0 = ld4(G + r * LG + 8 * cg), g1 = ld4(G + r * LG + 8 * cg + 4);
            const float4 c = ld4(C + r * LC + 4 * kg);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float a = lane4(g0, e), b = lane4(g1, e);
                acc[e][0] = fmaf(a, c.x, acc[e][0]);
                acc[e][1] = fmaf(a, c.y, acc[e][1]);
                acc[e][2] = fmaf(a, c.z, acc[e][2]);
                acc[e][3] = fmaf(a, c.w, acc[e][3]);
                acc[e + 4][0] = fmaf(b, c.x, acc[e + 4][0]);
                acc[e + 4][1] = fmaf(b, c.y, acc[e + 4][1]);
                acc[e + 4][2] = fmaf(b, c.z, acc[e + 4][2]);
                acc[e + 4][3] = fmaf(b, c.w, acc[e + 4][3]);
            }
        }
        if (threadIdx.x < Types * D)
            for (int r = 0; r < Rows; ++r)
                accType = fmaf(G[r * LG + V + threadIdx.x / D], C[r * LC + threadIdx.x % D], accType);
        __syncthreads();
    }
    float *mine = partial + size_t(blockIdx.x) * Partial;
#pragma unroll
    for (int e = 0; e < 8; ++e)
        st4(mine + (8 * cg + e) * D + 4 * kg, make_float4(acc[e][0], acc[e][1], acc[e][2], acc[e][3]));
    if (threadIdx.x < Types * D)
        mine[V * D + threadIdx.x] = accType;
}
template <typename Kernel> int grid(Kernel kernel, long M) {
    int device = 0, sms = 0, perSm = 0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Bytes)));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, kernel, Threads, Bytes));
    const long chunks = (M + Rows - 1) / Rows, most = long(sms) * (perSm > 0 ? perSm : 1);
    return int(chunks < most ? chunks : most);
}
} // namespace

bool centi_cell_loss_supported(int d) {
    return d == D;
}
// CTAs of the backward pass, which is the number of partial rows it writes, each of
// (256 + 5) d floats.
int centi_cell_loss_partials(long M) {
    return grid(cell_loss_backward, M);
}
void centi_cell_loss_forward(const float *cells, const float *tableT, const float *types, const int64_t *bytes,
                             float *loss, long M, int target, cudaStream_t stream) {
    if (M == 0)
        return;
    cell_loss_forward<<<grid(cell_loss_forward, M), Threads, Bytes, stream>>>(cells, tableT, types, bytes, loss, M,
                                                                              target);
    check(cudaGetLastError());
}
void centi_cell_loss_backward(const float *cells, const float *tableT, const float *all, const float *types,
                              const int64_t *bytes, const float *grad, float *dcells, float *partial, long M,
                              int target, cudaStream_t stream) {
    if (M == 0)
        return;
    cell_loss_backward<<<grid(cell_loss_backward, M), Threads, Bytes, stream>>>(cells, tableT, all, types, bytes,
                                                                                grad, dcells, partial, M, target);
    check(cudaGetLastError());
}
