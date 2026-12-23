// q, k and v of rows of width 64 with four heads of 16 channels on tensor cores, and their backward pass:
// the product with W_qkv fused with the projection's tail of v5.cu (project_forward, project_backward),
// in TF32 with FP32 sums like the cuBLAS product it replaces. The forward kernel writes q, k and v heads
// first straight from X, q and k RMS-normalized per head, together (model_v3.md) or, with Separate, each over its
// own RMS (model_v4.md, model_v5.md), and rotated by θ, so W_qkv's output is not stored: the backward pass recomputes q, k, v from X the same way. The backward kernel recomputes W_qkv's
// output, turns dq, dk, dv into its gradient dp, which it writes for the weight gradient (that product stays
// in cuBLAS), adds dp W_qkvᵀ to ∂L/∂X and the gradient of δ to ddelta.
//
// W_qkv's output has 192 columns in the natural order of row_products.cuh: q, k and v of head h are the
// n-tile pairs h, 4 + h and 8 + h. Lane t holds bands 2t and 2t + 1 of a head in the first n-tile of a pair
// and their partners 8 + 2t and 9 + 2t in the second, so a rotation pair stays in its lane, and the four lanes
// of a quad hold the 32 values of a head's q and k whose RMS normalizes them.
#include "row_products.cuh"
#include <algorithm>
#include <cuda_runtime.h>

namespace {
using namespace rowmma;
constexpr int H = 4, DH = 16, Bands = DH / 2, Pairs = 12, Warps = 8, Tile = 16;
constexpr int ForwardFrags = 8 * Pairs * 32, BackwardFrags = 24 * 4 * 32; // float4 B fragments of W_qkv, W_qkvᵀ

// Row n = b R + r of a batch of sequences of R rows: where head 0 of its q, k and v starts (heads first,
// [B, H, R, DH]) and where its angles start ([R, Bands]).
struct Row {
    long head0;
    int angle;
    bool valid;
};
__device__ Row row_at(long n, long rows, int R) {
    Row w;
    w.valid = n < rows;
    const long m = w.valid ? n : 0, b = m / R;
    const int r = int(m % R);
    w.head0 = (b * H * R + r) * DH;
    w.angle = r * Bands;
    return w;
}
// The A fragments of rows r0 + g, r0 + g + 8 of X.
__device__ void x_fragments(uint32_t (&a)[8][4], const float *X, long r0, long rows, int g, int t) {
    float x[2][16];
    load_rows(x, X, r0, rows, g, t);
#pragma unroll
    for (int s = 0; s < 8; ++s)
        a_row(a[s], x, s);
}
// The six C fragments of head h of W_qkv's output: q low, q high, k low, k high, v low, v high.
__device__ void head_product(float (&c)[6][4], const uint32_t (&a)[8][4], const float4 *S, int h, int lane) {
#pragma unroll
    for (int x = 0; x < 6; ++x)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            c[x][e] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        pair_over64<Pairs>(c[0], c[1], a[s], S, s, h, lane);
        pair_over64<Pairs>(c[2], c[3], a[s], S, s, 4 + h, lane);
        pair_over64<Pairs>(c[4], c[5], a[s], S, s, 8 + h, lane);
    }
}
// (mean square of the head's q and k + ε)^(-1/2) for row g + 8i, as the scale of q (x) and of k (y); with
// Separate, that of q and that of k.
template <bool Separate> __device__ float2 head_inv(const float (&c)[6][4], int i) {
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int x = 0; x < 4; ++x) {
        float &s = ss[Separate ? x / 2 : 0];
        s = fmaf(c[x][2 * i], c[x][2 * i], fmaf(c[x][2 * i + 1], c[x][2 * i + 1], s));
    }
    if constexpr (Separate)
        return make_float2(rsqrtf(quad_sum(ss[0]) / DH + Eps), rsqrtf(quad_sum(ss[1]) / DH + Eps));
    const float inv = rsqrtf(quad_sum(ss[0]) / (2 * DH) + Eps);
    return make_float2(inv, inv);
}
__device__ void put2(float *p, float a, float b) { *reinterpret_cast<float2 *>(p) = make_float2(a, b); }
__device__ float2 get2(const float *p) { return *reinterpret_cast<const float2 *>(p); }

template <bool Separate>
__global__ void __launch_bounds__(Warps * 32)
    qkv_forward(const float *__restrict__ X, const float *__restrict__ W, const float *__restrict__ cosine,
                const float *__restrict__ sine, float *__restrict__ q, float *__restrict__ k, float *__restrict__ v,
                long rows, int R) {
    extern __shared__ float4 smem[];
    stage_over64<Pairs>(smem, W, 3 * D, 1);
    __syncthreads();
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const long stride = long(Tile) * gridDim.x * Warps;
    for (long r0 = Tile * (long(blockIdx.x) * Warps + threadIdx.x / 32); r0 < rows; r0 += stride) {
        uint32_t a[8][4];
        x_fragments(a, X, r0, rows, g, t);
        Row w[2];
        float2 cs[2], sn[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            w[i] = row_at(r0 + g + 8 * i, rows, R);
            cs[i] = get2(cosine + w[i].angle + 2 * t), sn[i] = get2(sine + w[i].angle + 2 * t);
        }
#pragma unroll 1
        for (int h = 0; h < H; ++h) {
            float c[6][4];
            head_product(c, a, smem, h, lane);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 inv = head_inv<Separate>(c, i);
                if (!w[i].valid)
                    continue;
                const float co[2] = {cs[i].x, cs[i].y}, si[2] = {sn[i].x, sn[i].y};
                float qo[2][2], ko[2][2]; // [low, high][e]
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float ql = c[0][2 * i + e], qh = c[1][2 * i + e], kl = c[2][2 * i + e], kh = c[3][2 * i + e];
                    qo[0][e] = (co[e] * ql - si[e] * qh) * inv.x, qo[1][e] = (si[e] * ql + co[e] * qh) * inv.x;
                    ko[0][e] = (co[e] * kl - si[e] * kh) * inv.y, ko[1][e] = (si[e] * kl + co[e] * kh) * inv.y;
                }
                const long o = w[i].head0 + long(h) * R * DH + 2 * t;
                put2(q + o, qo[0][0], qo[0][1]), put2(q + o + Bands, qo[1][0], qo[1][1]);
                put2(k + o, ko[0][0], ko[0][1]), put2(k + o + Bands, ko[1][0], ko[1][1]);
                put2(v + o, c[4][2 * i], c[4][2 * i + 1]), put2(v + o + Bands, c[5][2 * i], c[5][2 * i + 1]);
            }
        }
    }
}

// With q̂ = q inv and q' = Rot(θ) q̂: dq̂ = Rot(θ)ᵀ dq', dq = inv dq̂ + 2 q dss with
// dss = −inv³/(4 DH) Σ(dq̂ q + dk̂ k); with Separate, dss = −inv³/(2 DH) Σ dq̂ q of its own, and k alike.
// dδ_j += Σ (dq'_{j+B} q'_j − dq'_j q'_{j+B} + the same of k) θ_j.
template <bool Separate>
__global__ void __launch_bounds__(Warps * 32, 1)
    qkv_backward(const float *__restrict__ X, const float *__restrict__ W, const float *__restrict__ theta,
                 const float *__restrict__ cosine, const float *__restrict__ sine, const float *__restrict__ dq,
                 const float *__restrict__ dk, const float *__restrict__ dv, float *__restrict__ dX,
                 float *__restrict__ dp, float *__restrict__ ddelta, long rows, int R) {
    extern __shared__ float4 smem[];
    __shared__ float part[Warps][Bands];
    float4 *Bf = smem, *Bt = smem + ForwardFrags;
    stage_over64<Pairs>(Bf, W, 3 * D, 1);
    stage_into64<24>(Bt, W, 1, 3 * D);
    __syncthreads();
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const long stride = long(Tile) * gridDim.x * Warps;
    float dd[2] = {0.f, 0.f}; // dδ of bands 2t, 2t + 1
    for (long r0 = Tile * (long(blockIdx.x) * Warps + threadIdx.x / 32); r0 < rows; r0 += stride) {
        uint32_t a[8][4];
        x_fragments(a, X, r0, rows, g, t);
        Row w[2];
        float2 cs[2], sn[2], th[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            w[i] = row_at(r0 + g + 8 * i, rows, R);
            cs[i] = get2(cosine + w[i].angle + 2 * t), sn[i] = get2(sine + w[i].angle + 2 * t);
            th[i] = get2(theta + w[i].angle + 2 * t);
        }
        float acc[8][4] = {};
#pragma unroll 1
        for (int h = 0; h < H; ++h) {
            float c[6][4], p[6][4];
            head_product(c, a, Bf, h, lane);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 inv = head_inv<Separate>(c, i);
                const long o = w[i].head0 + long(h) * R * DH + 2 * t;
                const float2 zero = make_float2(0.f, 0.f);
                const bool on = w[i].valid;
                const float2 gq[2] = {on ? get2(dq + o) : zero, on ? get2(dq + o + Bands) : zero};
                const float2 gk[2] = {on ? get2(dk + o) : zero, on ? get2(dk + o + Bands) : zero};
                const float2 gv[2] = {on ? get2(dv + o) : zero, on ? get2(dv + o + Bands) : zero};
                const float co[2] = {cs[i].x, cs[i].y}, si[2] = {sn[i].x, sn[i].y}, an[2] = {th[i].x, th[i].y};
                float dql[2], dqh[2], dkl[2], dkh[2], sum[2] = {0.f, 0.f};
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float ql = c[0][2 * i + e], qh = c[1][2 * i + e], kl = c[2][2 * i + e], kh = c[3][2 * i + e];
                    const float gq1 = e ? gq[0].y : gq[0].x, gq2 = e ? gq[1].y : gq[1].x;
                    const float gk1 = e ? gk[0].y : gk[0].x, gk2 = e ? gk[1].y : gk[1].x;
                    dql[e] = co[e] * gq1 + si[e] * gq2, dqh[e] = co[e] * gq2 - si[e] * gq1;
                    dkl[e] = co[e] * gk1 + si[e] * gk2, dkh[e] = co[e] * gk2 - si[e] * gk1;
                    if constexpr (Separate)
                        sum[0] += dql[e] * ql + dqh[e] * qh, sum[1] += dkl[e] * kl + dkh[e] * kh;
                    else
                        sum[0] += dql[e] * ql + dqh[e] * qh + dkl[e] * kl + dkh[e] * kh;
                    const float q1 = (co[e] * ql - si[e] * qh) * inv.x, q2 = (si[e] * ql + co[e] * qh) * inv.x;
                    const float k1 = (co[e] * kl - si[e] * kh) * inv.y, k2 = (si[e] * kl + co[e] * kh) * inv.y;
                    dd[e] += on ? (gq2 * q1 - gq1 * q2 + gk2 * k1 - gk1 * k2) * an[e] : 0.f;
                }
                float2 dss;
                if constexpr (Separate)
                    dss = make_float2(-quad_sum(sum[0]) * inv.x * inv.x * inv.x / (2 * DH),
                                      -quad_sum(sum[1]) * inv.y * inv.y * inv.y / (2 * DH));
                else
                    dss.x = dss.y = -quad_sum(sum[0]) * inv.x * inv.x * inv.x / (4 * DH);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    p[0][2 * i + e] = fmaf(dql[e], inv.x, 2 * c[0][2 * i + e] * dss.x);
                    p[1][2 * i + e] = fmaf(dqh[e], inv.x, 2 * c[1][2 * i + e] * dss.x);
                    p[2][2 * i + e] = fmaf(dkl[e], inv.y, 2 * c[2][2 * i + e] * dss.y);
                    p[3][2 * i + e] = fmaf(dkh[e], inv.y, 2 * c[3][2 * i + e] * dss.y);
                }
                p[4][2 * i] = gv[0].x, p[4][2 * i + 1] = gv[0].y, p[5][2 * i] = gv[1].x, p[5][2 * i + 1] = gv[1].y;
            }
            // dp of head h to its six n-tiles of the rows, and dp Wᵀ, whose k-steps are those n-tiles, into acc.
            const int tiles[6] = {2 * h, 2 * h + 1, 8 + 2 * h, 9 + 2 * h, 16 + 2 * h, 17 + 2 * h};
#pragma unroll
            for (int i = 0; i < 2; ++i)
                if (w[i].valid)
#pragma unroll
                    for (int x = 0; x < 6; ++x)
                        put2(dp + (r0 + g + 8 * i) * 3 * D + 8 * tiles[x] + 2 * t, p[x][2 * i], p[x][2 * i + 1]);
#pragma unroll
            for (int x = 0; x < 6; ++x) {
                uint32_t pa[4];
                a_wide(pa, p[x][0], p[x][1], p[x][2], p[x][3]);
                into64(acc, pa, Bt, tiles[x], lane);
            }
        }
        float y[2][16], before[2][16];
        as_rows(y, acc);
        load_rows(before, dX, r0, rows, g, t);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int c = 0; c < 16; ++c)
                y[i][c] += before[i][c];
        store_rows(dX, y, r0, rows, g, t);
    }
    // dδ: the lanes of a band (same t) by shuffles, then the warps, then one atomic add per band and block.
#pragma unroll
    for (int e = 0; e < 2; ++e)
        for (int m = 4; m < 32; m *= 2)
            dd[e] += __shfl_xor_sync(0xffffffff, dd[e], m);
    if (g == 0)
        part[threadIdx.x / 32][2 * t] = dd[0], part[threadIdx.x / 32][2 * t + 1] = dd[1];
    __syncthreads();
    if (threadIdx.x < Bands) {
        float s = 0;
        for (int i = 0; i < Warps; ++i)
            s += part[i][threadIdx.x];
        atomicAdd(ddelta + threadIdx.x, s);
    }
}

// perSM blocks per multiprocessor, at most one warp per tile of rows.
int blocks_for(long rows, int perSM) {
    return int(std::min<long>(long(perSM) * multiprocessors(), ((rows + Tile - 1) / Tile + Warps - 1) / Warps));
}
template <bool Separate>
void forward(const float *X, const float *W, const float *cosine, const float *sine, float *q, float *k, float *v,
             long rows, int R, cudaStream_t stream) {
    constexpr int bytes = ForwardFrags * sizeof(float4); // 48 KB: two blocks per multiprocessor
    if (rows > 0)
        qkv_forward<Separate><<<blocks_for(rows, 2), Warps * 32, bytes, stream>>>(X, W, cosine, sine, q, k, v, rows, R);
}
template <bool Separate>
void backward(const float *X, const float *W, const float *theta, const float *cosine, const float *sine,
              const float *dq, const float *dk, const float *dv, float *dX, float *dp, float *ddelta, long rows, int R,
              cudaStream_t stream) {
    constexpr int bytes = (ForwardFrags + BackwardFrags) * sizeof(float4);
    static const cudaError_t set =
        cudaFuncSetAttribute(qkv_backward<Separate>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    (void)set; // a failure shows at the launch
    if (rows > 0)
        qkv_backward<Separate><<<blocks_for(rows, 1), Warps * 32, bytes, stream>>>(X, W, theta, cosine, sine, dq, dk, dv,
                                                                                   dX, dp, ddelta, rows, R);
}
} // namespace

bool v5_qkv_fits(int d, int heads) { return d == D && heads == H; }

void v5_qkv_forward(const float *X, const float *W, const float *cosine, const float *sine, float *q, float *k, float *v,
                    long rows, int R, bool separate, cudaStream_t stream) {
    (separate ? forward<true> : forward<false>)(X, W, cosine, sine, q, k, v, rows, R, stream);
}

void v5_qkv_backward(const float *X, const float *W, const float *theta, const float *cosine, const float *sine,
                     const float *dq, const float *dk, const float *dv, float *dX, float *dp, float *ddelta, long rows,
                     int R, bool separate, cudaStream_t stream) {
    (separate ? backward<true> : backward<false>)(X, W, theta, cosine, sine, dq, dk, dv, dX, dp, ddelta, rows, R, stream);
}
