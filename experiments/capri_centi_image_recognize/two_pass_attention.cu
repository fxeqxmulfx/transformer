// Fused CUDA kernels of the two-pass model's attention (two_pass.hpp, rms_attention): one thread per
// query row reads its visible keys from shared memory twice, first for the RMS of its scores and
// their extremes, then for the softmax and the output. No score tensor is ever stored. The backward
// pass recomputes the scores: one kernel per query row (dq, ds, D) in one pass over its keys, one
// per key of a group (dk, dv of its own rows) and one per prefix key and chunk of groups (partial dkp,
// dvp, summed by the caller).
// Row p of group j sees the concatenated keys u < visible[j] + p + 1: the prefix, then its own rows.
// Groups of at most 96 rows take the grouped kernels further down, which give the same bits faster.
// Without cnt (null) the scores keep their scale and are divided by √DH, as in model_v4.md and model_v5.md, not by
// their RMS: s2 is then DH, a constant, and ds = 0.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

// Whether groups of at most 96 rows take the grouped kernels below; the checks turn it off to compare.
bool two_pass_attention_grouped = true;
// Whether groups of at most 96 rows of heads of 16 channels take the tensor-core kernels of two_pass_mma.cu,
// which round the operands of the products to TF32: off by default; centi-v3-cuda turns it on with TF32.
bool two_pass_attention_tensor = false;
bool two_pass_mma_fits(int dh, int P);
void two_pass_mma_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                          const float *gain, const float *lam, const float *cnt, const int *visible, int vis0, float *out,
                          float *lse, float *f, float *s2, int BH, int H, int T, int P, int Lp, int os,
                          cudaStream_t stream);
void two_pass_mma_backward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                           const float *lam, const float *cnt, const int *visible, int vis0, const float *out,
                           const float *dout, const float *lse, const float *f, const float *s2, float *dq, float *dk,
                           float *dv, float *ds, float *D, float *dgainPart, float *dkpPart, float *dvpPart, int chunks,
                           int BH, int H, int T, int P, int Lp, int os, cudaStream_t stream);
// Without cnt these groups take the one-pass kernels of flash_mma.cu, which write neither s2 nor ds.
void flash_mma_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                       const float *gain, const float *lam, const int *visible, int vis0, float *out, float *lse,
                       float *f, int BH, int H, int T, int P, int Lp, int os, cudaStream_t stream);
void flash_mma_backward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                        const float *lam, const int *visible, int vis0, const float *out, const float *dout,
                        const float *lse, const float *f, float *dq, float *dk, float *dv, float *D, float *dgainPart,
                        float *dkpPart, float *dvpPart, int chunks, int BH, int H, int T, int P, int Lp, int os,
                        cudaStream_t stream);

namespace {
constexpr int Rows = 96; // query rows or keys per block
constexpr int KT = 64;   // keys per shared tile
constexpr int RT = 32;   // query rows per shared tile of the key kernels
constexpr float Eps = 1e-5f;

struct Shapes {
    int H, T, P, Lp;
    int os; // floats from a row of out and dout to the next: DH heads first, H·DH in rows
};

// Where row p of group j of head bh starts in out and dout: heads first [B, H, T·P, DH] when os = DH, or
// in rows [B, T·P, H·DH], the layout of the matrix products, when os = H·DH.
template <int DH> __device__ size_t out_row(const Shapes &s, int bh, int j, int p) {
    const size_t r = size_t(j) * s.P + p;
    return s.os == DH ? (size_t(bh) * s.T * s.P + r) * DH
                      : (size_t(bh / s.H) * s.T * s.P + r) * s.os + size_t(bh % s.H) * DH;
}

template <int DH> struct Keys {
    const float *own, *pre; // [P][DH] of this group, [Lp][DH] of this (b, h)
    int vis;
    __device__ const float *row(int u) const { return u < vis ? pre + size_t(u) * DH : own + size_t(u - vis) * DH; }
};

// Load keys t0 .. t0 + KT (below n) of k and, when V is set, of v into shared memory.
template <int DH, bool V>
__device__ void load_tile(float (*Ks)[DH], float (*Vs)[DH], const Keys<DH> &k, const Keys<DH> &v, int t0, int n) {
    for (int i = threadIdx.x; i < KT * DH; i += blockDim.x) {
        const int uu = i / DH, d = i % DH, u = t0 + uu;
        const bool in = u < n;
        Ks[uu][d] = in ? k.row(u)[d] : 0.f;
        if (V)
            Vs[uu][d] = in ? v.row(u)[d] : 0.f;
    }
}

template <int DH> __device__ float dot(const float (&a)[DH], const float *b) {
    float r = 0;
#pragma unroll
    for (int d = 0; d < DH; ++d)
        r = fmaf(a[d], b[d], r);
    return r;
}

template <int DH>
__global__ void __launch_bounds__(Rows) forward_kernel(const float *__restrict__ q, const float *__restrict__ k,
                                                       const float *__restrict__ v, const float *__restrict__ kp,
                                                       const float *__restrict__ vp, const float *__restrict__ gain,
                                                       const float *__restrict__ lam, const float *__restrict__ cnt,
                                                       const int *__restrict__ visible, int vis0, float *__restrict__ out,
                                                       float *__restrict__ lse, float *__restrict__ fo,
                                                       float *__restrict__ s2o, Shapes s) {
    __shared__ float Ks[KT][DH], Vs[KT][DH];
    const int j = blockIdx.y, bh = blockIdx.x, p = blockIdx.z * Rows + threadIdx.x;
    const int vis = visible ? visible[j] : vis0;
    const bool valid = p < s.P;
    const int nBlock = vis + min(s.P, int(blockIdx.z + 1) * Rows), nRow = valid ? vis + p + 1 : 0;
    const size_t group = size_t(bh) * s.T + j, row = group * s.P + (valid ? p : 0);
    const Keys<DH> keys{k + group * s.P * DH, kp + size_t(bh) * s.Lp * DH, vis};
    const Keys<DH> vals{v + group * s.P * DH, vp + size_t(bh) * s.Lp * DH, vis};
    float qr[DH];
#pragma unroll
    for (int d = 0; d < DH; ++d)
        qr[d] = valid ? q[row * DH + d] : 0.f;
    float sum = 0, rmax = -INFINITY, rmin = INFINITY;
    for (int t0 = 0; t0 < nBlock; t0 += KT) {
        load_tile<DH, false>(Ks, Vs, keys, vals, t0, nBlock);
        __syncthreads();
        const int n = min(KT, nRow - t0);
        for (int uu = 0; uu < n; ++uu) {
            const float r = dot<DH>(qr, Ks[uu]);
            sum = fmaf(r, r, sum);
            rmax = fmaxf(rmax, r);
            rmin = fminf(rmin, r);
        }
        __syncthreads();
    }
    float s2 = 1, f = 0, m = 0;
    if (valid) {
        const int at = j * s.P + p;
        s2 = cnt ? sum / cnt[at] + Eps : float(DH);
        f = gain[bh % s.H] * lam[at] / sqrtf(s2);
        m = f >= 0 ? f * rmax : f * rmin;
    }
    float acc[DH] = {};
    float den = 0;
    for (int t0 = 0; t0 < nBlock; t0 += KT) {
        load_tile<DH, true>(Ks, Vs, keys, vals, t0, nBlock);
        __syncthreads();
        const int n = min(KT, nRow - t0);
        for (int uu = 0; uu < n; ++uu) {
            const float e = expf(f * dot<DH>(qr, Ks[uu]) - m);
            den += e;
#pragma unroll
            for (int d = 0; d < DH; ++d)
                acc[d] = fmaf(e, Vs[uu][d], acc[d]);
        }
        __syncthreads();
    }
    if (valid) {
#pragma unroll
        for (int d = 0; d < DH; ++d)
            out[out_row<DH>(s, bh, j, p) + d] = acc[d] / den;
        lse[row] = m + logf(den);
        fo[row] = f;
        s2o[row] = s2;
    }
}

// dq of each query row, with ds = ∂L/∂s and D = do·o stored for the key kernels, and the row's
// gain gradient summed per block. f = g λ (s/n + ε)^(-1/2), so ∂f/∂s = -f / (2 n s2).
template <int DH>
__global__ void __launch_bounds__(Rows) rows_kernel(const float *__restrict__ q, const float *__restrict__ k,
                                                    const float *__restrict__ v, const float *__restrict__ kp,
                                                    const float *__restrict__ vp, const float *__restrict__ lam,
                                                    const float *__restrict__ cnt, const int *__restrict__ visible,
                                                    int vis0, const float *__restrict__ out,
                                                    const float *__restrict__ dout, const float *__restrict__ lse,
                                                    const float *__restrict__ fo, const float *__restrict__ s2o,
                                                    float *__restrict__ dq, float *__restrict__ dsOut,
                                                    float *__restrict__ DOut, float *__restrict__ dgainPart, Shapes s) {
    __shared__ float Ks[KT][DH], Vs[KT][DH];
    __shared__ float partial[Rows / 32];
    const int j = blockIdx.y, bh = blockIdx.x, p = blockIdx.z * Rows + threadIdx.x;
    const int vis = visible ? visible[j] : vis0;
    const bool valid = p < s.P;
    const int nBlock = vis + min(s.P, int(blockIdx.z + 1) * Rows), nRow = valid ? vis + p + 1 : 0;
    const size_t group = size_t(bh) * s.T + j, row = group * s.P + (valid ? p : 0);
    const Keys<DH> keys{k + group * s.P * DH, kp + size_t(bh) * s.Lp * DH, vis};
    const Keys<DH> vals{v + group * s.P * DH, vp + size_t(bh) * s.Lp * DH, vis};
    float qr[DH], dor[DH];
    float D = 0;
#pragma unroll
    for (int d = 0; d < DH; ++d) {
        qr[d] = valid ? q[row * DH + d] : 0.f;
        dor[d] = valid ? dout[out_row<DH>(s, bh, j, p) + d] : 0.f;
        D = fmaf(dor[d], valid ? out[out_row<DH>(s, bh, j, p) + d] : 0.f, D);
    }
    const float l = valid ? lse[row] : 0.f, f = valid ? fo[row] : 0.f, s2 = valid ? s2o[row] : 1.f;
    // dq = Σ dr k with dr = f a (da - D) + 2 ds r, and ds needs df over every key first: one pass
    // gathers Σ a (da - D) k and Σ r k apart and combines them once ds is known.
    float df = 0, soft[DH] = {}, raw[DH] = {};
    for (int t0 = 0; t0 < nBlock; t0 += KT) {
        load_tile<DH, true>(Ks, Vs, keys, vals, t0, nBlock);
        __syncthreads();
        const int n = min(KT, nRow - t0);
        for (int uu = 0; uu < n; ++uu) {
            const float r = dot<DH>(qr, Ks[uu]);
            const float w = expf(f * r - l) * (dot<DH>(dor, Vs[uu]) - D);
            df = fmaf(r, w, df);
#pragma unroll
            for (int d = 0; d < DH; ++d) {
                soft[d] = fmaf(w, Ks[uu][d], soft[d]);
                raw[d] = fmaf(r, Ks[uu][d], raw[d]);
            }
        }
        __syncthreads();
    }
    const int at = j * s.P + (valid ? p : 0);
    const float ds = valid && cnt ? -df * f / (2 * cnt[at] * s2) : 0.f;
    float dqr[DH];
#pragma unroll
    for (int d = 0; d < DH; ++d)
        dqr[d] = fmaf(f, soft[d], 2 * ds * raw[d]);
    float g = valid ? df * lam[at] / sqrtf(s2) : 0.f;
    if (valid) {
#pragma unroll
        for (int d = 0; d < DH; ++d)
            dq[row * DH + d] = dqr[d];
        dsOut[row] = ds;
        DOut[row] = D;
    }
    for (int o = 16; o > 0; o /= 2)
        g += __shfl_down_sync(0xffffffff, g, o);
    if (threadIdx.x % 32 == 0)
        partial[threadIdx.x / 32] = g;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0;
        for (int w = 0; w < Rows / 32; ++w)
            total += partial[w];
        dgainPart[(size_t(bh) * s.T + j) * gridDim.z + blockIdx.z] = total;
    }
}

// The query rows a key kernel reads, RT at a time: q, do and the row scalars f, lse, D, ds.
template <int DH> struct RowTile {
    float q[RT][DH], g[RT][DH], f[RT], l[RT], D[RT], ds[RT];
    // g0: rows gs floats apart.
    __device__ void load(const float *q0, const float *g0, int gs, const float *f0, const float *l0, const float *D0,
                         const float *ds0, int n) {
        for (int i = threadIdx.x; i < RT * DH; i += blockDim.x) {
            const int r = i / DH, d = i % DH;
            q[r][d] = r < n ? q0[size_t(r) * DH + d] : 0.f;
            g[r][d] = r < n ? g0[size_t(r) * gs + d] : 0.f;
        }
        for (int r = threadIdx.x; r < RT; r += blockDim.x) {
            f[r] = r < n ? f0[r] : 0.f;
            l[r] = r < n ? l0[r] : 0.f;
            D[r] = r < n ? D0[r] : 0.f;
            ds[r] = r < n ? ds0[r] : 0.f;
        }
    }
    // Add row r's contributions to the gradients of key kr and value vr.
    __device__ void add(int r, const float (&kr)[DH], const float (&vr)[DH], float (&dk)[DH], float (&dv)[DH]) const {
        float rr = 0, da = 0;
#pragma unroll
        for (int d = 0; d < DH; ++d) {
            rr = fmaf(q[r][d], kr[d], rr);
            da = fmaf(g[r][d], vr[d], da);
        }
        const float a = expf(f[r] * rr - l[r]);
        const float dr = fmaf(f[r] * a, da - D[r], 2 * ds[r] * rr);
#pragma unroll
        for (int d = 0; d < DH; ++d) {
            dk[d] = fmaf(dr, q[r][d], dk[d]);
            dv[d] = fmaf(a, g[r][d], dv[d]);
        }
    }
};

// dk and dv of the own rows of each group: key kk is read by rows p ≥ kk.
template <int DH>
__global__ void __launch_bounds__(Rows) own_kernel(const float *__restrict__ q, const float *__restrict__ k,
                                                   const float *__restrict__ v, const float *__restrict__ dout,
                                                   const float *__restrict__ lse, const float *__restrict__ fo,
                                                   const float *__restrict__ Dbuf, const float *__restrict__ dsbuf,
                                                   float *__restrict__ dk, float *__restrict__ dv, Shapes s) {
    __shared__ RowTile<DH> tile;
    const int j = blockIdx.y, bh = blockIdx.x, kk = blockIdx.z * Rows + threadIdx.x;
    const bool valid = kk < s.P;
    const size_t group = size_t(bh) * s.T + j, base = group * s.P;
    float kr[DH], vr[DH], dkr[DH] = {}, dvr[DH] = {};
#pragma unroll
    for (int d = 0; d < DH; ++d) {
        kr[d] = valid ? k[(base + kk) * DH + d] : 0.f;
        vr[d] = valid ? v[(base + kk) * DH + d] : 0.f;
    }
    for (int p0 = blockIdx.z * Rows; p0 < s.P; p0 += RT) {
        const int n = min(RT, s.P - p0);
        tile.load(q + (base + p0) * DH, dout + out_row<DH>(s, bh, j, p0), s.os, fo + base + p0, lse + base + p0,
                  Dbuf + base + p0, dsbuf + base + p0, n);
        __syncthreads();
        if (valid)
            for (int r = max(0, kk - p0); r < n; ++r)
                tile.add(r, kr, vr, dkr, dvr);
        __syncthreads();
    }
    if (valid)
#pragma unroll
        for (int d = 0; d < DH; ++d) {
            dk[(base + kk) * DH + d] = dkr[d];
            dv[(base + kk) * DH + d] = dvr[d];
        }
}

// Partial dkp and dvp of prefix key u over the groups of chunk c: group j reads u < visible[j].
template <int DH>
__global__ void __launch_bounds__(Rows) prefix_kernel(const float *__restrict__ q, const float *__restrict__ kp,
                                                      const float *__restrict__ vp, const float *__restrict__ dout,
                                                      const float *__restrict__ lse, const float *__restrict__ fo,
                                                      const float *__restrict__ Dbuf, const float *__restrict__ dsbuf,
                                                      const int *__restrict__ visible, int vis0,
                                                      float *__restrict__ dkPart, float *__restrict__ dvPart,
                                                      int groupsPerChunk, Shapes s) {
    __shared__ RowTile<DH> tile;
    const int c = blockIdx.y, bh = blockIdx.x, u0 = blockIdx.z * Rows, u = u0 + threadIdx.x;
    const bool valid = u < s.Lp;
    float kr[DH], vr[DH], dkr[DH] = {}, dvr[DH] = {};
#pragma unroll
    for (int d = 0; d < DH; ++d) {
        kr[d] = valid ? kp[(size_t(bh) * s.Lp + u) * DH + d] : 0.f;
        vr[d] = valid ? vp[(size_t(bh) * s.Lp + u) * DH + d] : 0.f;
    }
    const int j1 = min(s.T, (c + 1) * groupsPerChunk);
    for (int j = c * groupsPerChunk; j < j1; ++j) {
        const int vis = visible ? visible[j] : vis0;
        if (vis <= u0)
            continue;
        const size_t base = (size_t(bh) * s.T + j) * s.P;
        for (int p0 = 0; p0 < s.P; p0 += RT) {
            const int n = min(RT, s.P - p0);
            tile.load(q + (base + p0) * DH, dout + out_row<DH>(s, bh, j, p0), s.os, fo + base + p0, lse + base + p0,
                      Dbuf + base + p0, dsbuf + base + p0, n);
            __syncthreads();
            if (valid && u < vis)
                for (int r = 0; r < n; ++r)
                    tile.add(r, kr, vr, dkr, dvr);
            __syncthreads();
        }
    }
    if (valid) {
        const size_t at = ((size_t(c) * gridDim.x + bh) * s.Lp + u) * DH;
#pragma unroll
        for (int d = 0; d < DH; ++d) {
            dkPart[at + d] = dkr[d];
            dvPart[at + d] = dvr[d];
        }
    }
}

// The grouped kernels serve groups of at most G·32 rows (the 81 of a tile). One warp takes one group, and
// lane l holds its rows (or keys) l, l + S, …, l + (G − 1)·S with S = ⌈P / G⌉: each key or row read from
// shared memory then serves G of them, where the kernels above served one, and the triangle of a group's
// own keys spreads evenly over the lanes. The keys (rows) are swept in ranges over which a fixed number of
// slots is live, so a slot that no row of the warp needs costs nothing, and the live slots run without
// branches: a lane whose row does not read a key adds exact zeros. A row reads a prefix of the keys (a key
// is read by a suffix of the rows) and none of the sums is ever −0, so these zeros change no bit. Every row
// and key runs the arithmetic of the kernels above in the same order, and both give the same bits.
constexpr int G = 3;   // rows or keys per lane
constexpr int GW = 4;  // warps, hence groups, per block
constexpr int GT = 32; // keys or rows per tile of a warp
static_assert(G == 3, "the sweeps below have three ranges");
template <int N> using Const = std::integral_constant<int, N>;

template <int DH> __device__ void copy_row(float *dst, const float *src) {
#pragma unroll
    for (int c = 0; c < DH; c += 4)
        *reinterpret_cast<float4 *>(dst + c) = *reinterpret_cast<const float4 *>(src + c);
}
template <int DH> __device__ void read_row(float (&r)[DH], const float *src) {
#pragma unroll
    for (int c = 0; c < DH; c += 4) {
        const float4 x = *reinterpret_cast<const float4 *>(src + c);
        r[c] = x.x, r[c + 1] = x.y, r[c + 2] = x.z, r[c + 3] = x.w;
    }
}

// r[i] = dot(a[i], b) for the slots i ≥ From, each summed in dot's order, the slots interleaved so that
// their chains of fmaf overlap.
template <int From, int DH> __device__ void dots(float (&r)[G], const float (&a)[G][DH], const float *b) {
#pragma unroll
    for (int i = From; i < G; ++i)
        r[i] = 0;
#pragma unroll
    for (int d = 0; d < DH; ++d) {
        const float x = b[d];
#pragma unroll
        for (int i = From; i < G; ++i)
            r[i] = fmaf(a[i][d], x, r[i]);
    }
}

// Keys t0 … t0 + m of a warp's tile, m = min(GT, n − t0), handed to step(Const<i>, u, uu) so that slots
// i … G − 1 are live for u < last[i] and only slot G − 1 at the end (last is nondecreasing).
template <class Step> __device__ void sweep_keys(int t0, int n, const int (&last)[G], Step &&step) {
    const int m = min(GT, n - t0);
    int uu = 0;
    for (; uu < min(m, last[0] - t0); ++uu)
        step(Const<0>{}, t0 + uu, uu);
    for (; uu < min(m, last[1] - t0); ++uu)
        step(Const<1>{}, t0 + uu, uu);
    for (; uu < m; ++uu)
        step(Const<2>{}, t0 + uu, uu);
}

template <int DH>
__global__ void __launch_bounds__(GW * 32) forward_grouped(const float *__restrict__ q, const float *__restrict__ k,
                                                         const float *__restrict__ v, const float *__restrict__ kp,
                                                         const float *__restrict__ vp, const float *__restrict__ gain,
                                                         const float *__restrict__ lam, const float *__restrict__ cnt,
                                                         const int *__restrict__ visible, int vis0,
                                                         float *__restrict__ out, float *__restrict__ lse,
                                                         float *__restrict__ fo, float *__restrict__ s2o, Shapes s,
                                                         int groups) {
    __shared__ __align__(16) float Ks[GW][GT][DH], Vs[GW][GT][DH];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = blockIdx.x * GW + w;
    if (g >= groups)
        return;
    const int bh = g / s.T, j = g % s.T, vis = visible ? visible[j] : vis0, S = (s.P + G - 1) / G, n = vis + s.P;
    const Keys<DH> keys{k + size_t(g) * s.P * DH, kp + size_t(bh) * s.Lp * DH, vis};
    const Keys<DH> vals{v + size_t(g) * s.P * DH, vp + size_t(bh) * s.Lp * DH, vis};
    float qr[G][DH];
    int nRow[G], last[G]; // keys that row i reads, and that some row of slot i reads (the same over the warp)
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const int p = lane + S * i;
        const bool valid = lane < S && p < s.P;
        nRow[i] = valid ? vis + p + 1 : 0;
        last[i] = vis + min(s.P, S * (i + 1));
#pragma unroll
        for (int d = 0; d < DH; ++d)
            qr[i][d] = valid ? q[(size_t(g) * s.P + p) * DH + d] : 0.f;
    }
    float sum[G], rmax[G], rmin[G];
#pragma unroll
    for (int i = 0; i < G; ++i)
        sum[i] = 0, rmax[i] = -INFINITY, rmin[i] = INFINITY;
    for (int t0 = 0; t0 < n; t0 += GT) {
        if (t0 + lane < n)
            copy_row<DH>(Ks[w][lane], keys.row(t0 + lane));
        __syncwarp();
        sweep_keys(t0, n, last, [&](auto from, int u, int uu) {
            constexpr int F = decltype(from)::value;
            float kr[DH], r[G];
            read_row<DH>(kr, Ks[w][uu]);
            dots<F>(r, qr, kr);
#pragma unroll
            for (int i = F; i < G; ++i) {
                const bool on = u < nRow[i];
                const float x = on ? r[i] : 0.f;
                sum[i] = fmaf(x, x, sum[i]);
                rmax[i] = fmaxf(rmax[i], on ? r[i] : -INFINITY);
                rmin[i] = fminf(rmin[i], on ? r[i] : INFINITY);
            }
        });
        __syncwarp();
    }
    float s2[G], f[G], mx[G];
#pragma unroll
    for (int i = 0; i < G; ++i) {
        s2[i] = 1, f[i] = 0, mx[i] = 0;
        if (nRow[i] > 0) {
            const int at = j * s.P + lane + S * i;
            s2[i] = cnt ? sum[i] / cnt[at] + Eps : float(DH);
            f[i] = gain[bh % s.H] * lam[at] / sqrtf(s2[i]);
            mx[i] = f[i] >= 0 ? f[i] * rmax[i] : f[i] * rmin[i];
        }
    }
    float acc[G][DH] = {}, den[G] = {};
    for (int t0 = 0; t0 < n; t0 += GT) {
        if (t0 + lane < n) {
            copy_row<DH>(Ks[w][lane], keys.row(t0 + lane));
            copy_row<DH>(Vs[w][lane], vals.row(t0 + lane));
        }
        __syncwarp();
        sweep_keys(t0, n, last, [&](auto from, int u, int uu) {
            constexpr int F = decltype(from)::value;
            float kr[DH], vr[DH], r[G];
            read_row<DH>(kr, Ks[w][uu]);
            read_row<DH>(vr, Vs[w][uu]);
            dots<F>(r, qr, kr);
#pragma unroll
            for (int i = F; i < G; ++i) {
                const float e = u < nRow[i] ? expf(f[i] * r[i] - mx[i]) : 0.f;
                den[i] += e;
#pragma unroll
                for (int d = 0; d < DH; ++d)
                    acc[i][d] = fmaf(e, vr[d], acc[i][d]);
            }
        });
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < G; ++i)
        if (nRow[i] > 0) {
            const size_t row = size_t(g) * s.P + lane + S * i;
#pragma unroll
            for (int d = 0; d < DH; ++d)
                out[out_row<DH>(s, bh, j, lane + S * i) + d] = acc[i][d] / den[i];
            lse[row] = mx[i] + logf(den[i]);
            fo[row] = f[i];
            s2o[row] = s2[i];
        }
}

// dq, ds and D of each row as rows_kernel computes them. The gain gradient of a group is summed over
// its rows in rows_kernel's order: a tree over each 32 rows, then the three trees in turn.
template <int DH>
__global__ void __launch_bounds__(GW * 32) rows_grouped(const float *__restrict__ q, const float *__restrict__ k,
                                                      const float *__restrict__ v, const float *__restrict__ kp,
                                                      const float *__restrict__ vp, const float *__restrict__ lam,
                                                      const float *__restrict__ cnt, const int *__restrict__ visible,
                                                      int vis0, const float *__restrict__ out,
                                                      const float *__restrict__ dout, const float *__restrict__ lse,
                                                      const float *__restrict__ fo, const float *__restrict__ s2o,
                                                      float *__restrict__ dq, float *__restrict__ dsOut,
                                                      float *__restrict__ DOut, float *__restrict__ dgainPart, Shapes s,
                                                      int groups) {
    __shared__ __align__(16) float Ks[GW][GT][DH], Vs[GW][GT][DH];
    __shared__ float gains[GW][Rows];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = blockIdx.x * GW + w;
    if (g >= groups)
        return;
    const int bh = g / s.T, j = g % s.T, vis = visible ? visible[j] : vis0, S = (s.P + G - 1) / G, n = vis + s.P;
    const Keys<DH> keys{k + size_t(g) * s.P * DH, kp + size_t(bh) * s.Lp * DH, vis};
    const Keys<DH> vals{v + size_t(g) * s.P * DH, vp + size_t(bh) * s.Lp * DH, vis};
    float qr[G][DH], dor[G][DH], D[G], l[G], f[G], s2[G];
    int nRow[G], last[G];
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const int p = lane + S * i;
        const bool valid = lane < S && p < s.P;
        const size_t row = size_t(g) * s.P + (valid ? p : 0), o = out_row<DH>(s, bh, j, valid ? p : 0);
        nRow[i] = valid ? vis + p + 1 : 0;
        last[i] = vis + min(s.P, S * (i + 1));
        D[i] = 0;
#pragma unroll
        for (int d = 0; d < DH; ++d) {
            qr[i][d] = valid ? q[row * DH + d] : 0.f;
            dor[i][d] = valid ? dout[o + d] : 0.f;
            D[i] = fmaf(dor[i][d], valid ? out[o + d] : 0.f, D[i]);
        }
        l[i] = valid ? lse[row] : 0.f, f[i] = valid ? fo[row] : 0.f, s2[i] = valid ? s2o[row] : 1.f;
    }
    float df[G] = {}, soft[G][DH] = {}, raw[G][DH] = {};
    for (int t0 = 0; t0 < n; t0 += GT) {
        if (t0 + lane < n) {
            copy_row<DH>(Ks[w][lane], keys.row(t0 + lane));
            copy_row<DH>(Vs[w][lane], vals.row(t0 + lane));
        }
        __syncwarp();
        sweep_keys(t0, n, last, [&](auto from, int u, int uu) {
            constexpr int F = decltype(from)::value;
            float kr[DH], r[G], da[G];
            read_row<DH>(kr, Ks[w][uu]);
            dots<F>(r, qr, kr);
            dots<F>(da, dor, Vs[w][uu]);
#pragma unroll
            for (int i = F; i < G; ++i) {
                const bool on = u < nRow[i];
                const float wt = on ? expf(f[i] * r[i] - l[i]) * (da[i] - D[i]) : 0.f;
                const float x = on ? r[i] : 0.f;
                df[i] = fmaf(x, wt, df[i]);
#pragma unroll
                for (int d = 0; d < DH; ++d) {
                    soft[i][d] = fmaf(wt, kr[d], soft[i][d]);
                    raw[i][d] = fmaf(x, kr[d], raw[i][d]);
                }
            }
        });
        __syncwarp();
    }
    for (int p = lane; p < Rows; p += 32)
        gains[w][p] = 0.f;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < G; ++i)
        if (nRow[i] > 0) {
            const int p = lane + S * i, at = j * s.P + p;
            const size_t row = size_t(g) * s.P + p;
            const float ds = cnt ? -df[i] * f[i] / (2 * cnt[at] * s2[i]) : 0.f;
#pragma unroll
            for (int d = 0; d < DH; ++d)
                dq[row * DH + d] = fmaf(f[i], soft[i][d], 2 * ds * raw[i][d]);
            dsOut[row] = ds;
            DOut[row] = D[i];
            gains[w][p] = df[i] * lam[at] / sqrtf(s2[i]);
        }
    __syncwarp();
    float total = 0;
    for (int b = 0; b < Rows / 32; ++b) {
        float x = gains[w][32 * b + lane];
        for (int o = 16; o > 0; o /= 2)
            x += __shfl_down_sync(0xffffffff, x, o);
        total += x;
    }
    if (lane == 0)
        dgainPart[g] = total;
}

// The query rows a grouped key kernel reads, GT at a time: q, do and the row scalars f, lse, D, ds.
template <int DH> struct WarpRows {
    float q[GT][DH], g[GT][DH];
    float4 x[GT]; // f, lse, D, ds
    // Lane l loads row l of the GT rows from q0 on (from g0 on, rows gs floats apart), if it is below n.
    __device__ void load(const float *q0, const float *g0, int gs, const float *f0, const float *l0, const float *D0,
                         const float *ds0, int lane, int n) {
        if (lane < n) {
            copy_row<DH>(q[lane], q0 + size_t(lane) * DH);
            copy_row<DH>(g[lane], g0 + size_t(lane) * gs);
            x[lane] = make_float4(f0[lane], l0[lane], D0[lane], ds0[lane]);
        }
    }
    // Add row r's contributions to the gradients dk, dv of the keys kr and values vr of slots i < To, as
    // RowTile::add, where on[i]; the slots interleaved.
    template <int To>
    __device__ void add(int r, const bool (&on)[G], const float (&kr)[G][DH], const float (&vr)[G][DH],
                        float (&dk)[G][DH], float (&dv)[G][DH]) const {
        const float4 c = x[r];
        float rr[G], da[G], dr[G], am[G];
#pragma unroll
        for (int i = 0; i < To; ++i)
            rr[i] = 0, da[i] = 0;
#pragma unroll
        for (int d = 0; d < DH; ++d) {
            const float qd = q[r][d], gd = g[r][d];
#pragma unroll
            for (int i = 0; i < To; ++i) {
                rr[i] = fmaf(qd, kr[i][d], rr[i]);
                da[i] = fmaf(gd, vr[i][d], da[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < To; ++i) {
            const float a = expf(c.x * rr[i] - c.y);
            dr[i] = on[i] ? fmaf(c.x * a, da[i] - c.z, 2 * c.w * rr[i]) : 0.f, am[i] = on[i] ? a : 0.f;
        }
#pragma unroll
        for (int d = 0; d < DH; ++d) {
            const float qd = q[r][d], gd = g[r][d];
#pragma unroll
            for (int i = 0; i < To; ++i) {
                dk[i][d] = fmaf(dr[i], qd, dk[i][d]);
                dv[i][d] = fmaf(am[i], gd, dv[i][d]);
            }
        }
    }
};

// dk and dv of the own rows of each group as own_kernel computes them: key kk is read by rows p ≥ kk, so
// slot i is live from row S·i on.
template <int DH>
__global__ void __launch_bounds__(GW * 32) own_grouped(const float *__restrict__ q, const float *__restrict__ k,
                                                     const float *__restrict__ v, const float *__restrict__ dout,
                                                     const float *__restrict__ lse, const float *__restrict__ fo,
                                                     const float *__restrict__ Dbuf, const float *__restrict__ dsbuf,
                                                     float *__restrict__ dk, float *__restrict__ dv, Shapes s,
                                                     int groups) {
    __shared__ __align__(16) WarpRows<DH> tiles[GW];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, g = blockIdx.x * GW + w;
    if (g >= groups)
        return;
    const int S = (s.P + G - 1) / G;
    const size_t base = size_t(g) * s.P;
    WarpRows<DH> &tile = tiles[w];
    float kr[G][DH], vr[G][DH], dkr[G][DH] = {}, dvr[G][DH] = {};
    int key[G]; // the key of slot i, or P when it has none
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const int kk = lane + S * i;
        const bool valid = lane < S && kk < s.P;
        key[i] = valid ? kk : s.P;
#pragma unroll
        for (int d = 0; d < DH; ++d) {
            kr[i][d] = valid ? k[(base + kk) * DH + d] : 0.f;
            vr[i][d] = valid ? v[(base + kk) * DH + d] : 0.f;
        }
    }
    auto step = [&](auto live, int r, int p) {
        bool on[G];
#pragma unroll
        for (int i = 0; i < G; ++i)
            on[i] = p >= key[i];
        tile.template add<decltype(live)::value>(r, on, kr, vr, dkr, dvr);
    };
    for (int p0 = 0; p0 < s.P; p0 += GT) {
        const int n = min(GT, s.P - p0);
        tile.load(q + (base + p0) * DH, dout + out_row<DH>(s, g / s.T, g % s.T, p0), s.os, fo + base + p0,
                  lse + base + p0, Dbuf + base + p0, dsbuf + base + p0, lane, n);
        __syncwarp();
        int r = 0;
        for (; r < min(n, S - p0); ++r)
            step(Const<1>{}, r, p0 + r);
        for (; r < min(n, 2 * S - p0); ++r)
            step(Const<2>{}, r, p0 + r);
        for (; r < n; ++r)
            step(Const<3>{}, r, p0 + r);
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < G; ++i)
        if (key[i] < s.P)
#pragma unroll
            for (int d = 0; d < DH; ++d) {
                dk[(base + key[i]) * DH + d] = dkr[i][d];
                dv[(base + key[i]) * DH + d] = dvr[i][d];
            }
}

// Partial dkp and dvp as prefix_kernel computes them, with its chunks: one warp per Rows prefix keys of
// one (b, h) and chunk of groups, slot i holding keys u0 + 32 i + lane; group j reads keys u < visible[j].
template <int DH>
__global__ void __launch_bounds__(32) prefix_grouped(const float *__restrict__ q, const float *__restrict__ kp,
                                                     const float *__restrict__ vp, const float *__restrict__ dout,
                                                     const float *__restrict__ lse, const float *__restrict__ fo,
                                                     const float *__restrict__ Dbuf, const float *__restrict__ dsbuf,
                                                     const int *__restrict__ visible, int vis0,
                                                     float *__restrict__ dkPart, float *__restrict__ dvPart,
                                                     int groupsPerChunk, Shapes s) {
    static_assert(Rows == 32 * G, "a warp holds the keys of a block of prefix_kernel");
    __shared__ __align__(16) WarpRows<DH> tile;
    const int c = blockIdx.y, bh = blockIdx.x, u0 = blockIdx.z * Rows, lane = threadIdx.x;
    float kr[G][DH], vr[G][DH], dkr[G][DH] = {}, dvr[G][DH] = {};
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const int u = u0 + 32 * i + lane;
        const bool valid = u < s.Lp;
#pragma unroll
        for (int d = 0; d < DH; ++d) {
            kr[i][d] = valid ? kp[(size_t(bh) * s.Lp + u) * DH + d] : 0.f;
            vr[i][d] = valid ? vp[(size_t(bh) * s.Lp + u) * DH + d] : 0.f;
        }
    }
    const int j1 = min(s.T, (c + 1) * groupsPerChunk);
    for (int j = c * groupsPerChunk; j < j1; ++j) {
        const int vis = visible ? visible[j] : vis0;
        if (vis <= u0)
            continue;
        const int live = min(G, (vis - u0 + 31) / 32); // slots with a key below vis
        bool on[G];
#pragma unroll
        for (int i = 0; i < G; ++i)
            on[i] = u0 + 32 * i + lane < vis;
        auto rows = [&](auto slots, int n) {
            for (int r = 0; r < n; ++r)
                tile.template add<decltype(slots)::value>(r, on, kr, vr, dkr, dvr);
        };
        const size_t base = (size_t(bh) * s.T + j) * s.P;
        for (int p0 = 0; p0 < s.P; p0 += GT) {
            const int n = min(GT, s.P - p0);
            tile.load(q + (base + p0) * DH, dout + out_row<DH>(s, bh, j, p0), s.os, fo + base + p0, lse + base + p0,
                      Dbuf + base + p0, dsbuf + base + p0, lane, n);
            __syncwarp();
            if (live == 1)
                rows(Const<1>{}, n);
            else if (live == 2)
                rows(Const<2>{}, n);
            else
                rows(Const<3>{}, n);
            __syncwarp();
        }
    }
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const int u = u0 + 32 * i + lane;
        if (u < s.Lp) {
            const size_t at = ((size_t(c) * gridDim.x + bh) * s.Lp + u) * DH;
#pragma unroll
            for (int d = 0; d < DH; ++d) {
                dkPart[at + d] = dkr[i][d];
                dvPart[at + d] = dvr[i][d];
            }
        }
    }
}

bool aligned(std::initializer_list<const void *> pointers) {
    for (const void *p : pointers)
        if (reinterpret_cast<uintptr_t>(p) % 16)
            return false;
    return true;
}
bool grouped_fits(int P, std::initializer_list<const void *> pointers) {
    return two_pass_attention_grouped && P <= G * 32 && aligned(pointers);
}
bool tensor_fits(int dh, int P, std::initializer_list<const void *> pointers) {
    return two_pass_attention_tensor && two_pass_mma_fits(dh, P) && aligned(pointers);
}

template <int DH> void forward_dh(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                                  const float *gain, const float *lam, const float *cnt, const int *visible, int vis0,
                                  float *out, float *lse, float *f, float *s2, int BH, Shapes s, cudaStream_t stream) {
    if (tensor_fits(DH, s.P, {q, k, v, kp, vp, out})) {
        if (!cnt) {
            flash_mma_forward(q, k, v, kp, vp, gain, lam, visible, vis0, out, lse, f, BH, s.H, s.T, s.P, s.Lp, s.os,
                              stream);
            return;
        }
        two_pass_mma_forward(q, k, v, kp, vp, gain, lam, cnt, visible, vis0, out, lse, f, s2, BH, s.H, s.T, s.P, s.Lp,
                             s.os, stream);
        return;
    }
    if (grouped_fits(s.P, {k, v, kp, vp})) {
        const int groups = BH * s.T;
        forward_grouped<DH><<<(groups + GW - 1) / GW, GW * 32, 0, stream>>>(q, k, v, kp, vp, gain, lam, cnt, visible, vis0,
                                                                            out, lse, f, s2, s, groups);
        return;
    }
    dim3 grid(BH, s.T, (s.P + Rows - 1) / Rows); // BH may pass 65,535, the limit of y and z
    forward_kernel<DH><<<grid, Rows, 0, stream>>>(q, k, v, kp, vp, gain, lam, cnt, visible, vis0, out, lse, f, s2, s);
}
template <int DH>
void backward_dh(const float *q, const float *k, const float *v, const float *kp, const float *vp, const float *lam,
                 const float *cnt, const int *visible, int vis0, const float *out, const float *dout, const float *lse,
                 const float *f, const float *s2, float *dq, float *dk, float *dv, float *ds, float *D,
                 float *dgainPart, float *dkpPart, float *dvpPart, int chunks, int BH, Shapes s, cudaStream_t stream) {
    const int per = (s.T + chunks - 1) / chunks;
    if (tensor_fits(DH, s.P, {q, k, v, kp, vp, out, dout})) {
        if (!cnt) {
            flash_mma_backward(q, k, v, kp, vp, lam, visible, vis0, out, dout, lse, f, dq, dk, dv, D, dgainPart, dkpPart,
                               dvpPart, chunks, BH, s.H, s.T, s.P, s.Lp, s.os, stream);
            return;
        }
        two_pass_mma_backward(q, k, v, kp, vp, lam, cnt, visible, vis0, out, dout, lse, f, s2, dq, dk, dv, ds, D,
                              dgainPart, dkpPart, dvpPart, chunks, BH, s.H, s.T, s.P, s.Lp, s.os, stream);
        return;
    }
    dim3 pg(BH, chunks, (s.Lp + Rows - 1) / Rows);
    if (grouped_fits(s.P, {q, k, v, kp, vp, dout})) {
        const int groups = BH * s.T, blocks = (groups + GW - 1) / GW;
        rows_grouped<DH><<<blocks, GW * 32, 0, stream>>>(q, k, v, kp, vp, lam, cnt, visible, vis0, out, dout, lse, f, s2,
                                                         dq, ds, D, dgainPart, s, groups);
        own_grouped<DH><<<blocks, GW * 32, 0, stream>>>(q, k, v, dout, lse, f, D, ds, dk, dv, s, groups);
        if (s.Lp > 0)
            prefix_grouped<DH><<<pg, 32, 0, stream>>>(q, kp, vp, dout, lse, f, D, ds, visible, vis0, dkpPart, dvpPart, per,
                                                      s);
        return;
    }
    dim3 grid(BH, s.T, (s.P + Rows - 1) / Rows); // BH may pass 65,535, the limit of y and z
    rows_kernel<DH><<<grid, Rows, 0, stream>>>(q, k, v, kp, vp, lam, cnt, visible, vis0, out, dout, lse, f, s2, dq, ds,
                                               D, dgainPart, s);
    own_kernel<DH><<<grid, Rows, 0, stream>>>(q, k, v, dout, lse, f, D, ds, dk, dv, s);
    if (s.Lp > 0)
        prefix_kernel<DH><<<pg, Rows, 0, stream>>>(q, kp, vp, dout, lse, f, D, ds, visible, vis0, dkpPart, dvpPart,
                                                   per, s);
}
} // namespace

bool two_pass_attention_supported(int dh) { return dh == 8 || dh == 16; }
int two_pass_attention_row_blocks(int P) { return (P + Rows - 1) / Rows; }

void two_pass_attention_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                                const float *gain, const float *lam, const float *cnt, const int *visible, int vis0,
                                float *out, float *lse, float *f, float *s2, int BH, int H, int T, int P, int Lp,
                                int dh, bool rows, cudaStream_t stream) {
    const Shapes s{H, T, P, Lp, rows ? H * dh : dh};
    if (dh == 16)
        forward_dh<16>(q, k, v, kp, vp, gain, lam, cnt, visible, vis0, out, lse, f, s2, BH, s, stream);
    else
        forward_dh<8>(q, k, v, kp, vp, gain, lam, cnt, visible, vis0, out, lse, f, s2, BH, s, stream);
}

void two_pass_attention_backward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                                 const float *lam, const float *cnt, const int *visible, int vis0, const float *out,
                                 const float *dout, const float *lse, const float *f, const float *s2, float *dq,
                                 float *dk, float *dv, float *ds, float *D, float *dgainPart, float *dkpPart,
                                 float *dvpPart, int chunks, int BH, int H, int T, int P, int Lp, int dh,
                                 bool rows, cudaStream_t stream) {
    const Shapes s{H, T, P, Lp, rows ? H * dh : dh};
    if (dh == 16)
        backward_dh<16>(q, k, v, kp, vp, lam, cnt, visible, vis0, out, dout, lse, f, s2, dq, dk, dv, ds, D, dgainPart,
                        dkpPart, dvpPart, chunks, BH, s, stream);
    else
        backward_dh<8>(q, k, v, kp, vp, lam, cnt, visible, vis0, out, dout, lse, f, s2, dq, dk, dv, ds, D, dgainPart,
                       dkpPart, dvpPart, chunks, BH, s, stream);
}
