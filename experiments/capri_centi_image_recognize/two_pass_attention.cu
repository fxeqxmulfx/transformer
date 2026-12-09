// Fused CUDA kernels of the two-pass model's attention (two_pass.hpp, rms_attention): one thread per
// query row reads its visible keys from shared memory twice, first for the RMS of its scores and
// their extremes, then for the softmax and the output. No score tensor is ever stored. The backward
// pass recomputes the scores: one kernel per query row (dq, ds, D) in one pass over its keys, one
// per key of a group (dk, dv of its own rows) and one per prefix key and chunk of groups (partial dkp,
// dvp, summed by the caller).
// Row p of group j sees the concatenated keys u < visible[j] + p + 1: the prefix, then its own rows.
#include <cuda_runtime.h>
#include <cmath>

namespace {
constexpr int Rows = 96; // query rows or keys per block
constexpr int KT = 64;   // keys per shared tile
constexpr int RT = 32;   // query rows per shared tile of the key kernels
constexpr float Eps = 1e-5f;

struct Shapes {
    int H, T, P, Lp;
};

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
        s2 = sum / cnt[at] + Eps;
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
            out[row * DH + d] = acc[d] / den;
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
        dor[d] = valid ? dout[row * DH + d] : 0.f;
        D = fmaf(dor[d], valid ? out[row * DH + d] : 0.f, D);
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
    const float ds = valid ? -df * f / (2 * cnt[at] * s2) : 0.f;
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
    __device__ void load(const float *q0, const float *g0, const float *f0, const float *l0, const float *D0,
                         const float *ds0, int n) {
        for (int i = threadIdx.x; i < RT * DH; i += blockDim.x) {
            const int r = i / DH, d = i % DH;
            q[r][d] = r < n ? q0[size_t(r) * DH + d] : 0.f;
            g[r][d] = r < n ? g0[size_t(r) * DH + d] : 0.f;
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
        const float dr = f[r] * a * (da - D[r]) + 2 * ds[r] * rr;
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
        tile.load(q + (base + p0) * DH, dout + (base + p0) * DH, fo + base + p0, lse + base + p0, Dbuf + base + p0,
                  dsbuf + base + p0, n);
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
            tile.load(q + (base + p0) * DH, dout + (base + p0) * DH, fo + base + p0, lse + base + p0,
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

template <int DH> void forward_dh(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                                  const float *gain, const float *lam, const float *cnt, const int *visible, int vis0,
                                  float *out, float *lse, float *f, float *s2, int BH, Shapes s, cudaStream_t stream) {
    dim3 grid(BH, s.T, (s.P + Rows - 1) / Rows); // BH may pass 65,535, the limit of y and z
    forward_kernel<DH><<<grid, Rows, 0, stream>>>(q, k, v, kp, vp, gain, lam, cnt, visible, vis0, out, lse, f, s2, s);
}
template <int DH>
void backward_dh(const float *q, const float *k, const float *v, const float *kp, const float *vp, const float *lam,
                 const float *cnt, const int *visible, int vis0, const float *out, const float *dout, const float *lse,
                 const float *f, const float *s2, float *dq, float *dk, float *dv, float *ds, float *D,
                 float *dgainPart, float *dkpPart, float *dvpPart, int chunks, int BH, Shapes s, cudaStream_t stream) {
    dim3 grid(BH, s.T, (s.P + Rows - 1) / Rows); // BH may pass 65,535, the limit of y and z
    rows_kernel<DH><<<grid, Rows, 0, stream>>>(q, k, v, kp, vp, lam, cnt, visible, vis0, out, dout, lse, f, s2, dq, ds,
                                               D, dgainPart, s);
    own_kernel<DH><<<grid, Rows, 0, stream>>>(q, k, v, dout, lse, f, D, ds, dk, dv, s);
    if (s.Lp > 0) {
        const int per = (s.T + chunks - 1) / chunks;
        dim3 pg(BH, chunks, (s.Lp + Rows - 1) / Rows);
        prefix_kernel<DH><<<pg, Rows, 0, stream>>>(q, kp, vp, dout, lse, f, D, ds, visible, vis0, dkpPart, dvpPart,
                                                   per, s);
    }
}
} // namespace

bool two_pass_attention_supported(int dh) { return dh == 8 || dh == 16; }
int two_pass_attention_row_blocks(int P) { return (P + Rows - 1) / Rows; }

void two_pass_attention_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                                const float *gain, const float *lam, const float *cnt, const int *visible, int vis0,
                                float *out, float *lse, float *f, float *s2, int BH, int H, int T, int P, int Lp,
                                int dh, cudaStream_t stream) {
    const Shapes s{H, T, P, Lp};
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
                                 cudaStream_t stream) {
    const Shapes s{H, T, P, Lp};
    if (dh == 16)
        backward_dh<16>(q, k, v, kp, vp, lam, cnt, visible, vis0, out, dout, lse, f, s2, dq, dk, dv, ds, D, dgainPart,
                        dkpPart, dvpPart, chunks, BH, s, stream);
    else
        backward_dh<8>(q, k, v, kp, vp, lam, cnt, visible, vis0, out, dout, lse, f, s2, dq, dk, dv, ds, D, dgainPart,
                       dkpPart, dvpPart, chunks, BH, s, stream);
}
