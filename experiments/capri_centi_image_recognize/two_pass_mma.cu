// The attention of two_pass_attention.cu on tensor cores, in TF32 with FP32 sums, for heads of 16 channels
// and groups of at most 96 rows: the forks and pass 1 of centi-v3-cuda. A block takes a group, and a warp
// 16 of its rows (the forward pass and the row kernel of the backward pass, which stream the keys through
// shared memory) or 16 of its keys (the key kernels, which stream the rows); every product runs on
// mma.sync m16n8k8. The scores, their RMS and extremes, the softmax and every sum over rows or keys stay in
// FP32; only the operands of the products are rounded to TF32, as in the matrix products of the model.
// Row p of group j sees the concatenated keys u < visible[j] + p + 1: the prefix, then its own rows.
//
// Fragments. Lane l of a warp has g = l / 4 and t = l % 4. An m16n8k8 product reads A by rows g, g + 8 and
// columns t, t + 4, B by columns g and rows t, t + 4, and leaves C by rows g, g + 8 and columns 2t, 2t + 1.
// The first product of a pair (scores q·k, or do·v) takes its 8 columns in the order σ(n) = n / 2 + 4 (n % 2),
// so its C holds columns t and t + 4 where the second product (with o, dq, dk or dv) wants its A: the
// probabilities pass from one product to the next in registers.
//
// Shared memory holds rows of 16 channels (keys, values, queries or output gradients): channel c + 4i of
// row r at word 16 r + 4 c + (i + 2·bit1(r)) mod 4. A lane reads its columns of B as one float4 (row σ(g),
// channels t + 4i), and its rows of B as single words (rows t, t + 4, channel g): both without conflicts.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {
constexpr int DH = 16;
constexpr int Warps = 6;  // warps of a block, 16 rows or keys each: groups of at most 96 rows
constexpr int KTile = 64; // keys per shared tile of the row kernels
constexpr float Eps = 1e-5f;

struct Shapes {
    int H, T, P, Lp, os; // os: floats from a row of out and dout to the next (DH heads first, H·DH in rows)
};
__device__ size_t out_row(const Shapes &s, int bh, int j, int p) {
    const size_t r = size_t(j) * s.P + p;
    return s.os == DH ? (size_t(bh) * s.T * s.P + r) * DH
                      : (size_t(bh / s.H) * s.T * s.P + r) * s.os + size_t(bh % s.H) * DH;
}

__device__ uint32_t tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
// c += a b: a 16 × 8, b 8 × 8, both TF32, c FP32.
__device__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Lane {
    int g, t, sg; // sg = σ(g)
    __device__ Lane() : g(threadIdx.x % 32 / 4), t(threadIdx.x % 4), sg(g / 2 + 4 * (g % 2)) {}
};
__device__ int word(int r, int ch) { return 16 * r + 4 * (ch & 3) + (((ch >> 2) + (r & 2)) & 3); }

// Row r of a shared array from 16 floats at x (zeros without x), rounded to TF32.
__device__ void put_row(float *S, int r, const float *x) {
    for (int c4 = 0; c4 < 4; ++c4) {
        const float4 v = x ? *reinterpret_cast<const float4 *>(x + 4 * c4) : make_float4(0.f, 0.f, 0.f, 0.f);
        const int off = (c4 + (r & 2)) & 3; // channels 4 c4 + e, e = 0 … 3, sit at 4 e + off
        S[16 * r + off] = __uint_as_float(tf32(v.x));
        S[16 * r + 4 + off] = __uint_as_float(tf32(v.y));
        S[16 * r + 8 + off] = __uint_as_float(tf32(v.z));
        S[16 * r + 12 + off] = __uint_as_float(tf32(v.w));
    }
}
// B of the first product of a pair, columns r0 + σ(g), both halves of the 16 channels: b[2 h], b[2 h + 1].
__device__ void columns(uint32_t (&b)[4], const float *S, int r0, Lane l) {
    const float4 x = *reinterpret_cast<const float4 *>(S + 16 * (r0 + l.sg) + 4 * l.t);
    const bool rot = l.sg & 2; // r0 is a multiple of 8
    b[0] = __float_as_uint(rot ? x.z : x.x), b[1] = __float_as_uint(rot ? x.w : x.y);
    b[2] = __float_as_uint(rot ? x.x : x.z), b[3] = __float_as_uint(rot ? x.y : x.w);
}
// c = a b with a the A fragments of 16 channels (two halves) and b from columns().
__device__ void first(float (&c)[4], const uint32_t (&a)[2][4], const uint32_t (&b)[4]) {
    c[0] = c[1] = c[2] = c[3] = 0.f;
    mma(c, a[0], b[0], b[1]);
    mma(c, a[1], b[2], b[3]);
}
// acc[h] += a S[r0 …] for channels 8h … 8h + 7 with a from the C of a first product (rows t, t + 4).
__device__ void second(float (&acc)[2][4], const uint32_t (&a)[4], const float *S, int r0, Lane l) {
    for (int h = 0; h < 2; ++h)
        mma(acc[h], a, __float_as_uint(S[word(r0 + l.t, l.g + 8 * h)]),
            __float_as_uint(S[word(r0 + l.t + 4, l.g + 8 * h)]));
}
// The C of a first product as the A of a second one, rounded to TF32.
__device__ void as_a(uint32_t (&a)[4], const float (&c)[4]) {
    a[0] = tf32(c[0]), a[1] = tf32(c[2]), a[2] = tf32(c[1]), a[3] = tf32(c[3]);
}
// The A fragments of rows r0 + g, r0 + g + 8 of a matrix with rows `stride` floats apart (rows from n on zero).
__device__ void rows_a(uint32_t (&a)[2][4], const float *x, size_t stride, int r0, int n, Lane l) {
    for (int h = 0; h < 2; ++h)
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + l.g + 8 * i;
            const float *row = x + r * stride + 8 * h + l.t;
            a[h][i] = tf32(r < n ? row[0] : 0.f);
            a[h][2 + i] = tf32(r < n ? row[4] : 0.f);
        }
}

// Keys t0 … t0 + KTile − 1 of k (prefix kp below vis, then the own rows k) into S, zero from n on.
__device__ void stage_keys(float *S, const float *own, const float *pre, int vis, int t0, int n) {
    for (int kk = threadIdx.x; kk < KTile; kk += blockDim.x) {
        const int u = t0 + kk;
        put_row(S, kk, u >= n ? nullptr : u < vis ? pre + size_t(u) * DH : own + size_t(u - vis) * DH);
    }
}

__global__ void __launch_bounds__(Warps * 32) forward_tc(const float *__restrict__ q, const float *__restrict__ k,
                                                         const float *__restrict__ v, const float *__restrict__ kp,
                                                         const float *__restrict__ vp, const float *__restrict__ gain,
                                                         const float *__restrict__ lam, const float *__restrict__ cnt,
                                                         const int *__restrict__ visible, int vis0,
                                                         float *__restrict__ out, float *__restrict__ lse,
                                                         float *__restrict__ fo, float *__restrict__ s2o, Shapes s) {
    __shared__ __align__(16) float Ks[KTile * DH], Vs[KTile * DH];
    const Lane l;
    const int grp = blockIdx.x, bh = grp / s.T, j = grp % s.T, vis = visible ? visible[j] : vis0, n = vis + s.P;
    const int r0 = 16 * (threadIdx.x / 32), p[2] = {r0 + l.g, r0 + l.g + 8};
    const int lim[2] = {vis + p[0] + 1, vis + p[1] + 1}, nWarp = vis + min(s.P, r0 + 16), whole = vis + r0 + 1;
    const float *own = k + size_t(grp) * s.P * DH, *pre = kp + size_t(bh) * s.Lp * DH;
    const float *vown = v + size_t(grp) * s.P * DH, *vpre = vp + size_t(bh) * s.Lp * DH;
    uint32_t qa[2][4];
    rows_a(qa, q + size_t(grp) * s.P * DH, DH, r0, s.P, l);
    // Score c[i] is of row p[i / 2] and key u0 + 4 (i % 2), with u0 = t0 + k0 + t.
    auto masked = [&](float (&c)[4], int u0, float zero) {
        if (u0 - l.t + 8 <= whole)
            return;
        for (int i = 0; i < 4; ++i)
            if (u0 + 4 * (i % 2) >= lim[i / 2])
                c[i] = zero;
    };
    float sum[2] = {}, mx[2] = {-INFINITY, -INFINITY}, mn[2] = {INFINITY, INFINITY};
    for (int t0 = 0; t0 < n; t0 += KTile) {
        stage_keys(Ks, own, pre, vis, t0, n);
        __syncthreads();
        const int end = min(KTile, nWarp - t0);
        for (int k0 = 0; k0 < end; k0 += 8) {
            uint32_t b[4];
            columns(b, Ks, k0, l);
            float c[4], hi[4], lo[4];
            first(c, qa, b);
            for (int i = 0; i < 4; ++i)
                hi[i] = lo[i] = c[i];
            masked(c, t0 + k0 + l.t, 0.f);
            masked(hi, t0 + k0 + l.t, -INFINITY);
            masked(lo, t0 + k0 + l.t, INFINITY);
            for (int i = 0; i < 4; ++i) {
                sum[i / 2] = fmaf(c[i], c[i], sum[i / 2]);
                mx[i / 2] = fmaxf(mx[i / 2], hi[i]);
                mn[i / 2] = fminf(mn[i / 2], lo[i]);
            }
        }
        __syncthreads();
    }
    float f[2], m[2], s2[2];
    for (int i = 0; i < 2; ++i) {
        for (int o = 1; o < 4; o *= 2) {
            sum[i] += __shfl_xor_sync(0xffffffff, sum[i], o);
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffff, mx[i], o));
            mn[i] = fminf(mn[i], __shfl_xor_sync(0xffffffff, mn[i], o));
        }
        s2[i] = 1, f[i] = 0, m[i] = 0;
        if (p[i] < s.P) {
            const int at = j * s.P + p[i];
            s2[i] = sum[i] / cnt[at] + Eps;
            f[i] = gain[bh % s.H] * lam[at] / sqrtf(s2[i]);
            m[i] = f[i] >= 0 ? f[i] * mx[i] : f[i] * mn[i];
        }
    }
    float acc[2][4] = {}, den[2] = {};
    for (int t0 = 0; t0 < n; t0 += KTile) {
        stage_keys(Ks, own, pre, vis, t0, n);
        stage_keys(Vs, vown, vpre, vis, t0, n);
        __syncthreads();
        const int end = min(KTile, nWarp - t0);
        for (int k0 = 0; k0 < end; k0 += 8) {
            uint32_t b[4], a[4];
            columns(b, Ks, k0, l);
            float c[4];
            first(c, qa, b);
            for (int i = 0; i < 4; ++i)
                c[i] = __expf(f[i / 2] * c[i] - m[i / 2]);
            masked(c, t0 + k0 + l.t, 0.f);
            den[0] += c[0] + c[1], den[1] += c[2] + c[3];
            as_a(a, c);
            second(acc, a, Vs, k0, l);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i) {
        for (int o = 1; o < 4; o *= 2)
            den[i] += __shfl_xor_sync(0xffffffff, den[i], o);
        if (p[i] >= s.P)
            continue;
        float *o = out + out_row(s, bh, j, p[i]);
        for (int h = 0; h < 2; ++h)
            *reinterpret_cast<float2 *>(o + 8 * h + 2 * l.t) =
                make_float2(acc[h][2 * i] / den[i], acc[h][2 * i + 1] / den[i]);
        if (l.t == 0) {
            const size_t at = size_t(grp) * s.P + p[i];
            lse[at] = m[i] + logf(den[i]);
            fo[at] = f[i];
            s2o[at] = s2[i];
        }
    }
}

// dq of each row, with ds = ∂L/∂s2 and D = do·o for the key kernels and the gain gradient of each group:
// rows_kernel of two_pass_attention.cu. dq = Σ dr k with dr = f a (da − D) + 2 ds r: one pass gathers
// Σ a (da − D) k and Σ r k apart and combines them once ds is known.
__global__ void __launch_bounds__(Warps * 32) rows_tc(const float *__restrict__ q, const float *__restrict__ k,
                                                      const float *__restrict__ v, const float *__restrict__ kp,
                                                      const float *__restrict__ vp, const float *__restrict__ lam,
                                                      const float *__restrict__ cnt, const int *__restrict__ visible,
                                                      int vis0, const float *__restrict__ out,
                                                      const float *__restrict__ dout, const float *__restrict__ lse,
                                                      const float *__restrict__ fo, const float *__restrict__ s2o,
                                                      float *__restrict__ dq, float *__restrict__ dsOut,
                                                      float *__restrict__ DOut, float *__restrict__ dgainPart, Shapes s) {
    __shared__ __align__(16) float Ks[KTile * DH], Vs[KTile * DH];
    __shared__ float partial[Warps];
    const Lane l;
    const int grp = blockIdx.x, bh = grp / s.T, j = grp % s.T, vis = visible ? visible[j] : vis0, n = vis + s.P;
    const int w = threadIdx.x / 32, r0 = 16 * w, p[2] = {r0 + l.g, r0 + l.g + 8};
    const int lim[2] = {vis + p[0] + 1, vis + p[1] + 1}, nWarp = vis + min(s.P, r0 + 16), whole = vis + r0 + 1;
    const float *own = k + size_t(grp) * s.P * DH, *pre = kp + size_t(bh) * s.Lp * DH;
    const float *vown = v + size_t(grp) * s.P * DH, *vpre = vp + size_t(bh) * s.Lp * DH;
    uint32_t qa[2][4], ga[2][4];
    rows_a(qa, q + size_t(grp) * s.P * DH, DH, r0, s.P, l);
    const float *dout0 = dout + out_row(s, bh, j, 0), *out0 = out + out_row(s, bh, j, 0);
    rows_a(ga, dout0, s.os, r0, s.P, l);
    // D = do·o with do in TF32, as da = do·v reads it: then da − D cancels as the forward pass summed o (a
    // row that sees one key gets da = D up to the order of the sums, and ds = 0).
    float D[2], L[2], f[2], s2[2];
    for (int i = 0; i < 2; ++i) {
        const bool valid = p[i] < s.P;
        const float *dor = dout0 + p[i] * size_t(s.os) + l.t, *orow = out0 + p[i] * size_t(s.os) + l.t;
        float x = 0;
        for (int c = 0; c < 4; ++c)
            x = valid ? fmaf(__uint_as_float(tf32(dor[4 * c])), orow[4 * c], x) : 0.f;
        for (int o = 1; o < 4; o *= 2)
            x += __shfl_xor_sync(0xffffffff, x, o);
        const size_t at = size_t(grp) * s.P + (valid ? p[i] : 0);
        D[i] = x, L[i] = valid ? lse[at] : 0.f, f[i] = valid ? fo[at] : 0.f, s2[i] = valid ? s2o[at] : 1.f;
    }
    float soft[2][4] = {}, raw[2][4] = {}, df[2] = {};
    for (int t0 = 0; t0 < n; t0 += KTile) {
        stage_keys(Ks, own, pre, vis, t0, n);
        stage_keys(Vs, vown, vpre, vis, t0, n);
        __syncthreads();
        const int end = min(KTile, nWarp - t0);
        for (int k0 = 0; k0 < end; k0 += 8) {
            uint32_t bk[4], bv[4], a[4];
            columns(bk, Ks, k0, l);
            columns(bv, Vs, k0, l);
            float r[4], da[4];
            first(r, qa, bk);
            first(da, ga, bv);
            const int u0 = t0 + k0 + l.t;
            const bool all = u0 - l.t + 8 <= whole;
            for (int i = 0; i < 4; ++i) {
                const bool on = all || u0 + 4 * (i % 2) < lim[i / 2];
                const float x = __expf(f[i / 2] * r[i] - L[i / 2]) * (da[i] - D[i / 2]);
                da[i] = on ? x : 0.f, r[i] = on ? r[i] : 0.f;
                df[i / 2] = fmaf(r[i], da[i], df[i / 2]);
            }
            as_a(a, da);
            second(soft, a, Ks, k0, l);
            as_a(a, r);
            second(raw, a, Ks, k0, l);
        }
        __syncthreads();
    }
    float gsum = 0;
    for (int i = 0; i < 2; ++i) {
        for (int o = 1; o < 4; o *= 2)
            df[i] += __shfl_xor_sync(0xffffffff, df[i], o);
        if (p[i] >= s.P)
            continue;
        const int at = j * s.P + p[i];
        const size_t row = size_t(grp) * s.P + p[i];
        const float ds = -df[i] * f[i] / (2 * cnt[at] * s2[i]);
        for (int h = 0; h < 2; ++h)
            *reinterpret_cast<float2 *>(dq + row * DH + 8 * h + 2 * l.t) =
                make_float2(fmaf(f[i], soft[h][2 * i], 2 * ds * raw[h][2 * i]),
                            fmaf(f[i], soft[h][2 * i + 1], 2 * ds * raw[h][2 * i + 1]));
        if (l.t == 0) {
            dsOut[row] = ds;
            DOut[row] = D[i];
            gsum += df[i] * lam[at] / sqrtf(s2[i]);
        }
    }
    for (int o = 16; o > 0; o /= 2)
        gsum += __shfl_down_sync(0xffffffff, gsum, o);
    if (l.g == 0 && l.t == 0)
        partial[w] = gsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0;
        for (int i = 0; i < int(blockDim.x / 32); ++i)
            total += partial[i];
        dgainPart[grp] = total;
    }
}

// The rows a key kernel reads: q and do of up to 96 rows in shared memory, with f, lse, D and ds.
struct Rows {
    float q[96 * DH], g[96 * DH];
    float4 x[96]; // f, lse, D, ds
};
// Rows of group grp into R, zero from P on (rows to the next multiple of 8).
__device__ void stage_rows(Rows &R, const float *q, const float *dout, const float *lse, const float *fo,
                           const float *Dbuf, const float *dsbuf, const Shapes &s, int grp) {
    const int bh = grp / s.T, j = grp % s.T, n = (s.P + 7) / 8 * 8;
    const size_t base = size_t(grp) * s.P;
    for (int r = threadIdx.x; r < 2 * n; r += blockDim.x) {
        const int p = r % n;
        const bool valid = p < s.P;
        if (r < n)
            put_row(R.q, p, valid ? q + (base + p) * DH : nullptr);
        else
            put_row(R.g, p, valid ? dout + out_row(s, bh, j, p) : nullptr);
    }
    for (int p = threadIdx.x; p < n; p += blockDim.x)
        R.x[p] = p < s.P ? make_float4(fo[base + p], lse[base + p], Dbuf[base + p], dsbuf[base + p])
                         : make_float4(0.f, 0.f, 0.f, 0.f);
}
// Add rows r0 … r0 + 7 to dk, dv of the warp's keys (A fragments ka, va), where on(i) says whether score i
// (key g or g + 8 by i / 2, row r0 + t or r0 + t + 4 by i % 2) counts.
template <class On>
__device__ void add_rows(float (&dk)[2][4], float (&dv)[2][4], const uint32_t (&ka)[2][4], const uint32_t (&va)[2][4],
                         const Rows &R, int r0, Lane l, On on) {
    uint32_t bq[4], bg[4], a[4];
    columns(bq, R.q, r0, l);
    columns(bg, R.g, r0, l);
    float r[4], da[4], dr[4];
    first(r, ka, bq);
    first(da, va, bg);
    const float4 x[2] = {R.x[r0 + l.t], R.x[r0 + l.t + 4]};
    for (int i = 0; i < 4; ++i) {
        const float4 c = x[i % 2];
        const float e = __expf(c.x * r[i] - c.y);
        const bool in = on(i);
        dr[i] = in ? fmaf(c.x * e, da[i] - c.z, 2 * c.w * r[i]) : 0.f;
        da[i] = in ? e : 0.f;
    }
    as_a(a, dr);
    second(dk, a, R.q, r0, l);
    as_a(a, da);
    second(dv, a, R.g, r0, l);
}
// dk, dv (C fragments of 16 keys) to rows r0 + g, r0 + g + 8 of dk, dv, below n.
__device__ void store_keys(float *dk, float *dv, const float (&ck)[2][4], const float (&cv)[2][4], int r0, int n,
                           Lane l) {
    for (int i = 0; i < 2; ++i) {
        const int r = r0 + l.g + 8 * i;
        if (r >= n)
            continue;
        for (int h = 0; h < 2; ++h) {
            *reinterpret_cast<float2 *>(dk + size_t(r) * DH + 8 * h + 2 * l.t) = make_float2(ck[h][2 * i], ck[h][2 * i + 1]);
            *reinterpret_cast<float2 *>(dv + size_t(r) * DH + 8 * h + 2 * l.t) = make_float2(cv[h][2 * i], cv[h][2 * i + 1]);
        }
    }
}

// dk and dv of the own keys of each group: key kk is read by rows p ≥ kk.
__global__ void __launch_bounds__(Warps * 32) own_tc(const float *__restrict__ q, const float *__restrict__ k,
                                                     const float *__restrict__ v, const float *__restrict__ dout,
                                                     const float *__restrict__ lse, const float *__restrict__ fo,
                                                     const float *__restrict__ Dbuf, const float *__restrict__ dsbuf,
                                                     float *__restrict__ dk, float *__restrict__ dv, Shapes s) {
    __shared__ __align__(16) Rows R;
    const Lane l;
    const int grp = blockIdx.x, k0 = 16 * (threadIdx.x / 32);
    const size_t base = size_t(grp) * s.P;
    stage_rows(R, q, dout, lse, fo, Dbuf, dsbuf, s, grp);
    uint32_t ka[2][4], va[2][4];
    rows_a(ka, k + base * DH, DH, k0, s.P, l);
    rows_a(va, v + base * DH, DH, k0, s.P, l);
    __syncthreads();
    float ck[2][4] = {}, cv[2][4] = {};
    for (int r0 = k0; r0 < s.P; r0 += 8) {
        if (r0 >= k0 + 16 && r0 + 8 <= s.P)
            add_rows(ck, cv, ka, va, R, r0, l, [](int) { return true; });
        else
            add_rows(ck, cv, ka, va, R, r0, l, [&](int i) {
                const int p = r0 + l.t + 4 * (i % 2);
                return p < s.P && p >= k0 + l.g + 8 * (i / 2);
            });
    }
    store_keys(dk + base * DH, dv + base * DH, ck, cv, k0, s.P, l);
}

// Partial dkp and dvp of the prefix keys of block z over the groups of chunk c: group j reads u < visible[j].
__global__ void __launch_bounds__(Warps * 32) prefix_tc(const float *__restrict__ q, const float *__restrict__ kp,
                                                        const float *__restrict__ vp, const float *__restrict__ dout,
                                                        const float *__restrict__ lse, const float *__restrict__ fo,
                                                        const float *__restrict__ Dbuf, const float *__restrict__ dsbuf,
                                                        const int *__restrict__ visible, int vis0,
                                                        float *__restrict__ dkPart, float *__restrict__ dvPart,
                                                        int groupsPerChunk, Shapes s) {
    __shared__ __align__(16) Rows R;
    const Lane l;
    const int c = blockIdx.y, bh = blockIdx.x, u0 = 16 * Warps * blockIdx.z, k0 = u0 + 16 * (threadIdx.x / 32);
    uint32_t ka[2][4], va[2][4];
    rows_a(ka, kp + size_t(bh) * s.Lp * DH, DH, k0, s.Lp, l);
    rows_a(va, vp + size_t(bh) * s.Lp * DH, DH, k0, s.Lp, l);
    float ck[2][4] = {}, cv[2][4] = {};
    const int j1 = min(s.T, (c + 1) * groupsPerChunk);
    for (int j = c * groupsPerChunk; j < j1; ++j) {
        const int vis = visible ? visible[j] : vis0;
        if (vis <= u0)
            continue;
        stage_rows(R, q, dout, lse, fo, Dbuf, dsbuf, s, bh * s.T + j);
        __syncthreads();
        if (k0 < vis) {
            const bool full = k0 + 16 <= vis;
            for (int r0 = 0; r0 < s.P; r0 += 8) {
                if (full && r0 + 8 <= s.P)
                    add_rows(ck, cv, ka, va, R, r0, l, [](int) { return true; });
                else
                    add_rows(ck, cv, ka, va, R, r0, l, [&](int i) {
                        return r0 + l.t + 4 * (i % 2) < s.P && k0 + l.g + 8 * (i / 2) < vis;
                    });
            }
        }
        __syncthreads();
    }
    const size_t at = (size_t(c) * gridDim.x + bh) * s.Lp * DH;
    store_keys(dkPart + at, dvPart + at, ck, cv, k0, s.Lp, l);
}
} // namespace

// Whether the tensor-core kernels serve groups of P rows of heads of dh channels.
bool two_pass_mma_fits(int dh, int P) { return dh == DH && P <= 16 * Warps; }

void two_pass_mma_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                          const float *gain, const float *lam, const float *cnt, const int *visible, int vis0, float *out,
                          float *lse, float *f, float *s2, int BH, int H, int T, int P, int Lp, int os,
                          cudaStream_t stream) {
    const Shapes s{H, T, P, Lp, os};
    forward_tc<<<BH * T, 32 * ((P + 15) / 16), 0, stream>>>(q, k, v, kp, vp, gain, lam, cnt, visible, vis0, out, lse, f,
                                                            s2, s);
}

void two_pass_mma_backward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                           const float *lam, const float *cnt, const int *visible, int vis0, const float *out,
                           const float *dout, const float *lse, const float *f, const float *s2, float *dq, float *dk,
                           float *dv, float *ds, float *D, float *dgainPart, float *dkpPart, float *dvpPart, int chunks,
                           int BH, int H, int T, int P, int Lp, int os, cudaStream_t stream) {
    const Shapes s{H, T, P, Lp, os};
    const int threads = 32 * ((P + 15) / 16);
    rows_tc<<<BH * T, threads, 0, stream>>>(q, k, v, kp, vp, lam, cnt, visible, vis0, out, dout, lse, f, s2, dq, ds, D,
                                            dgainPart, s);
    own_tc<<<BH * T, threads, 0, stream>>>(q, k, v, dout, lse, f, D, ds, dk, dv, s);
    if (Lp > 0) {
        const int per = (T + chunks - 1) / chunks;
        prefix_tc<<<dim3(BH, chunks, (Lp + 16 * Warps - 1) / (16 * Warps)), 32 * Warps, 0, stream>>>(
            q, kp, vp, dout, lse, f, D, ds, visible, vis0, dkpPart, dvpPart, per, s);
    }
}
