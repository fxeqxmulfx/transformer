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
// row r at word 16 π(r) + 4c + i, where π swaps rows 4 … 7 of every 8 in pairs. A lane reads its columns
// of B as one float4 (row σ(g), channels t + 4i), and π puts the two rows that a quarter of the warp reads
// together, m and m + 4, in different halves of the banks. Its rows of B are single words (rows t, t + 4,
// channel g).
//
// The loops are the cost: with 16 channels a score takes 32 multiply-adds on the tensor cores and about as
// many instructions around them. Steps of 8 keys that every row of a warp sees run without masks, and the
// exponentials are single ex2 instructions with log2(e) folded into f and the offsets.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {
constexpr int DH = 16;
constexpr int Warps = 6;   // warps of a block, 16 rows or keys each: groups of at most 96 rows
constexpr int KTile = 128; // keys per shared tile of the row kernels
constexpr float Eps = 1e-5f;
constexpr float Log2e = 1.44269504088896341f, Ln2 = 0.693147180559945309f;
template <bool B> using Masked = std::integral_constant<bool, B>;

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
__device__ float ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
// c += a b: a 16 × 8, b 8 × 8, both TF32, c FP32.
__device__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ int place(int r) { return r ^ ((r >> 2) & 1); }
__device__ int word(int r, int ch) { return 16 * place(r) + 4 * (ch & 3) + (ch >> 2); }
// The lane's coordinates and its words in a block of 8 rows: col for its columns of B (row σ(g)), row[i][h]
// for its rows of B (row t + 4i, channel g + 8h).
struct Lane {
    int g, t, col, row[2][2];
    __device__ Lane() : g(threadIdx.x % 32 / 4), t(threadIdx.x % 4) {
        col = 16 * place(g / 2 + 4 * (g % 2)) + 4 * t;
        for (int i = 0; i < 2; ++i)
            for (int h = 0; h < 2; ++h)
                row[i][h] = word(t + 4 * i, g + 8 * h);
    }
};

// Channels c, c + 4, c + 8, c + 12 of row r of a shared array from the 16 floats at x (zeros without x),
// rounded to TF32: one 16-byte store.
__device__ void put_chunk(float *S, int r, int c, const float *x) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (x)
        v = make_float4(__uint_as_float(tf32(x[c])), __uint_as_float(tf32(x[c + 4])),
                        __uint_as_float(tf32(x[c + 8])), __uint_as_float(tf32(x[c + 12])));
    *reinterpret_cast<float4 *>(S + 16 * place(r) + 4 * c) = v;
}
// c = a b: the first product of a pair, with b the columns r0 + σ(g) of S.
__device__ void first(float (&c)[4], const uint32_t (&a)[2][4], const float *S, int r0, const Lane &l) {
    const uint4 b = *reinterpret_cast<const uint4 *>(S + 16 * r0 + l.col);
    c[0] = c[1] = c[2] = c[3] = 0.f;
    mma(c, a[0], b.x, b.y);
    mma(c, a[1], b.z, b.w);
}
// acc[h] += a S[r0 …] for channels 8h … 8h + 7 with a from the C of a first product (rows t, t + 4).
__device__ void second(float (&acc)[2][4], const uint32_t (&a)[4], const float *S, int r0, const Lane &l) {
    const float *s = S + 16 * r0;
    for (int h = 0; h < 2; ++h)
        mma(acc[h], a, __float_as_uint(s[l.row[0][h]]), __float_as_uint(s[l.row[1][h]]));
}
// The C of a first product as the A of a second one, rounded to TF32.
__device__ void as_a(uint32_t (&a)[4], const float (&c)[4]) {
    a[0] = tf32(c[0]), a[1] = tf32(c[2]), a[2] = tf32(c[1]), a[3] = tf32(c[3]);
}
// The A fragments of rows r0 + g, r0 + g + 8 of a matrix with rows `stride` floats apart (rows from n on zero).
__device__ void rows_a(uint32_t (&a)[2][4], const float *x, size_t stride, int r0, int n, const Lane &l) {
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
    for (int i = threadIdx.x; i < 4 * KTile; i += blockDim.x) {
        const int kk = i / 4, u = t0 + kk;
        put_chunk(S, kk, i % 4, u >= n ? nullptr : u < vis ? pre + size_t(u) * DH : own + size_t(u - vis) * DH);
    }
}

// The row kernels sweep the keys of a tile in steps of 8: first those that every row of the warp sees
// (k0 + 8 ≤ whole), without masks, then the rest, masked by the rows' limits. step(Masked<…>, k0).
template <class Step> __device__ void sweep(int t0, int whole, int end, Step step) {
    const int full = max(0, min(end, (whole - t0) / 8 * 8));
    int k0 = 0;
#pragma unroll 2
    for (; k0 < full; k0 += 8)
        step(Masked<false>(), k0);
    for (; k0 < end; k0 += 8)
        step(Masked<true>(), k0);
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
    const int nWarp = vis + min(s.P, r0 + 16), whole = vis + r0 + 1;
    const float *own = k + size_t(grp) * s.P * DH, *pre = kp + size_t(bh) * s.Lp * DH;
    const float *vown = v + size_t(grp) * s.P * DH, *vpre = vp + size_t(bh) * s.Lp * DH;
    uint32_t qa[2][4];
    rows_a(qa, q + size_t(grp) * s.P * DH, DH, r0, s.P, l);
    // Score c[i] is of row p[i / 2] and key t0 + k0 + t + 4 (i % 2): it counts below lim[i / 2].
    int lim[2] = {vis + p[0] + 1 - l.t, vis + p[1] + 1 - l.t};
    float sum[2] = {}, mx[2] = {-INFINITY, -INFINITY}, mn[2] = {INFINITY, INFINITY};
    for (int t0 = 0; t0 < n; t0 += KTile) {
        stage_keys(Ks, own, pre, vis, t0, n);
        __syncthreads();
        sweep(t0, whole, min(KTile, nWarp - t0), [&](auto masked, int k0) {
            float c[4];
            first(c, qa, Ks, k0, l);
            for (int i = 0; i < 4; ++i) {
                float x = c[i], hi = c[i], lo = c[i];
                if constexpr (decltype(masked)::value) {
                    const bool on = t0 + k0 + 4 * (i % 2) < lim[i / 2];
                    x = on ? x : 0.f, hi = on ? hi : -INFINITY, lo = on ? lo : INFINITY;
                }
                sum[i / 2] = fmaf(x, x, sum[i / 2]);
                mx[i / 2] = fmaxf(mx[i / 2], hi);
                mn[i / 2] = fminf(mn[i / 2], lo);
            }
        });
        __syncthreads();
    }
    float f[2], m[2], s2[2], f2[2], m2[2];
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
        f2[i] = f[i] * Log2e, m2[i] = m[i] * Log2e;
    }
    float acc[2][4] = {}, den[2] = {};
    for (int t0 = 0; t0 < n; t0 += KTile) {
        stage_keys(Ks, own, pre, vis, t0, n);
        stage_keys(Vs, vown, vpre, vis, t0, n);
        __syncthreads();
        sweep(t0, whole, min(KTile, nWarp - t0), [&](auto masked, int k0) {
            float c[4];
            first(c, qa, Ks, k0, l);
            for (int i = 0; i < 4; ++i) {
                c[i] = ex2(fmaf(f2[i / 2], c[i], -m2[i / 2]));
                if constexpr (decltype(masked)::value)
                    c[i] = t0 + k0 + 4 * (i % 2) < lim[i / 2] ? c[i] : 0.f;
            }
            den[0] += c[0] + c[1], den[1] += c[2] + c[3];
            uint32_t a[4];
            as_a(a, c);
            second(acc, a, Vs, k0, l);
        });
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
    const int lim[2] = {vis + p[0] + 1 - l.t, vis + p[1] + 1 - l.t}, nWarp = vis + min(s.P, r0 + 16),
              whole = vis + r0 + 1;
    const float *own = k + size_t(grp) * s.P * DH, *pre = kp + size_t(bh) * s.Lp * DH;
    const float *vown = v + size_t(grp) * s.P * DH, *vpre = vp + size_t(bh) * s.Lp * DH;
    uint32_t qa[2][4], ga[2][4];
    rows_a(qa, q + size_t(grp) * s.P * DH, DH, r0, s.P, l);
    const float *dout0 = dout + out_row(s, bh, j, 0), *out0 = out + out_row(s, bh, j, 0);
    rows_a(ga, dout0, s.os, r0, s.P, l);
    // D = do·o with do in TF32, as da = do·v reads it: then da − D cancels as the forward pass summed o (a
    // row that sees one key gets da = D up to the order of the sums, and ds = 0).
    float D[2], L2[2], f[2], f2[2], s2[2];
    for (int i = 0; i < 2; ++i) {
        const bool valid = p[i] < s.P;
        const float *dor = dout0 + p[i] * size_t(s.os) + l.t, *orow = out0 + p[i] * size_t(s.os) + l.t;
        float x = 0;
        for (int c = 0; c < 4; ++c)
            x = valid ? fmaf(__uint_as_float(tf32(dor[4 * c])), orow[4 * c], x) : 0.f;
        for (int o = 1; o < 4; o *= 2)
            x += __shfl_xor_sync(0xffffffff, x, o);
        const size_t at = size_t(grp) * s.P + (valid ? p[i] : 0);
        D[i] = x, L2[i] = valid ? lse[at] * Log2e : 0.f, f[i] = valid ? fo[at] : 0.f, s2[i] = valid ? s2o[at] : 1.f;
        f2[i] = f[i] * Log2e;
    }
    float soft[2][4] = {}, raw[2][4] = {}, df[2] = {};
    for (int t0 = 0; t0 < n; t0 += KTile) {
        stage_keys(Ks, own, pre, vis, t0, n);
        stage_keys(Vs, vown, vpre, vis, t0, n);
        __syncthreads();
        sweep(t0, whole, min(KTile, nWarp - t0), [&](auto masked, int k0) {
            float r[4], da[4];
            first(r, qa, Ks, k0, l);
            first(da, ga, Vs, k0, l);
            for (int i = 0; i < 4; ++i) {
                da[i] = ex2(fmaf(f2[i / 2], r[i], -L2[i / 2])) * (da[i] - D[i / 2]);
                if constexpr (decltype(masked)::value) {
                    const bool on = t0 + k0 + 4 * (i % 2) < lim[i / 2];
                    da[i] = on ? da[i] : 0.f, r[i] = on ? r[i] : 0.f;
                }
                df[i / 2] = fmaf(r[i], da[i], df[i / 2]);
            }
            uint32_t a[4];
            as_a(a, da);
            second(soft, a, Ks, k0, l);
            as_a(a, r);
            second(raw, a, Ks, k0, l);
        });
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

// The rows a key kernel reads: q and do of up to 96 rows in shared memory, with f log2(e), lse log2(e), D
// and ds.
struct Rows {
    float q[96 * DH], g[96 * DH];
    float4 x[96];
};
// Rows of group grp into R, zero from P on (rows to the next multiple of 8).
__device__ void stage_rows(Rows &R, const float *q, const float *dout, const float *lse, const float *fo,
                           const float *Dbuf, const float *dsbuf, const Shapes &s, int grp) {
    const int bh = grp / s.T, j = grp % s.T, n = (s.P + 7) / 8 * 8;
    const size_t base = size_t(grp) * s.P;
    for (int i = threadIdx.x; i < 8 * n; i += blockDim.x) {
        const int r = i / 4, p = r % n;
        const bool valid = p < s.P;
        if (r < n)
            put_chunk(R.q, p, i % 4, valid ? q + (base + p) * DH : nullptr);
        else
            put_chunk(R.g, p, i % 4, valid ? dout + out_row(s, bh, j, p) : nullptr);
    }
    for (int p = threadIdx.x; p < n; p += blockDim.x)
        R.x[p] = p < s.P ? make_float4(fo[base + p] * Log2e, lse[base + p] * Log2e, Dbuf[base + p], dsbuf[base + p])
                         : make_float4(0.f, 0.f, 0.f, 0.f);
}
// Add rows r0 … r0 + 7 to dk, dv of the warp's keys (A fragments ka, va). Masked: on(i) says whether score
// i (key g or g + 8 by i / 2, row r0 + t or r0 + t + 4 by i % 2) counts.
template <class Mask, class On>
__device__ void add_rows(float (&dk)[2][4], float (&dv)[2][4], const uint32_t (&ka)[2][4], const uint32_t (&va)[2][4],
                         const Rows &R, int r0, const Lane &l, Mask, On on) {
    float r[4], da[4];
    first(r, ka, R.q, r0, l);
    first(da, va, R.g, r0, l);
    const float4 x[2] = {R.x[r0 + l.t], R.x[r0 + l.t + 4]};
    const float fe[2] = {x[0].x * Ln2, x[1].x * Ln2};
    for (int i = 0; i < 4; ++i) {
        const float4 c = x[i % 2];
        const float e = ex2(fmaf(c.x, r[i], -c.y));
        float dr = fmaf(fe[i % 2] * e, da[i] - c.z, 2 * c.w * r[i]), a = e;
        if constexpr (Mask::value) {
            const bool in = on(i);
            dr = in ? dr : 0.f, a = in ? a : 0.f;
        }
        r[i] = dr, da[i] = a;
    }
    uint32_t a[4];
    as_a(a, r);
    second(dk, a, R.q, r0, l);
    as_a(a, da);
    second(dv, a, R.g, r0, l);
}
// dk, dv (C fragments of 16 keys) to rows r0 + g, r0 + g + 8 of dk, dv, below n.
__device__ void store_keys(float *dk, float *dv, const float (&ck)[2][4], const float (&cv)[2][4], int r0, int n,
                           const Lane &l) {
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
    // Rows below k0 + 16 meet the diagonal; rows from P on are padding.
    const int full = max(k0 + 16, min(s.P / 8 * 8, s.P));
    for (int r0 = k0; r0 < min(k0 + 16, s.P); r0 += 8)
        add_rows(ck, cv, ka, va, R, r0, l, Masked<true>(), [&](int i) {
            const int p = r0 + l.t + 4 * (i % 2);
            return p < s.P && p >= k0 + l.g + 8 * (i / 2);
        });
#pragma unroll 2
    for (int r0 = k0 + 16; r0 < s.P / 8 * 8; r0 += 8)
        add_rows(ck, cv, ka, va, R, r0, l, Masked<false>(), [](int) { return true; });
    for (int r0 = full; r0 < s.P; r0 += 8)
        add_rows(ck, cv, ka, va, R, r0, l, Masked<true>(), [&](int i) { return r0 + l.t + 4 * (i % 2) < s.P; });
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
    const int j1 = min(s.T, (c + 1) * groupsPerChunk), whole = s.P / 8 * 8;
    for (int j = c * groupsPerChunk; j < j1; ++j) {
        const int vis = visible ? visible[j] : vis0;
        if (vis <= u0)
            continue;
        stage_rows(R, q, dout, lse, fo, Dbuf, dsbuf, s, bh * s.T + j);
        __syncthreads();
        if (k0 + 16 <= vis) { // every key of the warp: rows from whole on are the last, partial step
#pragma unroll 2
            for (int r0 = 0; r0 < whole; r0 += 8)
                add_rows(ck, cv, ka, va, R, r0, l, Masked<false>(), [](int) { return true; });
            for (int r0 = whole; r0 < s.P; r0 += 8)
                add_rows(ck, cv, ka, va, R, r0, l, Masked<true>(), [&](int i) { return r0 + l.t + 4 * (i % 2) < s.P; });
        } else if (k0 < vis)
            for (int r0 = 0; r0 < s.P; r0 += 8)
                add_rows(ck, cv, ka, va, R, r0, l, Masked<true>(), [&](int i) {
                    return r0 + l.t + 4 * (i % 2) < s.P && k0 + l.g + 8 * (i / 2) < vis;
                });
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
