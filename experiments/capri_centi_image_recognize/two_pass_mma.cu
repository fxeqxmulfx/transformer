// The attention of two_pass_attention.cu on tensor cores, in TF32 with FP32 sums, for heads of 16 channels
// and groups of at most 96 rows: the forks and pass 1 of centi-v3-cuda. A block takes a group, and a warp
// 16 of its rows (the forward pass and the row kernel of the backward pass, which stream the keys through
// shared memory) or 16 of its keys (the key kernels, which stream the rows); every product runs on
// mma.sync m16n8k8. The scores, their RMS and extremes, the softmax and every sum over rows or keys stay in
// FP32; only the operands of the products are rounded to TF32, as in the matrix products of the model.
// Row p of group j sees the concatenated keys u < visible[j] + p + 1: the prefix, then its own rows.
//
// The shared pieces, fragments and shared-memory layout are in mma_attention.cuh.
#include "mma_attention.cuh"

namespace {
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
    own_tc<true><<<BH * T, threads, 0, stream>>>(q, k, v, dout, lse, f, D, ds, dk, dv, s);
    if (Lp > 0) {
        const int per = (T + chunks - 1) / chunks;
        prefix_tc<true><<<dim3(BH, chunks, (Lp + 16 * Warps - 1) / (16 * Warps)), 32 * Warps, 0, stream>>>(
            q, kp, vp, dout, lse, f, D, ds, visible, vis0, dkpPart, dvpPart, per, s);
    }
}
