// The attention of two_pass_mma.cu with the RMS of the scores replaced by √16: a = softmax(κ ln(t + e) r / 4)
// instead of softmax(κ ln(t + e) r / σ), σ the RMS of the row's scores. The factor f = κ ln(t + e) / 4 of a
// row is then known before its first score, so the forward pass reads the keys once, as FlashAttention
// does: an online softmax keeps the largest scaled score so far and rescales the sums when it grows. The
// backward pass loses the term of ∂σ: the row kernel makes two products per step of keys instead of three,
// and the key kernels are those of two_pass_mma.cu without it. This is a benchmark of a change to the
// model of model_v3.md, not part of it: centi-flash-bench compares it with the kernels of two_pass_mma.cu.
#include "mma_attention.cuh"

namespace {
constexpr float InvSqrtDh = 0.25f; // 1/√DH

// Steps of 8 keys that one online-softmax update covers: the largest score of a row is shared by its 4
// lanes once per chunk, and the sums rescaled once.
constexpr int Chunk = 4;

__global__ void __launch_bounds__(Warps * 32) forward_flash(const float *__restrict__ q, const float *__restrict__ k,
                                                            const float *__restrict__ v, const float *__restrict__ kp,
                                                            const float *__restrict__ vp,
                                                            const float *__restrict__ gain,
                                                            const float *__restrict__ lam,
                                                            const int *__restrict__ visible, int vis0,
                                                            float *__restrict__ out, float *__restrict__ lse,
                                                            float *__restrict__ fo, Shapes s) {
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
    const int lim[2] = {vis + p[0] + 1 - l.t, vis + p[1] + 1 - l.t};
    float f[2], f2[2];
    for (int i = 0; i < 2; ++i) {
        f[i] = p[i] < s.P ? gain[bh % s.H] * lam[j * s.P + p[i]] * InvSqrtDh : 0.f;
        f2[i] = f[i] * Log2e;
    }
    // m: the largest f r log2(e) so far; den and acc: Σ 2^(f r log2(e) − m) and Σ 2^(…) v.
    float m[2] = {-INFINITY, -INFINITY}, den[2] = {}, acc[2][4] = {};
    // Steps k0, k0 + 8, … of a chunk (count of them): the scores, their largest, the rescaling, then the
    // probabilities into den and acc.
    auto chunk = [&](auto masked, int t0, int k0, int count) {
        float c[Chunk][4], top[2] = {m[0], m[1]};
#pragma unroll
        for (int st = 0; st < Chunk; ++st)
            if (st < count) {
                first(c[st], qa, Ks, k0 + 8 * st, l);
                for (int i = 0; i < 4; ++i) {
                    float x = f2[i / 2] * c[st][i];
                    if constexpr (decltype(masked)::value)
                        x = t0 + k0 + 8 * st + 4 * (i % 2) < lim[i / 2] ? x : -INFINITY;
                    c[st][i] = x;
                    top[i / 2] = fmaxf(top[i / 2], x);
                }
            }
        float off[2];
        for (int i = 0; i < 2; ++i) {
            for (int o = 1; o < 4; o *= 2)
                top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffff, top[i], o));
            off[i] = top[i] == -INFINITY ? 0.f : top[i]; // a row with no key yet keeps sums of 0
            const float scale = ex2(m[i] - off[i]);
            m[i] = top[i], den[i] *= scale;
            for (int h = 0; h < 2; ++h)
                acc[h][2 * i] *= scale, acc[h][2 * i + 1] *= scale;
        }
#pragma unroll
        for (int st = 0; st < Chunk; ++st)
            if (st < count) {
                for (int i = 0; i < 4; ++i)
                    c[st][i] = ex2(c[st][i] - off[i / 2]);
                den[0] += c[st][0] + c[st][1], den[1] += c[st][2] + c[st][3];
                uint32_t a[4];
                as_a(a, c[st]);
                second(acc, a, Vs, k0 + 8 * st, l);
            }
    };
    for (int t0 = 0; t0 < n; t0 += KTile) {
        stage_keys(Ks, own, pre, vis, t0, n);
        stage_keys(Vs, vown, vpre, vis, t0, n);
        __syncthreads();
        const int end = min(KTile, nWarp - t0), full = max(0, min(end, (whole - t0) / 8 * 8));
        int k0 = 0;
        for (; k0 < full; k0 += 8 * Chunk)
            chunk(Masked<false>(), t0, k0, min(Chunk, (full - k0) / 8));
        for (k0 = full; k0 < end; k0 += 8 * Chunk)
            chunk(Masked<true>(), t0, k0, min(Chunk, (end - k0 + 7) / 8));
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
            lse[at] = (m[i] + log2f(den[i])) * Ln2;
            fo[at] = f[i];
        }
    }
}

// dq of each row, D = do·o for the key kernels and the gain gradient of each group. With g = a (da − D),
// dq = f Σ g k, and ∂L/∂f = Σ g r = q·Σ g k: one product per step besides the scores and da.
__global__ void __launch_bounds__(Warps * 32) rows_flash(const float *__restrict__ q, const float *__restrict__ k,
                                                         const float *__restrict__ v, const float *__restrict__ kp,
                                                         const float *__restrict__ vp, const float *__restrict__ lam,
                                                         const int *__restrict__ visible, int vis0,
                                                         const float *__restrict__ out,
                                                         const float *__restrict__ dout,
                                                         const float *__restrict__ lse, const float *__restrict__ fo,
                                                         float *__restrict__ dq, float *__restrict__ DOut,
                                                         float *__restrict__ dgainPart, Shapes s) {
    __shared__ __align__(16) float Ks[KTile * DH], Vs[KTile * DH];
    __shared__ float partial[Warps];
    const Lane l;
    const int grp = blockIdx.x, bh = grp / s.T, j = grp % s.T, vis = visible ? visible[j] : vis0, n = vis + s.P;
    const int w = threadIdx.x / 32, r0 = 16 * w, p[2] = {r0 + l.g, r0 + l.g + 8};
    const int lim[2] = {vis + p[0] + 1 - l.t, vis + p[1] + 1 - l.t}, nWarp = vis + min(s.P, r0 + 16),
              whole = vis + r0 + 1;
    const float *own = k + size_t(grp) * s.P * DH, *pre = kp + size_t(bh) * s.Lp * DH;
    const float *vown = v + size_t(grp) * s.P * DH, *vpre = vp + size_t(bh) * s.Lp * DH;
    const float *q0 = q + size_t(grp) * s.P * DH;
    uint32_t qa[2][4], ga[2][4];
    rows_a(qa, q0, DH, r0, s.P, l);
    const float *dout0 = dout + out_row(s, bh, j, 0), *out0 = out + out_row(s, bh, j, 0);
    rows_a(ga, dout0, s.os, r0, s.P, l);
    // D = do·o with do in TF32, as da = do·v reads it (two_pass_mma.cu).
    float D[2], L2[2], f[2], f2[2];
    for (int i = 0; i < 2; ++i) {
        const bool valid = p[i] < s.P;
        const float *dor = dout0 + p[i] * size_t(s.os) + l.t, *orow = out0 + p[i] * size_t(s.os) + l.t;
        float x = 0;
        for (int c = 0; c < 4; ++c)
            x = valid ? fmaf(__uint_as_float(tf32(dor[4 * c])), orow[4 * c], x) : 0.f;
        for (int o = 1; o < 4; o *= 2)
            x += __shfl_xor_sync(0xffffffff, x, o);
        const size_t at = size_t(grp) * s.P + (valid ? p[i] : 0);
        D[i] = x, L2[i] = valid ? lse[at] * Log2e : 0.f, f[i] = valid ? fo[at] : 0.f;
        f2[i] = f[i] * Log2e;
    }
    float soft[2][4] = {};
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
                if constexpr (decltype(masked)::value)
                    da[i] = t0 + k0 + 4 * (i % 2) < lim[i / 2] ? da[i] : 0.f;
            }
            uint32_t a[4];
            as_a(a, da);
            second(soft, a, Ks, k0, l);
        });
        __syncthreads();
    }
    float gsum = 0;
    for (int i = 0; i < 2; ++i) {
        // ∂L/∂f = q·Σ g k over the 16 channels: lane t holds channels 8h + 2t, 8h + 2t + 1.
        const int pr = p[i] < s.P ? p[i] : 0;
        float df = 0;
        for (int h = 0; h < 2; ++h) {
            const float2 x = *reinterpret_cast<const float2 *>(q0 + size_t(pr) * DH + 8 * h + 2 * l.t);
            df = fmaf(x.x, soft[h][2 * i], fmaf(x.y, soft[h][2 * i + 1], df));
        }
        for (int o = 1; o < 4; o *= 2)
            df += __shfl_xor_sync(0xffffffff, df, o);
        if (p[i] >= s.P)
            continue;
        const size_t row = size_t(grp) * s.P + p[i];
        for (int h = 0; h < 2; ++h)
            *reinterpret_cast<float2 *>(dq + row * DH + 8 * h + 2 * l.t) =
                make_float2(f[i] * soft[h][2 * i], f[i] * soft[h][2 * i + 1]);
        if (l.t == 0) {
            DOut[row] = D[i];
            gsum += df * lam[j * s.P + p[i]] * InvSqrtDh;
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

// out, lse and f = κ ln(t + e) / 4 of every row: the shapes and layouts of two_pass_mma_forward.
void flash_mma_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                       const float *gain, const float *lam, const int *visible, int vis0, float *out, float *lse,
                       float *f, int BH, int H, int T, int P, int Lp, int os, cudaStream_t stream) {
    const Shapes s{H, T, P, Lp, os};
    forward_flash<<<BH * T, 32 * ((P + 15) / 16), 0, stream>>>(q, k, v, kp, vp, gain, lam, visible, vis0, out, lse, f,
                                                               s);
}

// dq, dk, dv, the partial dkp, dvp of the prefix by chunk of groups, and the gain gradient by group.
void flash_mma_backward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                        const float *lam, const int *visible, int vis0, const float *out, const float *dout,
                        const float *lse, const float *f, float *dq, float *dk, float *dv, float *D, float *dgainPart,
                        float *dkpPart, float *dvpPart, int chunks, int BH, int H, int T, int P, int Lp, int os,
                        cudaStream_t stream) {
    const Shapes s{H, T, P, Lp, os};
    const int threads = 32 * ((P + 15) / 16);
    rows_flash<<<BH * T, threads, 0, stream>>>(q, k, v, kp, vp, lam, visible, vis0, out, dout, lse, f, dq, D,
                                               dgainPart, s);
    own_tc<false><<<BH * T, threads, 0, stream>>>(q, k, v, dout, lse, f, D, nullptr, dk, dv, s);
    if (Lp > 0) {
        const int per = (T + chunks - 1) / chunks;
        prefix_tc<false><<<dim3(BH, chunks, (Lp + 16 * Warps - 1) / (16 * Warps)), 32 * Warps, 0, stream>>>(
            q, kp, vp, dout, lse, f, D, nullptr, visible, vis0, dkpPart, dvpPart, per, s);
    }
}
