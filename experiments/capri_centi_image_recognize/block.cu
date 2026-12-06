// A whole Centi block for short sequences (the tile encoder and decoder), fused so that no
// intermediate leaves the chip. One CTA keeps one sequence in shared memory:
//   qkv = x Wqkv;  q~, k~ = the rotated queries and keys with their shared RMS scale
//   att = causal attention of query rows first..n-1 (formulas in attention.cu)
//   y   = x + gamma rms(att Wout);  u = rms(silu(y Wup));  out = y + gamma rms(u Wdown)
// with rms(a) = a rsqrt(mean(a^2) + 1e-5), as in rows.cu. The projections and weight gradients
// run in FP32 on CUDA cores, or on tensor cores in TF32 under Precision::Tf32; with 16-wide
// heads the TF32 kernels also compute the attention scores and value sums on tensor cores.
// Every sum accumulates in FP32, and softmax and normalization stay in FP32. The backward pass
// recomputes the block from x, keeps every intermediate in shared memory and accumulates the
// weight, rotary-angle and gain gradients per CTA over the sequences it handles; the caller
// sums the CTA partials, so the sums do not depend on scheduling.
//
// Activations are row-major with leading dimensions of width + 4 floats, so the rows read by
// eight consecutive lanes fall in distinct banks. The FP32 GEMMs (tile.cuh) give each thread a
// few rows, a fixed stride apart, by four adjacent columns; the TF32 ones give each warp 16 rows
// by 16 columns. Both read the weights through the read-only cache.
#include "norm_eps.hpp"
#include "tile.cuh"
#include <type_traits>

namespace {
constexpr int MaxRows = 52;
// Tc: the projections and weight gradients run on tensor cores in TF32 (Precision::Tf32);
// otherwise in FP32 on CUDA cores.
template <int D_, int F_, int H_, bool Tc_> struct Dims {
    static constexpr int D = D_, F = F_, H = H_, DH = D / H, B = DH / 2, Q = 3 * D;
    static constexpr bool Tc = Tc_;
    static constexpr int LD = D + 4, LQ = Q + 4, LF = F + 4;
    // Weights packed as Wqkv [D][3D] | Wout [D][D] | Wup [D][F] | Wdown [F][D], and their
    // transposes at the same offsets of a second pack.
    static constexpr int OQKV = 0, OOUT = 3 * D * D, OUP = 4 * D * D, ODOWN = 4 * D * D + D * F;
    static constexpr int WG = 4 * D * D + 2 * D * F;
};
// C = A W for rows r0 .. NP - 1 (see gemm and mma_gemm).
template <class T, int K, int N, typename Put>
__device__ void project(const float *A, int lda, const float *__restrict__ W, int r0, int NP, Put put) {
    if constexpr (T::Tc)
        mma_gemm<K, N>(A, lda, W, r0, NP, put);
    else
        gemm<K, N>(A, lda, W, r0, NP, put);
}

// The backward CTA owns the four weight gradients in registers, 16 floats a thread, and sums
// them over every row of every sequence. Each owner type gives accumulate(acc, A, lda, G, ldg,
// r0, NP): acc += A^T G over rows r0 .. NP - 1 (A [rows][K], G [rows][N]), and write(acc, out),
// which puts the owned part at its place in a pack-ordered gradient row (rows need not be
// 16-byte aligned).
//
// FP32: threads [First, End) own the 4 x 4 tiles of the K x N matrix at pack offset Offset, in
// row-major tile order.
template <int K, int N_, int Offset_, int First> struct Owned {
    static constexpr int N = N_, Offset = Offset_, End = First + (K / 4) * (N / 4);
    __device__ static bool mine() {
        return int(threadIdx.x) >= First && int(threadIdx.x) < End;
    }
    __device__ static int row() {
        return 4 * ((int(threadIdx.x) - First) / (N / 4));
    }
    __device__ static int column() {
        return 4 * ((int(threadIdx.x) - First) % (N / 4));
    }
    __device__ static void accumulate(float (&acc)[16], const float *A, int lda, const float *G, int ldg, int r0,
                                      int NP) {
        if (!mine())
            return;
        const int i = row(), j = column();
        for (int r = r0; r < NP; ++r) {
            const float4 a = ld4(A + r * lda + i), g = ld4(G + r * ldg + j);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float x = lane4(a, e);
                acc[4 * e] = fmaf(x, g.x, acc[4 * e]);
                acc[4 * e + 1] = fmaf(x, g.y, acc[4 * e + 1]);
                acc[4 * e + 2] = fmaf(x, g.z, acc[4 * e + 2]);
                acc[4 * e + 3] = fmaf(x, g.w, acc[4 * e + 3]);
            }
        }
    }
    __device__ static void write(const float (&acc)[16], float *out) {
        if (!mine())
            return;
        const int i = row(), j = column();
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int f = 0; f < 4; ++f)
                out[Offset + (i + e) * N + j + f] = acc[4 * e + f];
    }
};
// TF32: warps [First, End) own the K x N matrix at pack offset Offset, 16 rows by 32 columns
// (four m16n8 product tiles, acc[4 j ..] tile j) each, in row-major order.
template <int K, int N_, int Offset_, int First> struct WarpOwned {
    static constexpr int N = N_, Offset = Offset_, End = First + K * N / 512;
    static_assert(K % 16 == 0 && N % 32 == 0, "A warp owns whole 16 x 32 blocks");
    __device__ static int warp() {
        return int(threadIdx.x >> 5) - First;
    }
    __device__ static bool mine() {
        return warp() >= 0 && warp() < End - First;
    }
    __device__ static void accumulate(float (&acc)[16], const float *A, int lda, const float *G, int ldg, int r0,
                                      int NP) {
        if (!mine())
            return;
        const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
        const int i = 16 * (warp() / (N / 32)) + g, j = 32 * (warp() % (N / 32)) + g;
        // The left operand is A^T: its 16 x 8 tile at rows i .., columns (sequence rows) r ..
        for (int r = r0; r < NP; r += 8) {
            const int ra = r + t, rb = r + t + 4;
            const bool va = ra < NP, vb = rb < NP;
            const float *pa = A + ra * lda + i, *pb = A + rb * lda + i, *ga = G + ra * ldg + j, *gb = G + rb * ldg + j;
            const uint32_t a[4] = {tf32(va ? pa[0] : 0.f), tf32(va ? pa[8] : 0.f), tf32(vb ? pb[0] : 0.f),
                                   tf32(vb ? pb[8] : 0.f)};
#pragma unroll
            for (int n = 0; n < 4; ++n)
                mma(acc + 4 * n, a, tf32(va ? ga[8 * n] : 0.f), tf32(vb ? gb[8 * n] : 0.f));
        }
    }
    __device__ static void write(const float (&acc)[16], float *out) {
        if (!mine())
            return;
        const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
        float *o = out + Offset + (16 * (warp() / (N / 32)) + g) * N + 32 * (warp() % (N / 32)) + 2 * t;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            o[8 * n] = acc[4 * n];
            o[8 * n + 1] = acc[4 * n + 1];
            o[8 * N + 8 * n] = acc[4 * n + 2];
            o[8 * N + 8 * n + 1] = acc[4 * n + 3];
        }
    }
};
template <class T, int K, int N, int Offset, int First>
using Owner = std::conditional_t<T::Tc, WarpOwned<K, N, Offset, First>, Owned<K, N, Offset, First>>;
// End counts threads for Owned and warps for WarpOwned.
template <class T> struct Owners {
    using Qkv = Owner<T, T::D, T::Q, T::OQKV, 0>;
    using Out = Owner<T, T::D, T::D, T::OOUT, Qkv::End>;
    using Up = Owner<T, T::D, T::F, T::OUP, Out::End>;
    using Down = Owner<T, T::F, T::D, T::ODOWN, Up::End>;
    static constexpr int Threads = T::Tc ? 32 * Down::End : Down::End;
};

// fn(row, quad lane) for rows r0 .. NP - 1, four threads per row. Every thread makes the
// same calls (rows past NP included), so fn may reduce over the quad with shuffles.
template <typename Fn> __device__ void per_row(int r0, int NP, Fn fn) {
    for (int base = r0; base < NP; base += int(blockDim.x) / 4)
        fn(base + int(threadIdx.x >> 2), int(threadIdx.x & 3));
}
// Y = X + gamma rms(A) (Y may alias X). With NA, also rms(A) there (NA may alias A) and
// the scale rsqrt(mean(A^2) + 1e-5) in RA.
template <int W>
__device__ void residual_rows(const float *X, const float *A, float *Y, int ld, float *NA, float *RA, int r0, int NP,
                              float gamma) {
    constexpr int C = W / 4;
    per_row(r0, NP, [&](int r, int q) {
        const bool live = r < NP;
        float a[C] = {}, ss = 0;
        if (live)
            load<C>(a, A + r * ld + q * C);
#pragma unroll
        for (int e = 0; e < C; ++e)
            ss = fmaf(a[e], a[e], ss);
        const float ra = rsqrtf(quad_sum(ss) / float(W) + centi::rmsEpsilon);
        if (!live)
            return;
        float x[C];
        load<C>(x, X + r * ld + q * C);
#pragma unroll
        for (int e = 0; e < C; ++e)
            x[e] = fmaf(gamma * ra, a[e], x[e]);
        store<C>(Y + r * ld + q * C, x);
        if (NA) {
#pragma unroll
            for (int e = 0; e < C; ++e)
                a[e] *= ra;
            store<C>(NA + r * ld + q * C, a);
            if (q == 0)
                RA[r] = ra;
        }
    });
}
// U = rms(silu(Hh)) (U may alias Hh).
template <int W> __device__ void gate_rows(const float *Hh, float *U, int ld, int r0, int NP) {
    constexpr int C = W / 4;
    per_row(r0, NP, [&](int r, int q) {
        const bool live = r < NP;
        float s[C] = {}, ss = 0, sigma;
        if (live)
            load<C>(s, Hh + r * ld + q * C);
#pragma unroll
        for (int e = 0; e < C; ++e) {
            s[e] = silu(s[e], sigma);
            ss = fmaf(s[e], s[e], ss);
        }
        const float ru = rsqrtf(quad_sum(ss) / float(W) + centi::rmsEpsilon);
        if (!live)
            return;
#pragma unroll
        for (int e = 0; e < C; ++e)
            s[e] *= ru;
        store<C>(U + r * ld + q * C, s);
    });
}
// out row r - first = Y + gamma rms(Cc) for rows first .. n - 1.
template <int W>
__device__ void output_rows(const float *Y, const float *Cc, int ld, float *out, int first, int n, int r0, int NP,
                            float gamma) {
    constexpr int C = W / 4;
    per_row(r0, NP, [&](int r, int q) {
        const bool live = r < NP;
        float c[C] = {}, ss = 0;
        if (live)
            load<C>(c, Cc + r * ld + q * C);
#pragma unroll
        for (int e = 0; e < C; ++e)
            ss = fmaf(c[e], c[e], ss);
        const float rc = gamma * rsqrtf(quad_sum(ss) / float(W) + centi::rmsEpsilon);
        if (r < first || r >= n)
            return;
        float y[C];
        load<C>(y, Y + r * ld + q * C);
#pragma unroll
        for (int e = 0; e < C; ++e)
            y[e] = fmaf(rc, c[e], y[e]);
#pragma unroll
        for (int e = 0; e < C; e += 4)
            st4(out + size_t(r - first) * W + q * C + e, make_float4(y[e], y[e + 1], y[e + 2], y[e + 3]));
    });
}
// From the output gradient g (global, rows first .. n - 1): DY = g and, in place of Cc,
// dC = gamma (rc g - rc^3 mean(g c) c); both zero on the other rows.
template <int W>
__device__ void output_backward_rows(float *Cc, float *DY, int ld, const float *g, int first, int n, int r0, int NP,
                                     float gamma) {
    constexpr int C = W / 4;
    per_row(r0, NP, [&](int r, int q) {
        const bool live = r < NP, in = live && r >= first && r < n;
        float c[C] = {}, gv[C] = {}, ss = 0, gc = 0;
        if (live)
            load<C>(c, Cc + r * ld + q * C);
        if (in) {
#pragma unroll
            for (int e = 0; e < C; e += 4) {
                const float4 t = ldg4(g + size_t(r - first) * W + q * C + e);
                gv[e] = t.x;
                gv[e + 1] = t.y;
                gv[e + 2] = t.z;
                gv[e + 3] = t.w;
            }
        }
#pragma unroll
        for (int e = 0; e < C; ++e) {
            ss = fmaf(c[e], c[e], ss);
            gc = fmaf(gv[e], c[e], gc);
        }
        const float rc = rsqrtf(quad_sum(ss) / float(W) + centi::rmsEpsilon);
        const float k = rc * rc * rc * quad_sum(gc) / float(W);
        if (!live)
            return;
        store<C>(DY + r * ld + q * C, gv);
#pragma unroll
        for (int e = 0; e < C; ++e)
            c[e] = gamma * (rc * gv[e] - k * c[e]);
        store<C>(Cc + r * ld + q * C, c);
    });
}
// In place of the gradient G of u = rms(silu(h)), the gradient of h.
template <int W> __device__ void gate_backward_rows(const float *Hh, float *G, int ld, int r0, int NP) {
    constexpr int C = W / 4;
    per_row(r0, NP, [&](int r, int q) {
        const bool live = r < NP;
        float h[C] = {}, g[C] = {}, s[C], sg[C], ss = 0, gs = 0;
        if (live) {
            load<C>(h, Hh + r * ld + q * C);
            load<C>(g, G + r * ld + q * C);
        }
#pragma unroll
        for (int e = 0; e < C; ++e) {
            s[e] = silu(h[e], sg[e]);
            ss = fmaf(s[e], s[e], ss);
            gs = fmaf(g[e], s[e], gs);
        }
        const float ru = rsqrtf(quad_sum(ss) / float(W) + centi::rmsEpsilon);
        const float k = ru * ru * ru * quad_sum(gs) / float(W);
        if (!live)
            return;
#pragma unroll
        for (int e = 0; e < C; ++e)
            g[e] = (ru * g[e] - k * s[e]) * sg[e] * (1.f + h[e] * (1.f - sg[e]));
        store<C>(G + r * ld + q * C, g);
    });
}
// In place of NA = rms(a) (scale RA), the gradient of a from the gradient G of
// y = x + gamma rms(a): gamma RA (g - mean(g NA) NA).
template <int W>
__device__ void residual_backward_rows(float *NA, const float *RA, const float *G, int ld, int r0, int NP,
                                       float gamma) {
    constexpr int C = W / 4;
    per_row(r0, NP, [&](int r, int q) {
        const bool live = r < NP;
        float na[C] = {}, g[C] = {}, gn = 0;
        if (live) {
            load<C>(na, NA + r * ld + q * C);
            load<C>(g, G + r * ld + q * C);
        }
#pragma unroll
        for (int e = 0; e < C; ++e)
            gn = fmaf(g[e], na[e], gn);
        const float m = quad_sum(gn) / float(W);
        if (!live)
            return;
        const float s = gamma * RA[r];
#pragma unroll
        for (int e = 0; e < C; ++e)
            na[e] = s * (g[e] - m * na[e]);
        store<C>(NA + r * ld + q * C, na);
    });
}
// Zero rows [r0, first) and [n, NP) of a [rows][W] buffer.
template <int W> __device__ void clear_rows(float *S, int ld, int r0, int first, int n, int NP) {
    for (int t = threadIdx.x; t < (NP - r0) * (W / 4); t += blockDim.x) {
        const int r = r0 + t / (W / 4), c = 4 * (t % (W / 4));
        if (r < first || r >= n)
            st4(S + r * ld + c, make_float4(0, 0, 0, 0));
    }
}
// x rows 0 .. n - 1 of one sequence into XS, zero rows n .. NP - 1.
template <int D> __device__ void load_rows(float *XS, int ld, const float *x, int n, int NP) {
    for (int t = threadIdx.x; t < NP * (D / 4); t += blockDim.x) {
        const int r = t / (D / 4), c = 4 * (t % (D / 4));
        st4(XS + r * ld + c, r < n ? ldg4(x + r * D + c) : make_float4(0, 0, 0, 0));
    }
}
// q~ and k~ of rows 0 .. n - 1 in place; their shared scale per (head, row) into invs if given.
// trig holds cos theta [n][B], then sin theta [n][B].
template <class T> __device__ void rotate_rows(float *QS, const float *trig, float *invs, int n, int NP, centi::AttentionEpsilon eps) {
    for (int item = threadIdx.x; item < n * T::H; item += blockDim.x) {
        const int r = item % n, h = item / n;
        float *qp = QS + r * T::LQ + h * T::DH, *kp = qp + T::D;
        float q[T::DH], k[T::DH], sq = 0;
        load<T::DH>(q, qp);
        load<T::DH>(k, kp);
#pragma unroll
        for (int e = 0; e < T::DH; ++e)
            sq = fmaf(q[e], q[e], fmaf(k[e], k[e], sq));
        const float inv = rsqrtf(sq / float(2 * T::DH) + eps.qk);
#pragma unroll
        for (int b = 0; b < T::B; ++b) {
            const float cs = __ldg(trig + r * T::B + b), sn = __ldg(trig + (n + r) * T::B + b);
            const float ql = q[b] * inv, qh = q[b + T::B] * inv, kl = k[b] * inv, kh = k[b + T::B] * inv;
            q[b] = cs * ql - sn * qh;
            q[b + T::B] = sn * ql + cs * qh;
            k[b] = cs * kl - sn * kh;
            k[b + T::B] = sn * kl + cs * kh;
        }
        store<T::DH>(qp, q);
        store<T::DH>(kp, k);
        if (invs)
            invs[h * NP + r] = inv;
    }
}
// fn(item, quad lane, live) for items 0 .. count - 1, four threads per item. Every thread
// makes the same calls, so fn may reduce over the quad with shuffles.
template <typename Fn> __device__ void per_item(int count, Fn fn) {
    for (int base = 0; base < 4 * count; base += blockDim.x) {
        const int t = base + int(threadIdx.x);
        fn(t >> 2, t & 3, (t >> 2) < count);
    }
}
__device__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(Full, v, 1));
    return fmaxf(v, __shfl_xor_sync(Full, v, 2));
}
__device__ float quad_min(float v) {
    v = fminf(v, __shfl_xor_sync(Full, v, 1));
    return fminf(v, __shfl_xor_sync(Full, v, 2));
}
template <int N> __device__ void quad_sum(float (&v)[N]) {
#pragma unroll
    for (int e = 0; e < N; ++e)
        v[e] = quad_sum(v[e]);
}
// Lane q of a quad stores the four-value chunks q, q + 4, ... of v.
template <int N> __device__ void store_part(float *p, const float (&v)[N], int q, float scale = 1.f) {
#pragma unroll
    for (int e = 0; e < N; e += 4)
        if (((e >> 2) & 3) == q)
            st4(p + e, make_float4(v[e] * scale, v[e + 1] * scale, v[e + 2] * scale, v[e + 3] * scale));
}
// The four lanes of a query row's quad take keys j = lane, lane + 4, ... <= last. Returns the
// scale a = r gain log(i + e) and the score maximum m of row i (pass one); r and c = gain
// log(i + e) as well.
template <class T>
__device__ void row_scale(const float (&q)[T::DH], const float *ks, int i, int last, int lane, float gain, float &r,
                          float &c, float &a, float &m, centi::AttentionEpsilon eps) {
    float sq = 0, hi = -INFINITY, lo = INFINITY;
    for (int j = lane; j <= last; j += 4) {
        const float raw = dot<T::DH>(q, ks + j * T::LQ);
        sq = fmaf(raw, raw, sq);
        hi = fmaxf(hi, raw);
        lo = fminf(lo, raw);
    }
    sq = quad_sum(sq);
    hi = quad_max(hi);
    lo = quad_min(lo);
    r = rsqrtf(sq / float(i + 1) + eps.scores);
    c = gain * logf(float(i) + E);
    a = r * c;
    m = a >= 0 ? a * hi : a * lo;
}
// Attention outputs of rows first .. n - 1 into AS.
template <class T> __device__ void attend(const float *QS, float *AS, const float *gain, int first, int n, centi::AttentionEpsilon eps) {
    const int nq = n - first;
    per_item(nq * T::H, [&](int item, int lane, bool live) {
        const int i = live ? first + item % nq : first, h = live ? item / nq : 0, last = live ? i : -1;
        const float *ks = QS + T::D + h * T::DH, *vs = QS + 2 * T::D + h * T::DH;
        float q[T::DH], acc[T::DH] = {}, r, c, a, m, l = 0;
        load<T::DH>(q, QS + i * T::LQ + h * T::DH);
        row_scale<T>(q, ks, i, last, lane, __ldg(gain + h), r, c, a, m, eps);
        for (int j = lane; j <= last; j += 4) {
            const float e = __expf(dot<T::DH>(q, ks + j * T::LQ) * a - m);
            l += e;
            axpy<T::DH>(acc, e, vs + j * T::LQ);
        }
        l = quad_sum(l);
        quad_sum<T::DH>(acc);
        if (live)
            store_part<T::DH>(AS + i * T::LD + h * T::DH, acc, lane, 1.f / l);
    });
}
// Row pass of the attention backward for query rows first .. n - 1: dq~ into DQ, the softmax
// statistics (a, m, 1/l, pd, bb) into STAT [heads][rows][5], gain terms into DGS [heads][rows].
template <class T>
__device__ void attention_rows_backward(const float *QS, const float *GO, float *DQ, float *STAT, float *DGS,
                                        const float *gain, int first, int n, int NP, centi::AttentionEpsilon eps) {
    const int nq = n - first;
    per_item(nq * T::H, [&](int item, int lane, bool live) {
        const int i = live ? first + item % nq : first, h = live ? item / nq : 0, last = live ? i : -1;
        const float *ks = QS + T::D + h * T::DH, *vs = QS + 2 * T::D + h * T::DH;
        float q[T::DH], go[T::DH], dq[T::DH] = {}, r, c, a, m;
        load<T::DH>(q, QS + i * T::LQ + h * T::DH);
        load<T::DH>(go, GO + i * T::LD + h * T::DH);
        row_scale<T>(q, ks, i, last, lane, __ldg(gain + h), r, c, a, m, eps);
        float l = 0, edp = 0, edpraw = 0, eraw = 0;
        for (int j = lane; j <= last; j += 4) {
            const float raw = dot<T::DH>(q, ks + j * T::LQ), dp = dot<T::DH>(go, vs + j * T::LQ);
            const float e = __expf(raw * a - m);
            l += e;
            edp = fmaf(e, dp, edp);
            edpraw = fmaf(e * dp, raw, edpraw);
            eraw = fmaf(e, raw, eraw);
        }
        l = quad_sum(l);
        edp = quad_sum(edp);
        edpraw = quad_sum(edpraw);
        eraw = quad_sum(eraw);
        const float il = 1.f / l, pd = edp * il, dsraw = (edpraw - pd * eraw) * il;
        const float bb = dsraw * c * r * r * r / float(i + 1);
        for (int j = lane; j <= last; j += 4) {
            const float raw = dot<T::DH>(q, ks + j * T::LQ), dp = dot<T::DH>(go, vs + j * T::LQ);
            const float p = __expf(raw * a - m) * il;
            axpy<T::DH>(dq, p * (dp - pd) * a - bb * raw, ks + j * T::LQ);
        }
        quad_sum<T::DH>(dq);
        if (!live)
            return;
        store_part<T::DH>(DQ + i * T::LD + h * T::DH, dq, lane);
        if (lane == 0) {
            DGS[h * NP + i] = dsraw * r * logf(float(i) + E);
            float *st = STAT + (h * NP + i) * 5;
            st[0] = a;
            st[1] = m;
            st[2] = il;
            st[3] = pd;
            st[4] = bb;
        }
    });
}
// Back through the rotation and the shared QK scale: tq, tk are q~, k~ and gq, gk their
// gradients; afterwards gq, gk are the gradients of the projected q and k. cosines and sines
// are the row's cos theta and sin theta.
template <int D>
__device__ void rotation_backward(float (&tq)[D], float (&tk)[D], float (&gq)[D], float (&gk)[D], const float *cosines,
                                  const float *sines, float inv, float (&dtheta)[D / 2]) {
    constexpr int B = D / 2;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float cs = __ldg(cosines + b), sn = __ldg(sines + b);
        const float gql = gq[b], gqh = gq[b + B], gkl = gk[b], gkh = gk[b + B];
        const float tql = tq[b], tqh = tq[b + B], tkl = tk[b], tkh = tk[b + B];
        dtheta[b] = -gql * tqh + gqh * tql - gkl * tkh + gkh * tkl;
        gq[b] = cs * gql + sn * gqh;
        gq[b + B] = -sn * gql + cs * gqh;
        gk[b] = cs * gkl + sn * gkh;
        gk[b + B] = -sn * gkl + cs * gkh;
        tq[b] = cs * tql + sn * tqh;
        tq[b + B] = -sn * tql + cs * tqh;
        tk[b] = cs * tkl + sn * tkh;
        tk[b + B] = -sn * tkl + cs * tkh;
    }
    float G = 0;
#pragma unroll
    for (int e = 0; e < D; ++e)
        G += gq[e] * tq[e] + gk[e] * tk[e];
    G /= float(2 * D);
#pragma unroll
    for (int e = 0; e < D; ++e) {
        gq[e] = inv * (gq[e] - G * tq[e]);
        gk[e] = inv * (gk[e] - G * tk[e]);
    }
}
// Column pass for key rows 0 .. n - 1: dk~ and dv, then back through the rotation with the
// row's dq~; writes dq, dk, dv into DQKV and the angle gradients into DTS [heads][rows][B].
template <class T>
__device__ void attention_cols_backward(const float *QS, const float *GO, const float *DQ, const float *STAT,
                                        const float *INV, const float *trig, float *DQKV, float *DTS, int first,
                                        int n, int NP) {
    per_item(n * T::H, [&](int item, int lane, bool live) {
        const int j = live ? item % n : 0, h = live ? item / n : 0, end = live ? n : 0;
        float k[T::DH], v[T::DH], dk[T::DH] = {}, dv[T::DH] = {};
        load<T::DH>(k, QS + j * T::LQ + T::D + h * T::DH);
        load<T::DH>(v, QS + j * T::LQ + 2 * T::D + h * T::DH);
        for (int i = (j > first ? j : first) + lane; i < end; i += 4) {
            const float *qi = QS + i * T::LQ + h * T::DH, *gi = GO + i * T::LD + h * T::DH;
            const float *st = STAT + (h * NP + i) * 5;
            const float raw = dot<T::DH>(k, qi), dp = dot<T::DH>(v, gi), ai = st[0];
            const float p = __expf(raw * ai - st[1]) * st[2];
            axpy<T::DH>(dk, p * (dp - st[3]) * ai - st[4] * raw, qi);
            axpy<T::DH>(dv, p, gi);
        }
        quad_sum<T::DH>(dk);
        quad_sum<T::DH>(dv);
        if (!live)
            return;
        float tq[T::DH], gq[T::DH] = {}, dtheta[T::B];
        load<T::DH>(tq, QS + j * T::LQ + h * T::DH);
        if (j >= first)
            load<T::DH>(gq, DQ + j * T::LD + h * T::DH);
        rotation_backward<T::DH>(tq, k, gq, dk, trig + j * T::B, trig + (n + j) * T::B, INV[h * NP + j], dtheta);
        store_part<T::DH>(DQKV + j * T::LQ + h * T::DH, gq, lane);
        store_part<T::DH>(DQKV + j * T::LQ + T::D + h * T::DH, dk, lane);
        store_part<T::DH>(DQKV + j * T::LQ + 2 * T::D + h * T::DH, dv, lane);
        if (lane == 0)
#pragma unroll
            for (int b = 0; b < T::B; ++b)
                DTS[(h * NP + j) * T::B + b] = dtheta[b];
    });
}


// Attention on tensor cores (TF32, head width 16). A warp takes one head and a tile of 16 query
// rows (or keys): with g = lane / 4 and t = lane % 4 a lane holds rows g and g + 8 of the tile
// and, of each block of 8 scores, columns 2t and 2t + 1. A score block goes back into mma as a
// left operand without moving: a product sums over its inner index in any order, so the right
// operand takes its rows in the order 2t, 2t + 1 that matches the left operand's columns t, t + 4.
constexpr int KeyTiles = (MaxRows + 7) / 8;
// p[row][col], or 0 outside rows lo .. hi - 1.
__device__ float at(const float *p, int ld, int row, int col, int lo, int hi) {
    return row >= lo && row < hi ? p[row * ld + col] : 0.f;
}
// Left operand: the 16 x 8 block at rows r, columns c of M.
__device__ void load_a(uint32_t (&a)[4], const float *M, int ld, int r, int c, int lo, int hi) {
    const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
    a[0] = tf32(at(M, ld, r + g, c + t, lo, hi));
    a[1] = tf32(at(M, ld, r + g + 8, c + t, lo, hi));
    a[2] = tf32(at(M, ld, r + g, c + t + 4, lo, hi));
    a[3] = tf32(at(M, ld, r + g + 8, c + t + 4, lo, hi));
}
// Right operand M^T for the 8 x 8 block at rows r, columns c of M.
__device__ void load_bt(uint32_t &b0, uint32_t &b1, const float *M, int ld, int r, int c, int lo, int hi) {
    const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
    b0 = tf32(at(M, ld, r + g, c + t, lo, hi));
    b1 = tf32(at(M, ld, r + g, c + t + 4, lo, hi));
}
// Right operand M for the 8 x 8 block at rows r, columns c, rows in the score-block order.
__device__ void load_bp(uint32_t &b0, uint32_t &b1, const float *M, int ld, int r, int c, int lo, int hi) {
    const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
    b0 = tf32(at(M, ld, r + 2 * t, c + g, lo, hi));
    b1 = tf32(at(M, ld, r + 2 * t + 1, c + g, lo, hi));
}
// A score block (product layout) as a left operand.
__device__ void score_a(uint32_t (&a)[4], const float (&s)[4]) {
    a[0] = tf32(s[0]);
    a[1] = tf32(s[2]);
    a[2] = tf32(s[1]);
    a[3] = tf32(s[3]);
}
// Raw scores of query rows m0 .. m0 + 15 against key blocks 0 .. last / 8: s[kt] in product
// layout, zero past last / 8.
template <class T>
__device__ void tile_scores(float (&s)[KeyTiles][4], const float *Q, const float *K, int m0, int last, int n) {
    uint32_t a0[4], a1[4];
    load_a(a0, Q, T::LQ, m0, 0, 0, n);
    load_a(a1, Q, T::LQ, m0, 8, 0, n);
#pragma unroll
    for (int kt = 0; kt < KeyTiles; ++kt) {
        s[kt][0] = s[kt][1] = s[kt][2] = s[kt][3] = 0;
        if (8 * kt <= last) {
            uint32_t b0, b1;
            load_bt(b0, b1, K, T::LQ, 8 * kt, 0, 0, n);
            mma(s[kt], a0, b0, b1);
            load_bt(b0, b1, K, T::LQ, 8 * kt, 8, 0, n);
            mma(s[kt], a1, b0, b1);
        }
    }
}
// The causal softmax scale of the lane's rows i[0], i[1] (see row_scale): a and m, with r and
// c = gain log(i + e). Rows at or past n get a = m = 0.
__device__ void tile_scale(const float (&s)[KeyTiles][4], const int (&i)[2], int n, float gain, float (&r)[2],
                           float (&c)[2], float (&a)[2], float (&m)[2], centi::AttentionEpsilon eps) {
    const int t = threadIdx.x & 3;
    float sq[2] = {}, hi[2] = {-INFINITY, -INFINITY}, lo[2] = {INFINITY, INFINITY};
#pragma unroll
    for (int kt = 0; kt < KeyTiles; ++kt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = e >> 1, j = 8 * kt + 2 * t + (e & 1);
            if (j <= i[row]) {
                sq[row] = fmaf(s[kt][e], s[kt][e], sq[row]);
                hi[row] = fmaxf(hi[row], s[kt][e]);
                lo[row] = fminf(lo[row], s[kt][e]);
            }
        }
#pragma unroll
    for (int row = 0; row < 2; ++row) {
        sq[row] = quad_sum(sq[row]);
        hi[row] = quad_max(hi[row]);
        lo[row] = quad_min(lo[row]);
        const bool live = i[row] < n;
        r[row] = rsqrtf(sq[row] / float(i[row] + 1) + eps.scores);
        c[row] = gain * logf(float(i[row]) + E);
        a[row] = live ? r[row] * c[row] : 0.f;
        m[row] = live ? (a[row] >= 0 ? a[row] * hi[row] : a[row] * lo[row]) : 0.f;
    }
}
// Attention outputs of rows first .. n - 1 into AS.
template <class T> __device__ void attend_tc(const float *QS, float *AS, const float *gain, int first, int n, centi::AttentionEpsilon eps) {
    const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3, tiles = (n - first + 15) / 16;
    for (int task = threadIdx.x >> 5; task < tiles * T::H; task += blockDim.x >> 5) {
        const int h = task / tiles, m0 = first + 16 * (task % tiles), last = min(m0 + 15, n - 1);
        const int i[2] = {m0 + g, m0 + g + 8};
        const float *Q = QS + h * T::DH, *K = Q + T::D, *V = Q + 2 * T::D;
        float s[KeyTiles][4], r[2], c[2], a[2], m[2], l[2] = {};
        tile_scores<T>(s, Q, K, m0, last, n);
        tile_scale(s, i, n, __ldg(gain + h), r, c, a, m, eps);
#pragma unroll
        for (int kt = 0; kt < KeyTiles; ++kt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = e >> 1, j = 8 * kt + 2 * t + (e & 1);
                s[kt][e] = j <= i[row] && i[row] < n ? __expf(s[kt][e] * a[row] - m[row]) : 0.f;
                l[row] += s[kt][e];
            }
        float o[2][4] = {};
#pragma unroll
        for (int kt = 0; kt < KeyTiles; ++kt)
            if (8 * kt <= last) {
                uint32_t p[4], b0, b1;
                score_a(p, s[kt]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    load_bp(b0, b1, V, T::LQ, 8 * kt, 8 * nt, 0, n);
                    mma(o[nt], p, b0, b1);
                }
            }
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            const float il = 1.f / quad_sum(l[row]);
            if (i[row] < n)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    float *out = AS + i[row] * T::LD + h * T::DH + 8 * nt + 2 * t;
                    out[0] = o[nt][2 * row] * il;
                    out[1] = o[nt][2 * row + 1] * il;
                }
        }
    }
}
// attention_rows_backward on tensor cores.
template <class T>
__device__ void attention_rows_backward_tc(const float *QS, const float *GO, float *DQ, float *STAT, float *DGS,
                                           const float *gain, int first, int n, int NP, centi::AttentionEpsilon eps) {
    const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3, tiles = (n - first + 15) / 16;
    for (int task = threadIdx.x >> 5; task < tiles * T::H; task += blockDim.x >> 5) {
        const int h = task / tiles, m0 = first + 16 * (task % tiles), last = min(m0 + 15, n - 1);
        const int i[2] = {m0 + g, m0 + g + 8};
        const float *Q = QS + h * T::DH, *K = Q + T::D, *V = Q + 2 * T::D, *G = GO + h * T::DH;
        float s[KeyTiles][4], dp[KeyTiles][4], r[2], c[2], a[2], m[2];
        tile_scores<T>(s, Q, K, m0, last, n);
        tile_scale(s, i, n, __ldg(gain + h), r, c, a, m, eps);
        {
            uint32_t a0[4], a1[4];
            load_a(a0, G, T::LD, m0, 0, 0, n);
            load_a(a1, G, T::LD, m0, 8, 0, n);
#pragma unroll
            for (int kt = 0; kt < KeyTiles; ++kt) {
                dp[kt][0] = dp[kt][1] = dp[kt][2] = dp[kt][3] = 0;
                if (8 * kt <= last) {
                    uint32_t b0, b1;
                    load_bt(b0, b1, V, T::LQ, 8 * kt, 0, 0, n);
                    mma(dp[kt], a0, b0, b1);
                    load_bt(b0, b1, V, T::LQ, 8 * kt, 8, 0, n);
                    mma(dp[kt], a1, b0, b1);
                }
            }
        }
        float l[2] = {}, edp[2] = {}, edpraw[2] = {}, eraw[2] = {};
#pragma unroll
        for (int kt = 0; kt < KeyTiles; ++kt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = e >> 1, j = 8 * kt + 2 * t + (e & 1);
                const float x = j <= i[row] && i[row] < n ? __expf(s[kt][e] * a[row] - m[row]) : 0.f;
                l[row] += x;
                edp[row] = fmaf(x, dp[kt][e], edp[row]);
                edpraw[row] = fmaf(x * dp[kt][e], s[kt][e], edpraw[row]);
                eraw[row] = fmaf(x, s[kt][e], eraw[row]);
            }
        float il[2], pd[2], dsraw[2], bb[2];
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            il[row] = 1.f / quad_sum(l[row]);
            pd[row] = quad_sum(edp[row]) * il[row];
            dsraw[row] = (quad_sum(edpraw[row]) - pd[row] * quad_sum(eraw[row])) * il[row];
            bb[row] = dsraw[row] * c[row] * r[row] * r[row] * r[row] / float(i[row] + 1);
        }
        // dS = P (dP - pd) a - bb raw, block by block (P recomputed from the raw scores), and
        // dq~ = dS K.
        float dq[2][4] = {};
#pragma unroll
        for (int kt = 0; kt < KeyTiles; ++kt)
            if (8 * kt <= last) {
                float x[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = e >> 1, j = 8 * kt + 2 * t + (e & 1);
                    const float p = __expf(s[kt][e] * a[row] - m[row]) * il[row];
                    x[e] = j <= i[row] && i[row] < n ? p * (dp[kt][e] - pd[row]) * a[row] - bb[row] * s[kt][e] : 0.f;
                }
                uint32_t ds[4], b0, b1;
                score_a(ds, x);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    load_bp(b0, b1, K, T::LQ, 8 * kt, 8 * nt, 0, n);
                    mma(dq[nt], ds, b0, b1);
                }
            }
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            if (i[row] >= n)
                continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                float *out = DQ + i[row] * T::LD + h * T::DH + 8 * nt + 2 * t;
                out[0] = dq[nt][2 * row];
                out[1] = dq[nt][2 * row + 1];
            }
            if (t == 0) {
                DGS[h * NP + i[row]] = dsraw[row] * r[row] * logf(float(i[row]) + E);
                float *st = STAT + (h * NP + i[row]) * 5;
                st[0] = a[row];
                st[1] = m[row];
                st[2] = il[row];
                st[3] = pd[row];
                st[4] = bb[row];
            }
        }
    }
}
// attention_cols_backward on tensor cores: a warp takes one head and 16 keys, and walks the
// blocks of 8 queries that see them. Lane bands 2t and 2t + 1 (dims b and b + 8) of its two key
// rows go back through the rotation locally.
template <class T>
__device__ void attention_cols_backward_tc(const float *QS, const float *GO, const float *DQ, const float *STAT,
                                           const float *INV, const float *trig, float *DQKV, float *DTS, int first,
                                           int n, int NP) {
    const int g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3, tiles = (n + 15) / 16;
    for (int task = threadIdx.x >> 5; task < tiles * T::H; task += blockDim.x >> 5) {
        const int h = task / tiles, k0 = 16 * (task % tiles);
        const int j[2] = {k0 + g, k0 + g + 8};
        const float *Q = QS + h * T::DH, *K = Q + T::D, *V = Q + 2 * T::D, *G = GO + h * T::DH;
        uint32_t ka[2][4], va[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            load_a(ka[ks], K, T::LQ, k0, 8 * ks, 0, n);
            load_a(va[ks], V, T::LQ, k0, 8 * ks, 0, n);
        }
        float dk[2][4] = {}, dv[2][4] = {};
        for (int q0 = max(k0, first) & ~7; q0 < n; q0 += 8) {
            // Transposed scores and dP of the 16 keys against queries q0 .. q0 + 7.
            float st[4] = {}, dpt[4] = {};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b0, b1;
                load_bt(b0, b1, Q, T::LQ, q0, 8 * ks, first, n);
                mma(st, ka[ks], b0, b1);
                load_bt(b0, b1, G, T::LD, q0, 8 * ks, first, n);
                mma(dpt, va[ks], b0, b1);
            }
            float p[4], ds[4];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int i = q0 + 2 * t + f;
                const bool q = i >= first && i < n;
                const float *s5 = STAT + (h * NP + min(i, NP - 1)) * 5;
                const float ai = q ? s5[0] : 0.f, mi = q ? s5[1] : 0.f, il = q ? s5[2] : 0.f;
                const float pd = q ? s5[3] : 0.f, bb = q ? s5[4] : 0.f;
#pragma unroll
                for (int row = 0; row < 2; ++row) {
                    const int e = 2 * row + f;
                    const bool live = q && i >= j[row] && j[row] < n;
                    p[e] = live ? __expf(st[e] * ai - mi) * il : 0.f;
                    ds[e] = live ? p[e] * (dpt[e] - pd) * ai - bb * st[e] : 0.f;
                }
            }
            uint32_t pa[4], da[4];
            score_a(pa, p);
            score_a(da, ds);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t b0, b1;
                load_bp(b0, b1, Q, T::LQ, q0, 8 * nt, first, n);
                mma(dk[nt], da, b0, b1);
                load_bp(b0, b1, G, T::LD, q0, 8 * nt, first, n);
                mma(dv[nt], pa, b0, b1);
            }
        }
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            const int jr = j[row], jc = min(jr, n - 1);
            float uq[2][2], uk[2][2], pq[2][2], pk[2][2], dth[2], part = 0;
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int b = 2 * t + f, e = 2 * row + f;
                const float tql = Q[jc * T::LQ + b], tqh = Q[jc * T::LQ + b + T::B];
                const float tkl = K[jc * T::LQ + b], tkh = K[jc * T::LQ + b + T::B];
                const bool dq = jr >= first && jr < n;
                const float gql = dq ? DQ[jr * T::LD + h * T::DH + b] : 0.f;
                const float gqh = dq ? DQ[jr * T::LD + h * T::DH + b + T::B] : 0.f;
                const float gkl = dk[0][e], gkh = dk[1][e];
                const float cs = __ldg(trig + jc * T::B + b), sn = __ldg(trig + (n + jc) * T::B + b);
                dth[f] = -gql * tqh + gqh * tql - gkl * tkh + gkh * tkl;
                uq[f][0] = cs * gql + sn * gqh;
                uq[f][1] = -sn * gql + cs * gqh;
                uk[f][0] = cs * gkl + sn * gkh;
                uk[f][1] = -sn * gkl + cs * gkh;
                pq[f][0] = cs * tql + sn * tqh;
                pq[f][1] = -sn * tql + cs * tqh;
                pk[f][0] = cs * tkl + sn * tkh;
                pk[f][1] = -sn * tkl + cs * tkh;
                part += uq[f][0] * pq[f][0] + uq[f][1] * pq[f][1] + uk[f][0] * pk[f][0] + uk[f][1] * pk[f][1];
            }
            // Back through the shared scale inv: the projection off the scaled vector.
            const float Gs = quad_sum(part) / float(2 * T::DH);
            if (jr >= n)
                continue;
            const float inv = INV[h * NP + jr];
            float *o = DQKV + jr * T::LQ + h * T::DH;
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int b = 2 * t + f, e = 2 * row + f;
                o[b] = inv * (uq[f][0] - Gs * pq[f][0]);
                o[b + T::B] = inv * (uq[f][1] - Gs * pq[f][1]);
                o[T::D + b] = inv * (uk[f][0] - Gs * pk[f][0]);
                o[T::D + b + T::B] = inv * (uk[f][1] - Gs * pk[f][1]);
                o[2 * T::D + b] = dv[0][e];
                o[2 * T::D + b + T::B] = dv[1][e];
                DTS[(h * NP + jr) * T::B + b] = dth[f];
            }
        }
    }
}
// The scalar or the tensor-core attention, by T.
template <class T> constexpr bool TcAttention = T::Tc && T::DH == 16;
template <class T>
__global__ void __launch_bounds__(Threads)
    block_forward_kernel(const float *x, const float *pack, const float *trig, const float *gain, float *out, int n,
                         int first, float gamma, centi::AttentionEpsilon eps) {
    extern __shared__ float4 smem4[];
    const int NP = (n + 3) & ~3, r0 = first & ~3, s = blockIdx.x;
    float *XS = reinterpret_cast<float *>(smem4), *QS = XS + NP * T::LD, *AS = QS + NP * T::LQ;
    load_rows<T::D>(XS, T::LD, x + size_t(s) * n * T::D, n, NP);
    __syncthreads();
    project<T, T::D, T::Q>(XS, T::LD, pack + T::OQKV, 0, NP, [&](int r, int c, float4 v) { st4(QS + r * T::LQ + c, v); });
    __syncthreads();
    rotate_rows<T>(QS, trig, nullptr, n, NP, eps);
    clear_rows<T::D>(AS, T::LD, r0, first, n, NP);
    __syncthreads();
    if constexpr (TcAttention<T>)
        attend_tc<T>(QS, AS, gain, first, n, eps);
    else
        attend<T>(QS, AS, gain, first, n, eps);
    __syncthreads();
    float *A = QS; // the output projection, [rows][LD]
    project<T, T::D, T::D>(AS, T::LD, pack + T::OOUT, r0, NP, [&](int r, int c, float4 v) { st4(A + r * T::LD + c, v); });
    __syncthreads();
    residual_rows<T::D>(XS, A, XS, T::LD, nullptr, nullptr, r0, NP, gamma);
    __syncthreads();
    float *Hh = QS; // [rows][LF]
    project<T, T::D, T::F>(XS, T::LD, pack + T::OUP, r0, NP, [&](int r, int c, float4 v) { st4(Hh + r * T::LF + c, v); });
    __syncthreads();
    gate_rows<T::F>(Hh, Hh, T::LF, r0, NP);
    __syncthreads();
    project<T, T::F, T::D>(Hh, T::LF, pack + T::ODOWN, r0, NP, [&](int r, int c, float4 v) { st4(AS + r * T::LD + c, v); });
    __syncthreads();
    output_rows<T::D>(XS, AS, T::LD, out + size_t(s) * (n - first) * T::D, first, n, r0, NP, gamma);
}

// Shared memory of the backward kernel, in floats: the activations, then INV, RA, the angle
// and gain partials.
template <class T> struct Layout {
    int NP, act, inv, ra, dth, dg, total;
    __host__ __device__ explicit Layout(int n) : NP((n + 3) & ~3) {
        act = NP * (6 * T::LD + T::LQ + 2 * T::LF);
        inv = act;
        ra = inv + T::H * NP;
        dth = ra + NP;
        dg = dth + NP * T::B;
        total = dg + 4;
    }
};
// Gradients of a block for the sequences blockIdx.x, blockIdx.x + gridDim.x, ...: dx, and per
// CTA the row partial [WG weight gradients in pack order | n B angle gradients | H gains].
template <class T>
__global__ void __launch_bounds__(Owners<T>::Threads)
    block_backward_kernel(const float *x, const float *dout, const float *pack, const float *packT, const float *trig,
                          const float *gain, float *dx, float *partial, int sequences, int n, int first, float gamma, centi::AttentionEpsilon eps) {
    extern __shared__ float4 smem4[];
    float *sm = reinterpret_cast<float *>(smem4);
    const Layout<T> lay(n);
    const int NP = lay.NP, r0 = first & ~3, nq = n - first;
    float *XS = sm, *QS = XS + NP * T::LD, *AS = QS + NP * T::LQ, *NS = AS + NP * T::LD, *YS = NS + NP * T::LD;
    float *HS = YS + NP * T::LD, *US = HS + NP * T::LF, *CS = US + NP * T::LF, *DYS = CS + NP * T::LD;
    float *INV = sm + lay.inv, *RA = sm + lay.ra, *DTH = sm + lay.dth, *DG = sm + lay.dg;
    // Reused after their first use: DQKV over HS and US, DQ over CS, STAT over NS, and the
    // per-head angle and gain terms over AS.
    float *DQKV = HS, *DQ = CS, *STAT = NS, *DTS = AS, *DGS = AS + T::H * NP * T::B;
    for (int t = threadIdx.x; t < NP * T::B + 4; t += blockDim.x)
        DTH[t] = 0; // DG follows DTH
    using O = Owners<T>;
    float acc[16] = {}; // the owned weight-gradient tile
    __syncthreads();
    for (int s = blockIdx.x; s < sequences; s += gridDim.x) {
        // Recompute the block, keeping every intermediate.
        load_rows<T::D>(XS, T::LD, x + size_t(s) * n * T::D, n, NP);
        __syncthreads();
        project<T, T::D, T::Q>(XS, T::LD, pack + T::OQKV, 0, NP,
                         [&](int r, int c, float4 v) { st4(QS + r * T::LQ + c, v); });
        __syncthreads();
        rotate_rows<T>(QS, trig, INV, n, NP, eps);
        clear_rows<T::D>(AS, T::LD, r0, first, n, NP);
        __syncthreads();
        if constexpr (TcAttention<T>)
            attend_tc<T>(QS, AS, gain, first, n, eps);
        else
            attend<T>(QS, AS, gain, first, n, eps);
        __syncthreads();
        project<T, T::D, T::D>(AS, T::LD, pack + T::OOUT, r0, NP,
                         [&](int r, int c, float4 v) { st4(NS + r * T::LD + c, v); });
        __syncthreads();
        residual_rows<T::D>(XS, NS, YS, T::LD, NS, RA, r0, NP, gamma);
        __syncthreads();
        project<T, T::D, T::F>(YS, T::LD, pack + T::OUP, r0, NP,
                         [&](int r, int c, float4 v) { st4(HS + r * T::LF + c, v); });
        __syncthreads();
        gate_rows<T::F>(HS, US, T::LF, r0, NP);
        __syncthreads();
        project<T, T::F, T::D>(US, T::LF, pack + T::ODOWN, r0, NP,
                         [&](int r, int c, float4 v) { st4(CS + r * T::LD + c, v); });
        __syncthreads();
        // Backward.
        output_backward_rows<T::D>(CS, DYS, T::LD, dout + size_t(s) * nq * T::D, first, n, r0, NP, gamma);
        __syncthreads();
        O::Down::accumulate(acc, US, T::LF, CS, T::LD, r0, NP);
        __syncthreads();
        project<T, T::D, T::F>(CS, T::LD, packT + T::ODOWN, r0, NP,
                         [&](int r, int c, float4 v) { st4(US + r * T::LF + c, v); });
        __syncthreads();
        gate_backward_rows<T::F>(HS, US, T::LF, r0, NP);
        __syncthreads();
        O::Up::accumulate(acc, YS, T::LD, US, T::LF, r0, NP);
        project<T, T::F, T::D>(US, T::LF, packT + T::OUP, r0, NP, [&](int r, int c, float4 v) {
            float *d = DYS + r * T::LD + c;
            st4(d, add4(ld4(d), v));
        });
        __syncthreads();
        residual_backward_rows<T::D>(NS, RA, DYS, T::LD, r0, NP, gamma);
        __syncthreads();
        O::Out::accumulate(acc, AS, T::LD, NS, T::LD, r0, NP);
        project<T, T::D, T::D>(NS, T::LD, packT + T::OOUT, r0, NP,
                         [&](int r, int c, float4 v) { st4(YS + r * T::LD + c, v); });
        __syncthreads();
        if constexpr (TcAttention<T>)
            attention_rows_backward_tc<T>(QS, YS, DQ, STAT, DGS, gain, first, n, NP, eps);
        else
            attention_rows_backward<T>(QS, YS, DQ, STAT, DGS, gain, first, n, NP, eps);
        __syncthreads();
        if constexpr (TcAttention<T>)
            attention_cols_backward_tc<T>(QS, YS, DQ, STAT, INV, trig, DQKV, DTS, first, n, NP);
        else
            attention_cols_backward<T>(QS, YS, DQ, STAT, INV, trig, DQKV, DTS, first, n, NP);
        for (int t = threadIdx.x; t < (NP - n) * (T::Q / 4); t += blockDim.x)
            st4(DQKV + (n + t / (T::Q / 4)) * T::LQ + 4 * (t % (T::Q / 4)), make_float4(0, 0, 0, 0));
        __syncthreads();
        for (int t = threadIdx.x; t < n * T::B; t += blockDim.x) {
            float sum = 0;
            for (int h = 0; h < T::H; ++h)
                sum += DTS[(h * NP + t / T::B) * T::B + t % T::B];
            DTH[t] += sum;
        }
        if (threadIdx.x < T::H) {
            float sum = 0;
            for (int i = first; i < n; ++i)
                sum += DGS[threadIdx.x * NP + i];
            DG[threadIdx.x] += sum;
        }
        O::Qkv::accumulate(acc, XS, T::LD, DQKV, T::LQ, 0, NP);
        float *dxs = dx + size_t(s) * n * T::D;
        project<T, T::Q, T::D>(DQKV, T::LQ, packT + T::OQKV, 0, NP, [&](int r, int c, float4 v) {
            if (r < n)
                st4(dxs + r * T::D + c, r >= first ? add4(v, ld4(DYS + r * T::LD + c)) : v);
        });
        __syncthreads();
    }
    const int stride = T::WG + n * T::B + T::H;
    float *mine = partial + size_t(blockIdx.x) * stride;
    O::Qkv::write(acc, mine);
    O::Out::write(acc, mine);
    O::Up::write(acc, mine);
    O::Down::write(acc, mine);
    for (int t = threadIdx.x; t < n * T::B; t += blockDim.x)
        mine[T::WG + t] = DTH[t];
    if (threadIdx.x < T::H)
        mine[T::WG + n * T::B + threadIdx.x] = DG[threadIdx.x];
}

template <class T> struct Kernels {
    static size_t forward_bytes(int n) {
        return sizeof(float) * ((n + 3) & ~3) * (2 * T::LD + T::LQ);
    }
    static size_t backward_bytes(int n) {
        return sizeof(float) * Layout<T>(n).total;
    }
    static int grid(int sequences, int n) {
        int device = 0, sms = 0, perSm = 0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        const size_t bytes = backward_bytes(n);
        check(cudaFuncSetAttribute(block_backward_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, block_backward_kernel<T>, Owners<T>::Threads,
                                                             bytes));
        const int most = sms * (perSm > 0 ? perSm : 1);
        return sequences < most ? sequences : most;
    }
    static void forward(const float *x, const float *pack, const float *trig, const float *gain, float *out,
                        int sequences, int n, int first, float gamma, cudaStream_t stream, centi::AttentionEpsilon eps) {
        const size_t bytes = forward_bytes(n);
        check(cudaFuncSetAttribute(block_forward_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
        block_forward_kernel<T><<<sequences, Threads, bytes, stream>>>(x, pack, trig, gain, out, n, first, gamma, eps);
    }
    static void backward(const float *x, const float *dout, const float *pack, const float *packT,
                         const float *trig, const float *gain, float *dx, float *partial, int sequences, int n,
                         int first, float gamma, cudaStream_t stream, centi::AttentionEpsilon eps) {
        const size_t bytes = backward_bytes(n);
        const int blocks = grid(sequences, n);
        block_backward_kernel<T><<<blocks, Owners<T>::Threads, bytes, stream>>>(x, dout, pack, packT, trig, gain, dx, partial,
                                                                    sequences, n, first, gamma, eps);
    }
};
template <bool Tc> using W32F64H2 = Dims<32, 64, 2, Tc>;
template <bool Tc> using W32F64H4 = Dims<32, 64, 4, Tc>;
template <typename Fn> bool dispatch(int d, int inner, int heads, bool tf32, Fn fn) {
    if (d == 32 && inner == 64 && heads == 2)
        return tf32 ? fn(Kernels<W32F64H2<true>>()) : fn(Kernels<W32F64H2<false>>()), true;
    if (d == 32 && inner == 64 && heads == 4)
        return tf32 ? fn(Kernels<W32F64H4<true>>()) : fn(Kernels<W32F64H4<false>>()), true;
    return false;
}
int shared_limit() {
    static const int limit = [] {
        int device = 0, bytes = 0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        return bytes;
    }();
    return limit;
}
} // namespace

bool centi_block_supported(int n, int d, int inner, int heads) {
    bool fits = false;
    const bool known = dispatch(d, inner, heads, false, [&](auto k) {
        fits = k.backward_bytes(n) <= size_t(shared_limit()) && k.forward_bytes(n) <= size_t(shared_limit());
    });
    return known && n >= 1 && n <= MaxRows && fits;
}
// CTAs of the backward pass, which is the number of partial rows it writes.
int centi_block_partials(int sequences, int n, int d, int inner, int heads, bool tf32) {
    int blocks = 0;
    dispatch(d, inner, heads, tf32, [&](auto k) { blocks = k.grid(sequences, n); });
    return blocks;
}
// trig: cos theta [n][B], then sin theta [n][B] of the rotary angles.
void centi_block_forward(const float *x, const float *pack, const float *trig, const float *gain, float *out,
                         int sequences, int n, int first, int d, int inner, int heads, float gamma, bool tf32,
                         cudaStream_t stream, bool isolated) {
    dispatch(d, inner, heads, tf32,
             [&](auto k) { k.forward(x, pack, trig, gain, out, sequences, n, first, gamma, stream, centi::attention_epsilon(isolated)); });
    check(cudaGetLastError());
}
void centi_block_backward(const float *x, const float *dout, const float *pack, const float *packT,
                          const float *trig, const float *gain, float *dx, float *partial, int sequences, int n,
                          int first, int d, int inner, int heads, float gamma, bool tf32, cudaStream_t stream, bool isolated) {
    dispatch(d, inner, heads, tf32, [&](auto k) {
        k.backward(x, dout, pack, packT, trig, gain, dx, partial, sequences, n, first, gamma, stream, centi::attention_epsilon(isolated));
    });
    check(cudaGetLastError());
}
