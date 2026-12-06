// A whole Centi block for short sequences (the tile encoder and decoder), fused so that no
// intermediate leaves the chip. One CTA keeps one sequence in shared memory:
//   qkv = x Wqkv;  q~, k~ = the rotated queries and keys with their shared RMS scale
//   att = causal attention of query rows first..n-1 (formulas in attention.cu)
//   y   = x + gamma rms(att Wout);  u = rms(silu(y Wup));  out = y + gamma rms(u Wdown)
// with rms(a) = a rsqrt(mean(a^2) + 1e-5), as in rows.cu. The projections run in FP32 on CUDA
// cores. The backward pass recomputes the block from x, keeps every intermediate in shared
// memory and accumulates the weight, rotary-angle and gain gradients per CTA over the
// sequences it handles; the caller sums the CTA partials, so the sums do not depend on
// scheduling.
//
// Activations are row-major with leading dimensions of width + 4 floats, so the rows read by
// eight consecutive lanes fall in distinct banks. Every GEMM thread computes a 4 x 4 tile:
// rows g, g + RS, g + 2 RS, g + 3 RS (RS a quarter of the rows) and four adjacent columns.
// The weights are read through the read-only cache.
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {
constexpr float E = 2.718281828459045f;
constexpr unsigned Full = 0xffffffffu;
constexpr int Threads = 256, MaxRows = 52;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}
template <int D_, int F_, int H_> struct Dims {
    static constexpr int D = D_, F = F_, H = H_, DH = D / H, B = DH / 2, Q = 3 * D;
    static constexpr int LD = D + 4, LQ = Q + 4, LF = F + 4;
    // Weights packed as Wqkv [D][3D] | Wout [D][D] | Wup [D][F] | Wdown [F][D], and their
    // transposes at the same offsets of a second pack.
    static constexpr int OQKV = 0, OOUT = 3 * D * D, OUP = 4 * D * D, ODOWN = 4 * D * D + D * F;
    static constexpr int WG = 4 * D * D + 2 * D * F;
};

__device__ float4 ld4(const float *p) {
    return *reinterpret_cast<const float4 *>(p);
}
__device__ float4 ldg4(const float *p) {
    return __ldg(reinterpret_cast<const float4 *>(p));
}
__device__ void st4(float *p, float4 v) {
    *reinterpret_cast<float4 *>(p) = v;
}
__device__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ float lane4(const float4 &v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
template <int N> __device__ void load(float (&v)[N], const float *p) {
#pragma unroll
    for (int e = 0; e < N; e += 4) {
        const float4 t = ld4(p + e);
        v[e] = t.x;
        v[e + 1] = t.y;
        v[e + 2] = t.z;
        v[e + 3] = t.w;
    }
}
template <int N> __device__ void store(float *p, const float (&v)[N]) {
#pragma unroll
    for (int e = 0; e < N; e += 4)
        st4(p + e, make_float4(v[e], v[e + 1], v[e + 2], v[e + 3]));
}
template <int N> __device__ float dot(const float (&v)[N], const float *p) {
    float acc[4] = {};
#pragma unroll
    for (int e = 0; e < N; e += 4) {
        const float4 t = ld4(p + e);
        acc[0] = fmaf(v[e], t.x, acc[0]);
        acc[1] = fmaf(v[e + 1], t.y, acc[1]);
        acc[2] = fmaf(v[e + 2], t.z, acc[2]);
        acc[3] = fmaf(v[e + 3], t.w, acc[3]);
    }
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}
template <int N> __device__ void axpy(float (&acc)[N], float a, const float *p) {
#pragma unroll
    for (int e = 0; e < N; e += 4) {
        const float4 t = ld4(p + e);
        acc[e] = fmaf(a, t.x, acc[e]);
        acc[e + 1] = fmaf(a, t.y, acc[e + 1]);
        acc[e + 2] = fmaf(a, t.z, acc[e + 2]);
        acc[e + 3] = fmaf(a, t.w, acc[e + 3]);
    }
}
__device__ float silu(float h, float &sigma) {
    sigma = 1.f / (1.f + __expf(-h));
    return h * sigma;
}
__device__ float quad_sum(float v) {
    v += __shfl_xor_sync(Full, v, 1);
    return v + __shfl_xor_sync(Full, v, 2);
}

// put(row, column, four values) for C = A W over rows r0 .. NP - 1 (NP - r0 a multiple of 4):
// A [rows][K] in shared memory with leading dimension lda, W [K][N] row-major in global memory.
// A thread computes R rows (R = 2 or 4, RS apart) by four adjacent columns; R = 2 doubles the
// tiles of a narrow product, so more threads share it.
template <int K, int N, int R = (N > 64 ? 2 : N == 64 ? 4 : 2), typename Put>
__device__ void gemm(const float *A, int lda, const float *__restrict__ W, int r0, int NP, Put put) {
    const int RS = (NP - r0) / R, tiles = RS * (N / 4);
    for (int t = threadIdx.x; t < tiles; t += Threads) {
        const int g = t % RS, c = (t / RS) * 4;
        const float *a = A + (r0 + g) * lda;
        float acc[R][4] = {};
#pragma unroll 2
        for (int k = 0; k < K; k += 4) {
            float4 av[R], wv[4];
#pragma unroll
            for (int e = 0; e < R; ++e)
                av[e] = ld4(a + e * RS * lda + k);
#pragma unroll
            for (int f = 0; f < 4; ++f)
                wv[f] = ldg4(W + (k + f) * N + c);
#pragma unroll
            for (int e = 0; e < R; ++e)
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const float x = lane4(av[e], f);
                    acc[e][0] = fmaf(x, wv[f].x, acc[e][0]);
                    acc[e][1] = fmaf(x, wv[f].y, acc[e][1]);
                    acc[e][2] = fmaf(x, wv[f].z, acc[e][2]);
                    acc[e][3] = fmaf(x, wv[f].w, acc[e][3]);
                }
        }
#pragma unroll
        for (int e = 0; e < R; ++e)
            put(r0 + g + RS * e, c, make_float4(acc[e][0], acc[e][1], acc[e][2], acc[e][3]));
    }
}
// The tile of a K x N weight gradient a thread owns and the rows it sums: when the matrix
// has fewer tiles than threads, `parts` threads share a tile and take every parts-th row.
template <int K, int N> struct Owned {
    static constexpr int Tiles = (K / 4) * (N / 4), Parts = Threads / Tiles;
    static_assert(Parts >= 1 && Parts <= 4, "Each thread owns at most one tile of each weight gradient");
    __device__ static bool mine() {
        return threadIdx.x < Tiles * Parts;
    }
    __device__ static int row() {
        return 4 * ((threadIdx.x % Tiles) / (N / 4));
    }
    __device__ static int column() {
        return 4 * ((threadIdx.x % Tiles) % (N / 4));
    }
    __device__ static int part() {
        return threadIdx.x / Tiles;
    }
};
// acc += A^T G over rows r0 .. NP - 1 for the owned tile, A [rows][K] and G [rows][N].
template <int K, int N>
__device__ void accumulate(float (&acc)[16], const float *A, int lda, const float *G, int ldg, int r0, int NP) {
    using O = Owned<K, N>;
    if (!O::mine())
        return;
    const int i = O::row(), j = O::column();
    for (int r = r0 + O::part(); r < NP; r += O::Parts) {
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
template <int K, int N> __device__ void add_owned(const float (&acc)[16], float *red, int part) {
    using O = Owned<K, N>;
    if (!O::mine() || O::part() != part)
        return;
    const int i = O::row(), j = O::column();
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int f = 0; f < 4; ++f)
            red[(i + e) * N + j + f] += acc[4 * e + f];
}

// fn(row, quad lane) for rows r0 .. NP - 1, four threads per row. Every thread makes the
// same calls (rows past NP included), so fn may reduce over the quad with shuffles.
template <typename Fn> __device__ void per_row(int r0, int NP, Fn fn) {
    for (int base = r0; base < NP; base += Threads / 4)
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
        const float ra = rsqrtf(quad_sum(ss) / float(W) + 1e-5f);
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
        const float ru = rsqrtf(quad_sum(ss) / float(W) + 1e-5f);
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
        const float rc = gamma * rsqrtf(quad_sum(ss) / float(W) + 1e-5f);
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
        const float rc = rsqrtf(quad_sum(ss) / float(W) + 1e-5f);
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
        const float ru = rsqrtf(quad_sum(ss) / float(W) + 1e-5f);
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
    for (int t = threadIdx.x; t < (NP - r0) * (W / 4); t += Threads) {
        const int r = r0 + t / (W / 4), c = 4 * (t % (W / 4));
        if (r < first || r >= n)
            st4(S + r * ld + c, make_float4(0, 0, 0, 0));
    }
}
// x rows 0 .. n - 1 of one sequence into XS, zero rows n .. NP - 1.
template <int D> __device__ void load_rows(float *XS, int ld, const float *x, int n, int NP) {
    for (int t = threadIdx.x; t < NP * (D / 4); t += Threads) {
        const int r = t / (D / 4), c = 4 * (t % (D / 4));
        st4(XS + r * ld + c, r < n ? ldg4(x + r * D + c) : make_float4(0, 0, 0, 0));
    }
}
// q~ and k~ of rows 0 .. n - 1 in place; their shared scale per (head, row) into invs if given.
template <class T> __device__ void rotate_rows(float *QS, const float *theta, float *invs, int n, int NP) {
    for (int item = threadIdx.x; item < n * T::H; item += Threads) {
        const int r = item % n, h = item / n;
        float *qp = QS + r * T::LQ + h * T::DH, *kp = qp + T::D;
        float q[T::DH], k[T::DH], sq = 0;
        load<T::DH>(q, qp);
        load<T::DH>(k, kp);
#pragma unroll
        for (int e = 0; e < T::DH; ++e)
            sq = fmaf(q[e], q[e], fmaf(k[e], k[e], sq));
        const float inv = rsqrtf(sq / float(2 * T::DH) + 1.f / 8388608.f);
#pragma unroll
        for (int b = 0; b < T::B; ++b) {
            float sn, cs;
            sincosf(__ldg(theta + r * T::B + b), &sn, &cs);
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
    for (int base = 0; base < 4 * count; base += Threads) {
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
                          float &c, float &a, float &m) {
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
    r = rsqrtf(sq / float(i + 1) + 1e-8f);
    c = gain * logf(float(i) + E);
    a = r * c;
    m = a >= 0 ? a * hi : a * lo;
}
// Attention outputs of rows first .. n - 1 into AS.
template <class T> __device__ void attend(const float *QS, float *AS, const float *gain, int first, int n) {
    const int nq = n - first;
    per_item(nq * T::H, [&](int item, int lane, bool live) {
        const int i = live ? first + item % nq : first, h = live ? item / nq : 0, last = live ? i : -1;
        const float *ks = QS + T::D + h * T::DH, *vs = QS + 2 * T::D + h * T::DH;
        float q[T::DH], acc[T::DH] = {}, r, c, a, m, l = 0;
        load<T::DH>(q, QS + i * T::LQ + h * T::DH);
        row_scale<T>(q, ks, i, last, lane, __ldg(gain + h), r, c, a, m);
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
                                        const float *gain, int first, int n, int NP) {
    const int nq = n - first;
    per_item(nq * T::H, [&](int item, int lane, bool live) {
        const int i = live ? first + item % nq : first, h = live ? item / nq : 0, last = live ? i : -1;
        const float *ks = QS + T::D + h * T::DH, *vs = QS + 2 * T::D + h * T::DH;
        float q[T::DH], go[T::DH], dq[T::DH] = {}, r, c, a, m;
        load<T::DH>(q, QS + i * T::LQ + h * T::DH);
        load<T::DH>(go, GO + i * T::LD + h * T::DH);
        row_scale<T>(q, ks, i, last, lane, __ldg(gain + h), r, c, a, m);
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
// gradients; afterwards gq, gk are the gradients of the projected q and k.
template <int D>
__device__ void rotation_backward(float (&tq)[D], float (&tk)[D], float (&gq)[D], float (&gk)[D], const float *theta,
                                  float inv, float (&dtheta)[D / 2]) {
    constexpr int B = D / 2;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        float sn, cs;
        sincosf(__ldg(theta + b), &sn, &cs);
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
                                        const float *INV, const float *theta, float *DQKV, float *DTS, int first,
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
        rotation_backward<T::DH>(tq, k, gq, dk, theta + j * T::B, INV[h * NP + j], dtheta);
        store_part<T::DH>(DQKV + j * T::LQ + h * T::DH, gq, lane);
        store_part<T::DH>(DQKV + j * T::LQ + T::D + h * T::DH, dk, lane);
        store_part<T::DH>(DQKV + j * T::LQ + 2 * T::D + h * T::DH, dv, lane);
        if (lane == 0)
#pragma unroll
            for (int b = 0; b < T::B; ++b)
                DTS[(h * NP + j) * T::B + b] = dtheta[b];
    });
}

template <class T>
__global__ void __launch_bounds__(Threads)
    block_forward_kernel(const float *x, const float *pack, const float *theta, const float *gain, float *out, int n,
                         int first, float gamma) {
    extern __shared__ float4 smem4[];
    const int NP = (n + 3) & ~3, r0 = first & ~3, s = blockIdx.x;
    float *XS = reinterpret_cast<float *>(smem4), *QS = XS + NP * T::LD, *AS = QS + NP * T::LQ;
    load_rows<T::D>(XS, T::LD, x + size_t(s) * n * T::D, n, NP);
    __syncthreads();
    gemm<T::D, T::Q>(XS, T::LD, pack + T::OQKV, 0, NP, [&](int r, int c, float4 v) { st4(QS + r * T::LQ + c, v); });
    __syncthreads();
    rotate_rows<T>(QS, theta, nullptr, n, NP);
    clear_rows<T::D>(AS, T::LD, r0, first, n, NP);
    __syncthreads();
    attend<T>(QS, AS, gain, first, n);
    __syncthreads();
    float *A = QS; // the output projection, [rows][LD]
    gemm<T::D, T::D>(AS, T::LD, pack + T::OOUT, r0, NP, [&](int r, int c, float4 v) { st4(A + r * T::LD + c, v); });
    __syncthreads();
    residual_rows<T::D>(XS, A, XS, T::LD, nullptr, nullptr, r0, NP, gamma);
    __syncthreads();
    float *Hh = QS; // [rows][LF]
    gemm<T::D, T::F>(XS, T::LD, pack + T::OUP, r0, NP, [&](int r, int c, float4 v) { st4(Hh + r * T::LF + c, v); });
    __syncthreads();
    gate_rows<T::F>(Hh, Hh, T::LF, r0, NP);
    __syncthreads();
    gemm<T::F, T::D>(Hh, T::LF, pack + T::ODOWN, r0, NP, [&](int r, int c, float4 v) { st4(AS + r * T::LD + c, v); });
    __syncthreads();
    output_rows<T::D>(XS, AS, T::LD, out + size_t(s) * (n - first) * T::D, first, n, r0, NP, gamma);
}

// Shared memory of the backward kernel, in floats: the activations (at least WG floats, which
// the final weight-gradient reduction reuses), then INV, RA, the angle and gain partials.
template <class T> struct Layout {
    int NP, act, inv, ra, dth, dg, total;
    __host__ __device__ explicit Layout(int n) : NP((n + 3) & ~3) {
        act = NP * (6 * T::LD + T::LQ + 2 * T::LF);
        if (act < T::WG)
            act = T::WG;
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
__global__ void __launch_bounds__(Threads)
    block_backward_kernel(const float *x, const float *dout, const float *pack, const float *packT, const float *theta,
                          const float *gain, float *dx, float *partial, int sequences, int n, int first, float gamma) {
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
    for (int t = threadIdx.x; t < NP * T::B + 4; t += Threads)
        DTH[t] = 0; // DG follows DTH
    float accQkv[16] = {}, accOut[16] = {}, accUp[16] = {}, accDown[16] = {};
    __syncthreads();
    for (int s = blockIdx.x; s < sequences; s += gridDim.x) {
        // Recompute the block, keeping every intermediate.
        load_rows<T::D>(XS, T::LD, x + size_t(s) * n * T::D, n, NP);
        __syncthreads();
        gemm<T::D, T::Q>(XS, T::LD, pack + T::OQKV, 0, NP,
                         [&](int r, int c, float4 v) { st4(QS + r * T::LQ + c, v); });
        __syncthreads();
        rotate_rows<T>(QS, theta, INV, n, NP);
        clear_rows<T::D>(AS, T::LD, r0, first, n, NP);
        __syncthreads();
        attend<T>(QS, AS, gain, first, n);
        __syncthreads();
        gemm<T::D, T::D>(AS, T::LD, pack + T::OOUT, r0, NP,
                         [&](int r, int c, float4 v) { st4(NS + r * T::LD + c, v); });
        __syncthreads();
        residual_rows<T::D>(XS, NS, YS, T::LD, NS, RA, r0, NP, gamma);
        __syncthreads();
        gemm<T::D, T::F>(YS, T::LD, pack + T::OUP, r0, NP,
                         [&](int r, int c, float4 v) { st4(HS + r * T::LF + c, v); });
        __syncthreads();
        gate_rows<T::F>(HS, US, T::LF, r0, NP);
        __syncthreads();
        gemm<T::F, T::D>(US, T::LF, pack + T::ODOWN, r0, NP,
                         [&](int r, int c, float4 v) { st4(CS + r * T::LD + c, v); });
        __syncthreads();
        // Backward.
        output_backward_rows<T::D>(CS, DYS, T::LD, dout + size_t(s) * nq * T::D, first, n, r0, NP, gamma);
        __syncthreads();
        accumulate<T::F, T::D>(accDown, US, T::LF, CS, T::LD, r0, NP);
        __syncthreads();
        gemm<T::D, T::F>(CS, T::LD, packT + T::ODOWN, r0, NP,
                         [&](int r, int c, float4 v) { st4(US + r * T::LF + c, v); });
        __syncthreads();
        gate_backward_rows<T::F>(HS, US, T::LF, r0, NP);
        __syncthreads();
        accumulate<T::D, T::F>(accUp, YS, T::LD, US, T::LF, r0, NP);
        gemm<T::F, T::D>(US, T::LF, packT + T::OUP, r0, NP, [&](int r, int c, float4 v) {
            float *d = DYS + r * T::LD + c;
            st4(d, add4(ld4(d), v));
        });
        __syncthreads();
        residual_backward_rows<T::D>(NS, RA, DYS, T::LD, r0, NP, gamma);
        __syncthreads();
        accumulate<T::D, T::D>(accOut, AS, T::LD, NS, T::LD, r0, NP);
        gemm<T::D, T::D>(NS, T::LD, packT + T::OOUT, r0, NP,
                         [&](int r, int c, float4 v) { st4(YS + r * T::LD + c, v); });
        __syncthreads();
        attention_rows_backward<T>(QS, YS, DQ, STAT, DGS, gain, first, n, NP);
        __syncthreads();
        attention_cols_backward<T>(QS, YS, DQ, STAT, INV, theta, DQKV, DTS, first, n, NP);
        for (int t = threadIdx.x; t < (NP - n) * (T::Q / 4); t += Threads)
            st4(DQKV + (n + t / (T::Q / 4)) * T::LQ + 4 * (t % (T::Q / 4)), make_float4(0, 0, 0, 0));
        __syncthreads();
        for (int t = threadIdx.x; t < n * T::B; t += Threads) {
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
        accumulate<T::D, T::Q>(accQkv, XS, T::LD, DQKV, T::LQ, 0, NP);
        float *dxs = dx + size_t(s) * n * T::D;
        gemm<T::Q, T::D>(DQKV, T::LQ, packT + T::OQKV, 0, NP, [&](int r, int c, float4 v) {
            if (r < n)
                st4(dxs + r * T::D + c, r >= first ? add4(v, ld4(DYS + r * T::LD + c)) : v);
        });
        __syncthreads();
    }
    // Sum the parts of each owned tile in a fixed order, then write this CTA's partial.
    float *red = sm;
    for (int t = threadIdx.x; t < T::WG; t += Threads)
        red[t] = 0;
    __syncthreads();
    for (int part = 0; part < 4; ++part) {
        add_owned<T::D, T::Q>(accQkv, red + T::OQKV, part);
        add_owned<T::D, T::D>(accOut, red + T::OOUT, part);
        add_owned<T::D, T::F>(accUp, red + T::OUP, part);
        add_owned<T::F, T::D>(accDown, red + T::ODOWN, part);
        __syncthreads();
    }
    const int stride = T::WG + n * T::B + T::H;
    float *mine = partial + size_t(blockIdx.x) * stride;
    for (int t = threadIdx.x; t < T::WG; t += Threads)
        mine[t] = red[t];
    for (int t = threadIdx.x; t < n * T::B; t += Threads)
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
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, block_backward_kernel<T>, Threads, bytes));
        const int most = sms * (perSm > 0 ? perSm : 1);
        return sequences < most ? sequences : most;
    }
    static void forward(const float *x, const float *pack, const float *theta, const float *gain, float *out,
                        int sequences, int n, int first, float gamma, cudaStream_t stream) {
        const size_t bytes = forward_bytes(n);
        check(cudaFuncSetAttribute(block_forward_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
        block_forward_kernel<T><<<sequences, Threads, bytes, stream>>>(x, pack, theta, gain, out, n, first, gamma);
    }
    static void backward(const float *x, const float *dout, const float *pack, const float *packT,
                         const float *theta, const float *gain, float *dx, float *partial, int sequences, int n,
                         int first, float gamma, cudaStream_t stream) {
        const size_t bytes = backward_bytes(n);
        const int blocks = grid(sequences, n);
        block_backward_kernel<T><<<blocks, Threads, bytes, stream>>>(x, dout, pack, packT, theta, gain, dx, partial,
                                                                    sequences, n, first, gamma);
    }
};
using W32F64H2 = Dims<32, 64, 2>;
using W32F64H4 = Dims<32, 64, 4>;
template <typename Fn> bool dispatch(int d, int inner, int heads, Fn fn) {
    if (d == 32 && inner == 64 && heads == 2)
        return fn(Kernels<W32F64H2>()), true;
    if (d == 32 && inner == 64 && heads == 4)
        return fn(Kernels<W32F64H4>()), true;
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
    const bool known = dispatch(d, inner, heads, [&](auto k) {
        fits = k.backward_bytes(n) <= size_t(shared_limit()) && k.forward_bytes(n) <= size_t(shared_limit());
    });
    return known && n >= 1 && n <= MaxRows && fits;
}
// CTAs of the backward pass, which is the number of partial rows it writes.
int centi_block_partials(int sequences, int n, int d, int inner, int heads) {
    int blocks = 0;
    dispatch(d, inner, heads, [&](auto k) { blocks = k.grid(sequences, n); });
    return blocks;
}
void centi_block_forward(const float *x, const float *pack, const float *theta, const float *gain, float *out,
                         int sequences, int n, int first, int d, int inner, int heads, float gamma,
                         cudaStream_t stream) {
    dispatch(d, inner, heads,
             [&](auto k) { k.forward(x, pack, theta, gain, out, sequences, n, first, gamma, stream); });
    check(cudaGetLastError());
}
void centi_block_backward(const float *x, const float *dout, const float *pack, const float *packT,
                          const float *theta, const float *gain, float *dx, float *partial, int sequences, int n,
                          int first, int d, int inner, int heads, float gamma, cudaStream_t stream) {
    dispatch(d, inner, heads, [&](auto k) {
        k.backward(x, dout, pack, packT, theta, gain, dx, partial, sequences, n, first, gamma, stream);
    });
    check(cudaGetLastError());
}
