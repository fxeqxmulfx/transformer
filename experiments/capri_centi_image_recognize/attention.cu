// Fused attention sublayer of a Centi block, from the QKV projection to the head outputs.
//
// Input qkv is [sequences, n, 3, heads, dh] (the row-major output of x times [Wq|Wk|Wv]),
// theta is [n, dh / 2] (rotary angles shared by all sequences), gain is [heads].
// For each sequence, head and row i, with lo/hi the two halves of a head:
//   inv_i  = rsqrt((|q_i|^2 + |k_i|^2) / (2 dh) + eps.qk)
//   q~_i   = R(theta_i) inv_i q_i,  k~_i = R(theta_i) inv_i k_i,
//            R rotates each pair (lo_b, hi_b) by theta_ib
//   raw_ij = q~_i . k~_j                         (j <= i)
//   r_i    = rsqrt(sum_{j<=i} raw_ij^2 / (i + 1) + eps.scores)
//   s_ij   = raw_ij r_i gain log(i + e)
//   o_i    = sum_j softmax_j(s_ij) v_j
// One block handles one (sequence, head). Lanes of a warp share the keys of a row (or the
// rows of a key); head vectors stay in registers and multi-value shuffles reduce them.
// The backward pass makes a row pass (dq~ and per-row softmax statistics) and a column
// pass (dk~ and dv), recomputing the scores, then goes back through the rotation and the
// shared QK scale. It writes dqkv in the layout of qkv, a theta partial per block and a
// gain partial per block; the caller sums the partials.
#include "norm_eps.hpp"
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
constexpr float E = 2.718281828459045f;
constexpr unsigned Full = 0xffffffffu;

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
__host__ __device__ constexpr int log2i(int n) {
    return n <= 1 ? 0 : 1 + log2i(n / 2);
}
// Sum N <= 32 values over the warp. Afterwards v[0] of lane L holds the total of element
// (L >> (5 - log2 N)) & (N - 1); lanes whose low 5 - log2 N bits are zero own a distinct one.
template <int N> __device__ void warp_sum_many(float (&v)[N]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int c = N, o = 16; c > 1; c >>= 1, o >>= 1) {
        const bool upper = lane & o;
#pragma unroll
        for (int t = 0; t < c / 2; ++t) {
            const float send = upper ? v[t] : v[t + c / 2];
            const float keep = upper ? v[t + c / 2] : v[t];
            v[t] = keep + __shfl_xor_sync(Full, send, o);
        }
    }
#pragma unroll
    for (int o = 16 >> log2i(N); o; o >>= 1)
        v[0] += __shfl_xor_sync(Full, v[0], o);
}
// Reduce a head vector of D values (D a power of two, 8 to 64) and store it with `put`.
template <int D, typename Put> __device__ void reduce_store(float (&v)[D], Put put) {
    const int lane = threadIdx.x & 31;
    constexpr int Part = D < 32 ? D : 32, Shift = 5 - log2i(Part);
#pragma unroll
    for (int base = 0; base < D; base += Part) {
        float part[Part];
#pragma unroll
        for (int t = 0; t < Part; ++t)
            part[t] = v[base + t];
        warp_sum_many<Part>(part);
        if ((lane & ((1 << Shift) - 1)) == 0)
            put(base + ((lane >> Shift) & (Part - 1)), part[0]);
    }
}
struct Shape {
    centi::AttentionEpsilon eps;
    int n, heads, d, first; // queries are rows first..n-1; keys and values are all rows
    __device__ size_t qkv(int s, int i, int part, int h, int dh) const {
        return ((size_t(s) * n + i) * 3 + part) * d + h * dh;
    }
};
// Normalize and rotate the queries and keys of every row; store q~, k~, v (and inv).
template <int D, int W>
__device__ void prepare(const float *qkv, const float *theta, const Shape &sh, int s, int h, float *qs,
                        float *ks, float *vs, float *invs) {
    constexpr int S = D + 1, B = D / 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = warp; i < sh.n; i += W) {
        const float *q = qkv + sh.qkv(s, i, 0, h, D), *k = qkv + sh.qkv(s, i, 1, h, D),
                    *v = qkv + sh.qkv(s, i, 2, h, D);
        float sq = 0;
        for (int e = lane; e < D; e += 32)
            sq += q[e] * q[e] + k[e] * k[e];
        const float inv = rsqrtf(warp_sum(sq) / float(2 * D) + sh.eps.qk);
        for (int b = lane; b < B; b += 32) {
            float sn, cs;
            sincosf(theta[i * B + b], &sn, &cs);
            const float ql = q[b] * inv, qh = q[b + B] * inv;
            const float kl = k[b] * inv, kh = k[b + B] * inv;
            qs[i * S + b] = cs * ql - sn * qh;
            qs[i * S + b + B] = sn * ql + cs * qh;
            ks[i * S + b] = cs * kl - sn * kh;
            ks[i * S + b + B] = sn * kl + cs * kh;
        }
        for (int e = lane; e < D; e += 32)
            vs[i * S + e] = v[e];
        if (invs && lane == 0)
            invs[i] = inv;
    }
}
template <int D> __device__ void load_row(float (&r)[D], const float *src) {
#pragma unroll
    for (int e = 0; e < D; ++e)
        r[e] = src[e];
}
// Four independent partial sums shorten the dependent FMA chain.
template <int D> __device__ float dot(const float (&r)[D], const float *src) {
    float acc[4] = {};
#pragma unroll
    for (int e = 0; e < D; ++e)
        acc[e % 4] = fmaf(r[e], src[e], acc[e % 4]);
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}
template <int P> struct Row {
    float raw[P], p[P];
    float a, m, scale, r, c;
};
// Scores and probabilities of row i; lane holds keys j = lane + 32 t.
template <int P, int D> __device__ Row<P> scores(const float (&q)[D], const float *ks, int i, float gain, float scoreEps) {
    constexpr int S = D + 1;
    Row<P> row;
    const int lane = threadIdx.x & 31;
    float sq = 0;
#pragma unroll
    for (int t = 0; t < P; ++t) {
        const int j = lane + 32 * t;
        // 32 t <= i is uniform over the warp: whole slots past the row are skipped.
        const float acc = 32 * t <= i && j <= i ? dot<D>(q, ks + j * S) : 0.f;
        row.raw[t] = acc;
        sq = fmaf(acc, acc, sq);
    }
    row.r = rsqrtf(warp_sum(sq) / float(i + 1) + scoreEps);
    row.c = gain * logf(float(i) + E);
    row.a = row.r * row.c;
    float m = -INFINITY;
#pragma unroll
    for (int t = 0; t < P; ++t)
        if (lane + 32 * t <= i)
            m = fmaxf(m, row.raw[t] * row.a);
    row.m = warp_max(m);
    float l = 0;
#pragma unroll
    for (int t = 0; t < P; ++t) {
        const float e = lane + 32 * t <= i ? __expf(row.raw[t] * row.a - row.m) : 0.f;
        row.p[t] = e;
        l += e;
    }
    row.scale = 1.f / warp_sum(l);
#pragma unroll
    for (int t = 0; t < P; ++t)
        row.p[t] *= row.scale;
    return row;
}

template <int P, int D, int W>
__global__ void __launch_bounds__(32 * W) forward_kernel(const float *qkv, const float *theta,
                                                         const float *gain, float *o, Shape sh) {
    constexpr int S = D + 1;
    extern __shared__ float smem[];
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float *qs = smem, *ks = qs + sh.n * S, *vs = ks + sh.n * S;
    prepare<D, W>(qkv, theta, sh, s, h, qs, ks, vs, nullptr);
    __syncthreads();
    const float g = gain[h];
    for (int i = sh.first + warp; i < sh.n; i += W) {
        float q[D];
        load_row<D>(q, qs + i * S);
        Row<P> row = scores<P, D>(q, ks, i, g, sh.eps.scores);
        float acc[D] = {};
#pragma unroll
        for (int t = 0; t < P; ++t) {
            const int j = lane + 32 * t;
            if (32 * t <= i && j <= i) {
#pragma unroll
                for (int e = 0; e < D; ++e)
                    acc[e] = fmaf(row.p[t], vs[j * S + e], acc[e]);
            }
        }
        float *out = o + (size_t(s) * (sh.n - sh.first) + i - sh.first) * sh.d + h * D;
        reduce_store<D>(acc, [&](int e, float value) { out[e] = value; });
    }
}

template <int P, int D, int W>
__global__ void __launch_bounds__(32 * W)
    backward_kernel(const float *qkv, const float *theta, const float *gain, const float *dout,
                    float *dqkv, float *dtheta, float *dgain, Shape sh) {
    constexpr int S = D + 1, B = D / 2;
    extern __shared__ float smem[];
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int area = sh.n * S;
    float *qs = smem, *ks = qs + area, *vs = ks + area, *dos = vs + area;
    float *invs = dos + area, *A = invs + sh.n, *M = A + sh.n, *L = M + sh.n, *Dd = L + sh.n,
          *Bb = Dd + sh.n, *spare = Bb + sh.n + warp * 2 * D;
    __shared__ float partial[W];
    prepare<D, W>(qkv, theta, sh, s, h, qs, ks, vs, invs);
    const int rows = sh.n - sh.first;
    for (int t = threadIdx.x; t < rows * D; t += 32 * W) {
        const int r = t / D, e = t % D;
        dos[(sh.first + r) * S + e] = dout[(size_t(s) * rows + r) * sh.d + h * D + e];
    }
    // Rows before `first` have no query: their dq~ is zero.
    for (int t = threadIdx.x; t < sh.first * D; t += 32 * W)
        dqkv[sh.qkv(s, t / D, 0, h, D) + t % D] = 0.f;
    __syncthreads();
    const float g = gain[h];
    float dgainWarp = 0;
    // Row pass: softmax statistics and dq~ of each row, parked in the q slot of dqkv.
    for (int i = sh.first + warp; i < sh.n; i += W) {
        float q[D], go[D];
        load_row<D>(q, qs + i * S);
        load_row<D>(go, dos + i * S);
        Row<P> row = scores<P, D>(q, ks, i, g, sh.eps.scores);
        float ds[P], pd = 0;
#pragma unroll
        for (int t = 0; t < P; ++t) {
            const int j = lane + 32 * t;
            ds[t] = 32 * t <= i && j <= i ? dot<D>(go, vs + j * S) : 0.f;
            pd = fmaf(row.p[t], ds[t], pd);
        }
        pd = warp_sum(pd);
        float dc = 0, dr = 0;
#pragma unroll
        for (int t = 0; t < P; ++t) {
            ds[t] = row.p[t] * (ds[t] - pd);
            dc = fmaf(ds[t], row.raw[t] * row.r, dc);
            dr = fmaf(ds[t], row.raw[t] * row.c, dr);
        }
        dc = warp_sum(dc);
        dr = warp_sum(dr);
        dgainWarp += dc * logf(float(i) + E);
        const float bb = dr * row.r * row.r * row.r / float(i + 1);
        float acc[D] = {};
#pragma unroll
        for (int t = 0; t < P; ++t) {
            const int j = lane + 32 * t;
            if (32 * t <= i && j <= i) {
                const float draw = ds[t] * row.a - bb * row.raw[t];
#pragma unroll
                for (int e = 0; e < D; ++e)
                    acc[e] = fmaf(draw, ks[j * S + e], acc[e]);
            }
        }
        float *dq = dqkv + sh.qkv(s, i, 0, h, D);
        reduce_store<D>(acc, [&](int e, float value) { dq[e] = value; });
        if (lane == 0) {
            A[i] = row.a;
            M[i] = row.m;
            L[i] = row.scale;
            Dd[i] = pd;
            Bb[i] = bb;
        }
    }
    if (lane == 0)
        partial[warp] = dgainWarp;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0;
        for (int w = 0; w < W; ++w)
            total += partial[w];
        dgain[blockIdx.x] = total;
    }
    // Column pass: dk~ and dv of each key, then back through the rotation and QK scale.
    for (int j = warp; j < sh.n; j += W) {
        float k[D], v[D], dk[D] = {}, dv[D] = {};
        load_row<D>(k, ks + j * S);
        load_row<D>(v, vs + j * S);
#pragma unroll
        for (int t = 0; t < P; ++t) {
            const int start = j > sh.first ? j : sh.first, i = start + lane + 32 * t;
            if (start + 32 * t < sh.n && i < sh.n) {
                const float *qi = qs + i * S, *goi = dos + i * S;
                float raw = 0, dp = 0;
#pragma unroll
                for (int e = 0; e < D; ++e) {
                    raw = fmaf(qi[e], k[e], raw);
                    dp = fmaf(goi[e], v[e], dp);
                }
                const float a = A[i];
                const float p = __expf(raw * a - M[i]) * L[i];
                const float draw = p * (dp - Dd[i]) * a - Bb[i] * raw;
#pragma unroll
                for (int e = 0; e < D; ++e) {
                    dk[e] = fmaf(draw, qi[e], dk[e]);
                    dv[e] = fmaf(p, goi[e], dv[e]);
                }
            }
        }
        float *gk = spare, *gv = spare + D;
        reduce_store<D>(dk, [&](int e, float value) { gk[e] = value; });
        reduce_store<D>(dv, [&](int e, float value) { gv[e] = value; });
        __syncwarp();
        float *dqo = dqkv + sh.qkv(s, j, 0, h, D), *dko = dqkv + sh.qkv(s, j, 1, h, D),
              *dvo = dqkv + sh.qkv(s, j, 2, h, D);
        constexpr int U = (B + 31) / 32;
        float dql[U], dqh[U], dkl[U], dkh[U], ql[U], qh[U], kl[U], kh[U];
        float G = 0;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = lane + 32 * u;
            if (b < B) {
                float sn, cs;
                sincosf(theta[j * B + b], &sn, &cs);
                const float gql = dqo[b], gqh = dqo[b + B], gkl = gk[b], gkh = gk[b + B];
                const float tql = qs[j * S + b], tqh = qs[j * S + b + B];
                const float tkl = ks[j * S + b], tkh = ks[j * S + b + B];
                dtheta[(size_t(blockIdx.x) * sh.n + j) * B + b] =
                    -gql * tqh + gqh * tql - gkl * tkh + gkh * tkl;
                dql[u] = cs * gql + sn * gqh;
                dqh[u] = -sn * gql + cs * gqh;
                dkl[u] = cs * gkl + sn * gkh;
                dkh[u] = -sn * gkl + cs * gkh;
                ql[u] = cs * tql + sn * tqh;
                qh[u] = -sn * tql + cs * tqh;
                kl[u] = cs * tkl + sn * tkh;
                kh[u] = -sn * tkl + cs * tkh;
                G += dql[u] * ql[u] + dqh[u] * qh[u] + dkl[u] * kl[u] + dkh[u] * kh[u];
            }
        }
        G = warp_sum(G) / float(2 * D);
        const float inv = invs[j];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = lane + 32 * u;
            if (b < B) {
                dqo[b] = inv * (dql[u] - G * ql[u]);
                dqo[b + B] = inv * (dqh[u] - G * qh[u]);
                dko[b] = inv * (dkl[u] - G * kl[u]);
                dko[b + B] = inv * (dkh[u] - G * kh[u]);
            }
        }
        for (int e = lane; e < D; e += 32)
            dvo[e] = gv[e];
        __syncwarp();
    }
}
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}
int warps(int n) {
    return n > 96 ? 8 : 4;
}
size_t forward_bytes(int n, int dh) {
    return sizeof(float) * 3 * n * (dh + 1);
}
size_t backward_bytes(int n, int dh) {
    return sizeof(float) * (4 * n * (dh + 1) + 6 * n + warps(n) * 2 * dh);
}
// Thread-per-row kernels for head widths 8 and 16. Thread i owns row i: its head vectors
// stay in registers while it loops over the other rows in shared memory. Every active lane
// of a warp reads the same row at once (a broadcast), so no shuffles are needed until the
// block sums its gain partial. The row pass folds the softmax statistics into three running
// sums: with e_ij = exp(s_ij - m_i) and l_i = sum_j e_ij,
//   pd_i = sum_j e_ij dp_ij / l_i,   sum_j ds_ij raw_ij = (sum_j e_ij dp_ij raw_ij - pd_i sum_j e_ij raw_ij) / l_i.
template <int D> __device__ void load4(float (&r)[D], const float *src) {
#pragma unroll
    for (int e = 0; e < D; e += 4) {
        const float4 x = *reinterpret_cast<const float4 *>(src + e);
        r[e] = x.x;
        r[e + 1] = x.y;
        r[e + 2] = x.z;
        r[e + 3] = x.w;
    }
}
template <int D> __device__ void store4(float *dst, const float (&r)[D]) {
#pragma unroll
    for (int e = 0; e < D; e += 4)
        *reinterpret_cast<float4 *>(dst + e) = make_float4(r[e], r[e + 1], r[e + 2], r[e + 3]);
}
template <int D> __device__ float dot4(const float (&r)[D], const float *src) {
    float acc[4] = {};
#pragma unroll
    for (int e = 0; e < D; e += 4) {
        const float4 x = *reinterpret_cast<const float4 *>(src + e);
        acc[0] = fmaf(r[e], x.x, acc[0]);
        acc[1] = fmaf(r[e + 1], x.y, acc[1]);
        acc[2] = fmaf(r[e + 2], x.z, acc[2]);
        acc[3] = fmaf(r[e + 3], x.w, acc[3]);
    }
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}
template <int D> __device__ void axpy4(float (&acc)[D], float a, const float *src) {
#pragma unroll
    for (int e = 0; e < D; e += 4) {
        const float4 x = *reinterpret_cast<const float4 *>(src + e);
        acc[e] = fmaf(a, x.x, acc[e]);
        acc[e + 1] = fmaf(a, x.y, acc[e + 1]);
        acc[e + 2] = fmaf(a, x.z, acc[e + 2]);
        acc[e + 3] = fmaf(a, x.w, acc[e + 3]);
    }
}
// Row i of one head: q~ and k~ (normalized by the shared QK scale, then rotated) and v.
template <int D>
__device__ float rotate_row(const float *qkv, const float *theta, const Shape &sh, int s, int i, int h,
                            float (&q)[D], float (&k)[D], float (&v)[D]) {
    constexpr int B = D / 2;
    load4<D>(q, qkv + sh.qkv(s, i, 0, h, D));
    load4<D>(k, qkv + sh.qkv(s, i, 1, h, D));
    load4<D>(v, qkv + sh.qkv(s, i, 2, h, D));
    float sq = 0;
#pragma unroll
    for (int e = 0; e < D; ++e)
        sq = fmaf(q[e], q[e], fmaf(k[e], k[e], sq));
    const float inv = rsqrtf(sq / float(2 * D) + sh.eps.qk);
#pragma unroll
    for (int b = 0; b < B; ++b) {
        float sn, cs;
        sincosf(theta[i * B + b], &sn, &cs);
        const float ql = q[b] * inv, qh = q[b + B] * inv, kl = k[b] * inv, kh = k[b + B] * inv;
        q[b] = cs * ql - sn * qh;
        q[b + B] = sn * ql + cs * qh;
        k[b] = cs * kl - sn * kh;
        k[b + B] = sn * kl + cs * kh;
    }
    return inv;
}
// Scale a_i = r_i gain log(i + e) and max m_i of the scores of row i (pass one).
template <int D>
__device__ void row_scale(const float (&q)[D], const float *ks, int i, float gain, float &r, float &c,
                          float &a, float &m, float scoreEps) {
    float sq = 0, hi = -INFINITY, lo = INFINITY;
    for (int j = 0; j <= i; ++j) {
        const float raw = dot4<D>(q, ks + j * D);
        sq = fmaf(raw, raw, sq);
        hi = fmaxf(hi, raw);
        lo = fminf(lo, raw);
    }
    r = rsqrtf(sq / float(i + 1) + scoreEps);
    c = gain * logf(float(i) + E);
    a = r * c;
    m = a >= 0 ? a * hi : a * lo; // max_j raw_ij a, exactly: rounding is monotonic
}
template <int D>
__global__ void row_forward_kernel(const float *qkv, const float *theta, const float *gain, float *o,
                                   Shape sh) {
    extern __shared__ float4 smem4[];
    float *ks = reinterpret_cast<float *>(smem4), *vs = ks + sh.n * D;
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads, i = threadIdx.x;
    float q[D], k[D], v[D];
    if (i < sh.n) {
        rotate_row<D>(qkv, theta, sh, s, i, h, q, k, v);
        store4<D>(ks + i * D, k);
        store4<D>(vs + i * D, v);
    }
    __syncthreads();
    if (i < sh.first || i >= sh.n)
        return;
    float r, c, a, m;
    row_scale<D>(q, ks, i, gain[h], r, c, a, m, sh.eps.scores);
    float l = 0, acc[D] = {};
    for (int j = 0; j <= i; ++j) {
        const float e = __expf(dot4<D>(q, ks + j * D) * a - m);
        l += e;
        axpy4<D>(acc, e, vs + j * D);
    }
    const float scale = 1.f / l;
#pragma unroll
    for (int e = 0; e < D; ++e)
        acc[e] *= scale;
    store4<D>(o + (size_t(s) * (sh.n - sh.first) + i - sh.first) * sh.d + h * D, acc);
}
template <int D>
__global__ void row_backward_kernel(const float *qkv, const float *theta, const float *gain,
                                    const float *dout, float *dqkv, float *dtheta, float *dgain, Shape sh) {
    constexpr int B = D / 2;
    extern __shared__ float4 smem4[];
    const int n = sh.n, area = n * D;
    float *qs = reinterpret_cast<float *>(smem4), *ks = qs + area, *vs = ks + area, *dos = vs + area;
    float *A = dos + area, *M = A + n, *L = M + n, *Dd = L + n, *Bb = Dd + n;
    __shared__ float partial[32];
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads, i = threadIdx.x;
    float inv = 0;
    if (i < n) {
        float q[D], k[D], v[D];
        inv = rotate_row<D>(qkv, theta, sh, s, i, h, q, k, v);
        store4<D>(qs + i * D, q);
        store4<D>(ks + i * D, k);
        store4<D>(vs + i * D, v);
        if (i >= sh.first) {
            float go[D];
            load4<D>(go, dout + (size_t(s) * (n - sh.first) + i - sh.first) * sh.d + h * D);
            store4<D>(dos + i * D, go);
        }
    }
    __syncthreads();
    // Row pass: softmax statistics and dq~ of row i, parked in the q slot of dqkv.
    float dgainRow = 0;
    float *dqo = dqkv + sh.qkv(s, i < n ? i : 0, 0, h, D);
    if (i >= sh.first && i < n) {
        float q[D], go[D], dq[D] = {};
        load4<D>(q, qs + i * D);
        load4<D>(go, dos + i * D);
        float r, c, a, m;
        row_scale<D>(q, ks, i, gain[h], r, c, a, m, sh.eps.scores);
        float l = 0, edp = 0, edpraw = 0, eraw = 0;
        for (int j = 0; j <= i; ++j) {
            const float raw = dot4<D>(q, ks + j * D), dp = dot4<D>(go, vs + j * D);
            const float e = __expf(raw * a - m);
            l += e;
            edp = fmaf(e, dp, edp);
            edpraw = fmaf(e * dp, raw, edpraw);
            eraw = fmaf(e, raw, eraw);
        }
        const float il = 1.f / l, pd = edp * il, dsraw = (edpraw - pd * eraw) * il;
        dgainRow = dsraw * r * logf(float(i) + E);
        const float bb = dsraw * c * r * r * r / float(i + 1);
        for (int j = 0; j <= i; ++j) {
            const float raw = dot4<D>(q, ks + j * D), dp = dot4<D>(go, vs + j * D);
            const float p = __expf(raw * a - m) * il;
            axpy4<D>(dq, p * (dp - pd) * a - bb * raw, ks + j * D);
        }
        store4<D>(dqo, dq);
        A[i] = a;
        M[i] = m;
        L[i] = il;
        Dd[i] = pd;
        Bb[i] = bb;
    } else if (i < n) {
        float zero[D] = {};
        store4<D>(dqo, zero); // rows before `first` have no query
    }
    const float t = warp_sum(dgainRow);
    if ((i & 31) == 0)
        partial[i >> 5] = t;
    __syncthreads();
    if (i == 0) {
        float total = 0;
        for (int w = 0; w < int(blockDim.x >> 5); ++w)
            total += partial[w];
        dgain[blockIdx.x] = total;
    }
    if (i >= n)
        return;
    // Column pass: dk~ and dv of key j = i. The loop start is uniform over the warp, so
    // its active lanes read the same query row.
    const int j = i, start = j > sh.first ? j : sh.first;
    const int warpStart = (j & ~31) > sh.first ? (j & ~31) : sh.first;
    float k[D], v[D], dk[D] = {}, dv[D] = {};
    load4<D>(k, ks + j * D);
    load4<D>(v, vs + j * D);
    for (int row = warpStart; row < n; ++row) {
        if (row < start)
            continue;
        const float *qi = qs + row * D, *goi = dos + row * D;
        const float raw = dot4<D>(k, qi), dp = dot4<D>(v, goi);
        const float ai = A[row], p = __expf(raw * ai - M[row]) * L[row];
        axpy4<D>(dk, p * (dp - Dd[row]) * ai - Bb[row] * raw, qi);
        axpy4<D>(dv, p, goi);
    }
    // Back through the rotation and the shared QK scale.
    float tq[D], gq[D], gqo[D], gko[D];
    load4<D>(tq, qs + j * D);
    load4<D>(gq, dqo);
    float G = 0;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        float sn, cs;
        sincosf(theta[j * B + b], &sn, &cs);
        const float gql = gq[b], gqh = gq[b + B], gkl = dk[b], gkh = dk[b + B];
        const float tql = tq[b], tqh = tq[b + B], tkl = k[b], tkh = k[b + B];
        dtheta[(size_t(blockIdx.x) * n + j) * B + b] = -gql * tqh + gqh * tql - gkl * tkh + gkh * tkl;
        // Unrotated gradients and normalized vectors, kept in the output arrays for now.
        gqo[b] = cs * gql + sn * gqh;
        gqo[b + B] = -sn * gql + cs * gqh;
        gko[b] = cs * gkl + sn * gkh;
        gko[b + B] = -sn * gkl + cs * gkh;
        tq[b] = cs * tql + sn * tqh;
        tq[b + B] = -sn * tql + cs * tqh;
        k[b] = cs * tkl + sn * tkh;
        k[b + B] = -sn * tkl + cs * tkh;
    }
#pragma unroll
    for (int e = 0; e < D; ++e)
        G += gqo[e] * tq[e] + gko[e] * k[e];
    G /= float(2 * D);
#pragma unroll
    for (int e = 0; e < D; ++e) {
        gqo[e] = inv * (gqo[e] - G * tq[e]);
        gko[e] = inv * (gko[e] - G * k[e]);
    }
    store4<D>(dqo, gqo);
    store4<D>(dqkv + sh.qkv(s, j, 1, h, D), gko);
    store4<D>(dqkv + sh.qkv(s, j, 2, h, D), dv);
}
// The same backward in two kernels, for sequences whose single-kernel backward exceeds
// shared memory. The row pass keeps k~ and v in shared memory and writes dq~ and the
// per-row softmax statistics (a, m, 1/l, pd, bb) to `stats`; the column pass keeps q~, the
// output gradients and the statistics in shared memory. Each thread handles rows
// threadIdx.x, threadIdx.x + blockDim.x, ..., so a block may have fewer threads than rows.
template <int D>
__global__ void row_backward_rows_kernel(const float *qkv, const float *theta, const float *gain,
                                         const float *dout, float *dqkv, float *stats, float *dgain, Shape sh) {
    extern __shared__ float4 smem4[];
    const int n = sh.n;
    float *ks = reinterpret_cast<float *>(smem4), *vs = ks + n * D;
    __shared__ float partial[32];
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float q[D], k[D], v[D];
        rotate_row<D>(qkv, theta, sh, s, i, h, q, k, v);
        store4<D>(ks + i * D, k);
        store4<D>(vs + i * D, v);
    }
    __syncthreads();
    float dgainRow = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float *dqo = dqkv + sh.qkv(s, i, 0, h, D);
        float q[D], k[D], v[D], dq[D] = {};
        if (i < sh.first) {
            store4<D>(dqo, dq); // rows before `first` have no query
            continue;
        }
        rotate_row<D>(qkv, theta, sh, s, i, h, q, k, v);
        float go[D];
        load4<D>(go, dout + (size_t(s) * (n - sh.first) + i - sh.first) * sh.d + h * D);
        float r, c, a, m;
        row_scale<D>(q, ks, i, gain[h], r, c, a, m, sh.eps.scores);
        float l = 0, edp = 0, edpraw = 0, eraw = 0;
        for (int j = 0; j <= i; ++j) {
            const float raw = dot4<D>(q, ks + j * D), dp = dot4<D>(go, vs + j * D);
            const float e = __expf(raw * a - m);
            l += e;
            edp = fmaf(e, dp, edp);
            edpraw = fmaf(e * dp, raw, edpraw);
            eraw = fmaf(e, raw, eraw);
        }
        const float il = 1.f / l, pd = edp * il, dsraw = (edpraw - pd * eraw) * il;
        dgainRow += dsraw * r * logf(float(i) + E);
        const float bb = dsraw * c * r * r * r / float(i + 1);
        for (int j = 0; j <= i; ++j) {
            const float raw = dot4<D>(q, ks + j * D), dp = dot4<D>(go, vs + j * D);
            const float p = __expf(raw * a - m) * il;
            axpy4<D>(dq, p * (dp - pd) * a - bb * raw, ks + j * D);
        }
        store4<D>(dqo, dq);
        float *st = stats + (size_t(blockIdx.x) * n + i) * 5;
        st[0] = a;
        st[1] = m;
        st[2] = il;
        st[3] = pd;
        st[4] = bb;
    }
    const float t = warp_sum(dgainRow);
    if ((threadIdx.x & 31) == 0)
        partial[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0;
        for (int w = 0; w < int(blockDim.x >> 5); ++w)
            total += partial[w];
        dgain[blockIdx.x] = total;
    }
}
template <int D>
__global__ void row_backward_cols_kernel(const float *qkv, const float *theta, const float *dout, float *dqkv,
                                         float *dtheta, const float *stats, Shape sh) {
    constexpr int B = D / 2;
    extern __shared__ float4 smem4[];
    const int n = sh.n;
    float *qs = reinterpret_cast<float *>(smem4), *dos = qs + n * D;
    float *A = dos + n * D, *M = A + n, *L = M + n, *Dd = L + n, *Bb = Dd + n;
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float q[D], k[D], v[D];
        rotate_row<D>(qkv, theta, sh, s, j, h, q, k, v);
        store4<D>(qs + j * D, q);
        if (j >= sh.first) {
            float go[D];
            load4<D>(go, dout + (size_t(s) * (n - sh.first) + j - sh.first) * sh.d + h * D);
            store4<D>(dos + j * D, go);
            const float *st = stats + (size_t(blockIdx.x) * n + j) * 5;
            A[j] = st[0];
            M[j] = st[1];
            L[j] = st[2];
            Dd[j] = st[3];
            Bb[j] = st[4];
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float q[D], k[D], v[D];
        const float inv = rotate_row<D>(qkv, theta, sh, s, j, h, q, k, v);
        const int start = j > sh.first ? j : sh.first;
        const int warpStart = (j & ~31) > sh.first ? (j & ~31) : sh.first;
        float dk[D] = {}, dv[D] = {};
        for (int row = warpStart; row < n; ++row) {
            if (row < start)
                continue;
            const float *qi = qs + row * D, *goi = dos + row * D;
            const float raw = dot4<D>(k, qi), dp = dot4<D>(v, goi);
            const float ai = A[row], p = __expf(raw * ai - M[row]) * L[row];
            axpy4<D>(dk, p * (dp - Dd[row]) * ai - Bb[row] * raw, qi);
            axpy4<D>(dv, p, goi);
        }
        float *dqo = dqkv + sh.qkv(s, j, 0, h, D);
        float gq[D];
        load4<D>(gq, dqo);
        float *dth = dtheta + (size_t(blockIdx.x) * n + j) * B;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float sn, cs;
            sincosf(theta[j * B + b], &sn, &cs);
            const float gql = gq[b], gqh = gq[b + B], gkl = dk[b], gkh = dk[b + B];
            const float tql = q[b], tqh = q[b + B], tkl = k[b], tkh = k[b + B];
            dth[b] = -gql * tqh + gqh * tql - gkl * tkh + gkh * tkl;
            gq[b] = cs * gql + sn * gqh;
            gq[b + B] = -sn * gql + cs * gqh;
            dk[b] = cs * gkl + sn * gkh;
            dk[b + B] = -sn * gkl + cs * gkh;
            q[b] = cs * tql + sn * tqh;
            q[b + B] = -sn * tql + cs * tqh;
            k[b] = cs * tkl + sn * tkh;
            k[b + B] = -sn * tkl + cs * tkh;
        }
        float G = 0;
#pragma unroll
        for (int e = 0; e < D; ++e)
            G += gq[e] * q[e] + dk[e] * k[e];
        G /= float(2 * D);
#pragma unroll
        for (int e = 0; e < D; ++e) {
            gq[e] = inv * (gq[e] - G * q[e]);
            dk[e] = inv * (dk[e] - G * k[e]);
        }
        store4<D>(dqo, gq);
        store4<D>(dqkv + sh.qkv(s, j, 1, h, D), dk);
        store4<D>(dqkv + sh.qkv(s, j, 2, h, D), dv);
    }
}
// Threads of a block of `kernel` for n rows: one per row, up to what its registers allow.
template <typename K> int block_threads(K kernel, int n) {
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, reinterpret_cast<const void *>(kernel)));
    const int rows = 32 * ((n + 31) / 32), most = attributes.maxThreadsPerBlock & ~31;
    return rows < most ? rows : most;
}
size_t row_split_bytes(int n, int dh) {
    return sizeof(float) * (2 * n * dh + 5 * n);
}
size_t row_forward_bytes(int n, int dh) {
    return sizeof(float) * 2 * n * dh;
}
size_t row_backward_bytes(int n, int dh) {
    return sizeof(float) * (4 * n * dh + 5 * n);
}
// Thread-per-row kernels: head widths 8 and 16, up to 1,024 rows within shared memory.
bool row_kernels(int dh) {
    return dh == 8 || dh == 16;
}
template <int D> struct RowKernels {
    static void forward(const float *qkv, const float *theta, const float *gain, float *o, int sequences,
                        Shape sh, cudaStream_t stream) {
        const size_t bytes = row_forward_bytes(sh.n, D);
        check(cudaFuncSetAttribute(row_forward_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   int(bytes)));
        row_forward_kernel<D><<<sequences * sh.heads, 32 * ((sh.n + 31) / 32), bytes, stream>>>(qkv, theta,
                                                                                               gain, o, sh);
    }
    static void backward(const float *qkv, const float *theta, const float *gain, const float *dout,
                         float *dqkv, float *dtheta, float *dgain, float *scratch, int sequences, Shape sh,
                         cudaStream_t stream) {
        const int blocks = sequences * sh.heads, threads = 32 * ((sh.n + 31) / 32);
        if (!scratch) {
            const size_t bytes = row_backward_bytes(sh.n, D);
            check(cudaFuncSetAttribute(row_backward_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       int(bytes)));
            row_backward_kernel<D><<<blocks, threads, bytes, stream>>>(qkv, theta, gain, dout, dqkv, dtheta,
                                                                       dgain, sh);
            return;
        }
        const size_t rows = row_forward_bytes(sh.n, D), cols = row_split_bytes(sh.n, D);
        check(cudaFuncSetAttribute(row_backward_rows_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   int(rows)));
        check(cudaFuncSetAttribute(row_backward_cols_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   int(cols)));
        row_backward_rows_kernel<D><<<blocks, block_threads(row_backward_rows_kernel<D>, sh.n), rows, stream>>>(qkv, theta, gain, dout, dqkv, scratch,
                                                                      dgain, sh);
        row_backward_cols_kernel<D><<<blocks, block_threads(row_backward_cols_kernel<D>, sh.n), cols, stream>>>(qkv, theta, dout, dqkv, dtheta, scratch,
                                                                      sh);
    }
};
template <typename F> void dispatch_rows(int dh, F f) {
    if (dh == 8)
        return f(RowKernels<8>{});
    return f(RowKernels<16>{});
}

template <int P, int D, int W> struct Kernels {
    static void forward(const float *qkv, const float *theta, const float *gain, float *o, int sequences,
                        Shape sh, cudaStream_t stream) {
        const size_t bytes = forward_bytes(sh.n, D);
        check(cudaFuncSetAttribute(forward_kernel<P, D, W>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   int(bytes)));
        forward_kernel<P, D, W><<<sequences * sh.heads, 32 * W, bytes, stream>>>(qkv, theta, gain, o, sh);
    }
    static void backward(const float *qkv, const float *theta, const float *gain, const float *dout,
                         float *dqkv, float *dtheta, float *dgain, float *, int sequences, Shape sh,
                         cudaStream_t stream) {
        const size_t bytes = backward_bytes(sh.n, D);
        check(cudaFuncSetAttribute(backward_kernel<P, D, W>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   int(bytes)));
        backward_kernel<P, D, W><<<sequences * sh.heads, 32 * W, bytes, stream>>>(qkv, theta, gain, dout,
                                                                                 dqkv, dtheta, dgain, sh);
    }
};
// Instantiate for lanes per row P (n <= 32 P) and head widths 8, 16, 32 and 64.
template <int P, typename F> void by_width(int dh, int n, F f) {
    constexpr int W = P <= 3 ? 4 : 8; // matches warps(n)
    switch (dh) {
    case 8: return f(Kernels<P, 8, W>{});
    case 16: return f(Kernels<P, 16, W>{});
    case 32: return f(Kernels<P, 32, W>{});
    case 64: return f(Kernels<P, 64, W>{});
    }
    throw std::runtime_error("Fused attention needs a head width of 8, 16, 32 or 64");
}
template <typename F> void dispatch(int n, int dh, F f) {
    switch ((n + 31) / 32) {
    case 1: return by_width<1>(dh, n, f);
    case 2: return by_width<2>(dh, n, f);
    case 3: return by_width<3>(dh, n, f);
    case 4: return by_width<4>(dh, n, f);
    case 5: return by_width<5>(dh, n, f);
    case 6: return by_width<6>(dh, n, f);
    case 7: return by_width<7>(dh, n, f);
    case 8: return by_width<8>(dh, n, f);
    case 9: return by_width<9>(dh, n, f);
    }
    throw std::runtime_error("Fused attention supports at most 288 rows");
}
// Branch rows (model.cpp, branch_block): branch row i of a sequence continues the first
// base + i main rows, so it reads main keys 0 .. base + i - 1 and its own key, and its score
// scale uses the row index base + i, as in one causal sequence. Main rows are keys only.
struct Branch {
    centi::AttentionEpsilon eps;
    int n, m, heads, d, base; // main key rows, branch rows, heads, model width, first prefix
    __device__ Shape main() const {
        return {eps, n, heads, d, 0};
    }
    __device__ Shape rows() const {
        return {eps, m, heads, d, 0};
    }
};
template <int D> __device__ float dot_regs(const float (&x)[D], const float (&y)[D]) {
    float acc[4] = {};
#pragma unroll
    for (int e = 0; e < D; ++e)
        acc[e % 4] = fmaf(x[e], y[e], acc[e % 4]);
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}
// Scale a = r gain log(L + e) and max m of the scores of a branch row over its L main keys
// and itself.
template <int D>
__device__ void branch_scale(const float (&q)[D], const float (&k)[D], const float *ks, int L, float gain,
                             float &r, float &c, float &a, float &m, float scoreEps) {
    float sq = 0, hi = -INFINITY, lo = INFINITY;
    for (int j = 0; j <= L; ++j) {
        const float raw = j < L ? dot4<D>(q, ks + j * D) : dot_regs<D>(q, k);
        sq = fmaf(raw, raw, sq);
        hi = fmaxf(hi, raw);
        lo = fminf(lo, raw);
    }
    r = rsqrtf(sq / float(L + 1) + scoreEps);
    c = gain * logf(float(L) + E);
    a = r * c;
    m = a >= 0 ? a * hi : a * lo;
}
// Back through the rotation and the shared QK scale of one row: tq, tk are q~, k~ and gq,
// gk their gradients; afterwards gq, gk are the gradients of the projected q and k.
template <int D>
__device__ void rotation_backward(float (&tq)[D], float (&tk)[D], float (&gq)[D], float (&gk)[D],
                                  const float *theta, float inv, float *dtheta) {
    constexpr int B = D / 2;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        float sn, cs;
        sincosf(theta[b], &sn, &cs);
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
template <int D>
__global__ void branch_forward_kernel(const float *mqkv, const float *mtheta, const float *bqkv,
                                      const float *btheta, const float *gain, float *o, Branch sh) {
    extern __shared__ float4 smem4[];
    float *ks = reinterpret_cast<float *>(smem4), *vs = ks + sh.n * D;
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads;
    for (int j = threadIdx.x; j < sh.n; j += blockDim.x) {
        float q[D], k[D], v[D];
        rotate_row<D>(mqkv, mtheta, sh.main(), s, j, h, q, k, v);
        store4<D>(ks + j * D, k);
        store4<D>(vs + j * D, v);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < sh.m; i += blockDim.x) {
        float q[D], k[D], v[D];
        rotate_row<D>(bqkv, btheta, sh.rows(), s, i, h, q, k, v);
        const int L = sh.base + i;
        float r, c, a, m;
        branch_scale<D>(q, k, ks, L, gain[h], r, c, a, m, sh.eps.scores);
        float l = 0, acc[D] = {};
        for (int j = 0; j < L; ++j) {
            const float e = __expf(dot4<D>(q, ks + j * D) * a - m);
            l += e;
            axpy4<D>(acc, e, vs + j * D);
        }
        const float e = __expf(dot_regs<D>(q, k) * a - m);
        l += e;
        const float scale = 1.f / l;
#pragma unroll
        for (int x = 0; x < D; ++x)
            acc[x] = (acc[x] + e * v[x]) * scale;
        store4<D>(o + (size_t(s) * sh.m + i) * sh.d + h * D, acc);
    }
}
template <int D>
__global__ void branch_backward_kernel(const float *mqkv, const float *mtheta, const float *bqkv,
                                       const float *btheta, const float *gain, const float *dout, float *dmqkv,
                                       float *dbqkv, float *dmtheta, float *dbtheta, float *dgain, Branch sh) {
    constexpr int B = D / 2;
    extern __shared__ float4 smem4[];
    float *ks = reinterpret_cast<float *>(smem4), *vs = ks + sh.n * D, *qs = vs + sh.n * D, *dos = qs + sh.m * D;
    float *A = dos + sh.m * D, *M = A + sh.m, *Li = M + sh.m, *Dd = Li + sh.m, *Bb = Dd + sh.m;
    __shared__ float partial[32];
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads;
    const Shape main = sh.main(), rows = sh.rows();
    for (int t = threadIdx.x; t < sh.n + sh.m; t += blockDim.x) {
        float q[D], k[D], v[D];
        if (t < sh.n) {
            rotate_row<D>(mqkv, mtheta, main, s, t, h, q, k, v);
            store4<D>(ks + t * D, k);
            store4<D>(vs + t * D, v);
        } else {
            const int i = t - sh.n;
            rotate_row<D>(bqkv, btheta, rows, s, i, h, q, k, v);
            store4<D>(qs + i * D, q);
            float go[D];
            load4<D>(go, dout + (size_t(s) * sh.m + i) * sh.d + h * D);
            store4<D>(dos + i * D, go);
        }
    }
    __syncthreads();
    // Row pass of each branch row: softmax statistics, dq~ and its own key and value
    // gradients, then back through its rotation and QK scale.
    float dgainRow = 0;
    for (int i = threadIdx.x; i < sh.m; i += blockDim.x) {
        float q[D], k[D], v[D], go[D], dq[D] = {}, dk[D], dv[D];
        const float inv = rotate_row<D>(bqkv, btheta, rows, s, i, h, q, k, v);
        load4<D>(go, dos + i * D);
        const int L = sh.base + i;
        float r, c, a, m;
        branch_scale<D>(q, k, ks, L, gain[h], r, c, a, m, sh.eps.scores);
        float l = 0, edp = 0, edpraw = 0, eraw = 0;
        for (int j = 0; j <= L; ++j) {
            const float raw = j < L ? dot4<D>(q, ks + j * D) : dot_regs<D>(q, k);
            const float dp = j < L ? dot4<D>(go, vs + j * D) : dot_regs<D>(go, v);
            const float e = __expf(raw * a - m);
            l += e;
            edp = fmaf(e, dp, edp);
            edpraw = fmaf(e * dp, raw, edpraw);
            eraw = fmaf(e, raw, eraw);
        }
        const float il = 1.f / l, pd = edp * il, dsraw = (edpraw - pd * eraw) * il;
        dgainRow += dsraw * r * logf(float(L) + E);
        const float bb = dsraw * c * r * r * r / float(L + 1);
        for (int j = 0; j < L; ++j) {
            const float raw = dot4<D>(q, ks + j * D), dp = dot4<D>(go, vs + j * D);
            const float p = __expf(raw * a - m) * il;
            axpy4<D>(dq, p * (dp - pd) * a - bb * raw, ks + j * D);
        }
        const float raw = dot_regs<D>(q, k), dp = dot_regs<D>(go, v);
        const float p = __expf(raw * a - m) * il, coef = p * (dp - pd) * a - bb * raw;
#pragma unroll
        for (int x = 0; x < D; ++x) {
            dq[x] = fmaf(coef, k[x], dq[x]);
            dk[x] = coef * q[x];
            dv[x] = p * go[x];
        }
        A[i] = a;
        M[i] = m;
        Li[i] = il;
        Dd[i] = pd;
        Bb[i] = bb;
        rotation_backward<D>(q, k, dq, dk, btheta + i * B, inv, dbtheta + (size_t(blockIdx.x) * sh.m + i) * B);
        store4<D>(dbqkv + rows.qkv(s, i, 0, h, D), dq);
        store4<D>(dbqkv + rows.qkv(s, i, 1, h, D), dk);
        store4<D>(dbqkv + rows.qkv(s, i, 2, h, D), dv);
    }
    const float total = warp_sum(dgainRow);
    if ((threadIdx.x & 31) == 0)
        partial[threadIdx.x >> 5] = total;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0;
        for (int w = 0; w < int(blockDim.x >> 5); ++w)
            sum += partial[w];
        dgain[blockIdx.x] = sum;
    }
    // Column pass of each main key j: the branch rows i >= j - base + 1 read it. Their
    // queries do not exist, so dq~ of a main row is zero apart from the shared QK scale.
    for (int j = threadIdx.x; j < sh.n; j += blockDim.x) {
        const int start = j - sh.base + 1 > 0 ? j - sh.base + 1 : 0;
        const int first = (j & ~31) - sh.base + 1 > 0 ? (j & ~31) - sh.base + 1 : 0;
        float q[D], k[D], v[D], dk[D] = {}, dv[D] = {}, dq[D] = {};
        const float inv = rotate_row<D>(mqkv, mtheta, main, s, j, h, q, k, v);
        for (int i = first; i < sh.m; ++i) {
            if (i < start)
                continue;
            const float *qi = qs + i * D, *goi = dos + i * D;
            const float raw = dot4<D>(k, qi), dp = dot4<D>(v, goi);
            const float ai = A[i], p = __expf(raw * ai - M[i]) * Li[i];
            axpy4<D>(dk, p * (dp - Dd[i]) * ai - Bb[i] * raw, qi);
            axpy4<D>(dv, p, goi);
        }
        rotation_backward<D>(q, k, dq, dk, mtheta + j * B, inv, dmtheta + (size_t(blockIdx.x) * sh.n + j) * B);
        store4<D>(dmqkv + main.qkv(s, j, 0, h, D), dq);
        store4<D>(dmqkv + main.qkv(s, j, 1, h, D), dk);
        store4<D>(dmqkv + main.qkv(s, j, 2, h, D), dv);
    }
}
size_t branch_forward_bytes(int n, int dh) {
    return sizeof(float) * 2 * n * dh;
}
size_t branch_backward_bytes(int n, int m, int dh) {
    return sizeof(float) * (2 * (n + m) * dh + 5 * m);
}
constexpr int BranchThreads = 256;
template <int D> void branch_forward(const float *mqkv, const float *mtheta, const float *bqkv, const float *btheta,
                                     const float *gain, float *o, int sequences, Branch sh, cudaStream_t stream) {
    const size_t bytes = branch_forward_bytes(sh.n, D);
    check(cudaFuncSetAttribute(branch_forward_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    branch_forward_kernel<D><<<sequences * sh.heads, BranchThreads, bytes, stream>>>(mqkv, mtheta, bqkv, btheta,
                                                                                    gain, o, sh);
}
template <int D>
void branch_backward(const float *mqkv, const float *mtheta, const float *bqkv, const float *btheta,
                     const float *gain, const float *dout, float *dmqkv, float *dbqkv, float *dmtheta,
                     float *dbtheta, float *dgain, int sequences, Branch sh, cudaStream_t stream) {
    const size_t bytes = branch_backward_bytes(sh.n, sh.m, D);
    check(cudaFuncSetAttribute(branch_backward_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    branch_backward_kernel<D><<<sequences * sh.heads, BranchThreads, bytes, stream>>>(
        mqkv, mtheta, bqkv, btheta, gain, dout, dmqkv, dbqkv, dmtheta, dbtheta, dgain, sh);
}
// New rows that continue a cached prefix (model.cpp, PrefixAttention). The prefix keeps the
// rotated keys and values of its n rows per head, [sequences, heads, capacity, dh]; the m new
// rows come as projections [sequences, m, 3, heads, dh] with angles [m, dh / 2]. New row i has
// the causal index n + i and reads prefix rows 0 .. n - 1 and new rows 0 .. i. One block takes
// one (sequence, head): a warp per new row splits its keys over the lanes, then a thread per
// key collects that key's gradient from the new rows, so each prefix key has a single writer.
struct Prefix {
    centi::AttentionEpsilon eps;
    int n, m, heads, d, capacity;
    __device__ Shape rows() const {
        return {eps, m, heads, d, 0};
    }
    __device__ size_t cache(int s, int h) const {
        return (size_t(s) * heads + h) * capacity;
    }
    __device__ size_t own(int s, int h, int i, int dh) const {
        return ((size_t(s) * heads + h) * m + i) * dh;
    }
};
constexpr int PrefixWarps = 8;
// Row j of the stream a new row reads: a prefix row from the cache or a new row from shared memory.
template <int D> __device__ const float *prefix_row(const float *cache, const float *fresh, int n, int j) {
    return j < n ? cache + size_t(j) * D : fresh + size_t(j - n) * D;
}
// Prefix rows loaded ahead in the score pass and in the passes over keys and values. More
// registers cost the lane forward its third block per SM and the lane backward its second.
constexpr int ScoreAhead = 2, PairAhead = 1;
// Calls f(j, k, v) for the rows j = first, first + step, ... below limit in order: prefix rows
// from the cache kc, vc in global memory, then new rows from ks, vs in shared memory. Separate
// loops give every load its address space, and Ahead prefix rows are loaded before the first is
// used. Without Values, v is k.
template <int D, int Ahead, bool Values, class F>
__device__ __forceinline__ void for_keys(const float *kc, const float *vc, const float *ks, const float *vs, int n,
                                         int first, int step, int limit, F &&f) {
    int j = first;
    const int stop = n < limit ? n : limit;
    for (; j + (Ahead - 1) * step < stop; j += Ahead * step) {
        float k[Ahead][D], v[Ahead][D];
#pragma unroll
        for (int u = 0; u < Ahead; ++u) {
            load4<D>(k[u], kc + size_t(j + u * step) * D);
            if constexpr (Values)
                load4<D>(v[u], vc + size_t(j + u * step) * D);
        }
#pragma unroll
        for (int u = 0; u < Ahead; ++u) {
            if constexpr (Values)
                f(j + u * step, k[u], v[u]);
            else
                f(j + u * step, k[u], k[u]);
        }
    }
    for (; j < stop; j += step) {
        float k[D], v[D];
        load4<D>(k, kc + size_t(j) * D);
        if constexpr (Values) {
            load4<D>(v, vc + size_t(j) * D);
            f(j, k, v);
        } else
            f(j, k, k);
    }
    for (; j < limit; j += step) {
        float k[D], v[D];
        load4<D>(k, ks + size_t(j - n) * D);
        if constexpr (Values) {
            load4<D>(v, vs + size_t(j - n) * D);
            f(j, k, v);
        } else
            f(j, k, k);
    }
}
// for_keys for a whole block, with the prefix rows staged through shared memory: the block
// copies chunks of StageRows cache rows asynchronously, one chunk ahead, and each thread reads its
// rows from there in the same order. Every thread of the block calls it with the same n and limit,
// first < step and step dividing StageRows. stage holds stage_floats<D>() floats, 16-byte aligned;
// it is free again when the call returns.
constexpr int StageRows = 64;
template <int D> constexpr int stage_floats() {
    return 2 * 2 * StageRows * D; // two buffers of keys and values
}
template <int D, bool Values>
__device__ __forceinline__ void stage_chunk(float *buffer, const float *kc, const float *vc, int from, int to) {
    const int pieces = (to - from) * (D / 4);
    for (int p = threadIdx.x; p < pieces; p += blockDim.x) {
        __pipeline_memcpy_async(buffer + 4 * p, kc + size_t(from) * D + 4 * p, 16);
        if constexpr (Values)
            __pipeline_memcpy_async(buffer + StageRows * D + 4 * p, vc + size_t(from) * D + 4 * p, 16);
    }
    __pipeline_commit();
}
template <int D, bool Values, class F>
__device__ __forceinline__ void for_staged_keys(float *stage, const float *kc, const float *vc, const float *ks,
                                                const float *vs, int n, int first, int step, int limit, F &&f) {
    constexpr int Buffer = 2 * StageRows * D;
    const int stop = n < limit ? n : limit;
    if (stop > 0)
        stage_chunk<D, Values>(stage, kc, vc, 0, stop < StageRows ? stop : StageRows);
    for (int c = 0, from = 0; from < stop; ++c, from += StageRows) {
        const int next = from + StageRows, to = next < stop ? next : stop;
        if (next < stop) {
            stage_chunk<D, Values>(stage + ((c + 1) & 1) * Buffer, kc, vc, next,
                                   next + StageRows < stop ? next + StageRows : stop);
            __pipeline_wait_prior(1);
        } else
            __pipeline_wait_prior(0);
        __syncthreads();
        const float *bk = stage + (c & 1) * Buffer, *bv = bk + StageRows * D;
        for (int j = from + first; j < to; j += step) {
            float k[D], v[D];
            load4<D>(k, bk + (j - from) * D);
            if constexpr (Values) {
                load4<D>(v, bv + (j - from) * D);
                f(j, k, v);
            } else
                f(j, k, k);
        }
        __syncthreads();
    }
    int j = first;
    if (stop > first)
        j += (stop - first + step - 1) / step * step; // the first of this thread's rows at or after stop
    for (; j < limit; j += step) {
        float k[D], v[D];
        load4<D>(k, ks + size_t(j - n) * D);
        if constexpr (Values) {
            load4<D>(v, vs + size_t(j - n) * D);
            f(j, k, v);
        } else
            f(j, k, k);
    }
}
template <int D>
__global__ void __launch_bounds__(32 * PrefixWarps)
    prefix_forward_kernel(const float *keys, const float *values, const float *qkv, const float *theta,
                          const float *gain, float *o, float *ownK, float *ownV, float *stats, Prefix sh) {
    extern __shared__ float4 smem4[];
    float *qs = reinterpret_cast<float *>(smem4), *ks = qs + sh.m * D, *vs = ks + sh.m * D;
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads, lane = threadIdx.x & 31,
              warp = threadIdx.x >> 5;
    const Shape rows = sh.rows();
    for (int i = threadIdx.x; i < sh.m; i += blockDim.x) {
        float q[D], k[D], v[D];
        rotate_row<D>(qkv, theta, rows, s, i, h, q, k, v);
        store4<D>(qs + i * D, q);
        store4<D>(ks + i * D, k);
        store4<D>(vs + i * D, v);
        store4<D>(ownK + sh.own(s, h, i, D), k);
        store4<D>(ownV + sh.own(s, h, i, D), v);
    }
    __syncthreads();
    const float *kc = keys + sh.cache(s, h) * D, *vc = values + sh.cache(s, h) * D;
    for (int i = warp; i < sh.m; i += PrefixWarps) {
        float q[D];
        load4<D>(q, qs + i * D);
        const int visible = sh.n + i + 1;
        float sq = 0, hi = -INFINITY, lo = INFINITY;
        for_keys<D, ScoreAhead, false>(kc, vc, ks, vs, sh.n, lane, 32, visible,
                                       [&](int, const float(&k)[D], const float(&)[D]) {
                                           const float raw = dot_regs<D>(q, k);
                                           sq = fmaf(raw, raw, sq);
                                           hi = fmaxf(hi, raw);
                                           lo = fminf(lo, raw);
                                       });
        sq = warp_sum(sq);
        hi = warp_max(hi);
        lo = -warp_max(-lo);
        const float r = rsqrtf(sq / float(visible) + sh.eps.scores);
        const float a = r * gain[h] * logf(float(sh.n + i) + E);
        const float mx = a >= 0 ? a * hi : a * lo; // max_j raw_ij a, exactly: rounding is monotonic
        float l = 0, acc[D] = {};
        for_keys<D, PairAhead, true>(kc, vc, ks, vs, sh.n, lane, 32, visible,
                                     [&](int, const float(&k)[D], const float(&v)[D]) {
                                         const float e = __expf(dot_regs<D>(q, k) * a - mx);
                                         l += e;
#pragma unroll
                                         for (int x = 0; x < D; ++x)
                                             acc[x] = fmaf(e, v[x], acc[x]);
                                     });
        const float il = 1.f / warp_sum(l);
        float *out = o + (size_t(s) * sh.m + i) * sh.d + h * D;
        reduce_store<D>(acc, [&](int e, float x) { out[e] = x * il; });
        if (lane == 0) {
            float *st = stats + (size_t(blockIdx.x) * sh.m + i) * 4;
            st[0] = a;
            st[1] = mx;
            st[2] = il;
            st[3] = r;
        }
    }
}
// dKeys and dValues, when given, receive the prefix gradients added to what they hold;
// dOwnK and dOwnV, when given, are gradients of the new rows' rotated keys and values.
template <int D>
__global__ void __launch_bounds__(32 * PrefixWarps)
    prefix_backward_kernel(const float *keys, const float *values, const float *qkv, const float *theta,
                           const float *gain, const float *stats, const float *dout, const float *dOwnK,
                           const float *dOwnV, float *dKeys, float *dValues, float *dqkv, float *dtheta,
                           float *dgain, Prefix sh) {
    constexpr int B = D / 2;
    extern __shared__ float4 smem4[];
    const int m = sh.m;
    float *qs = reinterpret_cast<float *>(smem4), *ks = qs + m * D, *vs = ks + m * D, *gos = vs + m * D,
          *dqs = gos + m * D;
    float *A = dqs + m * D, *M = A + m, *IL = M + m, *PD = IL + m, *BB = PD + m;
    __shared__ float partial[PrefixWarps];
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads, lane = threadIdx.x & 31,
              warp = threadIdx.x >> 5;
    const Shape rows = sh.rows();
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        float q[D], k[D], v[D], go[D];
        rotate_row<D>(qkv, theta, rows, s, i, h, q, k, v);
        store4<D>(qs + i * D, q);
        store4<D>(ks + i * D, k);
        store4<D>(vs + i * D, v);
        load4<D>(go, dout + (size_t(s) * m + i) * sh.d + h * D);
        store4<D>(gos + i * D, go);
        const float *st = stats + (size_t(blockIdx.x) * m + i) * 4;
        A[i] = st[0];
        M[i] = st[1];
        IL[i] = st[2];
    }
    __syncthreads();
    const float *kc = keys + sh.cache(s, h) * D, *vc = values + sh.cache(s, h) * D;
    // Row pass: softmax statistics and dq~ of every new row.
    float dgainRows = 0;
    for (int i = warp; i < m; i += PrefixWarps) {
        float q[D], go[D], dq[D] = {};
        load4<D>(q, qs + i * D);
        load4<D>(go, gos + i * D);
        const int visible = sh.n + i + 1;
        const float a = A[i], mx = M[i], il = IL[i], r = stats[(size_t(blockIdx.x) * m + i) * 4 + 3];
        float edp = 0, edpraw = 0, eraw = 0;
        for_keys<D, PairAhead, true>(kc, vc, ks, vs, sh.n, lane, 32, visible,
                                     [&](int, const float(&k)[D], const float(&v)[D]) {
                                         const float raw = dot_regs<D>(q, k), dp = dot_regs<D>(go, v);
                                         const float e = __expf(raw * a - mx);
                                         edp = fmaf(e, dp, edp);
                                         edpraw = fmaf(e * dp, raw, edpraw);
                                         eraw = fmaf(e, raw, eraw);
                                     });
        const float pd = warp_sum(edp) * il, dsraw = (warp_sum(edpraw) - pd * warp_sum(eraw)) * il;
        const float logIndex = logf(float(sh.n + i) + E);
        const float bb = dsraw * gain[h] * logIndex * r * r * r / float(visible);
        dgainRows += dsraw * r * logIndex;
        for_keys<D, PairAhead, true>(kc, vc, ks, vs, sh.n, lane, 32, visible,
                                     [&](int, const float(&k)[D], const float(&v)[D]) {
                                         const float raw = dot_regs<D>(q, k), dp = dot_regs<D>(go, v);
                                         const float coef = __expf(raw * a - mx) * il * (dp - pd) * a - bb * raw;
#pragma unroll
                                         for (int x = 0; x < D; ++x)
                                             dq[x] = fmaf(coef, k[x], dq[x]);
                                     });
        reduce_store<D>(dq, [&](int e, float x) { dqs[i * D + e] = x; });
        if (lane == 0) {
            PD[i] = pd;
            BB[i] = bb;
        }
    }
    if (lane == 0)
        partial[warp] = dgainRows;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0;
        for (int w = 0; w < PrefixWarps; ++w)
            total += partial[w];
        dgain[blockIdx.x] = total;
    }
    // Column pass: key j collects its gradient from the new rows that read it, i >= j - n.
    for (int j = threadIdx.x; j < sh.n + m; j += blockDim.x) {
        float k[D], v[D], dk[D] = {}, dv[D] = {};
        load4<D>(k, prefix_row<D>(kc, ks, sh.n, j));
        load4<D>(v, prefix_row<D>(vc, vs, sh.n, j));
        for (int i = j > sh.n ? j - sh.n : 0; i < m; ++i) {
            const float *qi = qs + i * D, *goi = gos + i * D;
            const float raw = dot4<D>(k, qi), dp = dot4<D>(v, goi);
            const float ai = A[i], p = __expf(raw * ai - M[i]) * IL[i];
            axpy4<D>(dk, p * (dp - PD[i]) * ai - BB[i] * raw, qi);
            axpy4<D>(dv, p, goi);
        }
        if (j < sh.n) {
            if (dKeys) {
                float *gk = dKeys + (sh.cache(s, h) + j) * D, *gv = dValues + (sh.cache(s, h) + j) * D;
                axpy4<D>(dk, 1.f, gk);
                axpy4<D>(dv, 1.f, gv);
                store4<D>(gk, dk);
                store4<D>(gv, dv);
            }
            continue;
        }
        const int t = j - sh.n;
        if (dOwnK)
            axpy4<D>(dk, 1.f, dOwnK + sh.own(s, h, t, D));
        if (dOwnV)
            axpy4<D>(dv, 1.f, dOwnV + sh.own(s, h, t, D));
        float q[D], gq[D];
        const float inv = rotate_row<D>(qkv, theta, rows, s, t, h, q, k, v);
        load4<D>(gq, dqs + t * D);
        rotation_backward<D>(q, k, gq, dk, theta + t * B, inv, dtheta + (size_t(blockIdx.x) * m + t) * B);
        store4<D>(dqkv + rows.qkv(s, t, 0, h, D), gq);
        store4<D>(dqkv + rows.qkv(s, t, 1, h, D), dk);
        store4<D>(dqkv + rows.qkv(s, t, 2, h, D), dv);
    }
}
// The same attention for calls with many new rows: a lane per new row and a warp per share of
// the keys, so every lane of a warp reads the same key at once and the key loads are broadcasts.
// The shares of a row's sums are added in shared memory, in warp order.
constexpr int LaneRowsMin = 16; // fewer new rows take the warp-per-row kernels above
constexpr int ForwardShares = 8;
template <int D>
__global__ void __launch_bounds__(32 * ForwardShares)
    prefix_lane_forward_kernel(const float *keys, const float *values, const float *qkv, const float *theta,
                               const float *gain, float *o, float *ownK, float *ownV, float *stats, Prefix sh) {
    extern __shared__ float4 smem4[];
    const int rowBlocks = (sh.m + 31) / 32, pair = blockIdx.x / rowBlocks, first = blockIdx.x % rowBlocks * 32;
    const int s = pair / sh.heads, h = pair % sh.heads, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int last = first + 32 < sh.m ? first + 32 : sh.m; // new rows first .. last - 1
    float *ks = reinterpret_cast<float *>(smem4), *vs = ks + last * D, *part = vs + last * D;
    __shared__ float A[32], MX[32];
    const Shape rows = sh.rows();
    // New keys 0 .. last - 1 are the ones this block's rows can read.
    for (int t = threadIdx.x; t < last; t += blockDim.x) {
        float q[D], k[D], v[D];
        rotate_row<D>(qkv, theta, rows, s, t, h, q, k, v);
        store4<D>(ks + t * D, k);
        store4<D>(vs + t * D, v);
        if (t >= first) {
            store4<D>(ownK + sh.own(s, h, t, D), k);
            store4<D>(ownV + sh.own(s, h, t, D), v);
        }
    }
    const int i = first + lane;
    const bool valid = i < sh.m;
    float q[D] = {};
    if (valid) {
        float k[D], v[D];
        rotate_row<D>(qkv, theta, rows, s, i, h, q, k, v);
    }
    __syncthreads();
    const float *kc = keys + sh.cache(s, h) * D, *vc = values + sh.cache(s, h) * D;
    const int visible = valid ? sh.n + i + 1 : 0, limit = sh.n + last;
    float sq = 0, hi = -INFINITY, lo = INFINITY;
    for_staged_keys<D, false>(part, kc, vc, ks, vs, sh.n, warp, ForwardShares, limit,
                                   [&](int j, const float(&k)[D], const float(&)[D]) {
                                       if (j < visible) {
                                           const float raw = dot_regs<D>(q, k);
                                           sq = fmaf(raw, raw, sq);
                                           hi = fmaxf(hi, raw);
                                           lo = fminf(lo, raw);
                                       }
                                   });
    float *mine = part + (warp * 32 + lane) * (D + 1);
    mine[0] = sq;
    mine[1] = hi;
    mine[2] = lo;
    __syncthreads();
    if (warp == 0) {
        float total = 0, top = -INFINITY, bottom = INFINITY;
        for (int w = 0; w < ForwardShares; ++w) {
            const float *p = part + (w * 32 + lane) * (D + 1);
            total += p[0];
            top = fmaxf(top, p[1]);
            bottom = fminf(bottom, p[2]);
        }
        const float r = rsqrtf(total / float(visible > 0 ? visible : 1) + sh.eps.scores);
        const float a = r * gain[h] * logf(float(sh.n + i) + E);
        A[lane] = a;
        MX[lane] = a >= 0 ? a * top : a * bottom; // max_j raw_ij a, exactly: rounding is monotonic
        if (valid) {
            float *st = stats + (size_t(pair) * sh.m + i) * 4;
            st[0] = a;
            st[1] = MX[lane];
            st[3] = r;
        }
    }
    __syncthreads();
    const float a = A[lane], mx = MX[lane];
    float l = 0, acc[D] = {};
    for_staged_keys<D, true>(part, kc, vc, ks, vs, sh.n, warp, ForwardShares, limit,
                                 [&](int j, const float(&k)[D], const float(&v)[D]) {
                                     if (j < visible) {
                                         const float e = __expf(dot_regs<D>(q, k) * a - mx);
                                         l += e;
#pragma unroll
                                         for (int x = 0; x < D; ++x)
                                             acc[x] = fmaf(e, v[x], acc[x]);
                                     }
                                 });
#pragma unroll
    for (int x = 0; x < D; ++x)
        mine[x] = acc[x];
    mine[D] = l;
    __syncthreads();
    if (warp == 0 && valid) {
        float sum[D + 1] = {};
        for (int w = 0; w < ForwardShares; ++w) {
            const float *p = part + (w * 32 + lane) * (D + 1);
#pragma unroll
            for (int x = 0; x <= D; ++x)
                sum[x] += p[x];
        }
        const float il = 1.f / sum[D];
        float *out = o + (size_t(s) * sh.m + i) * sh.d + h * D;
#pragma unroll
        for (int x = 0; x < D; ++x)
            out[x] = sum[x] * il;
        stats[(size_t(pair) * sh.m + i) * 4 + 2] = il;
    }
}
// New keys and values of the last row block (at most m rows) and one share of sums per lane.
// The buffer of row partial sums is also the staging buffer of for_staged_keys.
size_t prefix_lane_forward_bytes(int m, int dh) {
    return sizeof(float) * (2 * m * dh + std::max(ForwardShares * 32 * (dh + 1), 4 * StageRows * dh));
}
// The backward pass with the row pass of prefix_lane_forward_kernel: 32 new rows per group of
// BackwardShares warps, two groups at a time. The column pass is that of prefix_backward_kernel,
// whose threads read the new rows as broadcasts already.
constexpr int BackwardShares = 4, BackwardWarps = 8;
// Offset in floats of the partial sums after the new rows and their statistics, 16-byte aligned.
__host__ __device__ constexpr int lane_backward_part(int m, int dh) {
    return (5 * m * dh + 5 * m + 3) / 4 * 4;
}
template <int D>
__global__ void __launch_bounds__(32 * BackwardWarps)
    prefix_lane_backward_kernel(const float *keys, const float *values, const float *qkv, const float *theta,
                                const float *gain, const float *stats, const float *dout, const float *dOwnK,
                                const float *dOwnV, float *dKeys, float *dValues, float *dqkv, float *dtheta,
                                float *dgain, Prefix sh) {
    constexpr int B = D / 2, Groups = BackwardWarps / BackwardShares;
    extern __shared__ float4 smem4[];
    const int m = sh.m;
    float *qs = reinterpret_cast<float *>(smem4), *ks = qs + m * D, *vs = ks + m * D, *gos = vs + m * D,
          *dqs = gos + m * D;
    float *A = dqs + m * D, *M = A + m, *IL = M + m, *PD = IL + m, *BB = PD + m;
    float *part = qs + lane_backward_part(m, D); // also the staging buffer of for_staged_keys
    __shared__ float partial[BackwardWarps];
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads, lane = threadIdx.x & 31,
              warp = threadIdx.x >> 5, group = warp / BackwardShares, share = warp % BackwardShares;
    const Shape rows = sh.rows();
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        float q[D], k[D], v[D], go[D];
        rotate_row<D>(qkv, theta, rows, s, i, h, q, k, v);
        store4<D>(qs + i * D, q);
        store4<D>(ks + i * D, k);
        store4<D>(vs + i * D, v);
        load4<D>(go, dout + (size_t(s) * m + i) * sh.d + h * D);
        store4<D>(gos + i * D, go);
        const float *st = stats + (size_t(blockIdx.x) * m + i) * 4;
        A[i] = st[0];
        M[i] = st[1];
        IL[i] = st[2];
    }
    __syncthreads();
    const float *kc = keys + sh.cache(s, h) * D, *vc = values + sh.cache(s, h) * D;
    float dgainRows = 0;
    float *mine = part + (warp * 32 + lane) * (D + 3);
    for (int base = 0; base < m; base += 32 * Groups) {
        const int i = base + group * 32 + lane;
        const bool valid = i < m;
        const int visible = valid ? sh.n + i + 1 : 0;
        const int limit = sh.n + (base + 32 * Groups < m ? base + 32 * Groups : m);
        float q[D] = {}, go[D] = {};
        float a = 0, mx = 0, il = 0, r = 0;
        if (valid) {
            load4<D>(q, qs + i * D);
            load4<D>(go, gos + i * D);
            a = A[i];
            mx = M[i];
            il = IL[i];
            r = stats[(size_t(blockIdx.x) * m + i) * 4 + 3];
        }
        float edp = 0, edpraw = 0, eraw = 0;
        for_staged_keys<D, true>(part, kc, vc, ks, vs, sh.n, share, BackwardShares, limit,
                                     [&](int j, const float(&k)[D], const float(&v)[D]) {
                                         if (j < visible) {
                                             const float raw = dot_regs<D>(q, k), dp = dot_regs<D>(go, v);
                                             const float e = __expf(raw * a - mx);
                                             edp = fmaf(e, dp, edp);
                                             edpraw = fmaf(e * dp, raw, edpraw);
                                             eraw = fmaf(e, raw, eraw);
                                         }
                                     });
        mine[0] = edp;
        mine[1] = edpraw;
        mine[2] = eraw;
        __syncthreads();
        if (share == 0 && valid) {
            float sums[3] = {};
            for (int w = 0; w < BackwardShares; ++w) {
                const float *p = part + ((group * BackwardShares + w) * 32 + lane) * (D + 3);
                sums[0] += p[0];
                sums[1] += p[1];
                sums[2] += p[2];
            }
            const float pd = sums[0] * il, dsraw = (sums[1] - pd * sums[2]) * il;
            const float logIndex = logf(float(sh.n + i) + E);
            PD[i] = pd;
            BB[i] = dsraw * gain[h] * logIndex * r * r * r / float(visible);
            dgainRows += dsraw * r * logIndex;
        }
        __syncthreads();
        const float pd = valid ? PD[i] : 0, bb = valid ? BB[i] : 0;
        float dq[D] = {};
        for_staged_keys<D, true>(part, kc, vc, ks, vs, sh.n, share, BackwardShares, limit,
                                     [&](int j, const float(&k)[D], const float(&v)[D]) {
                                         if (j < visible) {
                                             const float raw = dot_regs<D>(q, k), dp = dot_regs<D>(go, v);
                                             const float coef =
                                                 __expf(raw * a - mx) * il * (dp - pd) * a - bb * raw;
#pragma unroll
                                             for (int x = 0; x < D; ++x)
                                                 dq[x] = fmaf(coef, k[x], dq[x]);
                                         }
                                     });
#pragma unroll
        for (int x = 0; x < D; ++x)
            mine[x] = dq[x];
        __syncthreads();
        if (share == 0 && valid) {
            float sum[D] = {};
            for (int w = 0; w < BackwardShares; ++w) {
                const float *p = part + ((group * BackwardShares + w) * 32 + lane) * (D + 3);
#pragma unroll
                for (int x = 0; x < D; ++x)
                    sum[x] += p[x];
            }
            store4<D>(dqs + i * D, sum);
        }
        __syncthreads();
    }
    const float t = warp_sum(dgainRows);
    if (lane == 0)
        partial[warp] = t;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0;
        for (int w = 0; w < BackwardWarps; ++w)
            total += partial[w];
        dgain[blockIdx.x] = total;
    }
    // Column pass: key j collects its gradient from the new rows that read it, i >= j - n.
    for (int j = threadIdx.x; j < sh.n + m; j += blockDim.x) {
        float k[D], v[D], dk[D] = {}, dv[D] = {};
        load4<D>(k, prefix_row<D>(kc, ks, sh.n, j));
        load4<D>(v, prefix_row<D>(vc, vs, sh.n, j));
        for (int i = j > sh.n ? j - sh.n : 0; i < m; ++i) {
            const float *qi = qs + i * D, *goi = gos + i * D;
            const float raw = dot4<D>(k, qi), dp = dot4<D>(v, goi);
            const float ai = A[i], p = __expf(raw * ai - M[i]) * IL[i];
            axpy4<D>(dk, p * (dp - PD[i]) * ai - BB[i] * raw, qi);
            axpy4<D>(dv, p, goi);
        }
        if (j < sh.n) {
            if (dKeys) {
                float *gk = dKeys + (sh.cache(s, h) + j) * D, *gv = dValues + (sh.cache(s, h) + j) * D;
                axpy4<D>(dk, 1.f, gk);
                axpy4<D>(dv, 1.f, gv);
                store4<D>(gk, dk);
                store4<D>(gv, dv);
            }
            continue;
        }
        const int tt = j - sh.n;
        if (dOwnK)
            axpy4<D>(dk, 1.f, dOwnK + sh.own(s, h, tt, D));
        if (dOwnV)
            axpy4<D>(dv, 1.f, dOwnV + sh.own(s, h, tt, D));
        float q[D], gq[D];
        const float inv = rotate_row<D>(qkv, theta, rows, s, tt, h, q, k, v);
        load4<D>(gq, dqs + tt * D);
        rotation_backward<D>(q, k, gq, dk, theta + tt * B, inv, dtheta + (size_t(blockIdx.x) * m + tt) * B);
        store4<D>(dqkv + rows.qkv(s, tt, 0, h, D), gq);
        store4<D>(dqkv + rows.qkv(s, tt, 1, h, D), dk);
        store4<D>(dqkv + rows.qkv(s, tt, 2, h, D), dv);
    }
}
size_t prefix_lane_backward_bytes(int m, int dh) {
    return sizeof(float) * (lane_backward_part(m, dh) + std::max(BackwardWarps * 32 * (dh + 3), 4 * StageRows * dh));
}
size_t prefix_forward_bytes(int m, int dh) {
    return sizeof(float) * 3 * m * dh;
}
size_t prefix_backward_bytes(int m, int dh) {
    return sizeof(float) * (5 * m * dh + 5 * m);
}
// The attention of a call with one new row, as a global row of the stream makes: the whole block
// shares the row, a thread per key. A warp per row left so long between a block's two passes over
// its keys that the other blocks in flight pushed them out of L2, and each pass read them from
// DRAM. The backward pass folds the row's dq~ into its pass over the keys' gradients.
constexpr int RowThreads = 32 * PrefixWarps;
// The block's sums of x, returned to every thread; scratch holds PrefixWarps * N floats.
template <int N> __device__ void block_sum(float (&x)[N], float *scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int e = 0; e < N; ++e)
        x[e] = warp_sum(x[e]);
    __syncthreads();
    if (lane == 0)
#pragma unroll
        for (int e = 0; e < N; ++e)
            scratch[warp * N + e] = x[e];
    __syncthreads();
#pragma unroll
    for (int e = 0; e < N; ++e) {
        float total = 0;
        for (int w = 0; w < PrefixWarps; ++w)
            total += scratch[w * N + e];
        x[e] = total;
    }
}
__device__ float block_max(float x, float *scratch) {
    x = warp_max(x);
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        scratch[threadIdx.x >> 5] = x;
    __syncthreads();
    float top = -INFINITY;
    for (int w = 0; w < PrefixWarps; ++w)
        top = fmaxf(top, scratch[w]);
    return top;
}
template <int D>
__global__ void __launch_bounds__(RowThreads, 3)
    prefix_row_forward_kernel(const float *keys, const float *values, const float *qkv, const float *theta,
                              const float *gain, float *o, float *ownK, float *ownV, float *stats, Prefix sh) {
    __shared__ float4 own4[3 * D / 4];
    __shared__ float scratch[PrefixWarps * (D + 1)];
    float *qs = reinterpret_cast<float *>(own4), *ks = qs + D, *vs = ks + D;
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads;
    if (threadIdx.x == 0) {
        float q[D], k[D], v[D];
        rotate_row<D>(qkv, theta, sh.rows(), s, 0, h, q, k, v);
        store4<D>(qs, q);
        store4<D>(ks, k);
        store4<D>(vs, v);
        store4<D>(ownK + sh.own(s, h, 0, D), k);
        store4<D>(ownV + sh.own(s, h, 0, D), v);
    }
    __syncthreads();
    float q[D];
    load4<D>(q, qs);
    const float *kc = keys + sh.cache(s, h) * D, *vc = values + sh.cache(s, h) * D;
    const int visible = sh.n + 1;
    float sq[1] = {}, hi = -INFINITY, lo = INFINITY;
    for_keys<D, ScoreAhead, false>(kc, vc, ks, vs, sh.n, threadIdx.x, RowThreads, visible,
                                   [&](int, const float(&k)[D], const float(&)[D]) {
                                       const float raw = dot_regs<D>(q, k);
                                       sq[0] = fmaf(raw, raw, sq[0]);
                                       hi = fmaxf(hi, raw);
                                       lo = fminf(lo, raw);
                                   });
    block_sum<1>(sq, scratch);
    hi = block_max(hi, scratch);
    lo = -block_max(-lo, scratch);
    const float r = rsqrtf(sq[0] / float(visible) + sh.eps.scores);
    const float a = r * gain[h] * logf(float(sh.n) + E);
    const float mx = a >= 0 ? a * hi : a * lo; // max_j raw_j a, exactly: rounding is monotonic
    float acc[D + 1] = {};                     // the value sum, then the softmax denominator
    for_keys<D, PairAhead, true>(kc, vc, ks, vs, sh.n, threadIdx.x, RowThreads, visible,
                                 [&](int, const float(&k)[D], const float(&v)[D]) {
                                     const float e = __expf(dot_regs<D>(q, k) * a - mx);
                                     acc[D] += e;
#pragma unroll
                                     for (int x = 0; x < D; ++x)
                                         acc[x] = fmaf(e, v[x], acc[x]);
                                 });
    block_sum<D + 1>(acc, scratch);
    if (threadIdx.x == 0) {
        const float il = 1.f / acc[D];
        float *out = o + size_t(s) * sh.d + h * D;
#pragma unroll
        for (int x = 0; x < D; ++x)
            out[x] = acc[x] * il;
        float *st = stats + size_t(blockIdx.x) * 4;
        st[0] = a;
        st[1] = mx;
        st[2] = il;
        st[3] = r;
    }
}
template <int D>
__global__ void __launch_bounds__(RowThreads, 3)
    prefix_row_backward_kernel(const float *keys, const float *values, const float *qkv, const float *theta,
                               const float *gain, const float *stats, const float *dout, const float *dOwnK,
                               const float *dOwnV, float *dKeys, float *dValues, float *dqkv, float *dtheta,
                               float *dgain, Prefix sh) {
    constexpr int B = D / 2;
    __shared__ float4 own4[6 * D / 4]; // q~, k~, v and the output gradient of the row; dk~ and dv of its key
    __shared__ float scratch[PrefixWarps * (D + 1)];
    float *qs = reinterpret_cast<float *>(own4), *ks = qs + D, *vs = ks + D, *gos = vs + D, *dks = gos + D,
          *dvs = dks + D;
    const int s = blockIdx.x / sh.heads, h = blockIdx.x % sh.heads;
    const Shape rows = sh.rows();
    if (threadIdx.x == 0) {
        float q[D], k[D], v[D], go[D];
        rotate_row<D>(qkv, theta, rows, s, 0, h, q, k, v);
        store4<D>(qs, q);
        store4<D>(ks, k);
        store4<D>(vs, v);
        load4<D>(go, dout + size_t(s) * sh.d + h * D);
        store4<D>(gos, go);
    }
    __syncthreads();
    float q[D], go[D];
    load4<D>(q, qs);
    load4<D>(go, gos);
    const float *st = stats + size_t(blockIdx.x) * 4;
    const float a = st[0], mx = st[1], il = st[2], r = st[3];
    const float *kc = keys + sh.cache(s, h) * D, *vc = values + sh.cache(s, h) * D;
    const int visible = sh.n + 1;
    float sums[3] = {}; // sum_j e_j dp_j, sum_j e_j dp_j raw_j, sum_j e_j raw_j
    for_keys<D, PairAhead, true>(kc, vc, ks, vs, sh.n, threadIdx.x, RowThreads, visible,
                                 [&](int, const float(&k)[D], const float(&v)[D]) {
                                     const float raw = dot_regs<D>(q, k), dp = dot_regs<D>(go, v);
                                     const float e = __expf(raw * a - mx);
                                     sums[0] = fmaf(e, dp, sums[0]);
                                     sums[1] = fmaf(e * dp, raw, sums[1]);
                                     sums[2] = fmaf(e, raw, sums[2]);
                                 });
    block_sum<3>(sums, scratch);
    const float pd = sums[0] * il, dsraw = (sums[1] - pd * sums[2]) * il;
    const float logIndex = logf(float(sh.n) + E);
    const float bb = dsraw * gain[h] * logIndex * r * r * r / float(visible);
    if (threadIdx.x == 0)
        dgain[blockIdx.x] = dsraw * r * logIndex;
    float dq[D] = {};
    for_keys<D, PairAhead, true>(
        kc, vc, ks, vs, sh.n, threadIdx.x, RowThreads, visible, [&](int j, const float(&k)[D], const float(&v)[D]) {
            const float raw = dot_regs<D>(q, k), dp = dot_regs<D>(go, v);
            const float p = __expf(raw * a - mx) * il, coef = p * (dp - pd) * a - bb * raw;
            float dk[D], dv[D];
#pragma unroll
            for (int x = 0; x < D; ++x) {
                dq[x] = fmaf(coef, k[x], dq[x]);
                dk[x] = coef * q[x];
                dv[x] = p * go[x];
            }
            if (j == sh.n) {
                store4<D>(dks, dk);
                store4<D>(dvs, dv);
            } else if (dKeys) {
                float *gk = dKeys + (sh.cache(s, h) + j) * D, *gv = dValues + (sh.cache(s, h) + j) * D;
                axpy4<D>(dk, 1.f, gk);
                axpy4<D>(dv, 1.f, gv);
                store4<D>(gk, dk);
                store4<D>(gv, dv);
            }
        });
    block_sum<D>(dq, scratch);
    if (threadIdx.x == 0) {
        float tq[D], tk[D], tv[D], dk[D], dv[D];
        load4<D>(dk, dks);
        load4<D>(dv, dvs);
        if (dOwnK)
            axpy4<D>(dk, 1.f, dOwnK + sh.own(s, h, 0, D));
        if (dOwnV)
            axpy4<D>(dv, 1.f, dOwnV + sh.own(s, h, 0, D));
        const float inv = rotate_row<D>(qkv, theta, rows, s, 0, h, tq, tk, tv);
        rotation_backward<D>(tq, tk, dq, dk, theta, inv, dtheta + size_t(blockIdx.x) * B);
        store4<D>(dqkv + rows.qkv(s, 0, 0, h, D), dq);
        store4<D>(dqkv + rows.qkv(s, 0, 1, h, D), dk);
        store4<D>(dqkv + rows.qkv(s, 0, 2, h, D), dv);
    }
}
template <typename F> void dispatch_prefix(int dh, F f) {
    switch (dh) {
    case 8: return f(std::integral_constant<int, 8>{});
    case 16: return f(std::integral_constant<int, 16>{});
    case 32: return f(std::integral_constant<int, 32>{});
    case 64: return f(std::integral_constant<int, 64>{});
    }
    throw std::runtime_error("Prefix attention needs a head width of 8, 16, 32 or 64");
}
} // namespace

static int shared_limit() {
    static const int limit = [] {
        int device = 0, bytes = 0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        return bytes;
    }();
    return limit;
}
// The most threads a block of `kernel` can launch with, given its registers.
template <typename K> int kernel_threads(K kernel) {
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, reinterpret_cast<const void *>(kernel)));
    return attributes.maxThreadsPerBlock;
}
// Whether the backward pass of row kernels runs as a row and a column kernel, which then
// need a scratch buffer of 5 floats per (sequence, head, row): when the single kernel
// exceeds shared memory or cannot launch a thread per row.
bool centi_attention_split(int n, int dh) {
    if (!row_kernels(dh))
        return false;
    const int most = dh == 8 ? kernel_threads(row_backward_kernel<8>) : kernel_threads(row_backward_kernel<16>);
    return row_backward_bytes(n, dh) + 192 > size_t(shared_limit()) || 32 * ((n + 31) / 32) > most;
}
bool centi_attention_supported(int n, int dh) {
    if (row_kernels(dh))
        return 32 * ((n + 31) / 32) <=
                   (dh == 8 ? kernel_threads(row_forward_kernel<8>) : kernel_threads(row_forward_kernel<16>)) &&
               row_split_bytes(n, dh) + 192 <= size_t(shared_limit()) &&
               row_forward_bytes(n, dh) <= size_t(shared_limit());
    const bool width = dh == 32 || dh == 64;
    return width && n <= 288 && backward_bytes(n, dh) + 64 <= size_t(shared_limit());
}
void centi_attention_forward(const float *qkv, const float *theta, const float *gain, float *o,
                             int sequences, int n, int heads, int dh, int first, cudaStream_t stream, bool isolated) {
    const Shape sh{centi::attention_epsilon(isolated), n, heads, heads * dh, first};
    auto run = [&](auto k) { k.forward(qkv, theta, gain, o, sequences, sh, stream); };
    if (row_kernels(dh))
        dispatch_rows(dh, run);
    else
        dispatch(n, dh, run);
    check(cudaGetLastError());
}
void centi_attention_backward(const float *qkv, const float *theta, const float *gain,
                              const float *dout, float *dqkv, float *dtheta, float *dgain, float *scratch,
                              int sequences, int n, int heads, int dh, int first, cudaStream_t stream, bool isolated) {
    const Shape sh{centi::attention_epsilon(isolated), n, heads, heads * dh, first};
    auto run = [&](auto k) {
        k.backward(qkv, theta, gain, dout, dqkv, dtheta, dgain, scratch, sequences, sh, stream);
    };
    if (row_kernels(dh))
        dispatch_rows(dh, run);
    else
        dispatch(n, dh, run);
    check(cudaGetLastError());
}
bool centi_branch_supported(int n, int m, int dh) {
    return row_kernels(dh) && branch_backward_bytes(n, m, dh) + 128 <= size_t(shared_limit());
}
void centi_branch_forward(const float *mqkv, const float *mtheta, const float *bqkv, const float *btheta,
                          const float *gain, float *o, int sequences, int n, int m, int heads, int dh, int base,
                          cudaStream_t stream, bool isolated) {
    const Branch sh{centi::attention_epsilon(isolated), n, m, heads, heads * dh, base};
    if (dh == 8)
        branch_forward<8>(mqkv, mtheta, bqkv, btheta, gain, o, sequences, sh, stream);
    else
        branch_forward<16>(mqkv, mtheta, bqkv, btheta, gain, o, sequences, sh, stream);
    check(cudaGetLastError());
}
void centi_branch_backward(const float *mqkv, const float *mtheta, const float *bqkv, const float *btheta,
                           const float *gain, const float *dout, float *dmqkv, float *dbqkv, float *dmtheta,
                           float *dbtheta, float *dgain, int sequences, int n, int m, int heads, int dh, int base,
                           cudaStream_t stream, bool isolated) {
    const Branch sh{centi::attention_epsilon(isolated), n, m, heads, heads * dh, base};
    if (dh == 8)
        branch_backward<8>(mqkv, mtheta, bqkv, btheta, gain, dout, dmqkv, dbqkv, dmtheta, dbtheta, dgain,
                           sequences, sh, stream);
    else
        branch_backward<16>(mqkv, mtheta, bqkv, btheta, gain, dout, dmqkv, dbqkv, dmtheta, dbtheta, dgain,
                            sequences, sh, stream);
    check(cudaGetLastError());
}
// The lane-per-row kernels take calls of at least LaneRowsMin new rows at head widths 8 and 16.
static bool prefix_lanes(int m, int dh) {
    return m >= LaneRowsMin && (dh == 8 || dh == 16) &&
           prefix_lane_backward_bytes(m, dh) + 64 <= size_t(shared_limit()) &&
           prefix_lane_forward_bytes(m, dh) <= size_t(shared_limit());
}
bool centi_prefix_supported(int m, int dh) {
    return (dh == 8 || dh == 16 || dh == 32 || dh == 64) &&
           (prefix_lanes(m, dh) || prefix_backward_bytes(m, dh) + 64 <= size_t(shared_limit()));
}
void centi_prefix_forward(const float *keys, const float *values, int capacity, int n, const float *qkv,
                          const float *theta, const float *gain, float *o, float *ownK, float *ownV, float *stats,
                          int sequences, int m, int heads, int dh, cudaStream_t stream) {
    const Prefix sh{centi::attention_epsilon(false), n, m, heads, heads * dh, capacity};
    const bool lanes = prefix_lanes(m, dh);
    dispatch_prefix(dh, [&](auto width) {
        constexpr int D = decltype(width)::value;
        if constexpr (D <= 16) {
            if (m == 1) {
                prefix_row_forward_kernel<D><<<sequences * heads, RowThreads, 0, stream>>>(
                    keys, values, qkv, theta, gain, o, ownK, ownV, stats, sh);
                return;
            }
            if (lanes) {
                const size_t bytes = prefix_lane_forward_bytes(m, D);
                check(cudaFuncSetAttribute(prefix_lane_forward_kernel<D>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
                prefix_lane_forward_kernel<D><<<sequences * heads * ((m + 31) / 32), 32 * ForwardShares, bytes,
                                                stream>>>(keys, values, qkv, theta, gain, o, ownK, ownV, stats, sh);
                return;
            }
        }
        const size_t bytes = prefix_forward_bytes(m, D);
        check(cudaFuncSetAttribute(prefix_forward_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   int(bytes)));
        prefix_forward_kernel<D><<<sequences * heads, 32 * PrefixWarps, bytes, stream>>>(
            keys, values, qkv, theta, gain, o, ownK, ownV, stats, sh);
    });
    check(cudaGetLastError());
}
void centi_prefix_backward(const float *keys, const float *values, int capacity, int n, const float *qkv,
                           const float *theta, const float *gain, const float *stats, const float *dout,
                           const float *dOwnK, const float *dOwnV, float *dKeys, float *dValues, float *dqkv,
                           float *dtheta, float *dgain, int sequences, int m, int heads, int dh,
                           cudaStream_t stream) {
    const Prefix sh{centi::attention_epsilon(false), n, m, heads, heads * dh, capacity};
    const bool lanes = prefix_lanes(m, dh);
    dispatch_prefix(dh, [&](auto width) {
        constexpr int D = decltype(width)::value;
        if constexpr (D <= 16) {
            if (m == 1) {
                prefix_row_backward_kernel<D><<<sequences * heads, RowThreads, 0, stream>>>(
                    keys, values, qkv, theta, gain, stats, dout, dOwnK, dOwnV, dKeys, dValues, dqkv, dtheta, dgain,
                    sh);
                return;
            }
            if (lanes) {
                const size_t bytes = prefix_lane_backward_bytes(m, D);
                check(cudaFuncSetAttribute(prefix_lane_backward_kernel<D>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
                prefix_lane_backward_kernel<D><<<sequences * heads, 32 * BackwardWarps, bytes, stream>>>(
                    keys, values, qkv, theta, gain, stats, dout, dOwnK, dOwnV, dKeys, dValues, dqkv, dtheta, dgain,
                    sh);
                return;
            }
        }
        const size_t bytes = prefix_backward_bytes(m, D);
        check(cudaFuncSetAttribute(prefix_backward_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   int(bytes)));
        prefix_backward_kernel<D><<<sequences * heads, 32 * PrefixWarps, bytes, stream>>>(
            keys, values, qkv, theta, gain, stats, dout, dOwnK, dOwnV, dKeys, dValues, dqkv, dtheta, dgain, sh);
    });
    check(cudaGetLastError());
}
