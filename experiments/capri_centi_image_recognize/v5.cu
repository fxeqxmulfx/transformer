// centi-v5 (v5.hpp): the two-pass model of model_v5.md in plain CUDA. Rows are row-major
// [rows, width] float arrays. A kind of rows (the main stream, the forks, the tiles of pass 1) keeps
// every activation its backward pass needs, visit by visit; the backward pass is written out below.
#include "activation.cuh"
#include "records.hpp"
#include "v5.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <fstream>
#include <random>
#include <string_view>
#include <unordered_map>

// two_pass_attention.cu and two_pass_rows.cu
int two_pass_attention_row_blocks(int P);
extern bool two_pass_attention_tensor; // TF32 on: attention and the fused row kernels on tensor cores
void two_pass_attention_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                                const float *gain, const float *lam, const float *cnt, const int *visible, int vis0,
                                float *out, float *lse, float *f, float *s2, int BH, int H, int T, int P, int Lp,
                                int dh, bool rows, cudaStream_t stream);
void two_pass_attention_backward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                                 const float *lam, const float *cnt, const int *visible, int vis0, const float *out,
                                 const float *dout, const float *lse, const float *f, const float *s2, float *dq,
                                 float *dk, float *dv, float *ds, float *D, float *dgainPart, float *dkpPart,
                                 float *dvpPart, int chunks, int BH, int H, int T, int P, int Lp, int dh,
                                 bool rows, cudaStream_t stream);
void two_pass_rms_forward(const float *x, float *y, float *inv, long rows, int d, cudaStream_t stream);
void two_pass_rms_backward(const float *x, const float *inv, const float *dy, float *dx, long rows, int d,
                           cudaStream_t stream);
// v5_ffn.cu
bool v5_ffn_fits(int d, int inner);
void v5_ffn_forward(const float *Y, const float *Wup, const float *Wdown, float *U, float *Xout, long R, float gamma,
                    bool bounded, cudaStream_t stream);
void v5_ffn_backward(const float *U, const float *Wup, const float *Wdown, float *dX, float *Su, float *T, float *dU,
                     long R, float gamma, bool bounded, cudaStream_t stream);
// v5_qkv.cu
bool v5_qkv_fits(int d, int heads);
void v5_qkv_forward(const float *X, const float *W, const float *cosine, const float *sine, float *q, float *k, float *v,
                    long rows, int R, bool separate, cudaStream_t stream);
void v5_qkv_backward(const float *X, const float *W, const float *theta, const float *cosine, const float *sine,
                     const float *dq, const float *dk, const float *dv, float *dX, float *dp, float *ddelta, long rows,
                     int R, bool separate, cudaStream_t stream);
// v5_out.cu
bool v5_out_fits(int d);
void v5_out_forward(const float *att, const float *X, const float *W, float *Y, long R, float gamma, cudaStream_t stream);
void v5_out_backward(const float *att, const float *W, const float *dY, float *T, float *dAtt, long R, float gamma,
                     cudaStream_t stream);

// v5_wgrad.cu
bool v5_wgrad_fits(int M, int N);
long v5_wgrad_work();
void v5_wgrad(const float *A, const float *B, float *C, int M, int N, long K, float *work, cudaStream_t stream);
// v5_logits.cu
bool v5_logits_fits(int d);
void v5_logits(const float *X, const float *table, const int *target, float *dZ, long R, float wText, float wImage,
               double *sums, cudaStream_t stream);

namespace centi_v5 {
using centi::require;

namespace {
void ok(cudaError_t e, const char *what) { require(e == cudaSuccess, std::string(what) + ": " + cudaGetErrorString(e)); }
void ok(cublasStatus_t e, const char *what) {
    require(e == CUBLAS_STATUS_SUCCESS, std::string(what) + ": cuBLAS status " + std::to_string(int(e)));
}
#define CK(x) ok((x), #x)
#define LAUNCHED() ok(cudaGetLastError(), "kernel launch")

// A device array.
template <class T> struct Buf {
    T *p = nullptr;
    size_t n = 0;
    Buf() = default;
    Buf(const Buf &) = delete;
    Buf &operator=(const Buf &) = delete;
    ~Buf() { release(); }
    void release() {
        if (p)
            cudaFree(p);
        p = nullptr, n = 0;
    }
    void alloc(size_t count) {
        release();
        n = count;
        if (n)
            CK(cudaMalloc(&p, n * sizeof(T)));
    }
    void zero(cudaStream_t s) {
        if (n)
            CK(cudaMemsetAsync(p, 0, n * sizeof(T), s));
    }
    void upload(const T *host, size_t count, cudaStream_t s) {
        require(count <= n, "upload beyond its buffer");
        if (count)
            CK(cudaMemcpyAsync(p, host, count * sizeof(T), cudaMemcpyHostToDevice, s));
    }
    void upload(const std::vector<T> &host, cudaStream_t s) {
        if (n < host.size())
            alloc(host.size());
        upload(host.data(), host.size(), s);
    }
};

constexpr int Threads = 256;
constexpr float Eps = 1e-5f;
constexpr int Pixel0 = pixel(0); // the token of byte v is Pixel0 + v, in kernels too
unsigned blocks(long threads) { return unsigned((threads + Threads - 1) / Threads); }

__device__ float warp_sum(float x) {
    for (int o = 16; o > 0; o /= 2)
        x += __shfl_xor_sync(0xffffffff, x, o);
    return x;
}
__device__ float warp_max(float x) {
    for (int o = 16; o > 0; o /= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o));
    return x;
}

// Y = X + γ O r with r = (mean O² + ε)^(-1/2), a warp per row; inv = r.
__global__ void residual_rms_forward(const float *__restrict__ X, const float *__restrict__ O, float *__restrict__ Y,
                                     float *__restrict__ inv, long rows, int d, float gamma) {
    const long row = (blockIdx.x * long(blockDim.x) + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    const float *o = O + row * d;
    float s = 0;
    for (int i = lane; i < d; i += 32)
        s = fmaf(o[i], o[i], s);
    const float r = rsqrtf(warp_sum(s) / d + Eps);
    for (int i = lane; i < d; i += 32)
        Y[row * d + i] = X[row * d + i] + gamma * (o[i] * r);
    if (lane == 0)
        inv[row] = r;
}
// dO = γ (r dY − O r³ (dY·O)/d).
__global__ void residual_rms_backward(const float *__restrict__ O, const float *__restrict__ inv,
                                      const float *__restrict__ dY, float *__restrict__ dO, long rows, int d,
                                      float gamma) {
    const long row = (blockIdx.x * long(blockDim.x) + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    const float *o = O + row * d, *g = dY + row * d;
    float s = 0;
    for (int i = lane; i < d; i += 32)
        s = fmaf(o[i], g[i], s);
    const float r = inv[row], c = r * r * r * warp_sum(s) / d;
    for (int i = lane; i < d; i += 32)
        dO[row * d + i] = gamma * (r * g[i] - o[i] * c);
}
// rows[i] = rms(X[i P + P − 1]): the output at the last pixel of each tile.
__global__ void rms_last_forward(const float *__restrict__ X, float *__restrict__ out, float *__restrict__ inv, long n,
                                 int P, int d) {
    const long i = (blockIdx.x * long(blockDim.x) + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (i >= n)
        return;
    const float *x = X + (i * P + P - 1) * d;
    float s = 0;
    for (int c = lane; c < d; c += 32)
        s = fmaf(x[c], x[c], s);
    const float r = rsqrtf(warp_sum(s) / d + Eps);
    for (int c = lane; c < d; c += 32)
        out[i * d + c] = x[c] * r;
    if (lane == 0)
        inv[i] = r;
}
// dX at the last pixel of each tile; the other rows of dX are left as they are (zero).
__global__ void rms_last_backward(const float *__restrict__ X, const float *__restrict__ inv,
                                  const float *__restrict__ dOut, float *__restrict__ dX, long n, int P, int d) {
    const long i = (blockIdx.x * long(blockDim.x) + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (i >= n)
        return;
    const float *x = X + (i * P + P - 1) * d, *g = dOut + i * d;
    float s = 0;
    for (int c = lane; c < d; c += 32)
        s = fmaf(x[c], g[c], s);
    const float r = inv[i], k = r * r * r * warp_sum(s) / d;
    for (int c = lane; c < d; c += 32)
        dX[(i * P + P - 1) * d + c] = r * g[c] - x[c] * k;
}

template <bool Bounded> __global__ void activation_forward(const float *__restrict__ U, float *__restrict__ S, long n) {
    const long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i < n)
        S[i] = activate<Bounded>(U[i]);
}
// dU = dS f'(U), in place over dS allowed.
template <bool Bounded> __global__ void activation_backward(const float *__restrict__ U, const float *dS, float *dU, long n) {
    const long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i < n)
        dU[i] = activate_back<Bounded>(U[i], dS[i]);
}

// X[r] = Ê[src[r]] for a token, the row of distinct tile −1 − src[r] for a tile.
__global__ void gather_rows(const int *__restrict__ src, const float *__restrict__ table, const float *__restrict__ tiles,
                            float *__restrict__ X, long rows, int d) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= rows * d)
        return;
    const int s = src[o / d];
    X[o] = s >= 0 ? table[long(s) * d + o % d] : tiles[long(-1 - s) * d + o % d];
}
__global__ void scatter_rows(const int *__restrict__ src, const float *__restrict__ dX, float *__restrict__ dTable,
                             float *__restrict__ dTiles, long rows, int d) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= rows * d)
        return;
    const int s = src[o / d];
    atomicAdd(s >= 0 ? dTable + long(s) * d + o % d : dTiles + long(-1 - s) * d + o % d, dX[o]);
}
// X[i take + k] = Ê[pixel(bytes[i P + k])] for the first `take` pixels of each of n tiles.
__global__ void gather_pixels(const uint8_t *__restrict__ bytes, const float *__restrict__ table, float *__restrict__ X,
                              long n, int take, int d) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= n * take * d)
        return;
    const long row = o / d, i = row / take, k = row % take;
    X[o] = table[long((Pixel0 + bytes[i * P + k])) * d + o % d];
}
// dÊ[pixel(v)] += Σ dX over the rows of byte v, the rows of pixels [i P + k] for k < take of n tiles. A
// warp sums a run of Run rows, lane c holding channels c, c + 32, …, and adds the sum to dÊ only where
// the byte changes: neighbouring pixels mostly share theirs, the background above all.
constexpr int Run = 64;
template <int MaxWidth>
__global__ void scatter_pixels(const uint8_t *__restrict__ bytes, const float *__restrict__ dX, float *__restrict__ dTable,
                               long n, int take, int d) {
    const long warp = (blockIdx.x * long(blockDim.x) + threadIdx.x) / 32, rows = n * take;
    const int lane = threadIdx.x % 32;
    const long r0 = warp * Run, r1 = min(rows, r0 + Run);
    float acc[MaxWidth / 32] = {};
    int current = -1;
    for (long r = r0; r < r1; ++r) {
        const int v = bytes[r / take * P + r % take];
        if (v != current) {
            if (current >= 0)
#pragma unroll
                for (int i = 0; i < MaxWidth / 32; ++i)
                    if (lane + 32 * i < d)
                        atomicAdd(dTable + long(Pixel0 + current) * d + lane + 32 * i, acc[i]), acc[i] = 0;
            current = v;
        }
#pragma unroll
        for (int i = 0; i < MaxWidth / 32; ++i)
            if (lane + 32 * i < d)
                acc[i] += dX[r * d + lane + 32 * i];
    }
    if (current >= 0)
#pragma unroll
        for (int i = 0; i < MaxWidth / 32; ++i)
            if (lane + 32 * i < d)
                atomicAdd(dTable + long(Pixel0 + current) * d + lane + 32 * i, acc[i]);
}
constexpr int WidestRow = 1024;
void scatter_pixels(const uint8_t *bytes, const float *dX, float *dTable, long n, int take, int d, cudaStream_t s) {
    const long warps = (n * take + Run - 1) / Run;
    (d <= 128 ? scatter_pixels<128> : scatter_pixels<WidestRow>)<<<blocks(warps * 32), Threads, 0, s>>>(bytes, dX, dTable, n,
                                                                                                    take, d);
}
// The targets of the forks of tiles j0 … j0 + G − 1 of each of b examples of T tiles, `bytes` [b·T·P] those of
// the examples: pixel(bytes[i P + k + 1]) for pixel k of tile i, i counted over all the examples' tiles. Row
// k < P − 1 of a fork predicts pixel k + 1. The row of the last pixel predicts what the tile row does: the
// pixel the next tile starts with, bytes[(i + 1) P], and after the last tile of an example `after`.
__global__ void fork_targets(const uint8_t *__restrict__ bytes, int *__restrict__ target, int b, int j0, int G, int T,
                             int after) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= long(b) * G * P)
        return;
    const long at = (o / P / G * T + j0 + o / P % G) * P + o % P;
    target[o] = at % P + 1 < P || (at / P + 1) % T != 0 ? Pixel0 + bytes[at + 1] : after;
}

// A warp per row of logits Z [rows, V]: with t = target ≥ 0, ce = lse − z_t joins sums[text or image]
// and the row becomes w (softmax − onehot_t), w = wText for TEXT < t < END_TEXT, else wImage; with no
// target the row becomes 0.
__global__ void cross_entropy(float *__restrict__ Z, const int *__restrict__ target, long rows, float wText,
                              float wImage, double *__restrict__ sums) {
    __shared__ float part[2][Threads / 32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const long row = blockIdx.x * long(Threads / 32) + warp;
    float loss[2] = {0, 0};
    if (row < rows) {
        float *z = Z + row * V;
        const int t = target[row];
        if (t < 0) {
            for (int u = lane; u < V; u += 32)
                z[u] = 0;
        } else {
            float m = -INFINITY;
            for (int u = lane; u < V; u += 32)
                m = fmaxf(m, z[u]);
            m = warp_max(m);
            float e = 0;
            for (int u = lane; u < V; u += 32)
                e += expf(z[u] - m);
            const float lse = m + logf(warp_sum(e));
            const bool text = TEXT < t && t < END_TEXT;
            const float w = text ? wText : wImage;
            const float zt = z[t];
            for (int u = lane; u < V; u += 32)
                z[u] = w * (expf(z[u] - lse) - (u == t ? 1.f : 0.f));
            loss[text ? 0 : 1] = lse - zt;
        }
    }
    if (lane == 0)
        part[0][warp] = loss[0], part[1][warp] = loss[1];
    __syncthreads();
    if (threadIdx.x < 2 && sums) {
        float total = 0;
        for (int w = 0; w < Threads / 32; ++w)
            total += part[threadIdx.x][w];
        if (total != 0)
            atomicAdd(sums + threadIdx.x, double(total));
    }
}

// θ[r, j] = pos[r, j mod 2] exp(δ_j + base_j), base_j = −(4/dh) ln(10000) ⌊j/2⌋, and its cosine and sine.
__global__ void angles(const int *__restrict__ pos, const float *__restrict__ delta, float *__restrict__ theta,
                       float *__restrict__ cosine, float *__restrict__ sine, long rows, int bands, int dh) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= rows * bands)
        return;
    const int j = int(o % bands);
    const float base = float(-(4.0 / dh) * log(10000.0)) * float(j / 2);
    theta[o] = float(pos[o / bands * 2 + j % 2]) * expf(delta[j] + base);
    sincosf(theta[o], sine + o, cosine + o);
}

// The projection's tail: q, k and v of a row from W_qkv's output p [B·R, 3, H, DH], q and k RMS-normalized
// per head, together or, with Separate, each over its own RMS, and rotated by θ, written heads first [B, H, R, DH]. Thread o = ((b R + r) H + h)
// Bands + j holds bands j and j + Bands of head h of row b R + r: the threads of a row read it whole,
// and the Bands threads of a head add their squares by shuffles. total = B R H Bands is a multiple of
// Bands, so a head's threads are all in range or all out.
struct Band {
    long n, out; // the row b R + r, and where its head starts in q, k, v
    int r, h, j;
    bool valid;
};
template <int DH> __device__ Band band(long total, int H, int R) {
    constexpr int Bands = DH / 2;
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    Band a;
    a.valid = o < total;
    const long t = a.valid ? o : 0;
    a.j = int(t % Bands);
    a.h = int(t / Bands % H);
    a.n = t / Bands / H;
    a.r = int(a.n % R);
    a.out = ((a.n / R * H + a.h) * R + a.r) * DH;
    return a;
}
template <int DH> __device__ float group_sum(float x) {
    for (int m = 1; m < DH / 2; m *= 2)
        x += __shfl_xor_sync(0xffffffff, x, m);
    return x;
}
// (mean square + ε)^(-1/2) of a head's q and k, given the thread's own squares: the scale of q (x) and of k (y).
template <int DH, bool Separate> __device__ float2 head_scale(float qq, float kk) {
    if constexpr (Separate)
        return make_float2(rsqrtf(group_sum<DH>(qq) / DH + Eps), rsqrtf(group_sum<DH>(kk) / DH + Eps));
    const float inv = rsqrtf(group_sum<DH>(qq + kk) / (2 * DH) + Eps);
    return make_float2(inv, inv);
}
template <int DH, bool Separate>
__global__ void __launch_bounds__(Threads) project_forward(const float *__restrict__ p, const float *__restrict__ cosine,
                                                           const float *__restrict__ sine, float *__restrict__ q,
                                                           float *__restrict__ k, float *__restrict__ v, long total,
                                                           int H, int R) {
    constexpr int Bands = DH / 2;
    const Band a = band<DH>(total, H, R);
    const float *in = p + a.n * 3 * H * DH + a.h * DH + a.j;
    const float ql = in[0], qh = in[Bands], kl = in[H * DH], kh = in[H * DH + Bands];
    const float2 inv = head_scale<DH, Separate>(ql * ql + qh * qh, kl * kl + kh * kh);
    if (!a.valid)
        return;
    const float c = cosine[long(a.r) * Bands + a.j], s = sine[long(a.r) * Bands + a.j];
    const long o = a.out + a.j;
    q[o] = (c * ql - s * qh) * inv.x, q[o + Bands] = (s * ql + c * qh) * inv.x;
    k[o] = (c * kl - s * kh) * inv.y, k[o + Bands] = (s * kl + c * kh) * inv.y;
    v[o] = in[2 * H * DH], v[o + Bands] = in[2 * H * DH + Bands];
}
// With q̂ = q inv and q' = Rot(θ) q̂: ∂q'_j/∂θ_j = −q'_{j+B}, ∂q'_{j+B}/∂θ_j = q'_j, dq̂ = Rot(θ)ᵀ dq', and
// inv = (Σ(q² + k²)/(2 DH) + ε)^(−1/2) gives dq = inv dq̂ + 2 q dss with dss = −inv³/(4 DH) Σ(dq̂ q + dk̂ k);
// with Separate, q has inv = (Σ q²/DH + ε)^(−1/2) and dss = −inv³/(2 DH) Σ dq̂ q of its own, and k alike.
// dδ_j = Σ dθ_j θ_j over the rows and heads joins ddelta: the lanes of band j add theirs by shuffles,
// then the warps of the block.
template <int DH, bool Separate>
__global__ void __launch_bounds__(Threads)
    project_backward(const float *__restrict__ p, const float *__restrict__ theta, const float *__restrict__ cosine,
                     const float *__restrict__ sine, const float *__restrict__ dq, const float *__restrict__ dk,
                     const float *__restrict__ dv, float *__restrict__ dp, float *__restrict__ ddelta, long total, int H,
                     int R) {
    constexpr int Bands = DH / 2;
    __shared__ float part[Threads / 32][Bands];
    const Band a = band<DH>(total, H, R);
    const float *in = p + a.n * 3 * H * DH + a.h * DH + a.j;
    const float ql = in[0], qh = in[Bands], kl = in[H * DH], kh = in[H * DH + Bands];
    const float2 inv = head_scale<DH, Separate>(ql * ql + qh * qh, kl * kl + kh * kh);
    const long at = long(a.r) * Bands + a.j, o = a.out + a.j;
    const float c = a.valid ? cosine[at] : 0.f, s = a.valid ? sine[at] : 0.f;
    const float q1 = (c * ql - s * qh) * inv.x, q2 = (s * ql + c * qh) * inv.x;
    const float k1 = (c * kl - s * kh) * inv.y, k2 = (s * kl + c * kh) * inv.y;
    const float gq1 = a.valid ? dq[o] : 0.f, gq2 = a.valid ? dq[o + Bands] : 0.f;
    const float gk1 = a.valid ? dk[o] : 0.f, gk2 = a.valid ? dk[o + Bands] : 0.f;
    const float dql = c * gq1 + s * gq2, dqh = c * gq2 - s * gq1, dkl = c * gk1 + s * gk2, dkh = c * gk2 - s * gk1;
    float2 dss;
    if constexpr (Separate)
        dss = make_float2(-group_sum<DH>(dql * ql + dqh * qh) * inv.x * inv.x * inv.x / (2 * DH),
                          -group_sum<DH>(dkl * kl + dkh * kh) * inv.y * inv.y * inv.y / (2 * DH));
    else
        dss.x = dss.y = -group_sum<DH>(dql * ql + dqh * qh + dkl * kl + dkh * kh) * inv.x * inv.x * inv.x / (4 * DH);
    float dd = a.valid ? (gq2 * q1 - gq1 * q2 + gk2 * k1 - gk1 * k2) * theta[at] : 0.f;
    for (int m = Bands; m < 32; m *= 2)
        dd += __shfl_xor_sync(0xffffffff, dd, m);
    if (threadIdx.x % 32 < Bands)
        part[threadIdx.x / 32][threadIdx.x % 32] = dd;
    if (a.valid) {
        float *out = dp + a.n * 3 * H * DH + a.h * DH + a.j;
        out[0] = fmaf(dql, inv.x, 2 * ql * dss.x), out[Bands] = fmaf(dqh, inv.x, 2 * qh * dss.x);
        out[H * DH] = fmaf(dkl, inv.y, 2 * kl * dss.y), out[H * DH + Bands] = fmaf(dkh, inv.y, 2 * kh * dss.y);
        out[2 * H * DH] = dv[o], out[2 * H * DH + Bands] = dv[o + Bands];
    }
    __syncthreads();
    if (threadIdx.x < Bands) {
        float x = 0;
        for (int w = 0; w < Threads / 32; ++w)
            x += part[w][threadIdx.x];
        atomicAdd(ddelta + threadIdx.x, x);
    }
}
// dκ_h += Σ over b and i of part[(b H + h) n + i].
__global__ void gain_grad(const float *__restrict__ part, float *__restrict__ dgain, int B, int H, long n) {
    __shared__ float acc[Threads];
    const int h = blockIdx.y;
    float x = 0;
    for (long o = blockIdx.x * long(blockDim.x) + threadIdx.x; o < B * n; o += long(gridDim.x) * blockDim.x)
        x += part[(o / n * H + h) * n + o % n];
    acc[threadIdx.x] = x;
    __syncthreads();
    for (int s = Threads / 2; s > 0; s /= 2) {
        if (threadIdx.x < s)
            acc[threadIdx.x] += acc[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(dgain + h, acc[0]);
}
// out += Σ_c parts[c].
__global__ void add_chunks(const float *__restrict__ parts, float *__restrict__ out, long n, int chunks) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= n)
        return;
    float x = 0;
    for (int c = 0; c < chunks; ++c)
        x += parts[c * n + o];
    out[o] += x;
}
// x rounded to BF16, to nearest and ties to even.
__global__ void to_bf16(const float *__restrict__ x, uint16_t *__restrict__ y, long n) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= n)
        return;
    const uint32_t bits = __float_as_uint(x[o]);
    y[o] = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
__global__ void add_into(const float *__restrict__ x, float *__restrict__ y, long n) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o < n)
        y[o] += x[o];
}
// Σ x² over n numbers, in FP64.
__global__ void square_sum(const float *__restrict__ x, long n, double *__restrict__ out) {
    __shared__ double acc[Threads];
    double s = 0;
    for (long o = blockIdx.x * long(blockDim.x) + threadIdx.x; o < n; o += long(gridDim.x) * blockDim.x)
        s += double(x[o]) * x[o];
    acc[threadIdx.x] = s;
    __syncthreads();
    for (int k = Threads / 2; k > 0; k /= 2) {
        if (threadIdx.x < k)
            acc[threadIdx.x] += acc[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        atomicAdd(out, acc[0]);
}
// g = a g + b h with a = 1/max(‖g‖, 10⁻³⁰), b = 1/max(‖h‖, 10⁻³⁰) from the squared norms.
__global__ void unit_sum(float *__restrict__ g, const float *__restrict__ h, const double *__restrict__ squares, long n) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= n)
        return;
    const float a = float(1.0 / fmax(sqrt(squares[0]), 1e-30)), b = float(1.0 / fmax(sqrt(squares[1]), 1e-30));
    g[o] = g[o] * a + h[o] * b;
}
__global__ void adamw_step(float *__restrict__ p, const float *__restrict__ g, float *__restrict__ m, float *__restrict__ v,
                           const uint8_t *__restrict__ decays, long n, float lr, float bc1, float bc2) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= n)
        return;
    const float gr = g[o];
    m[o] = m[o] * 0.9f + 0.1f * gr;
    v[o] = v[o] * 0.98f + 0.02f * gr * gr;
    if (decays[o])
        p[o] *= 1 - lr * 0.1f;
    p[o] -= lr / bc1 * m[o] / (sqrtf(v[o]) / bc2 + 1e-8f);
}

// §13. X[i m + k] = Ê[pixel(canvas_i[at[k]])]: the pixels at the places at[0 … m) of each of b canvases.
__global__ void gather_canvas(const uint8_t *__restrict__ canvases, const int *__restrict__ at,
                              const float *__restrict__ table, float *__restrict__ X, int b, int m, int cells, int d) {
    const long o = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (o >= long(b) * m * d)
        return;
    const long row = o / d, i = row / m;
    X[o] = table[long(Pixel0 + canvases[i * cells + at[row % m]]) * d + o % d];
}
// The bytes [b·P] of the tile whose pixels lie at at[0 … P) of each of b canvases.
__global__ void canvas_tiles(const uint8_t *__restrict__ canvases, const int *__restrict__ at, uint8_t *__restrict__ bytes,
                             int b, int cells) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < b * P)
        bytes[o] = canvases[long(o / P) * cells + at[o % P]];
}
// A block per example i: the pixel at place `cell` of canvas i, drawn from softmax(o Ê_pixelsᵀ) with o row
// i m + m − 1 of X by inverting the distribution at uniform[i] ∈ [0, 1); its ln p joins logp[i].
__global__ void __launch_bounds__(256) sample_pixel(const float *__restrict__ X, const float *__restrict__ table,
                                                    const float *__restrict__ uniform, uint8_t *__restrict__ canvases,
                                                    double *__restrict__ logp, int m, int cell, int cells, int d) {
    __shared__ float z[256], top[8];
    const int i = blockIdx.x, v = threadIdx.x;
    const float *o = X + (long(i) * m + m - 1) * d, *row = table + long(Pixel0 + v) * d;
    float x = 0;
    for (int c = 0; c < d; ++c)
        x = fmaf(o[c], row[c], x);
    const float high = warp_max(x);
    if (v % 32 == 0)
        top[v / 32] = high;
    __syncthreads();
    float m0 = top[0];
    for (int w = 1; w < 8; ++w)
        m0 = fmaxf(m0, top[w]);
    z[v] = expf(x - m0);
    __syncthreads();
    if (v == 0) {
        double total = 0, below = 0;
        for (int u = 0; u < 256; ++u)
            total += z[u];
        const double goal = uniform[i] * total; // < total: some byte passes it
        int drawn = 0;
        for (int u = 0; u < 256; ++u) {
            below += z[u];
            if (below > goal) {
                drawn = u;
                break;
            }
        }
        canvases[long(i) * cells + cell] = uint8_t(drawn);
        logp[i] += log(double(z[drawn]) / total);
    }
}

// The attention of one kind of rows: T groups of Pg rows after the first visible[j] of Lp prefix rows;
// lam and cnt [T·Pg] are ln(t + e) and t + 1 for the causal index t of each row.
struct Attention {
    int T = 1, Pg = 1, Lp = 0, vis0 = 0;
    Buf<int> visible;
    std::vector<int> visibleRows; // visible on the host
    Buf<float> lam, cnt;
    void set(int T_, int Pg_, int Lp_, const std::vector<int> &visibleRows_, const std::vector<int> &t, cudaStream_t s) {
        T = T_, Pg = Pg_, Lp = Lp_;
        visibleRows = visibleRows_;
        vis0 = visibleRows.empty() ? 0 : visibleRows[0];
        if (visibleRows.size() > 1)
            visible.upload(visibleRows, s);
        std::vector<float> l(t.size()), c(t.size());
        for (size_t i = 0; i < t.size(); ++i)
            l[i] = float(std::log(t[i] + std::exp(1.0))), c[i] = float(t[i] + 1);
        lam.upload(l, s), cnt.upload(c, s);
    }
};
// Positions [R, 2], their angles [R, bands] and the cosines and sines of these.
struct Angles {
    long R = 0;
    Buf<int> pos;
    Buf<float> theta, cosine, sine;
    void set(const std::vector<int> &p, int bands, cudaStream_t s) {
        R = long(p.size() / 2);
        pos.upload(p, s);
        theta.alloc(R * bands), cosine.alloc(R * bands), sine.alloc(R * bands);
    }
};

// The activations of up to `cap` rows of one kind at every visit e < E: the input X_e (X_E is the
// output), W_qkv's output, the attention's output (in rows, as the products read it) and statistics,
// W_O's output O and its RMS, the sum Y, W_up's output U and f(U), W_down's output Dn and its RMS.
// The fused projection of v5_qkv.cu keeps q, k and v of each visit in the place of W_qkv's output;
// otherwise q, k, v of the current visit are recomputed from W_qkv's output when needed.
// cap is a multiple of four, so every array starts on 16 bytes.
struct Kind {
    long cap = 0;
    int E = 0, d = 0, I = 0, H = 0;
    Buf<float> mem, qkv, dX, dX2; // dX2: the second part's, in pass 1
    long perVisit() const { return 3L * d + d + 3L * H + d + 1 + d + I + d + 1 + I; }
    void alloc(long rows, int E_, int d_, int I_, int H_) {
        cap = (rows + 3) / 4 * 4, E = E_, d = d_, I = I_, H = H_;
        mem.alloc(size_t(cap) * ((E + 1) * d + E * perVisit()));
        qkv.alloc(size_t(cap) * 3 * d);
        dX.alloc(size_t(cap) * d), dX2.alloc(size_t(cap) * d);
    }
    float *X(int e) const { return mem.p + size_t(e) * cap * d; }
    float *at(int e, long offset) const { return mem.p + size_t(E + 1) * cap * d + size_t(e) * cap * perVisit() + cap * offset; }
    float *pqkv(int e) const { return at(e, 0); }
    float *att(int e) const { return at(e, 3L * d); }
    float *lse(int e) const { return at(e, 4L * d); }
    float *f(int e) const { return at(e, 4L * d + H); }
    float *s2(int e) const { return at(e, 4L * d + 2L * H); }
    float *O(int e) const { return at(e, 4L * d + 3L * H); }
    float *invO(int e) const { return at(e, 5L * d + 3L * H); }
    float *Y(int e) const { return at(e, 5L * d + 3L * H + 1); }
    float *U(int e) const { return at(e, 6L * d + 3L * H + 1); }
    float *Dn(int e) const { return at(e, 6L * d + 3L * H + 1 + I); }
    float *invD(int e) const { return at(e, 7L * d + 3L * H + 1 + I); }
    float *Su(int e) const { return at(e, 7L * d + 3L * H + 2 + I); }
    float *q() const { return qkv.p; }
    float *k() const { return qkv.p + size_t(cap) * d; }
    float *v() const { return qkv.p + 2 * size_t(cap) * d; }
};

// A batch of rows of one kind: B sequences of R rows that share their angles, those of rows firstAngle … of
// `angles`; the first row has entry firstRow of the attention's tables. `groups` of the attention's T groups,
// from group firstGroup on (0: all of them), make up a sequence.
struct Batch {
    int B, R;
    const Angles *angles;
    const Attention *attention;
    long firstAngle = 0, firstRow = 0;
    int firstGroup = 0, groups = 0;
    int T() const { return groups ? groups : attention->T; }
    // The counts of prefix rows the groups see: an array for several, a number for one.
    const int *visible() const { return T() > 1 ? attention->visible.p + firstGroup : nullptr; }
    int visible_first() const { return attention->visibleRows.empty() ? attention->vis0 : attention->visibleRows[firstGroup]; }
    long rows() const { return long(B) * R; }
};

// The distinct tiles of a batch: bytes [n·P] by walk, walk w at rows starts[w] …, and the distinct
// tile of each tile.
struct Distinct {
    std::vector<uint8_t> bytes;
    std::vector<int> starts, inverse;
};
Distinct distinct_tiles(const Canvas &c, const std::vector<uint8_t> &tiles, int count) {
    std::vector<std::unordered_map<std::string_view, int>> seen(4);
    std::vector<std::vector<int>> first(4); // the first tile of each distinct one, per walk
    std::vector<int> local(size_t(count) * c.tiles);
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < c.tiles; ++j) {
            const int w = c.walk[j];
            const long at = (long(i) * c.tiles + j) * P;
            std::string_view key(reinterpret_cast<const char *>(tiles.data() + at), P);
            auto [it, fresh] = seen[w].try_emplace(key, int(first[w].size()));
            if (fresh)
                first[w].push_back(int(at / P));
            local[long(i) * c.tiles + j] = it->second;
        }
    Distinct u;
    u.starts = {0};
    for (int w = 0; w < 4; ++w)
        u.starts.push_back(u.starts.back() + int(first[w].size()));
    u.bytes.resize(size_t(u.starts[4]) * P);
    for (int w = 0; w < 4; ++w)
        for (size_t k = 0; k < first[w].size(); ++k)
            std::memcpy(u.bytes.data() + (u.starts[w] + k) * P, tiles.data() + size_t(first[w][k]) * P, P);
    u.inverse.resize(local.size());
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < c.tiles; ++j)
            u.inverse[long(i) * c.tiles + j] = u.starts[c.walk[j]] + local[long(i) * c.tiles + j];
    return u;
}

// Row r of a snake of length m.
std::vector<int> snake(int r, int m) {
    std::vector<int> out(m);
    for (int i = 0; i < m; ++i)
        out[i] = r % 2 == 0 ? i : m - 1 - i;
    return out;
}
} // namespace

Canvas::Canvas(int h, int w) : H(h), W(w) {
    require(H >= 1 && W >= 1, "An image is at least 1 x 1");
    ny = 2 * (((H - 1) + (s - 2)) / (s - 1) / 2) + 1; // odd, else the snake ends at the bottom left corner
    nx = 2 * (((W - 1) + (s - 2)) / (s - 1) / 2) + 1; // odd, else the snake breaks at the turns
    Hc = ny * (s - 1) + 1, Wc = nx * (s - 1) + 1;
    ay = (Hc - H) / 2, ax = (Wc - W) / 2; // padding above and left, the rest below and right
    tiles = ny * nx;
    std::vector<bool> seen(size_t(Hc) * Wc);
    for (int gy = 0; gy < ny; ++gy)
        for (int gx : snake(gy, nx)) {
            walk.push_back(2 * (gy % 2) + gx % 2);
            for (int dy : snake(gx, s))
                for (int dx : snake(gy + dy, s)) {
                    const int y = gy * (s - 1) + dy, x = gx * (s - 1) + dx;
                    at.push_back(y * Wc + x);
                    yx.insert(yx.end(), {y, x});
                    fresh.push_back(ay <= y && y < ay + H && ax <= x && x < ax + W && !seen[size_t(y) * Wc + x]);
                    seen[size_t(y) * Wc + x] = true;
                }
        }
    for (int gy = 0; gy < 2; ++gy)
        for (int gx = 0; gx < 2; ++gx)
            for (int dy : snake(gx, s))
                for (int dx : snake(gy + dy, s))
                    local.insert(local.end(), {dy, dx});
}
void Canvas::tiles_of(const uint8_t *image, uint8_t *out) const {
    for (int i = 0; i < tiles * P; ++i) {
        const int y = at[i] / Wc - ay, x = at[i] % Wc - ax;
        out[i] = 0 <= y && y < H && 0 <= x && x < W ? image[y * W + x] : 255;
    }
}

Order::Order(const Canvas &c, bool draws) : drawing(draws) {
    const int T = c.tiles;
    const std::vector<int> words{TEXT, Digit, END_TEXT}, image{IMAGE, MEDIUM_IMAGE};
    if (drawing)
        tokens = words;
    tokens.insert(tokens.end(), image.begin(), image.end());
    N = int(tokens.size()) - 1;
    tokens.insert(tokens.end(), T, Tile);
    tokens.push_back(END_IMAGE);
    if (!drawing)
        tokens.insert(tokens.end(), words.begin(), words.end());
    L = int(tokens.size());
    text = int(std::find(tokens.begin(), tokens.end(), TEXT) - tokens.begin());
    // The cursor: a token at row t ≤ N sits at (t, t), canvas pixel (y, x) at (N + 1 + y, N + 1 + x), the
    // token at row N + 1 + T + i at (N + 1 + Hc + i, N + 1 + Wc + i), a tile row at its tile's center.
    for (int r = 0; r < L; ++r) {
        if (r <= N)
            pos.insert(pos.end(), {r, r});
        else if (r <= N + T) {
            const int j = r - N - 1, k = (P - 1) / 2;
            pos.insert(pos.end(), {N + 1 + c.yx[(j * P + k) * 2], N + 1 + c.yx[(j * P + k) * 2 + 1]});
        } else
            pos.insert(pos.end(), {r - T + c.Hc, r - T + c.Wc});
    }
    for (int v : c.yx)
        posPix.push_back(N + 1 + v);
    imageTargets = T * (P + 1); // the row before each tile and every row of each fork
    for (int r = 0; r < L; ++r) {
        target.push_back(r + 1 == L ? EOS : tokens[r + 1]);
        imageTargets += target.back() >= 0; // the digit is text, a tile counted in T·(P + 1)
    }
}

struct Net {
    Config cfg;
    Canvas canvas;
    Order orders[2];
    int micro, chunk, forkTiles, E, dh, bands;
    size_t prefix; // floats of the main stream's keys at one visit, for `micro` examples
    float gamma;
    std::vector<int> visits;
    cudaStream_t stream;
    cublasHandle_t blas;
    // The parameters, laid out as centi-v3 lists them, and their gradients for L_text (or the whole
    // loss) and L_img; AdamW's moments.
    struct Offsets {
        long emb, delta;
        std::vector<long> wqkv, wo, wup, wdown, gain;
        long total;
    } off;
    Buf<float> params, grads[2], m, v;
    Buf<uint8_t> decays;
    int64_t steps = 0;
    // Ê = rms(Emb) and its RMS, and dÊ per part.
    Buf<float> table, tableInv, dTable[2];
    // Angles: the main stream and the forks of each order, and pass 1 per walk.
    Angles mainAngles[2], forkAngles[2], tileAngles[4];
    Attention mainAttention[2], forkAttention[2], tileAttention;
    Kind main, forks; // pass 1 uses the forks' activations
    // Scratch of the backward pass, sized for the largest kind.
    Buf<float> t64a, dAtt, dU, dqkv, dp, ds, Dm, dgain, dkpPart, dvpPart, extraDk, extraDv, wgradWork;
    Buf<float> logits, mainLogits, mainLogits2, tileRows, tileInv, dTiles[2];
    Buf<int> mainSrc, mainTarget, forkTarget;
    Buf<uint8_t> batchTiles, distinctBytes;
    Buf<double> sums, squares;
    bool bf16 = false;
    Buf<uint16_t> rounded[2]; // the operands of a product in BF16

    Net(const Config &c, int H, int W, int micro_, int chunk_, int forkTiles_)
        : cfg(c), canvas(H, W), orders{Order(canvas, false), Order(canvas, true)}, micro(micro_), chunk(chunk_),
          forkTiles(forkTiles_ > 0 ? std::min(forkTiles_, canvas.tiles) : canvas.tiles) {}
};

namespace {
cudaStream_t S(const Net &n) { return n.stream; }
// What model_v4.md and model_v5.md change in the block (v5.hpp): the RMS of q and k apart, no RMS of the
// scores (the attention kernels then get no counts), and bounded-silu.
bool separate(const Net &n) { return n.cfg.version >= 4; }
bool bounded(const Net &n) { return n.cfg.version >= 5; }
const float *counts(const Net &n, const Batch &b) { return separate(n) ? nullptr : b.attention->cnt.p + b.firstRow; }

// C[M, N] = op(A) op(B) + β C, row-major, op(A) [M, K] and op(B) [K, N].
void gemm(Net &n, bool ta, bool tb, long M, long N, long K, const float *A, const float *B, float *C, float beta = 0) {
    const float one = 1;
    if (n.bf16) {
        const float *from[2] = {A, B};
        const long count[2] = {M * K, K * N};
        for (int i = 0; i < 2; ++i) {
            if (n.rounded[i].n < size_t(count[i])) {
                CK(cudaStreamSynchronize(n.stream)); // the products before may still read the old buffer
                n.rounded[i].alloc(count[i]);
            }
            to_bf16<<<blocks(count[i]), Threads, 0, n.stream>>>(from[i], n.rounded[i].p, count[i]);
        }
        LAUNCHED();
        CK(cublasGemmEx(n.blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, int(N), int(M), int(K), &one,
                        n.rounded[1].p, CUDA_R_16BF, int(tb ? K : N), n.rounded[0].p, CUDA_R_16BF, int(ta ? M : K), &beta, C,
                        CUDA_R_32F, int(N), CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return;
    }
    CK(cublasSgemm(n.blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, int(N), int(M), int(K), &one, B,
                   int(tb ? K : N), A, int(ta ? M : K), &beta, C, int(N)));
}
float *grad(Net &n, int part) { return n.grads[part].p; }
// C[M, N] += Aᵀ B over K rows, the gradient of a weight of a block: in v5_wgrad.cu with TF32 on and the
// shapes it serves, else in cuBLAS.
void wgrad(Net &n, long M, long N, long K, const float *A, const float *B, float *C) {
    if (two_pass_attention_tensor && v5_wgrad_fits(int(M), int(N))) {
        v5_wgrad(A, B, C, int(M), int(N), K, n.wgradWork.p, S(n));
        LAUNCHED();
    } else
        gemm(n, true, false, M, N, K, A, B, C, 1);
}
// The feed-forward half of a block runs in v5_ffn.cu, one kernel each way, with TF32 on and the widths it serves;
// the kernels keep f(U), W_down's output and its RMS out of memory, so Su, Dn and invD then stay unused in
// the forward pass, and the backward pass writes Su for the gradient of W_down.
bool fused_ffn(const Net &n) { return two_pass_attention_tensor && v5_ffn_fits(n.cfg.d, n.cfg.inner); }
// The product with W_qkv and the projection's tail run in v5_qkv.cu, one kernel each way, with TF32 on and
// the widths and heads it serves: q, k, v come straight from X, and take the place of W_qkv's output.
bool fused_qkv(const Net &n) { return two_pass_attention_tensor && v5_qkv_fits(n.cfg.d, n.cfg.heads); }
// The product with W_O and the residual RMS after it run in v5_out.cu, one kernel each way, with TF32 on and
// the width it serves: O and its RMS stay out of memory, and the backward pass recomputes them from att.
bool fused_out(const Net &n) { return two_pass_attention_tensor && v5_out_fits(n.cfg.d); }
// The forks' logits, their cross-entropy and its gradient run in v5_logits.cu, one kernel, with TF32 on and
// the width it serves: n.logits then only ever holds the gradient.
bool fused_logits(const Net &n) { return two_pass_attention_tensor && v5_logits_fits(n.cfg.d); }

// q, k, v of visit e of kind k, heads first. The fused projection keeps them for every visit, where W_qkv's
// output would be; otherwise they are those of the visit last projected.
struct Heads {
    float *q, *k, *v;
};
Heads heads(const Net &n, const Kind &k, int e) {
    if (!fused_qkv(n))
        return {k.q(), k.k(), k.v()};
    float *p = k.pqkv(e);
    return {p, p + size_t(k.cap) * k.d, p + 2 * size_t(k.cap) * k.d};
}

// q, k, v of visit e of the rows of b: from X_e in v5_qkv.cu, or from W_qkv's output.
void project(Net &n, Kind &k, const Batch &b, int e) {
    const float *c = b.angles->cosine.p + b.firstAngle * n.bands, *s = b.angles->sine.p + b.firstAngle * n.bands;
    const Heads h = heads(n, k, e);
    if (fused_qkv(n)) {
        v5_qkv_forward(k.X(e), n.params.p + n.off.wqkv[n.visits[e]], c, s, h.q, h.k, h.v, b.rows(), b.R,
                       separate(n), S(n));
        LAUNCHED();
        return;
    }
    const long total = b.rows() * n.cfg.heads * n.bands;
    const auto kernel = n.dh == 16 ? (separate(n) ? project_forward<16, true> : project_forward<16, false>)
                                   : (separate(n) ? project_forward<8, true> : project_forward<8, false>);
    kernel<<<blocks(total), Threads, 0, S(n)>>>(k.pqkv(e), c, s, h.q, h.k, h.v, total, n.cfg.heads, b.R);
    LAUNCHED();
}
// q, k, v of visit e at hand again for its backward pass: the fused projection has kept them.
void restore(Net &n, Kind &k, const Batch &b, int e) {
    if (!fused_qkv(n))
        project(n, k, b, e);
}
// The gradient n.dp of W_qkv's output from dq, dk, dv of visit e; dδ joins ddelta.
void project_back(Net &n, Kind &k, const Batch &b, int e, const float *dq, const float *dk, const float *dv, float *ddelta) {
    const long total = b.rows() * n.cfg.heads * n.bands;
    const Angles &a = *b.angles;
    const long at = b.firstAngle * n.bands;
    const auto kernel = n.dh == 16 ? (separate(n) ? project_backward<16, true> : project_backward<16, false>)
                                   : (separate(n) ? project_backward<8, true> : project_backward<8, false>);
    kernel<<<blocks(total), Threads, 0, S(n)>>>(k.pqkv(e), a.theta.p + at, a.cosine.p + at, a.sine.p + at, dq, dk, dv, n.dp.p,
                                                ddelta, total, n.cfg.heads, b.R);
    LAUNCHED();
}

// Visit e of block l over the rows of `b` (inputs X_e, output X_{e+1}), reading the keys and values kp, vp
// of the prefix (the main stream at this visit) when the attention has one.
void forward_visit(Net &n, Kind &k, const Batch &b, int e, const float *kp, const float *vp) {
    const int l = n.visits[e], d = n.cfg.d, H = n.cfg.heads, I = n.cfg.inner;
    const long R = b.rows();
    const Attention &a = *b.attention;
    if (!fused_qkv(n))
        gemm(n, false, false, R, 3 * d, d, k.X(e), n.params.p + n.off.wqkv[l], k.pqkv(e));
    project(n, k, b, e);
    const Heads h = heads(n, k, e);
    two_pass_attention_forward(h.q, h.k, h.v, kp ? kp : h.k, vp ? vp : h.v, n.params.p + n.off.gain[l],
                               a.lam.p + b.firstRow, counts(n, b), b.visible(), b.visible_first(), k.att(e), k.lse(e), k.f(e), k.s2(e),
                               b.B * H, H, b.T(), a.Pg, a.Lp, n.dh, true, S(n));
    LAUNCHED();
    if (fused_out(n)) {
        v5_out_forward(k.att(e), k.X(e), n.params.p + n.off.wo[l], k.Y(e), R, n.gamma, S(n));
    } else {
        gemm(n, false, false, R, d, d, k.att(e), n.params.p + n.off.wo[l], k.O(e));
        residual_rms_forward<<<blocks(R * 32), Threads, 0, S(n)>>>(k.X(e), k.O(e), k.Y(e), k.invO(e), R, d, n.gamma);
    }
    LAUNCHED();
    const float *Wup = n.params.p + n.off.wup[l], *Wdown = n.params.p + n.off.wdown[l];
    if (fused_ffn(n)) {
        v5_ffn_forward(k.Y(e), Wup, Wdown, k.U(e), k.X(e + 1), R, n.gamma, bounded(n), S(n));
        LAUNCHED();
        return;
    }
    gemm(n, false, false, R, I, d, k.Y(e), Wup, k.U(e));
    (bounded(n) ? activation_forward<true> : activation_forward<false>)<<<blocks(R * I), Threads, 0, S(n)>>>(k.U(e), k.Su(e), R * I);
    gemm(n, false, false, R, d, I, k.Su(e), Wdown, k.Dn(e));
    residual_rms_forward<<<blocks(R * 32), Threads, 0, S(n)>>>(k.Y(e), k.Dn(e), k.X(e + 1), k.invD(e), R, d, n.gamma);
    LAUNCHED();
}
// The backward pass of visit e: k.dX holds ∂L/∂X_{e+1} and becomes ∂L/∂X_e; the parameter gradients
// join part `part`. With a prefix, its key and value gradients join dkp, dvp; extraDk, extraDv (the
// forks' gradients of these rows' keys and values) join the own ones. q, k, v of visit e must be at hand.
void backward_visit(Net &n, Kind &k, const Batch &b, int e, float *dX, int part, const float *kp, const float *vp,
                    float *dkp, float *dvp, const float *extraDk, const float *extraDv) {
    const int l = n.visits[e], d = n.cfg.d, H = n.cfg.heads, I = n.cfg.inner;
    const long R = b.rows();
    const Attention &a = *b.attention;
    float *g = grad(n, part);
    // OUT = Y + γ rms(f(Y W_up) W_down)
    const float *Wup = n.params.p + n.off.wup[l], *Wdown = n.params.p + n.off.wdown[l];
    if (fused_ffn(n)) {
        v5_ffn_backward(k.U(e), Wup, Wdown, dX, k.Su(e), n.t64a.p, n.dU.p, R, n.gamma, bounded(n), S(n));
        LAUNCHED();
    } else {
        residual_rms_backward<<<blocks(R * 32), Threads, 0, S(n)>>>(k.Dn(e), k.invD(e), dX, n.t64a.p, R, d, n.gamma);
        gemm(n, false, true, R, I, d, n.t64a.p, Wdown, n.dU.p);
        (bounded(n) ? activation_backward<true> : activation_backward<false>)<<<blocks(R * I), Threads, 0, S(n)>>>(k.U(e), n.dU.p, n.dU.p, R * I);
        gemm(n, false, true, R, d, I, n.dU.p, Wup, dX, 1);
    }
    wgrad(n, I, d, R, k.Su(e), n.t64a.p, g + n.off.wdown[l]);
    wgrad(n, d, I, R, k.Y(e), n.dU.p, g + n.off.wup[l]);
    // Y = X + γ rms(att W_O)
    const float *Wo = n.params.p + n.off.wo[l];
    if (fused_out(n)) {
        v5_out_backward(k.att(e), Wo, dX, n.t64a.p, n.dAtt.p, R, n.gamma, S(n));
    } else {
        residual_rms_backward<<<blocks(R * 32), Threads, 0, S(n)>>>(k.O(e), k.invO(e), dX, n.t64a.p, R, d, n.gamma);
        gemm(n, false, true, R, d, d, n.t64a.p, Wo, n.dAtt.p);
    }
    wgrad(n, d, d, R, k.att(e), n.t64a.p, g + n.off.wo[l]);
    LAUNCHED();
    // att = attention(q, k, v, prefix)
    const Heads h = heads(n, k, e);
    float *dq = n.dqkv.p, *dk = dq + R * d, *dv = dk + R * d;
    const int chunks = std::min(b.T(), 16);
    two_pass_attention_backward(h.q, h.k, h.v, kp ? kp : h.k, vp ? vp : h.v, a.lam.p + b.firstRow,
                                counts(n, b), b.visible(), b.visible_first(), k.att(e), n.dAtt.p, k.lse(e), k.f(e), k.s2(e), dq,
                                dk, dv, n.ds.p, n.Dm.p, n.dgain.p, n.dkpPart.p, n.dvpPart.p, chunks, b.B * H, H, b.T(),
                                a.Pg, a.Lp, n.dh, true, S(n));
    LAUNCHED();
    const long perHead = long(b.T()) * two_pass_attention_row_blocks(a.Pg);
    gain_grad<<<dim3(std::min<long>(64, blocks(long(b.B) * perHead)), H), Threads, 0, S(n)>>>(
        n.dgain.p, g + n.off.gain[l], b.B, H, perHead);
    if (a.Lp > 0) {
        const long prefix = long(b.B) * H * a.Lp * n.dh;
        add_chunks<<<blocks(prefix), Threads, 0, S(n)>>>(n.dkpPart.p, dkp, prefix, chunks);
        add_chunks<<<blocks(prefix), Threads, 0, S(n)>>>(n.dvpPart.p, dvp, prefix, chunks);
    }
    if (extraDk) {
        add_into<<<blocks(R * d), Threads, 0, S(n)>>>(extraDk, dk, R * d);
        add_into<<<blocks(R * d), Threads, 0, S(n)>>>(extraDv, dv, R * d);
    }
    LAUNCHED();
    // q, k, v = rotate_heads(X W_qkv, θ)
    const float *Wqkv = n.params.p + n.off.wqkv[l];
    if (fused_qkv(n)) {
        const long at = b.firstAngle * n.bands;
        v5_qkv_backward(k.X(e), Wqkv, b.angles->theta.p + at, b.angles->cosine.p + at, b.angles->sine.p + at, dq, dk, dv, dX, n.dp.p,
                        g + n.off.delta, R, b.R, separate(n), S(n));
        LAUNCHED();
    } else {
        project_back(n, k, b, e, dq, dk, dv, g + n.off.delta);
        gemm(n, false, true, R, d, 3 * d, n.dp.p, Wqkv, dX, 1);
    }
    wgrad(n, d, 3 * d, R, k.X(e), n.dp.p, g + n.off.wqkv[l]);
}

void set_angles(Net &n, Angles &a) {
    angles<<<blocks(a.R * n.bands), Threads, 0, S(n)>>>(a.pos.p, n.params.p + n.off.delta, a.theta.p, a.cosine.p, a.sine.p, a.R,
                                                         n.bands, n.dh);
    LAUNCHED();
}
// Ê = rms(Emb) and the angles of every kind of rows for the current δ.
void prepare(Net &n) {
    two_pass_rms_forward(n.params.p + n.off.emb, n.table.p, n.tableInv.p, V, n.cfg.d, S(n));
    LAUNCHED();
    for (int o = 0; o < 2; ++o)
        set_angles(n, n.mainAngles[o]), set_angles(n, n.forkAngles[o]);
    for (auto &a : n.tileAngles)
        set_angles(n, a);
}

// Pass 1 over distinct tiles [first, first + count) of walk w, bytes on the device: the output rows of
// every visit stay in the forks' activations.
void encode(Net &n, const uint8_t *bytes, int w, int count) {
    Kind &k = n.forks;
    const Batch b{count, P, &n.tileAngles[w], &n.tileAttention};
    gather_pixels<<<blocks(long(count) * P * n.cfg.d), Threads, 0, S(n)>>>(bytes, n.table.p, k.X(0), count, P, n.cfg.d);
    LAUNCHED();
    for (int e = 0; e < n.E; ++e)
        forward_visit(n, k, b, e, nullptr, nullptr);
}
// The rows of the distinct tiles [n·d] and their RMS, chunk by chunk.
void encode_all(Net &n, const Distinct &u) {
    for (int w = 0; w < 4; ++w)
        for (int i = u.starts[w]; i < u.starts[w + 1]; i += n.chunk) {
            const int c = std::min(n.chunk, u.starts[w + 1] - i);
            encode(n, n.distinctBytes.p + size_t(i) * P, w, c);
            rms_last_forward<<<blocks(long(c) * 32), Threads, 0, S(n)>>>(n.forks.X(n.E), n.tileRows.p + size_t(i) * n.cfg.d,
                                                                         n.tileInv.p + i, c, P, n.cfg.d);
            LAUNCHED();
        }
}

// The rows of the main stream of b examples of order o: their sources (Ê or a distinct tile) and
// targets (−1 for none).
void main_rows(const Net &n, const Order &ord, const std::vector<int> &labels, const std::vector<int> &inverse,
               const std::vector<uint8_t> &tiles, int first, int b, std::vector<int> &src, std::vector<int> &target) {
    const int T = n.canvas.tiles;
    src.clear(), target.clear();
    for (int i = first; i < first + b; ++i)
        for (int r = 0; r < ord.L; ++r) {
            const int x = ord.tokens[r], t = ord.target[r];
            src.push_back(x == Tile ? -1 - inverse[long(i) * T + r - ord.N - 1] : x == Digit ? D(labels[i]) : x);
            if (t == Tile) // the row before tile j predicts the pixel it starts with
                target.push_back(pixel(tiles[(long(i) * T + r + 1 - ord.N - 1) * P]));
            else
                target.push_back(t == Digit ? D(labels[i]) : t);
        }
}

// The pixel rows of tiles [j0, j0 + G) of each of b examples: the forks of order o.
Batch fork_batch(const Net &n, int o, int b, int j0, int G) {
    return {b, G * P, &n.forkAngles[o], &n.forkAttention[o], long(j0) * P, long(j0) * P, j0, G};
}
// The backward pass of the main stream over b examples of order o for one part, from the gradient dZ of its
// logits and, with `forks`, those of its keys and values from the forks (n.extraDk, n.extraDv by visit).
void main_backward(Net &n, int o, int b, int part, const float *dZ, bool forks) {
    const Batch bm{b, n.orders[o].L, &n.mainAngles[o], &n.mainAttention[o]};
    const long Rm = bm.rows();
    const int d = n.cfg.d;
    float *dT = n.dTable[part].p;
    gemm(n, false, false, Rm, d, V, dZ, n.table.p, n.main.dX.p);
    gemm(n, true, false, V, d, Rm, dZ, n.main.X(n.E), dT, 1);
    for (int e = n.E - 1; e >= 0; --e) {
        restore(n, n.main, bm, e);
        backward_visit(n, n.main, bm, e, n.main.dX.p, part, nullptr, nullptr, nullptr, nullptr,
                       forks ? n.extraDk.p + e * n.prefix : nullptr, forks ? n.extraDv.p + e * n.prefix : nullptr);
    }
    scatter_rows<<<blocks(Rm * d), Threads, 0, S(n)>>>(n.mainSrc.p, n.main.dX.p, dT, n.dTiles[part].p, Rm, d);
    LAUNCHED();
}
// Pass 2 over examples [first, first + b) of the batch in order o and, with `backward`, its backward pass, for the
// cross-entropies with weights wText, wImage; sums[0], sums[1] gain those of the text and the image unweighted. With
// `split` the gradient of the text goes to part 0 and that of the image to part 1, else both to part 0.
// The forks read the main stream's keys and values and nothing of one another, so the main stream runs first,
// then the forks of n.forkTiles tiles at a time, forward and back, and last the main stream back.
void pass2(Net &n, int o, int first, int b, const std::vector<int> &labels, const std::vector<int> &inverse,
           const std::vector<uint8_t> &tiles, bool split, bool backward, float wText, float wImage, double *sums) {
    const Order &ord = n.orders[o];
    const int d = n.cfg.d, T = n.canvas.tiles, imagePart = split ? 1 : 0;
    std::vector<int> src, target;
    main_rows(n, ord, labels, inverse, tiles, first, b, src, target);
    n.mainSrc.upload(src, S(n)), n.mainTarget.upload(target, S(n));
    const Batch bm{b, ord.L, &n.mainAngles[o], &n.mainAttention[o]};
    const long Rm = bm.rows();
    gather_rows<<<blocks(Rm * d), Threads, 0, S(n)>>>(n.mainSrc.p, n.table.p, n.tileRows.p, n.main.X(0), Rm, d);
    LAUNCHED();
    for (int e = 0; e < n.E; ++e)
        forward_visit(n, n.main, bm, e, nullptr, nullptr);
    if (backward)
        n.extraDk.zero(S(n)), n.extraDv.zero(S(n));
    const uint8_t *bytes = n.batchTiles.p + size_t(first) * T * P;
    float *dT = n.dTable[imagePart].p;
    for (int j0 = 0; j0 < T; j0 += n.forkTiles) {
        const Batch bf = fork_batch(n, o, b, j0, std::min(n.forkTiles, T - j0));
        const int G = bf.groups;
        const long Rf = bf.rows();
        Kind &k = n.forks;
        // One sequence's tiles lie together in `bytes`, so each example gathers its own.
        for (int i = 0; i < b; ++i)
            gather_pixels<<<blocks(long(G) * P * d), Threads, 0, S(n)>>>(bytes + (long(i) * T + j0) * P, n.table.p,
                                                                         k.X(0) + size_t(i) * G * P * d, G, P, d);
        LAUNCHED();
        for (int e = 0; e < n.E; ++e) {
            if (!fused_qkv(n)) // k.k() of the main stream holds the visit last projected
                project(n, n.main, bm, e);
            const Heads m = heads(n, n.main, e);
            forward_visit(n, k, bf, e, m.k, m.v);
        }
        fork_targets<<<blocks(Rf), Threads, 0, S(n)>>>(bytes, n.forkTarget.p, b, j0, G, T, ord.target[ord.N + T]);
        if (fused_logits(n))
            v5_logits(k.X(n.E), n.table.p, n.forkTarget.p, n.logits.p, Rf, wText, wImage, sums, S(n));
        else {
            gemm(n, false, true, Rf, V, d, k.X(n.E), n.table.p, n.logits.p);
            cross_entropy<<<blocks(Rf * 32), Threads, 0, S(n)>>>(n.logits.p, n.forkTarget.p, Rf, wText, wImage, sums);
        }
        LAUNCHED();
        if (!backward)
            continue;
        gemm(n, false, false, Rf, d, V, n.logits.p, n.table.p, k.dX.p);
        gemm(n, true, false, V, d, Rf, n.logits.p, k.X(n.E), dT, 1);
        for (int e = n.E - 1; e >= 0; --e) {
            restore(n, n.main, bm, e), restore(n, k, bf, e);
            const Heads m = heads(n, n.main, e);
            backward_visit(n, k, bf, e, k.dX.p, imagePart, m.k, m.v, n.extraDk.p + e * n.prefix, n.extraDv.p + e * n.prefix,
                           nullptr, nullptr);
        }
        for (int i = 0; i < b; ++i)
            scatter_pixels(bytes + (long(i) * T + j0) * P, k.dX.p + size_t(i) * G * P * d, dT, G, P, d, S(n));
        LAUNCHED();
    }
    gemm(n, false, true, Rm, V, d, n.main.X(n.E), n.table.p, n.mainLogits.p);
    if (split) {
        CK(cudaMemcpyAsync(n.mainLogits2.p, n.mainLogits.p, size_t(Rm) * V * sizeof(float), cudaMemcpyDeviceToDevice, S(n)));
        cross_entropy<<<blocks(Rm * 32), Threads, 0, S(n)>>>(n.mainLogits.p, n.mainTarget.p, Rm, wText, 0, sums);
        cross_entropy<<<blocks(Rm * 32), Threads, 0, S(n)>>>(n.mainLogits2.p, n.mainTarget.p, Rm, 0, wImage, nullptr);
    } else
        cross_entropy<<<blocks(Rm * 32), Threads, 0, S(n)>>>(n.mainLogits.p, n.mainTarget.p, Rm, wText, wImage, sums);
    LAUNCHED();
    if (!backward)
        return;
    if (split)
        main_backward(n, o, b, 1, n.mainLogits2.p, true), main_backward(n, o, b, 0, n.mainLogits.p, false);
    else
        main_backward(n, o, b, 0, n.mainLogits.p, true);
}
// Pass 1 again with its activations, and its backward pass from the gradients of the tile rows of
// each part, the parts one after the other at each visit.
void backward1(Net &n, const Distinct &u, int parts) {
    const int d = n.cfg.d;
    Kind &k = n.forks;
    float *dX[2] = {k.dX.p, k.dX2.p};
    for (int w = 0; w < 4; ++w)
        for (int i = u.starts[w]; i < u.starts[w + 1]; i += n.chunk) {
            const int c = std::min(n.chunk, u.starts[w + 1] - i);
            const uint8_t *bytes = n.distinctBytes.p + size_t(i) * P;
            encode(n, bytes, w, c);
            const Batch b{c, P, &n.tileAngles[w], &n.tileAttention};
            for (int part = 0; part < parts; ++part) {
                CK(cudaMemsetAsync(dX[part], 0, size_t(c) * P * d * sizeof(float), S(n)));
                rms_last_backward<<<blocks(long(c) * 32), Threads, 0, S(n)>>>(
                    k.X(n.E), n.tileInv.p + i, n.dTiles[part].p + size_t(i) * d, dX[part], c, P, d);
                LAUNCHED();
            }
            for (int e = n.E - 1; e >= 0; --e) {
                restore(n, k, b, e);
                for (int part = 0; part < parts; ++part)
                    backward_visit(n, k, b, e, dX[part], part, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            }
            for (int part = 0; part < parts; ++part)
                scatter_pixels(bytes, dX[part], n.dTable[part].p, c, P, d, S(n));
            LAUNCHED();
        }
}

// host[from …] ~ N(0, sd²).
void fill_normal(std::vector<float> &host, std::mt19937 &rng, long from, long count, double sd) {
    std::normal_distribution<float> dist(0, float(sd));
    for (long i = 0; i < count; ++i)
        host[from + i] = dist(rng);
}

// The tiles of B images [B·H·W] in the order `order` of the examples.
std::vector<uint8_t> tiles_of(const Net &n, const uint8_t *images, const std::vector<int> &order) {
    const long per = long(n.canvas.tiles) * P;
    std::vector<uint8_t> tiles(order.size() * per);
    for (size_t i = 0; i < order.size(); ++i)
        n.canvas.tiles_of(images + size_t(order[i]) * n.canvas.H * n.canvas.W, tiles.data() + i * per);
    return tiles;
}
// Pass 1 of a set of tiles: its distinct tiles on the device and their rows in n.tileRows.
Distinct pass1(Net &n, const std::vector<uint8_t> &tiles, int count) {
    auto u = distinct_tiles(n.canvas, tiles, count);
    n.distinctBytes.upload(u.bytes, S(n));
    const int distinct = u.starts[4];
    if (n.tileRows.n < size_t(distinct) * n.cfg.d) {
        n.tileRows.alloc(size_t(distinct) * n.cfg.d), n.tileInv.alloc(distinct);
        for (auto &g : n.dTiles)
            g.alloc(size_t(distinct) * n.cfg.d);
    }
    encode_all(n, u);
    return u;
}
} // namespace

Net *create(const Config &cfg, int H, int W, int micro, int chunk, uint32_t seed, int forkTiles) {
    require(cfg.d % cfg.heads == 0 && (cfg.d / cfg.heads == 8 || cfg.d / cfg.heads == 16),
            "The kernels take heads of 8 or 16 channels");
    require(3 <= cfg.version && cfg.version <= 5, "The model is version 3, 4 or 5");
    require(cfg.version == 3 || cfg.loops == 1, "Versions 4 and 5 run each block once: one loop");
    require(cfg.d <= WidestRow, "Rows are at most 1024 wide");
    auto *n = new Net(cfg, H, W, micro, chunk, forkTiles);
    CK(cudaStreamCreate(&n->stream));
    CK(cublasCreate(&n->blas));
    CK(cublasSetStream(n->blas, n->stream));
    tf32(n, true);
    n->visits = {0};
    if (cfg.depth >= 3)
        for (int t = 0; t < cfg.loops; ++t)
            for (int i = 1; i < cfg.depth - 1; ++i)
                n->visits.push_back(i);
    if (cfg.depth >= 2)
        n->visits.push_back(cfg.depth - 1);
    n->E = int(n->visits.size());
    n->gamma = float(1 / std::sqrt(2.0 * n->E));
    n->dh = cfg.d / cfg.heads, n->bands = n->dh / 2;
    const int d = cfg.d, I = cfg.inner, Hh = cfg.heads;
    auto &o = n->off;
    long at = 0;
    o.emb = at, at += long(V) * d;
    o.delta = at, at += n->bands;
    for (int i = 0; i < cfg.depth; ++i) {
        o.wqkv.push_back(at), at += 3L * d * d;
        o.wo.push_back(at), at += long(d) * d;
        o.wup.push_back(at), at += long(d) * I;
        o.wdown.push_back(at), at += long(I) * d;
        o.gain.push_back(at), at += Hh;
    }
    o.total = at;
    // Emb, W ~ N(0, 1/d), W_down ~ N(0, 1/I), δ = 0, κ = 1.
    std::vector<float> host(at, 0.f);
    std::vector<uint8_t> decay(at, 1);
    std::mt19937 rng(seed);
    fill_normal(host, rng, o.emb, long(V) * d, 1 / std::sqrt(double(d)));
    std::fill(decay.begin() + o.delta, decay.begin() + o.delta + n->bands, 0);
    for (int i = 0; i < cfg.depth; ++i) {
        fill_normal(host, rng, o.wqkv[i], 3L * d * d, 1 / std::sqrt(double(d)));
        fill_normal(host, rng, o.wo[i], long(d) * d, 1 / std::sqrt(double(d)));
        fill_normal(host, rng, o.wup[i], long(d) * I, 1 / std::sqrt(double(d)));
        fill_normal(host, rng, o.wdown[i], long(I) * d, 1 / std::sqrt(double(I)));
        std::fill(host.begin() + o.gain[i], host.begin() + o.gain[i] + Hh, 1.f);
        std::fill(decay.begin() + o.gain[i], decay.begin() + o.gain[i] + Hh, 0);
    }
    n->params.alloc(at), n->grads[0].alloc(at), n->grads[1].alloc(at), n->m.alloc(at), n->v.alloc(at);
    n->params.upload(host, n->stream);
    n->decays.upload(decay, n->stream);
    n->m.zero(n->stream), n->v.zero(n->stream);
    n->table.alloc(size_t(V) * d), n->tableInv.alloc(V);
    for (auto &t : n->dTable)
        t.alloc(size_t(V) * d);
    // Angles and attention layouts.
    const Canvas &c = n->canvas;
    const int T = c.tiles;
    for (int k = 0; k < 2; ++k) {
        const Order &ord = n->orders[k];
        n->mainAngles[k].set(ord.pos, n->bands, n->stream);
        std::vector<int> fp, ft, visible, mt;
        for (int j = 0; j < T; ++j) {
            visible.push_back(ord.N + 1 + j);
            for (int q = 0; q < P; ++q) {
                fp.insert(fp.end(), {ord.posPix[(j * P + q) * 2], ord.posPix[(j * P + q) * 2 + 1]});
                ft.push_back(ord.N + 1 + j + q);
            }
        }
        for (int r = 0; r < ord.L; ++r)
            mt.push_back(r);
        n->forkAngles[k].set(fp, n->bands, n->stream);
        n->mainAttention[k].set(1, ord.L, 0, {}, mt, n->stream);
        n->forkAttention[k].set(T, P, ord.L, visible, ft, n->stream);
    }
    std::vector<int> pt;
    for (int q = 0; q < P; ++q)
        pt.push_back(q);
    for (int w = 0; w < 4; ++w)
        n->tileAngles[w].set(std::vector<int>(c.local.begin() + w * P * 2, c.local.begin() + (w + 1) * P * 2), n->bands,
                             n->stream);
    n->tileAttention.set(1, P, 0, {}, pt, n->stream);
    // Activations and scratch: pass 2 of `micro` examples, pass 1 of `chunk` tiles.
    const int L = n->orders[0].L;
    const long Rf = std::max(long(micro) * n->forkTiles * P, long(chunk) * P), Rm = long(micro) * L;
    n->forks.alloc(Rf, n->E, d, I, Hh);
    n->main.alloc(Rm, n->E, d, I, Hh);
    n->t64a.alloc(Rf * d), n->dAtt.alloc(Rf * d), n->dU.alloc(Rf * I);
    n->dqkv.alloc(Rf * 3 * d), n->dp.alloc(Rf * 3 * d), n->wgradWork.alloc(v5_wgrad_work());
    n->ds.alloc(Rf * Hh), n->Dm.alloc(Rf * Hh), n->dgain.alloc(Rf * Hh);
    const long prefix = long(micro) * Hh * L * n->dh;
    n->prefix = prefix;
    n->dkpPart.alloc(16 * prefix), n->dvpPart.alloc(16 * prefix);
    n->extraDk.alloc(n->E * prefix), n->extraDv.alloc(n->E * prefix);
    n->logits.alloc(size_t(long(micro) * n->forkTiles * P) * V), n->mainLogits.alloc(Rm * V), n->mainLogits2.alloc(Rm * V);
    n->forkTarget.alloc(long(micro) * n->forkTiles * P);
    n->sums.alloc(4), n->squares.alloc(2);
    CK(cudaStreamSynchronize(n->stream));
    return n;
}
void destroy(Net *n) {
    cublasDestroy(n->blas);
    cudaStreamDestroy(n->stream);
    delete n;
}
const Canvas &canvas(const Net *n) { return n->canvas; }
const Order &order(const Net *n, bool drawing) { return n->orders[drawing ? 1 : 0]; }

std::vector<float> parameters(const Net *n) {
    std::vector<float> out(n->off.total);
    CK(cudaMemcpy(out.data(), n->params.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}
void set_parameters(Net *n, const std::vector<float> &values) {
    require(long(values.size()) == n->off.total, "Wrong number of parameters");
    n->params.upload(values.data(), values.size(), n->stream);
    CK(cudaStreamSynchronize(n->stream));
}
std::vector<std::pair<std::string, int64_t>> parameter_sizes(const Net *n) {
    const int d = n->cfg.d, I = n->cfg.inner;
    std::vector<std::pair<std::string, int64_t>> out{{"emb", int64_t(V) * d}, {"delta", n->bands}};
    for (int i = 0; i < n->cfg.depth; ++i) {
        const auto k = std::to_string(i);
        out.insert(out.end(), {{"wqkv_" + k, 3L * d * d}, {"wo_" + k, long(d) * d}, {"wup_" + k, long(d) * I},
                               {"wdown_" + k, long(I) * d}, {"gain_" + k, n->cfg.heads}});
    }
    return out;
}
std::vector<float> gradient_values(const Net *n) {
    std::vector<float> out(n->off.total);
    CK(cudaMemcpy(out.data(), n->grads[0].p, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

Update gradient(Net *net, const uint8_t *images, const int *labelsIn, int B, bool modalityNorm) {
    Net &n = *net;
    const int parts = modalityNorm ? 2 : 1;
    // Examples in the batch's order: the even ones recognize, the odd ones draw.
    std::vector<int> order, labels;
    for (int start : {0, 1})
        for (int i = start; i < B; i += 2)
            order.push_back(i), labels.push_back(labelsIn[i]);
    const int recognizing = (B + 1) / 2;
    auto tiles = tiles_of(n, images, order);
    n.batchTiles.upload(tiles, S(n));
    for (auto &g : n.grads)
        g.zero(S(n));
    for (auto &t : n.dTable)
        t.zero(S(n));
    n.sums.zero(S(n));
    prepare(n);
    auto u = pass1(n, tiles, B);
    for (int p = 0; p < parts; ++p)
        CK(cudaMemsetAsync(n.dTiles[p].p, 0, size_t(u.starts[4]) * n.cfg.d * sizeof(float), S(n)));
    const float w = 1.f / B;
    for (int o = 0; o < 2; ++o) {
        const int from = o ? recognizing : 0, to = o ? B : recognizing;
        for (int first = from; first < to; first += n.micro) {
            const int b = std::min(n.micro, to - first);
            pass2(n, o, first, b, labels, u.inverse, tiles, modalityNorm, true, w, w, n.sums.p + 2 * o);
        }
    }
    backward1(n, u, parts);
    // Ê = rms(Emb): the gradient of Emb from that of Ê.
    for (int p = 0; p < parts; ++p)
        two_pass_rms_backward(n.params.p + n.off.emb, n.tableInv.p, n.dTable[p].p, grad(n, p) + n.off.emb, V, n.cfg.d, S(n));
    LAUNCHED();
    Update result;
    result.distinct = u.starts[4];
    if (modalityNorm) {
        n.squares.zero(S(n));
        for (int p = 0; p < 2; ++p)
            square_sum<<<256, Threads, 0, S(n)>>>(grad(n, p), n.off.total, n.squares.p + p);
        unit_sum<<<blocks(n.off.total), Threads, 0, S(n)>>>(grad(n, 0), grad(n, 1), n.squares.p, n.off.total);
        LAUNCHED();
        double squares[2];
        CK(cudaMemcpyAsync(squares, n.squares.p, sizeof squares, cudaMemcpyDeviceToHost, S(n)));
        CK(cudaStreamSynchronize(S(n)));
        result.sums[4] = std::sqrt(squares[0]), result.sums[5] = std::sqrt(squares[1]);
    }
    CK(cudaMemcpyAsync(result.sums, n.sums.p, 4 * sizeof(double), cudaMemcpyDeviceToHost, S(n)));
    CK(cudaStreamSynchronize(S(n)));
    return result;
}

void adamw(Net *n, double lr) {
    ++n->steps;
    const float bc1 = float(1 - std::pow(0.9, double(n->steps))), bc2 = float(std::sqrt(1 - std::pow(0.98, double(n->steps))));
    adamw_step<<<blocks(n->off.total), Threads, 0, n->stream>>>(n->params.p, n->grads[0].p, n->m.p, n->v.p, n->decays.p,
                                                                n->off.total, float(lr), bc1, bc2);
    LAUNCHED();
}
int64_t adam_steps(const Net *n) { return n->steps; }
void bf16(Net *n, bool on) { n->bf16 = on; }
void tf32(Net *n, bool on) {
    CK(cublasSetMathMode(n->blas, on ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
    two_pass_attention_tensor = on;
}

std::vector<float> recognize(Net *net, const uint8_t *images, int B) {
    Net &n = *net;
    const Order &ord = n.orders[0];
    const int d = n.cfg.d;
    prepare(n);
    std::vector<float> out(size_t(B) * V);
    for (int first = 0; first < B; first += n.micro) {
        const int b = std::min(n.micro, B - first);
        std::vector<int> order;
        for (int i = first; i < first + b; ++i)
            order.push_back(i);
        auto tiles = tiles_of(n, images, order);
        auto u = pass1(n, tiles, b);
        // The rows after TEXT, the digit among them, do not reach the TEXT row: any digit does.
        std::vector<int> src, target, zeros(b, 0);
        main_rows(n, ord, zeros, u.inverse, tiles, 0, b, src, target);
        n.mainSrc.upload(src, S(n));
        const Batch bm{b, ord.L, &n.mainAngles[0], &n.mainAttention[0]};
        gather_rows<<<blocks(bm.rows() * d), Threads, 0, S(n)>>>(n.mainSrc.p, n.table.p, n.tileRows.p, n.main.X(0),
                                                                 bm.rows(), d);
        LAUNCHED();
        for (int e = 0; e < n.E; ++e)
            forward_visit(n, n.main, bm, e, nullptr, nullptr);
        gemm(n, false, true, bm.rows(), V, d, n.main.X(n.E), n.table.p, n.mainLogits.p);
        std::vector<float> logits(size_t(bm.rows()) * V);
        CK(cudaMemcpyAsync(logits.data(), n.mainLogits.p, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, S(n)));
        CK(cudaStreamSynchronize(S(n)));
        for (int i = 0; i < b; ++i) {
            const float *z = logits.data() + (size_t(i) * ord.L + ord.text) * V;
            const float m = *std::max_element(z, z + V);
            double e = 0;
            for (int t = 0; t < V; ++t)
                e += std::exp(double(z[t] - m));
            const float lse = m + float(std::log(e));
            for (int t = 0; t < V; ++t)
                out[(size_t(first) + i) * V + t] = z[t] - lse;
        }
    }
    return out;
}

std::pair<double, double> losses(Net *net, const uint8_t *images, const int *labelsIn, int B, bool drawing) {
    Net &n = *net;
    prepare(n);
    n.sums.zero(S(n));
    for (int first = 0; first < B; first += n.micro) {
        const int b = std::min(n.micro, B - first);
        std::vector<int> order, labels;
        for (int i = first; i < first + b; ++i)
            order.push_back(i), labels.push_back(labelsIn[i]);
        auto tiles = tiles_of(n, images, order);
        n.batchTiles.upload(tiles, S(n));
        auto u = pass1(n, tiles, b);
        pass2(n, drawing ? 1 : 0, 0, b, labels, u.inverse, tiles, false, false, 0, 0, n.sums.p);
    }
    double sums[2];
    CK(cudaMemcpyAsync(sums, n.sums.p, sizeof sums, cudaMemcpyDeviceToHost, S(n)));
    CK(cudaStreamSynchronize(S(n)));
    return {sums[0], sums[1]};
}

// §13. The keys and values of a visit are [b·H, capacity, dh] each: the first rows are those of the main stream so
// far, and the fork of the tile being drawn goes right after them, to be overwritten by the row of the finished
// tile, which takes the same place. So the fork reads the main stream and its own rows as one prefix.
int drawable(const Net *net) {
    return int(std::min(net->forks.cap / P, net->main.cap / (net->orders[1].N + 1)));
}
Drawn draw(Net *net, const std::vector<int> &digits, uint64_t seed) {
    Net &n = *net;
    const Order &ord = n.orders[1];
    const Canvas &c = n.canvas;
    const int b = int(digits.size()), T = c.tiles, N = ord.N, d = n.cfg.d, H = n.cfg.heads, cells = c.Hc * c.Wc;
    const int capacity = N + 1 + T + P;
    require(0 < b && b <= drawable(net), "Too many drawings at a time");
    prepare(n);
    const size_t keys = size_t(b) * H * capacity * n.dh;
    Buf<float> cache; // keys and values of visit e at 2 e and 2 e + 1
    cache.alloc(2 * n.E * keys);
    Attention attention;
    std::vector<int> causal(capacity);
    for (int r = 0; r < capacity; ++r)
        causal[r] = r;
    attention.set(1, 1, capacity, {}, causal, S(n));
    // m rows a sequence, already in k.X(0), after the first `before` rows of the cache; theirs join it.
    auto advance = [&](Kind &k, const Angles &angles, long firstAngle, int before, int m) {
        attention.Pg = m, attention.vis0 = before;
        const Batch rows{b, m, &angles, &attention, firstAngle, before};
        for (int e = 0; e < n.E; ++e) {
            float *kp = cache.p + 2 * e * keys, *vp = kp + keys;
            forward_visit(n, k, rows, e, kp, vp);
            const Heads h = heads(n, k, e);
            const size_t line = size_t(m) * n.dh * sizeof(float), pitch = size_t(capacity) * n.dh * sizeof(float);
            for (auto [to, from] : {std::pair<float *, const float *>{kp, h.k}, {vp, h.v}})
                CK(cudaMemcpy2DAsync(to + size_t(before) * n.dh, pitch, from, line, line, size_t(b) * H,
                                     cudaMemcpyDeviceToDevice, S(n)));
        }
    };
    Buf<uint8_t> canvases, bytes;
    canvases.alloc(size_t(b) * cells), bytes.alloc(size_t(b) * P);
    CK(cudaMemsetAsync(canvases.p, 255, canvases.n, S(n)));
    Buf<int> at, prompt;
    at.upload(c.at, S(n));
    Buf<double> logp;
    logp.alloc(b), logp.zero(S(n));
    const int draws = int(std::count(c.fresh.begin(), c.fresh.end(), uint8_t(1)));
    std::vector<float> chance(size_t(draws) * b);
    std::mt19937_64 rng(seed);
    for (float &x : chance)
        x = float(rng() >> 40) * 0x1p-24f; // 24 random bits: below 1 in FP32 too
    Buf<float> uniform;
    uniform.upload(chance, S(n));
    // TEXT, D_c, END_TEXT, IMAGE, MEDIUM_IMAGE; the size token predicts the first pixel of the canvas.
    std::vector<int> src;
    for (int i = 0; i < b; ++i)
        for (int r = 0; r <= N; ++r)
            src.push_back(ord.tokens[r] == Digit ? D(digits[i]) : ord.tokens[r]);
    prompt.upload(src, S(n));
    gather_rows<<<blocks(long(src.size()) * d), Threads, 0, S(n)>>>(prompt.p, n.table.p, n.table.p, n.main.X(0),
                                                                    long(src.size()), d);
    LAUNCHED();
    advance(n.main, n.mainAngles[1], 0, 0, N + 1);
    const float *last = n.main.X(n.E); // the output that predicts the next pixel ends each run of `width` rows
    int width = N + 1, drawn = 0;
    for (int j = 0; j < T; ++j) {
        const int *place = at.p + long(j) * P;
        const int before = N + 1 + j; // the fork of tile j reads S[0 : N + 1 + j]
        int start = 0;
        for (int k = 0; k < P; ++k) {
            if (!c.fresh[long(j) * P + k])
                continue; // padding, or a pixel shared with an earlier tile: on the canvas already
            if (k > start) { // the pixels start … k − 1, known by now, in one step
                gather_canvas<<<blocks(long(b) * (k - start) * d), Threads, 0, S(n)>>>(
                    canvases.p, place + start, n.table.p, n.forks.X(0), b, k - start, cells, d);
                advance(n.forks, n.forkAngles[1], long(j) * P + start, before + start, k - start);
                last = n.forks.X(n.E), width = k - start;
            }
            sample_pixel<<<b, 256, 0, S(n)>>>(last, n.table.p, uniform.p + size_t(drawn++) * b, canvases.p, logp.p, width,
                                              c.at[long(j) * P + k], cells, d);
            LAUNCHED();
            start = k;
        }
        // The finished tile alone (enc); its row joins the main stream, and the rows after it read it there.
        canvas_tiles<<<blocks(long(b) * P), Threads, 0, S(n)>>>(canvases.p, place, bytes.p, b, cells);
        encode(n, bytes.p, c.walk[j], b);
        rms_last_forward<<<blocks(long(b) * 32), Threads, 0, S(n)>>>(n.forks.X(n.E), n.main.X(0), n.Dm.p, b, P, d);
        LAUNCHED();
        advance(n.main, n.mainAngles[1], N + 1 + j, before, 1);
        // Its output predicts the pixel the next tile starts with, the last of this one: on the canvas already.
    }
    Drawn out;
    std::vector<uint8_t> host(canvases.n);
    out.logp.resize(b);
    CK(cudaMemcpyAsync(host.data(), canvases.p, host.size(), cudaMemcpyDeviceToHost, S(n)));
    CK(cudaMemcpyAsync(out.logp.data(), logp.p, b * sizeof(double), cudaMemcpyDeviceToHost, S(n)));
    CK(cudaStreamSynchronize(S(n)));
    for (int i = 0; i < b; ++i)
        for (int y = 0; y < c.H; ++y) {
            const uint8_t *row = host.data() + size_t(i) * cells + size_t(c.ay + y) * c.Wc + c.ax;
            out.images.insert(out.images.end(), row, row + c.W);
        }
    return out;
}

// The first bytes of a checkpoint: CV3C, CV4C or CV5C, by the version of the model.
static std::string magic_of(const Net *n) { return "CV" + std::to_string(n->cfg.version) + "C"; }

void save(const Net *n, const std::string &path, const std::vector<int64_t> &options) {
    std::vector<float> host(n->off.total);
    std::ofstream out(path + ".tmp", std::ios::binary);
    out.write(magic_of(n).data(), 4);
    const int64_t count = options.size();
    out.write(reinterpret_cast<const char *>(&count), 8);
    out.write(reinterpret_cast<const char *>(options.data()), count * 8);
    out.write(reinterpret_cast<const char *>(&n->steps), 8);
    for (const Buf<float> *b : {&n->params, &n->m, &n->v}) {
        CK(cudaMemcpy(host.data(), b->p, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
        out.write(reinterpret_cast<const char *>(host.data()), host.size() * sizeof(float));
    }
    require(bool(out), "Cannot write " + path);
    out.close();
    std::filesystem::rename(path + ".tmp", path);
}
void load(Net *n, const std::string &path, const std::vector<int64_t> &options, bool withAdam) {
    std::ifstream in(path, std::ios::binary);
    char magic[4];
    in.read(magic, 4);
    require(in && std::string(magic, 4) == magic_of(n),
            "Not a checkpoint of model version " + std::to_string(n->cfg.version) + ": " + path);
    int64_t count = 0;
    in.read(reinterpret_cast<char *>(&count), 8);
    std::vector<int64_t> saved(count);
    in.read(reinterpret_cast<char *>(saved.data()), count * 8);
    require(count >= 5 && std::equal(saved.begin(), saved.begin() + 5, options.begin()), "Architecture differs from checkpoint");
    require(!withAdam || saved == options, "Training options differ from checkpoint");
    int64_t steps = 0;
    in.read(reinterpret_cast<char *>(&steps), 8);
    std::vector<float> host(n->off.total);
    for (Buf<float> *b : {&n->params, &n->m, &n->v}) {
        in.read(reinterpret_cast<char *>(host.data()), host.size() * sizeof(float));
        require(bool(in), "Truncated checkpoint " + path);
        if (b == &n->params || withAdam)
            b->upload(host.data(), host.size(), n->stream);
    }
    if (withAdam)
        n->steps = steps;
    CK(cudaStreamSynchronize(n->stream));
}
} // namespace centi_v5
