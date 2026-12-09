// Fused CUDA kernels of the two-pass model's row operations (two_pass_rows.cpp):
// - the projection's tail: q, k and v of a row from W_QKV's output, q and k RMS-normalized together
//   per head and rotated by θ, written heads first; the backward pass recomputes them and returns
//   the gradient of W_QKV's output and of θ, summed over the batch and heads by the caller;
// - RMS normalization of rows, a warp per row.
#include <cuda_runtime.h>

namespace {
constexpr float Eps = 1e-5f;
constexpr int Threads = 256;

// Thread t = (b H + h) R + r reads head h of row b R + r of p [B R, 3, H, DH].
template <int DH> struct Head {
    int r;
    const float *q, *k, *v;
    long n;
    __device__ Head(const float *p, int H, int R, long t) : r(int(t % R)) {
        const long bh = t / R;
        n = bh / H * R + r;
        const int h = int(bh % H);
        q = p + ((n * 3 + 0) * H + h) * DH;
        k = p + ((n * 3 + 1) * H + h) * DH;
        v = p + ((n * 3 + 2) * H + h) * DH;
    }
};

template <int DH> __device__ float load_pair(const Head<DH> &a, float (&q)[DH], float (&k)[DH]) {
    float ss = 0;
#pragma unroll
    for (int d = 0; d < DH; ++d) {
        q[d] = a.q[d];
        k[d] = a.k[d];
        ss = fmaf(q[d], q[d], fmaf(k[d], k[d], ss));
    }
    return rsqrtf(ss / (2 * DH) + Eps);
}

template <int DH>
__global__ void __launch_bounds__(Threads) project_forward(const float *__restrict__ p, const float *__restrict__ theta,
                                                           float *__restrict__ q, float *__restrict__ k,
                                                           float *__restrict__ v, long total, int H, int R) {
    constexpr int Bands = DH / 2;
    const long t = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (t >= total)
        return;
    const Head<DH> a(p, H, R, t);
    float qr[DH], kr[DH];
    const float inv = load_pair<DH>(a, qr, kr);
#pragma unroll
    for (int j = 0; j < Bands; ++j) {
        float s, c;
        sincosf(theta[size_t(a.r) * Bands + j], &s, &c);
        const float ql = qr[j] * inv, qh = qr[j + Bands] * inv, kl = kr[j] * inv, kh = kr[j + Bands] * inv;
        q[t * DH + j] = c * ql - s * qh;
        q[t * DH + j + Bands] = s * ql + c * qh;
        k[t * DH + j] = c * kl - s * kh;
        k[t * DH + j + Bands] = s * kl + c * kh;
    }
#pragma unroll
    for (int d = 0; d < DH; ++d)
        v[t * DH + d] = a.v[d];
}

// With q̂ = q inv and q' = Rot(θ) q̂: ∂q'_j/∂θ_j = -q'_{j+B}, ∂q'_{j+B}/∂θ_j = q'_j, dq̂ = Rot(θ)ᵀ dq', and
// inv = (Σ(q² + k²)/(2 DH) + ε)^(-1/2) gives dq = inv dq̂ + 2 q dss with dss = -inv³/(4 DH) Σ(dq̂ q + dk̂ k).
template <int DH>
__global__ void __launch_bounds__(Threads)
    project_backward(const float *__restrict__ p, const float *__restrict__ theta, const float *__restrict__ dq,
                     const float *__restrict__ dk, const float *__restrict__ dv, float *__restrict__ dp,
                     float *__restrict__ dthetaPart, long total, int H, int R) {
    constexpr int Bands = DH / 2;
    const long t = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (t >= total)
        return;
    const Head<DH> a(p, H, R, t);
    float qr[DH], kr[DH], dqh[DH], dkh[DH];
    const float inv = load_pair<DH>(a, qr, kr);
#pragma unroll
    for (int j = 0; j < Bands; ++j) {
        float s, c;
        sincosf(theta[size_t(a.r) * Bands + j], &s, &c);
        const float ql = qr[j] * inv, qh = qr[j + Bands] * inv, kl = kr[j] * inv, kh = kr[j + Bands] * inv;
        const float q1 = c * ql - s * qh, q2 = s * ql + c * qh, k1 = c * kl - s * kh, k2 = s * kl + c * kh;
        const float gq1 = dq[t * DH + j], gq2 = dq[t * DH + j + Bands];
        const float gk1 = dk[t * DH + j], gk2 = dk[t * DH + j + Bands];
        dthetaPart[t * Bands + j] = gq2 * q1 - gq1 * q2 + gk2 * k1 - gk1 * k2;
        dqh[j] = c * gq1 + s * gq2;
        dqh[j + Bands] = c * gq2 - s * gq1;
        dkh[j] = c * gk1 + s * gk2;
        dkh[j + Bands] = c * gk2 - s * gk1;
    }
    float dinv = 0;
#pragma unroll
    for (int d = 0; d < DH; ++d)
        dinv = fmaf(dqh[d], qr[d], fmaf(dkh[d], kr[d], dinv));
    const float dss = -dinv * inv * inv * inv / (4 * DH);
    const long n = a.n, h = t / R % H;
    float *gq = dp + ((n * 3 + 0) * H + h) * DH, *gk = dp + ((n * 3 + 1) * H + h) * DH,
          *gv = dp + ((n * 3 + 2) * H + h) * DH;
#pragma unroll
    for (int d = 0; d < DH; ++d) {
        gq[d] = fmaf(dqh[d], inv, 2 * qr[d] * dss);
        gk[d] = fmaf(dkh[d], inv, 2 * kr[d] * dss);
        gv[d] = dv[t * DH + d];
    }
}

__device__ float warp_sum(float x) {
    for (int o = 16; o > 0; o /= 2)
        x += __shfl_xor_sync(0xffffffff, x, o);
    return x;
}

// y = x r with r = (mean x² + ε)^(-1/2), a warp per row.
__global__ void __launch_bounds__(Threads) rms_forward(const float *__restrict__ x, float *__restrict__ y,
                                                       float *__restrict__ inv, long rows, int d) {
    const long row = (blockIdx.x * long(blockDim.x) + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    const float *xr = x + row * d;
    float s = 0;
    for (int i = lane; i < d; i += 32)
        s = fmaf(xr[i], xr[i], s);
    const float r = rsqrtf(warp_sum(s) / d + Eps);
    for (int i = lane; i < d; i += 32)
        y[row * d + i] = xr[i] * r;
    if (lane == 0)
        inv[row] = r;
}

// dx = r dy - x r³ (dy·x) / d.
__global__ void __launch_bounds__(Threads) rms_backward(const float *__restrict__ x, const float *__restrict__ inv,
                                                        const float *__restrict__ dy, float *__restrict__ dx, long rows,
                                                        int d) {
    const long row = (blockIdx.x * long(blockDim.x) + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    const float *xr = x + row * d, *gr = dy + row * d;
    float s = 0;
    for (int i = lane; i < d; i += 32)
        s = fmaf(xr[i], gr[i], s);
    const float r = inv[row], c = r * r * r * warp_sum(s) / d;
    for (int i = lane; i < d; i += 32)
        dx[row * d + i] = r * gr[i] - xr[i] * c;
}

unsigned blocks(long threads) { return unsigned((threads + Threads - 1) / Threads); }
} // namespace

bool two_pass_rows_supported(int dh) { return dh == 8 || dh == 16; }

void two_pass_project_forward(const float *p, const float *theta, float *q, float *k, float *v, int B, int H, int R,
                              int dh, cudaStream_t stream) {
    const long total = long(B) * H * R;
    if (dh == 16)
        project_forward<16><<<blocks(total), Threads, 0, stream>>>(p, theta, q, k, v, total, H, R);
    else
        project_forward<8><<<blocks(total), Threads, 0, stream>>>(p, theta, q, k, v, total, H, R);
}

void two_pass_project_backward(const float *p, const float *theta, const float *dq, const float *dk, const float *dv,
                               float *dp, float *dthetaPart, int B, int H, int R, int dh, cudaStream_t stream) {
    const long total = long(B) * H * R;
    if (dh == 16)
        project_backward<16><<<blocks(total), Threads, 0, stream>>>(p, theta, dq, dk, dv, dp, dthetaPart, total, H, R);
    else
        project_backward<8><<<blocks(total), Threads, 0, stream>>>(p, theta, dq, dk, dv, dp, dthetaPart, total, H, R);
}

void two_pass_rms_forward(const float *x, float *y, float *inv, long rows, int d, cudaStream_t stream) {
    rms_forward<<<blocks(rows * 32), Threads, 0, stream>>>(x, y, inv, rows, d);
}

void two_pass_rms_backward(const float *x, const float *inv, const float *dy, float *dx, long rows, int d,
                           cudaStream_t stream) {
    rms_backward<<<blocks(rows * 32), Threads, 0, stream>>>(x, inv, dy, dx, rows, d);
}
