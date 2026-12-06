// Row-wise parts of a Centi block, one warp per row of `cols` values:
//   residual: out = x + gamma * a * r,  r = rsqrt(mean(a^2) + 1e-5)
//   gate:     u = s * r,  s = silu(h),  r = rsqrt(mean(s^2) + 1e-5)
// and their backward passes. Matches `x * rsqrt(x.square().mean(-1) + 1e-5)` in model.cpp.
#include "norm_eps.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {
constexpr int Threads = 256;
__device__ float warp_sum(float x) {
    for (int o = 16; o; o >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, o);
    return x;
}
__device__ float silu(float h, float &sigma) {
    sigma = 1.f / (1.f + __expf(-h));
    return h * sigma;
}
__global__ void residual_forward(const float *x, const float *a, float *out, long rows, int cols,
                                 float gamma) {
    const long row = (long(blockIdx.x) * Threads + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows)
        return;
    const float *ar = a + row * cols;
    float sq = 0;
    for (int c = lane; c < cols; c += 32)
        sq += ar[c] * ar[c];
    const float r = gamma * rsqrtf(warp_sum(sq) / float(cols) + centi::rmsEpsilon);
    for (int c = lane; c < cols; c += 32)
        out[row * cols + c] = x[row * cols + c] + r * ar[c];
}
// da = gamma (r g - r^3 a mean(g a)); the residual passes g to x unchanged.
__global__ void residual_backward(const float *a, const float *g, float *da, long rows, int cols,
                                  float gamma) {
    const long row = (long(blockIdx.x) * Threads + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows)
        return;
    const float *ar = a + row * cols, *gr = g + row * cols;
    float sq = 0, ga = 0;
    for (int c = lane; c < cols; c += 32) {
        sq += ar[c] * ar[c];
        ga += gr[c] * ar[c];
    }
    const float r = rsqrtf(warp_sum(sq) / float(cols) + centi::rmsEpsilon);
    const float k = r * r * r * warp_sum(ga) / float(cols);
    for (int c = lane; c < cols; c += 32)
        da[row * cols + c] = gamma * (r * gr[c] - k * ar[c]);
}
__global__ void gate_forward(const float *h, float *u, long rows, int cols) {
    const long row = (long(blockIdx.x) * Threads + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows)
        return;
    const float *hr = h + row * cols;
    float sq = 0, sigma;
    for (int c = lane; c < cols; c += 32) {
        const float s = silu(hr[c], sigma);
        sq += s * s;
    }
    const float r = rsqrtf(warp_sum(sq) / float(cols) + centi::rmsEpsilon);
    for (int c = lane; c < cols; c += 32)
        u[row * cols + c] = r * silu(hr[c], sigma);
}
// ds = r g - r^3 s mean(g s), then dh = ds * sigma (1 + h (1 - sigma)).
__global__ void gate_backward(const float *h, const float *g, float *dh, long rows, int cols) {
    const long row = (long(blockIdx.x) * Threads + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows)
        return;
    const float *hr = h + row * cols, *gr = g + row * cols;
    float sq = 0, gs = 0, sigma;
    for (int c = lane; c < cols; c += 32) {
        const float s = silu(hr[c], sigma);
        sq += s * s;
        gs += gr[c] * s;
    }
    const float r = rsqrtf(warp_sum(sq) / float(cols) + centi::rmsEpsilon);
    const float k = r * r * r * warp_sum(gs) / float(cols);
    for (int c = lane; c < cols; c += 32) {
        const float hv = hr[c], s = silu(hv, sigma);
        dh[row * cols + c] = (r * gr[c] - k * s) * sigma * (1.f + hv * (1.f - sigma));
    }
}
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}
unsigned grid(long rows) {
    return unsigned((rows * 32 + Threads - 1) / Threads);
}
} // namespace

void centi_residual_forward(const float *x, const float *a, float *out, long rows, int cols, float gamma,
                            cudaStream_t stream) {
    residual_forward<<<grid(rows), Threads, 0, stream>>>(x, a, out, rows, cols, gamma);
    check(cudaGetLastError());
}
void centi_residual_backward(const float *a, const float *g, float *da, long rows, int cols, float gamma,
                             cudaStream_t stream) {
    residual_backward<<<grid(rows), Threads, 0, stream>>>(a, g, da, rows, cols, gamma);
    check(cudaGetLastError());
}
void centi_gate_forward(const float *h, float *u, long rows, int cols, cudaStream_t stream) {
    gate_forward<<<grid(rows), Threads, 0, stream>>>(h, u, rows, cols);
    check(cudaGetLastError());
}
void centi_gate_backward(const float *h, const float *g, float *dh, long rows, int cols,
                         cudaStream_t stream) {
    gate_backward<<<grid(rows), Threads, 0, stream>>>(h, g, dh, rows, cols);
    check(cudaGetLastError());
}
