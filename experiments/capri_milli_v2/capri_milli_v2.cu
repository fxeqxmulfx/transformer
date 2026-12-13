// Capri-Milli v2 in one CUDA file: the model, its training and its sampler of capri_milli_v2.py.
//
// The model, the data, the schedule, AdamW with FP32 masters, the CUDA graph of one update and
// the KV-cache sampler follow the Python program. Every matrix product runs in cuBLAS: the linear
// layers, attention's as one batched call over every (window, head) pair, and the sampler's over
// each head's KV cache. Everything else is written out below, forward and backward, for any
// shape: any width that splits into heads of even width, any feed-forward width, context and
// depth. Only training keeps every block's activations, so memory grows with depth by the
// training batch. The same templates build two precisions:
//
//   BF16 (default): weights, table, activations and their gradients in BF16, every product
//     summing in FP32, as in the Python program. RMSNorm, SiLU, softmax and LeRoPE compute in
//     FP32 inside. Attention's scores S and the gradient dP are BF16 between their product and
//     the softmax, as in Transformer Engine's unfused attention; flash attention, which the
//     Python program runs, keeps them FP32. The logits, the loss, the LeRoPE offsets, the SSMax
//     gains, the masters, the weight gradients and the table gradient are FP32.
//   FP32 (--fp32): everything FP32, with exact FP32 products (no TF32), for the float64 check.
//
// Build and run from this directory:
//   nvcc -O3 -std=c++20 -arch=native -o build/capri_milli_v2 capri_milli_v2.cu -lcublas
//   build/capri_milli_v2 [--fp32] [--width D] [--heads H] [--ffn F] [--context C] [--layers L]
//                        [--updates N] [--rate R] [--decay W] [--norms] [--seed S] [--text PATH]
//       train and sample, as the Python file; the shape, length, peak rate and weight decay default
//       to Config's. --norms adds the matrices' RMS to every report.
//   build/capri_milli_v2 --lookup --context 256 [--min-hops N] [--hops H] [--ramp U] [the same options]
//       train on N-Hop Lookup questions instead: of N hops (1) at first, of N to H hops (10) after U
//       updates (half of them; 0: from the start); then score them by hop count, 1 to 10
//   build/capri_milli_v2 --divide [--batch B] [--quotient-first [--learned A]] [the same options]
//       train on (a / b + c) mod 97 instead: windows a, b, c answered by q at c, B (512) an update,
//       drawn from a random half of the triples; score both halves. --quotient-first asks a / b at b
//       of the same windows first, until the share A (1) of the 9,312 pairs is answered
//   build/capri_milli_v2 check DIR [--fp32]
//       one update on the weights in DIR
// compare.py writes DIR and compares both programs with the float64 model.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using bf16 = __nv_bfloat16;

struct Config {
  int vocab = 0;
  int width = 128;
  int heads = 4;
  int ffn = 512;
  int layers = 2;
  int context = 64;
  int updates = 10000;           // the length of training, which the rate schedule spans
  double rate = 3e-3;            // AdamW's peak rate
  double decay = 1e-4;           // AdamW's decoupled weight decay of the table and the matrices
  bool norms = false;            // each report adds the matrices' RMS, as a multiple of the initial one
  float row_eps = 1e-5f;         // RMSNorm of the table rows and of both writes
  float qk_eps = 0x1p-23f;       // RMSNorm of each projected Q and K head
  float rotary_base = 10000.0f;  // band b of a head turns by rotary_base^(-2b/head) * exp(offset b)
};

constexpr int EVERY = 250, BATCH = 32;
constexpr double WARMUP = 0.01, COOLDOWN = 0.10;  // fractions of the updates
constexpr double BETA1 = 0.9, BETA2 = 0.98, ADAM_EPS = 1e-8;
constexpr int SCORE_WINDOWS = 128;  // windows per forward pass when a split is scored
constexpr float E_F = 2.718281828459045f;
constexpr double PI = 3.141592653589793;

#define CUDA(call) check_cuda((call), #call, __LINE__)
#define CUBLAS(call) check_cublas((call), #call, __LINE__)
static void check_cuda(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess) { fprintf(stderr, "line %d: %s: %s\n", line, what, cudaGetErrorString(e)); exit(1); }
}
static void check_cublas(cublasStatus_t s, const char* what, int line) {
  if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "line %d: %s: cuBLAS status %d\n", line, what, int(s)); exit(1); }
}
static unsigned cdiv(size_t a, size_t b) { return unsigned((a + b - 1) / b); }
static std::vector<void*> allocations;  // every device buffer, freed together by free_all
template <typename X> static X* alloc(size_t n) {
  X* p;
  CUDA(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(X)));
  CUDA(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(X)));
  allocations.push_back(p);
  return p;
}
static void free_all() {
  for (void* p : allocations) CUDA(cudaFree(p));
  allocations.clear();
}

/** The rate of update `step` (from 1) of `updates` as a fraction of the peak rate: linear warmup, then a cosine cooldown. */
__host__ __device__ double wsd(int step, int updates) {
  int warmup = int(WARMUP * updates + 0.5) > 1 ? int(WARMUP * updates + 0.5) : 1;
  int cooldown = updates - int(COOLDOWN * updates + 0.5);
  if (step > cooldown) return 0.5 * (1 + cos(PI * (step - cooldown) / (updates - cooldown)));
  return step < warmup ? double(step) / warmup : 1.0;
}

/** Where each parameter sits in the flat FP32 buffers: the decayed table and matrices first. */
struct Layout {
  size_t table = 0, offset = 0, decayed = 0, total = 0;
  std::vector<size_t> qkv, out, up, down, gain;
  explicit Layout(const Config& c) {
    size_t at = 0, d = c.width, H = c.ffn;
    at += size_t(c.vocab) * d;
    for (int b = 0; b < c.layers; ++b) {
      qkv.push_back(at), at += 3 * d * d;
      out.push_back(at), at += d * d;
      up.push_back(at), at += H * d;
      down.push_back(at), at += d * H;
    }
    decayed = offset = at, at += d / c.heads / 2;
    for (int b = 0; b < c.layers; ++b) gain.push_back(at), at += c.heads;
    total = at;
  }
};

struct Dims {
  int d, heads, dh, ctx;  // width, heads, head width, context
  int group;              // lanes per (row, head) in qk_prep and qk_bwd: a power of two, at most 32
  float qk_eps, base;
};

/** Device state of training: the schedule and the loss sums, readable inside a CUDA graph. */
struct State {
  int step, updates;         // updates done, and of how many
  float lr, bc1, bc2_sqrt;   // the current update's rate and AdamW bias corrections
  float loss, total, score;  // this update's loss sum, training-loss total, a split's loss sum
  int quotient;              // of --divide --quotient-first: 1 while the windows ask a b^(-1) at b
};

template <typename T> __device__ __forceinline__ float f32(T x) { return static_cast<float>(x); }
template <typename T> __device__ __forceinline__ T to(float x) { return static_cast<T>(x); }
__device__ __forceinline__ float warp_sum(float s) {
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  return s;
}
__device__ __forceinline__ float warp_max(float s) {
  for (int o = 16; o; o >>= 1) s = fmaxf(s, __shfl_xor_sync(~0u, s, o));
  return s;
}

// ---- Kernels. A warp per row unless said otherwise; blocks of 256 threads.

/** y = rms(x) over rows of n, keeping 1/rms. */
template <typename T>
__global__ void rms_rows(const T* x, T* y, float* rinv, int rows, int n, float eps) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  const T* xr = x + size_t(row) * n;
  float s = 0;
  for (int i = lane; i < n; i += 32) s += f32(xr[i]) * f32(xr[i]);
  float r = 1 / sqrtf(warp_sum(s) / n + eps);
  for (int i = lane; i < n; i += 32) y[size_t(row) * n + i] = to<T>(f32(xr[i]) * r);
  if (lane == 0) rinv[row] = r;
}

/** A write into the residual stream: out = x + gamma * rms(o), keeping 1/rms(o). */
template <typename T>
__global__ void add_rms(const T* x, const T* o, T* out, float* rinv, int rows, int n, float eps, float gamma) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  size_t at = size_t(row) * n;
  float s = 0;
  for (int i = lane; i < n; i += 32) s += f32(o[at + i]) * f32(o[at + i]);
  float r = 1 / sqrtf(warp_sum(s) / n + eps);
  for (int i = lane; i < n; i += 32) out[at + i] = to<T>(f32(x[at + i]) + gamma * (f32(o[at + i]) * r));
  if (lane == 0) rinv[row] = r;
}

/** Backward of gamma * rms(src): out = gamma * r * (g - y * mean(g * y)), y = src * r. */
template <typename G, typename S, typename O>
__global__ void rms_bwd(const G* g, const S* src, const float* rinv, O* out, int rows, int n, float gamma) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  size_t at = size_t(row) * n;
  float r = rinv[row], dot = 0;
  for (int i = lane; i < n; i += 32) dot += f32(g[at + i]) * f32(src[at + i]) * r;
  float mean = warp_sum(dot) / n;
  for (int i = lane; i < n; i += 32) out[at + i] = to<O>(gamma * r * (f32(g[at + i]) - f32(src[at + i]) * r * mean));
}

/** Sum over aligned groups of `width` lanes, a power of two dividing 32. */
__device__ __forceinline__ float group_sum(float s, int width) {
  for (int o = width / 2; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  return s;
}

/** For positions pos0, ..., pos0 + count - 1: the cosine, sine and angle of every LeRoPE band,
    cs[t][b] = (cos, sin, theta), and the SSMax factor ln(min(pos, ctx - 1) + e) / sqrt(dh). */
__global__ void angles(const float* offset, float* cs, float* sm, int pos0, int count, Dims D) {
  int half = D.dh / 2, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * half) return;
  int t = i / half, b = i % half, p = pos0 + t;
  float th = p * (powf(D.base, -2.f * b / D.dh) * expf(offset[b]));
  cs[3 * i] = cosf(th), cs[3 * i + 1] = sinf(th), cs[3 * i + 2] = th;
  if (b == 0) sm[t] = logf(float(min(p, D.ctx - 1)) + E_F) / sqrtf(float(D.dh));
}

/** Q and K of each (row, head), a group of D.group lanes each: lane l takes the bands b = l,
    l + group, ... below dh/2, and band b turns channel b with b + dh/2. RMSNorm, LeRoPE at the
    position of row % window in the angle table, and on Q the SSMax factor times the head's gain.
    With One, the group spans dh/2, so a lane has at most one band, and the compiler knows it. */
template <typename T, bool One>
__global__ void qk_prep(const T* qkv, T* qs, T* kr, float* rq, float* rk, const float* cs, const float* sm,
                        const float* gain, int rows, int window, Dims D) {
  int half = D.dh / 2, g = D.group;
  size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  int item = int(id / g), lane = int(id % g), row = item / D.heads, hh = item % D.heads, t = row % window;
  bool live = item < rows * D.heads;  // dead lanes still take part in the group's sums
  size_t qo = size_t(row) * 3 * D.d + hh * D.dh, oo = size_t(row) * D.d + hh * D.dh;
  float sq = 0, sk = 0;
  for (int b = lane; live && b < half; b = One ? half : b + g) {
    float a1 = f32(qkv[qo + b]), a2 = f32(qkv[qo + b + half]), b1 = f32(qkv[qo + D.d + b]), b2 = f32(qkv[qo + D.d + b + half]);
    sq += a1 * a1 + a2 * a2, sk += b1 * b1 + b2 * b2;
  }
  float r1 = 1 / sqrtf(group_sum(sq, g) / D.dh + D.qk_eps), r2 = 1 / sqrtf(group_sum(sk, g) / D.dh + D.qk_eps);
  if (!live) return;
  float scale = gain[hh] * sm[t];
  for (int b = lane; b < half; b = One ? half : b + g) {
    const float* e = cs + (size_t(t) * half + b) * 3;
    float c = e[0], s = e[1];
    float a1 = f32(qkv[qo + b]) * r1, a2 = f32(qkv[qo + b + half]) * r1;
    float b1 = f32(qkv[qo + D.d + b]) * r2, b2 = f32(qkv[qo + D.d + b + half]) * r2;
    qs[oo + b] = to<T>((a1 * c - a2 * s) * scale), qs[oo + b + half] = to<T>((a2 * c + a1 * s) * scale);
    kr[oo + b] = to<T>(b1 * c - b2 * s), kr[oo + b + half] = to<T>(b2 * c + b1 * s);
  }
  if (lane == 0) rq[item] = r1, rk[item] = r2;
}

/** Backward of qk_prep over training windows. A block's lane groups stride over the (row, head)
    items: dQ and dK go into dqkv, and the offset and gain gradients are summed in the block's
    shared memory, dh/2 + heads floats, then added to doffset and dgain once per block. For each
    item a first pass over the bands sums what the norms' backward needs; a second writes each
    band's gradients, keeping a lane's first band and recomputing others. One as in qk_prep. */
template <typename T, bool One>
__global__ void qk_bwd(const T* qkv, const float* rq, const float* rk, const T* dqs, const T* dkr, T* dqkv, const float* cs,
                       const float* sm, const float* gain, float* doffset, float* dgain, int rows, Dims D) {
  int half = D.dh / 2, g = D.group, items = rows * D.heads, lane = threadIdx.x % g;
  extern __shared__ float sums[];  // the offsets' dh/2 sums, then the gains' heads sums
  for (int i = threadIdx.x; i < half + D.heads; i += blockDim.x) sums[i] = 0;
  __syncthreads();
  struct Band { float a1, a2, y1, y2, g1, g2, dq1, dq2, b1, b2, dk1, dk2, dth; };
  float acc = 0;  // the lane's part of the offset gradient at its first band, b = lane
  // Every lane of a block takes as many rounds, for the group sums: blockDim is a multiple of g.
  for (size_t base = size_t(blockIdx.x) * blockDim.x; base < size_t(items) * g; base += size_t(gridDim.x) * blockDim.x) {
    int item = int((base + threadIdx.x) / g), row = item / D.heads, hh = item % D.heads, t = row % D.ctx;
    bool live = item < items;
    size_t qo = size_t(row) * 3 * D.d + hh * D.dh, oo = size_t(row) * D.d + hh * D.dh;
    float r1 = live ? rq[item] : 0, r2 = live ? rk[item] : 0, scale = live ? gain[hh] * sm[t] : 0;
    auto band = [&](int b) {
      const float* e = cs + (size_t(t) * half + b) * 3;
      float c = e[0], s = e[1];
      Band x;
      x.a1 = f32(qkv[qo + b]) * r1, x.a2 = f32(qkv[qo + b + half]) * r1;
      x.y1 = x.a1 * c - x.a2 * s, x.y2 = x.a2 * c + x.a1 * s, x.g1 = f32(dqs[oo + b]), x.g2 = f32(dqs[oo + b + half]);
      float h1 = x.g1 * scale, h2 = x.g2 * scale;
      x.dq1 = h1 * c + h2 * s, x.dq2 = h2 * c - h1 * s;
      x.b1 = f32(qkv[qo + D.d + b]) * r2, x.b2 = f32(qkv[qo + D.d + b + half]) * r2;
      float z1 = x.b1 * c - x.b2 * s, z2 = x.b2 * c + x.b1 * s, e1 = f32(dkr[oo + b]), e2 = f32(dkr[oo + b + half]);
      x.dk1 = e1 * c + e2 * s, x.dk2 = e2 * c - e1 * s;
      x.dth = (h2 * x.y1 - h1 * x.y2 + e2 * z1 - e1 * z2) * e[2];  // d theta / d offset = theta
      return x;
    };
    float dotq = 0, dotk = 0, dg = 0;
    Band first = live && lane < half ? band(lane) : Band{};
    for (int b = lane; live && b < half; b = One ? half : b + g) {
      Band x = b == lane ? first : band(b);
      if (b == lane) acc += x.dth;
      else atomicAdd(&sums[b], x.dth);
      dotq += x.dq1 * x.a1 + x.dq2 * x.a2, dotk += x.dk1 * x.b1 + x.dk2 * x.b2, dg += x.g1 * x.y1 + x.g2 * x.y2;
    }
    dotq = group_sum(dotq, g) / D.dh, dotk = group_sum(dotk, g) / D.dh, dg = group_sum(dg, g);
    if (live && lane == 0) atomicAdd(&sums[half + hh], dg * sm[t]);
    for (int b = lane; live && b < half; b = One ? half : b + g) {
      Band x = b == lane ? first : band(b);
      dqkv[qo + b] = to<T>((x.dq1 - x.a1 * dotq) * r1), dqkv[qo + b + half] = to<T>((x.dq2 - x.a2 * dotq) * r1);
      dqkv[qo + D.d + b] = to<T>((x.dk1 - x.b1 * dotk) * r2), dqkv[qo + D.d + b + half] = to<T>((x.dk2 - x.b2 * dotk) * r2);
    }
  }
  if (lane < half) atomicAdd(&sums[lane], acc);
  __syncthreads();
  for (int i = threadIdx.x; i < half; i += blockDim.x) atomicAdd(&doffset[i], sums[i]);
  for (int i = threadIdx.x; i < D.heads; i += blockDim.x) atomicAdd(&dgain[i], sums[half + i]);
}

/** Attention runs as batched cuBLAS products over the (window, head) pairs, item w * heads + h,
    with the C x C score matrices of the items stored one after another. */

/** P = softmax of each score row over its keys, computed in FP32, zero beyond them; a warp per
    row of C. Row r keeps the keys j <= r % C, causally, or with filled > 0 the first `filled`,
    the slots of a KV cache. */
template <typename T> __global__ void softmax_rows(const T* S, T* P, int rows, int C, int filled) {
  int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, i = filled > 0 ? filled - 1 : r % C;
  if (r >= rows) return;
  const T* s = S + size_t(r) * C;
  float mx = -INFINITY, sum = 0;
  for (int j = lane; j <= i; j += 32) mx = fmaxf(mx, f32(s[j]));
  mx = warp_max(mx);
  for (int j = lane; j <= i; j += 32) sum += expf(f32(s[j]) - mx);
  sum = warp_sum(sum);
  for (int j = lane; j < C; j += 32) P[size_t(r) * C + j] = to<T>(j <= i ? expf(f32(s[j]) - mx) / sum : 0.f);
}

/** The softmax's backward: dS = P (dP - dO . O), the last product over the head's channels,
    computed in FP32; a warp per row. */
template <typename T>
__global__ void softmax_bwd(const T* P, const T* dP, const T* o, const T* da, T* dS, int rows, Dims D) {
  int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, C = D.ctx;
  if (r >= rows) return;
  int item = r / C, hh = item % D.heads;
  size_t at = (size_t(item / D.heads) * C + r % C) * D.d + hh * D.dh;
  float delta = 0;
  for (int c = lane; c < D.dh; c += 32) delta += f32(da[at + c]) * f32(o[at + c]);
  delta = warp_sum(delta);
  for (int j = lane; j < C; j += 32) dS[size_t(r) * C + j] = to<T>(f32(P[size_t(r) * C + j]) * (f32(dP[size_t(r) * C + j]) - delta));
}

template <typename T> __global__ void silu(const T* u, T* s, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) s[i] = to<T>(f32(u[i]) / (1 + expf(-f32(u[i]))));
}

/** ds becomes du = ds * silu'(u). */
template <typename T> __global__ void silu_bwd(T* ds, const T* u, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = f32(u[i]), sg = 1 / (1 + expf(-x));
  ds[i] = to<T>(f32(ds[i]) * sg * (1 + x * (1 - sg)));
}

template <typename T> __global__ void embed(const T* tn, const int* tokens, T* x, int rows, int d) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size_t(rows) * d) x[i] = tn[size_t(tokens[i / d]) * d + i % d];
}

/** The lookup's backward, summed in FP32. */
template <typename T> __global__ void embed_bwd(const T* dx, const int* tokens, float* dtn, int rows, int d) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size_t(rows) * d) atomicAdd(&dtn[size_t(tokens[i / d]) * d + i % d], f32(dx[i]));
}

/** Cross-entropy of each row's FP32 logits, summed into *loss; with dlogits, also
    (softmax - onehot) / counted, the gradient of the mean over the `counted` rows that have a
    target. A row whose target is negative has none: no loss, and a zero gradient. */
template <typename T>
__global__ void cross_entropy(const float* logits, const int* targets, T* dlogits, float* loss, int rows, int V,
                              int counted) {
  __shared__ float part[8];
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = blockIdx.x * 8 + warp;
  float value = 0;
  if (row < rows && targets[row] < 0) {
    if (dlogits)
      for (int j = lane; j < V; j += 32) dlogits[size_t(row) * V + j] = to<T>(0.f);
  } else if (row < rows) {
    const float* z = logits + size_t(row) * V;
    float mx = -INFINITY, sum = 0;
    for (int j = lane; j < V; j += 32) mx = fmaxf(mx, z[j]);
    mx = warp_max(mx);
    for (int j = lane; j < V; j += 32) sum += expf(z[j] - mx);
    float lse = mx + logf(warp_sum(sum));
    value = lse - z[targets[row]];
    if (dlogits)
      for (int j = lane; j < V; j += 32)
        dlogits[size_t(row) * V + j] = to<T>((expf(z[j] - lse) - (j == targets[row])) / counted);
  }
  if (lane == 0) part[warp] = value;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0;
    for (int w = 0; w < 8; ++w) s += part[w];
    atomicAdd(loss, s);
  }
}

__host__ __device__ uint64_t mix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

/** `windows` training windows at random starts in a text of length n, new for every update. */
__global__ void draw_windows(const uint8_t* text, size_t n, int ctx, int windows, uint64_t seed, const State* st, int* tokens,
                             int* targets) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= windows * ctx) return;
  uint64_t start = mix64(seed ^ mix64(uint64_t(st->step) * windows + r / ctx)) % (n - ctx);
  tokens[r] = text[start + r % ctx], targets[r] = text[start + r % ctx + 1];
}

/** Consecutive windows from text position `first`. */
__global__ void read_windows(const uint8_t* text, size_t first, int rows, int* tokens, int* targets) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < rows) tokens[r] = text[first + r], targets[r] = text[first + r + 1];
}

/** One warp: caps the offsets' gradient at norm 1, advances the schedule, adds the mean loss. */
__global__ void finish_backward(State* st, float* doffset, int bands, int counted, double rate) {
  int lane = threadIdx.x;
  float sq = 0;
  for (int b = lane; b < bands; b += 32) sq += doffset[b] * doffset[b];
  float cap = fmaxf(sqrtf(warp_sum(sq)), 1.f);
  for (int b = lane; b < bands; b += 32) doffset[b] /= cap;
  if (lane == 0) {
    int step = ++st->step;
    st->lr = float(rate * wsd(step, st->updates));
    st->bc1 = float(1 - pow(BETA1, step)), st->bc2_sqrt = float(sqrt(1 - pow(BETA2, step)));
    st->total += st->loss / counted;
  }
}

/** AdamW on the FP32 masters, as PyTorch's, with weight decay `decay` on the first `decayed` entries,
    which are then rounded into the model's own copies. */
template <typename T>
__global__ void adamw(float* p, const float* g, float* m, float* v, T* low, size_t n, size_t decayed, float decay,
                      const State* st) {
  float lr = st->lr, step_size = lr / st->bc1, bc2 = st->bc2_sqrt;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    float x = p[i], gi = g[i];
    if (i < decayed) x *= 1 - lr * decay;
    float mi = m[i] + float(1 - BETA1) * (gi - m[i]), vi = float(BETA2) * v[i] + float(1 - BETA2) * gi * gi;
    x -= step_size * mi / (sqrtf(vi) / bc2 + float(ADAM_EPS));
    p[i] = x, m[i] = mi, v[i] = vi;
    if (i < decayed) low[i] = to<T>(x);
  }
}

template <typename T> __global__ void round_into(const float* p, T* low, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) low[i] = to<T>(p[i]);
}

// ---- The model and its training.

/** What a block writes besides the stream, for up to some number of windows: the activations that
    its backward pass reads, and the pointer arrays of its batched attention, item w * heads + h. */
template <typename T> struct Activations {
  T *x1, *qkv, *qs, *kr, *a, *o, *u, *s, *f, *P;  // P: attention's probabilities
  float *rq, *rk, *ro, *rf;                       // 1/rms of each Q and K head and of both writes
  void **Qp, **Kp, **Vp, **Op, **Pp;
};

template <typename T>
struct Model {
  static constexpr cudaDataType TT = std::is_same_v<T, bf16> ? CUDA_R_16BF : CUDA_R_32F;
  Config c;
  Layout L;
  int train_windows, score_windows;
  float gamma;
  Dims D;
  cudaStream_t stream;
  cublasHandle_t blas;
  float *master, *grad, *m1, *m2;  // flat FP32 buffers in Layout order
  T* low;                          // the table and the matrices as the model reads them
  State* state;
  T *tn, *dlogits, *cache;
  float *rt, *dtn, *logits, *cs, *smt;  // cs, smt: LeRoPE angles and SSMax factors by position
  int *tokens, *targets;
  std::vector<T*> xs;                 // in training, the stream before each block and after the last
  std::vector<Activations<T>> saved;  // in training, what each block keeps for the backward pass
  T* ys[2];                           // in scoring and sampling, which keep nothing, the stream, alternating
  Activations<T> scratch;             // and the buffers that every block there shares
  T *S, *dP, *dS;                     // scores, the gradients of P and of the scores, one block at a time
  void **Sp, **dPp, **dSp, **dOp, **dQp, **dKp, **dVp;
  T *dx, *dqkv, *dqs, *dkr, *da, *dout, *ds, *df;

  /** A model that trains on `train_windows` windows at a time and scores `score_windows`. */
  Model(const Config& cfg, int train_windows, int score_windows)
      : c(cfg), L(cfg), train_windows(train_windows), score_windows(score_windows) {
    gamma = float(1 / std::sqrt(2.0 * c.layers));
    if (c.width < 2 || c.heads < 1 || c.width % (2 * c.heads) || c.ffn < 1 || c.context < 1 || c.layers < 1) {
      fprintf(stderr, "unsupported shape: the width must split into heads of even width\n");
      exit(1);
    }
    int group = 1;
    while (group < c.width / c.heads / 2 && group < 32) group *= 2;
    D = {c.width, c.heads, c.width / c.heads, c.context, group, c.qk_eps, c.rotary_base};
    size_t R = size_t(train_windows) * c.context, Rs = size_t(score_windows) * c.context, Rmax = std::max(R, Rs);
    size_t d = c.width, H = c.ffn, V = c.vocab, h = c.heads, C = c.context;
    CUDA(cudaStreamCreate(&stream));
    CUBLAS(cublasCreate(&blas));
    CUBLAS(cublasSetStream(blas, stream));
    CUBLAS(cublasSetWorkspace(blas, alloc<char>(32 << 20), 32 << 20));
    master = alloc<float>(L.total), grad = alloc<float>(L.total), m1 = alloc<float>(L.total), m2 = alloc<float>(L.total);
    low = alloc<T>(L.decayed), state = alloc<State>(1);
    tn = alloc<T>(V * d), rt = alloc<float>(V), dtn = alloc<float>(V * d);
    tokens = alloc<int>(Rmax), targets = alloc<int>(Rmax), logits = alloc<float>(Rmax * V), dlogits = alloc<T>(R * V);
    for (int b = 0; b <= c.layers; ++b) xs.push_back(alloc<T>(R * d));
    for (int b = 0; b < c.layers; ++b) saved.push_back(activations(train_windows));
    ys[0] = alloc<T>(Rs * d), ys[1] = alloc<T>(Rs * d);
    scratch = activations(score_windows);
    dx = alloc<T>(R * d), dqkv = alloc<T>(R * 3 * d), dqs = alloc<T>(R * d), dkr = alloc<T>(R * d);
    da = alloc<T>(R * d), dout = alloc<T>(R * d), ds = alloc<T>(R * H), df = alloc<T>(R * d);
    cache = alloc<T>(c.layers * 2 * h * C * D.dh), cs = alloc<float>(C * D.dh / 2 * 3), smt = alloc<float>(C);
    S = alloc<T>(Rmax * h * C), dP = alloc<T>(R * h * C), dS = alloc<T>(R * h * C);
    size_t row = C * d, row3 = C * 3 * d, item = C * C;  // per window
    Sp = pointers(S, std::max(train_windows, score_windows), h * item, item);
    dPp = pointers(dP, train_windows, h * item, item), dSp = pointers(dS, train_windows, h * item, item);
    dOp = pointers(da, train_windows, row, D.dh), dQp = pointers(dqs, train_windows, row, D.dh);
    dKp = pointers(dkr, train_windows, row, D.dh), dVp = pointers(dqkv + 2 * d, train_windows, row3, D.dh);
  }
  /** The buffers of a block over `windows` windows. */
  Activations<T> activations(int windows) {
    size_t R = size_t(windows) * c.context, d = c.width, H = c.ffn, h = c.heads, C = c.context;
    Activations<T> v;
    v.x1 = alloc<T>(R * d), v.qkv = alloc<T>(R * 3 * d), v.qs = alloc<T>(R * d), v.kr = alloc<T>(R * d);
    v.a = alloc<T>(R * d), v.o = alloc<T>(R * d), v.u = alloc<T>(R * H), v.s = alloc<T>(R * H), v.f = alloc<T>(R * d);
    v.P = alloc<T>(R * h * C), v.rq = alloc<float>(R * h), v.rk = alloc<float>(R * h);
    v.ro = alloc<float>(R), v.rf = alloc<float>(R);
    v.Qp = pointers(v.qs, windows, C * d, D.dh), v.Kp = pointers(v.kr, windows, C * d, D.dh);
    v.Vp = pointers(v.qkv + 2 * d, windows, C * 3 * d, D.dh), v.Op = pointers(v.a, windows, C * d, D.dh);
    v.Pp = pointers(v.P, windows, h * C * C, C * C);
    return v;
  }
  ~Model() {
    CUDA(cudaStreamSynchronize(stream));
    CUBLAS(cublasDestroy(blas));
    CUDA(cudaStreamDestroy(stream));
  }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  T* w(size_t at) { return low + at; }
  /** A device array of the address of each (window, head) item: base + w * window + h * head. */
  template <typename X> void** pointers(X* base, int windows, size_t window, size_t head) {
    std::vector<void*> p;
    for (int w = 0; w < windows; ++w)
      for (int hh = 0; hh < c.heads; ++hh) p.push_back(base + w * window + hh * head);
    void** dev = alloc<void*>(p.size());
    CUDA(cudaMemcpy(dev, p.data(), p.size() * sizeof(void*), cudaMemcpyHostToDevice));
    return dev;
  }
  /** The same product, op(A) op(B), for each (window, head) item, as gemm reads it. */
  void batched(bool ta, bool tb, int M, int N, int K, const void* const* A, cudaDataType at, int lda,
               const void* const* B, cudaDataType bt, int ldb, void* const* Cm, cudaDataType ct, int ldc, int items) {
    float alpha = 1, beta = 0;
    CUBLAS(cublasGemmBatchedEx(blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, bt,
                               ldb, A, at, lda, &beta, Cm, ct, ldc, items, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  /** The same product for `items` items, operand X of item i at X + i * sX. */
  void strided(bool ta, bool tb, int M, int N, int K, const T* A, int lda, long long sa, const T* B, int ldb, long long sb,
               T* Cm, int ldc, long long sc, int items) {
    float alpha = 1, beta = 0;
    CUBLAS(cublasGemmStridedBatchedEx(blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B,
                                      TT, ldb, sb, A, TT, lda, sa, &beta, Cm, TT, ldc, sc, items, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT));
  }
  /** Causal attention of a block over whole windows: S = Q K^T, P = softmax, O = P V. */
  void attend(Activations<T>& v, int rows) {
    int C = c.context, items = rows / C * c.heads, d = c.width;
    batched(false, true, C, C, D.dh, v.Qp, TT, d, v.Kp, TT, d, Sp, TT, C, items);
    softmax_rows<<<cdiv(size_t(items) * C, 8), 256, 0, stream>>>(S, v.P, items * C, C, 0);
    batched(false, false, C, D.dh, C, v.Pp, TT, C, v.Vp, TT, 3 * d, v.Op, TT, d, items);
  }
  /** Its backward, from dO in da: dP = dO V^T, dS, then dQ = dS K, dK = dS^T Q and dV = P^T dO. */
  void attend_bwd(Activations<T>& v, int rows) {
    int C = c.context, items = rows / C * c.heads, d = c.width;
    batched(false, true, C, C, D.dh, dOp, TT, d, v.Vp, TT, 3 * d, dPp, TT, C, items);
    softmax_bwd<<<cdiv(size_t(items) * C, 8), 256, 0, stream>>>(v.P, dP, v.a, da, dS, items * C, D);
    batched(false, false, C, D.dh, C, dSp, TT, C, v.Kp, TT, d, dQp, TT, d, items);
    batched(true, false, C, D.dh, C, dSp, TT, C, v.Qp, TT, d, dKp, TT, d, items);
    batched(true, false, C, D.dh, C, v.Pp, TT, C, dOp, TT, d, dVp, TT, 3 * d, items);
  }
  /** The sampler's attention in block b at position t, one row: its key and value fill slot
      t mod C of the block's KV cache, then each head's query attends to the filled slots, with a
      product over the heads each way. */
  void attend_cache(int b, Activations<T>& v, int t) {
    int C = c.context, h = c.heads, dh = D.dh, filled = std::min(t + 1, C);
    long long head = (long long)C * dh;
    T *K = cache + size_t(b) * 2 * h * head, *Vc = K + h * head;
    size_t pitch = head * sizeof(T), piece = dh * sizeof(T);
    CUDA(cudaMemcpy2DAsync(K + (t % C) * dh, pitch, v.kr, piece, piece, h, cudaMemcpyDeviceToDevice, stream));
    CUDA(cudaMemcpy2DAsync(Vc + (t % C) * dh, pitch, v.qkv + 2 * c.width, piece, piece, h, cudaMemcpyDeviceToDevice, stream));
    strided(false, true, 1, filled, dh, v.qs, dh, dh, K, dh, head, S, C, C, h);
    softmax_rows<<<cdiv(h, 8), 256, 0, stream>>>(S, v.P, h, C, filled);
    strided(false, false, 1, dh, filled, v.P, C, C, Vc, dh, head, v.a, dh, dh, h);
  }
  /** Q and K of every row of block b, at positions pos0 + row % window. */
  void prepare_qk(Activations<T>& v, int b, int rows, int window, int pos0) {
    angles<<<cdiv(size_t(window) * D.dh / 2, 256), 256, 0, stream>>>(master + L.offset, cs, smt, pos0, window, D);
    auto kernel = one_band() ? qk_prep<T, true> : qk_prep<T, false>;
    kernel<<<cdiv(size_t(rows) * c.heads * D.group, 256), 256, 0, stream>>>(v.qkv, v.qs, v.kr, v.rq, v.rk, cs, smt,
                                                                           master + L.gain[b], rows, window, D);
  }
  /** Whether a lane group spans a head's dh/2 bands, so that each lane has at most one. */
  bool one_band() const { return D.group >= D.dh / 2; }
  float* g(size_t at) { return grad + at; }

  /** Row-major C[M, N] = op(A)[M, K] op(B)[K, N] + beta C, summed in FP32. */
  void gemm(bool ta, bool tb, int M, int N, int K, const void* A, cudaDataType at, int lda, const void* B,
            cudaDataType bt, int ldb, void* Cm, cudaDataType ct, int ldc, float beta) {
    float alpha = 1;
    CUBLAS(cublasGemmEx(blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, bt,
                        ldb, A, at, lda, &beta, Cm, ct, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  /** Y[rows, out] = X[rows, in] W[out, in]^T */
  void linear(const T* X, const T* W, T* Y, int rows, int in, int out) { gemm(false, true, rows, out, in, X, TT, in, W, TT, in, Y, TT, out, 0); }
  /** dX[rows, in] = dY[rows, out] W[out, in] + beta dX */
  void linear_dx(const T* dY, const T* W, T* dX, int rows, int in, int out, float beta) {
    gemm(false, false, rows, in, out, dY, TT, out, W, TT, in, dX, TT, in, beta);
  }
  /** dW[out, in] += dY[rows, out]^T X[rows, in], in FP32 */
  void linear_dw(const T* dY, const T* X, float* dW, int rows, int in, int out) {
    gemm(true, false, out, in, rows, dY, TT, out, X, TT, in, dW, CUDA_R_32F, in, 1);
  }

  void load(const std::vector<float>& params) {
    CUDA(cudaMemcpy(master, params.data(), L.total * sizeof(float), cudaMemcpyHostToDevice));
    round_into<<<cdiv(L.decayed, 256), 256, 0, stream>>>(master, low, L.decayed);
    CUDA(cudaMemsetAsync(m1, 0, L.total * sizeof(float), stream));
    CUDA(cudaMemsetAsync(m2, 0, L.total * sizeof(float), stream));
    CUDA(cudaMemsetAsync(state, 0, sizeof(State), stream));
    CUDA(cudaMemcpyAsync(&state->updates, &c.updates, sizeof(int), cudaMemcpyHostToDevice, stream));
  }
  State read_state() {
    State st;
    CUDA(cudaMemcpyAsync(&st, state, sizeof(State), cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    return st;
  }

  /** The table normalized for lookup and classifier. */
  void normalize_table() { rms_rows<<<cdiv(c.vocab, 8), 256, 0, stream>>>(w(L.table), tn, rt, c.vocab, c.width, c.row_eps); }

  /** The rest of block b from stream x after attention wrote v.a: Out, the write, the feed-forward
      write into stream y. */
  void finish_block(Activations<T>& v, int b, const T* x, T* y, int rows) {
    int d = c.width, H = c.ffn;
    linear(v.a, w(L.out[b]), v.o, rows, d, d);
    add_rms<<<cdiv(rows, 8), 256, 0, stream>>>(x, v.o, v.x1, v.ro, rows, d, c.row_eps, gamma);
    linear(v.x1, w(L.up[b]), v.u, rows, d, H);
    silu<<<cdiv(size_t(rows) * H, 256), 256, 0, stream>>>(v.u, v.s, size_t(rows) * H);
    linear(v.s, w(L.down[b]), v.f, rows, H, d);
    add_rms<<<cdiv(rows, 8), 256, 0, stream>>>(v.x1, v.f, y, v.rf, rows, d, c.row_eps, gamma);
  }

  /** Logits and losses of the windows in tokens/targets, `counted` rows of which have a target; with
      `train`, also the logits' gradient and every block's activations for the backward pass. */
  void forward(int rows, int counted, float* loss, bool train) {
    int d = c.width, V = c.vocab;
    normalize_table();
    T* x = train ? xs[0] : ys[0];
    embed<<<cdiv(size_t(rows) * d, 256), 256, 0, stream>>>(tn, tokens, x, rows, d);
    for (int b = 0; b < c.layers; ++b) {
      Activations<T>& v = train ? saved[b] : scratch;
      T* y = train ? xs[b + 1] : ys[(b + 1) % 2];
      linear(x, w(L.qkv[b]), v.qkv, rows, d, 3 * d);
      prepare_qk(v, b, rows, c.context, 0);
      attend(v, rows);
      finish_block(v, b, x, y, rows);
      x = y;
    }
    gemm(false, true, rows, V, d, x, TT, d, tn, TT, d, logits, CUDA_R_32F, V, 0);
    cross_entropy<<<cdiv(rows, 8), 256, 0, stream>>>(logits, targets, train ? dlogits : (T*)nullptr, loss, rows, V,
                                                      counted);
  }

  void backward(int rows) {
    int d = c.width, H = c.ffn, V = c.vocab;
    size_t sums = (D.dh / 2 + c.heads) * sizeof(float);  // qk_bwd's shared memory
    gemm(false, false, rows, d, V, dlogits, TT, V, tn, TT, d, dx, TT, d, 0);
    gemm(true, false, V, d, rows, dlogits, TT, V, xs[c.layers], TT, d, dtn, CUDA_R_32F, d, 0);
    for (int b = c.layers - 1; b >= 0; --b) {  // dx holds the gradient of xs[b + 1]
      Activations<T>& v = saved[b];
      rms_bwd<<<cdiv(rows, 8), 256, 0, stream>>>(dx, v.f, v.rf, df, rows, d, gamma);
      linear_dx(df, w(L.down[b]), ds, rows, H, d, 0);
      linear_dw(df, v.s, g(L.down[b]), rows, H, d);
      silu_bwd<<<cdiv(size_t(rows) * H, 256), 256, 0, stream>>>(ds, v.u, size_t(rows) * H);
      linear_dw(ds, v.x1, g(L.up[b]), rows, d, H);
      linear_dx(ds, w(L.up[b]), dx, rows, d, H, 1);
      rms_bwd<<<cdiv(rows, 8), 256, 0, stream>>>(dx, v.o, v.ro, dout, rows, d, gamma);
      linear_dx(dout, w(L.out[b]), da, rows, d, d, 0);
      linear_dw(dout, v.a, g(L.out[b]), rows, d, d);
      attend_bwd(v, rows);
      auto kernel = one_band() ? qk_bwd<T, true> : qk_bwd<T, false>;
      kernel<<<std::min(cdiv(size_t(rows) * c.heads * D.group, 256), 128u), 256, sums, stream>>>(
          v.qkv, v.rq, v.rk, dqs, dkr, dqkv, cs, smt, master + L.gain[b], g(L.offset), g(L.gain[b]), rows, D);
      linear_dw(dqkv, xs[b], g(L.qkv[b]), rows, d, 3 * d);
      linear_dx(dqkv, w(L.qkv[b]), dx, rows, d, 3 * d, 1);
    }
    embed_bwd<<<cdiv(size_t(rows) * d, 256), 256, 0, stream>>>(dx, tokens, dtn, rows, d);
    rms_bwd<<<cdiv(V, 8), 256, 0, stream>>>(dtn, w(L.table), rt, g(L.table), V, d, 1.f);
  }

  void optimize(int counted) {
    finish_backward<<<1, 32, 0, stream>>>(state, g(L.offset), D.dh / 2, counted, c.rate);
    adamw<<<cdiv(L.total, 256), 256, 0, stream>>>(master, grad, m1, m2, low, L.total, L.decayed, float(c.decay), state);
  }

  /** One AdamW update on the train_windows windows that `draw` writes into tokens and targets,
      `counted` rows with a target: capturable, all on the device. */
  template <typename Draw> void update(Draw draw, int counted) {
    int rows = train_windows * c.context;
    CUDA(cudaMemsetAsync(grad, 0, L.total * sizeof(float), stream));
    CUDA(cudaMemsetAsync(&state->loss, 0, sizeof(float), stream));
    draw();
    forward(rows, counted, &state->loss, true);
    backward(rows);
    optimize(counted);
  }

  /** Mean loss in nats per character of a text read in consecutive windows. */
  double score(const uint8_t* text, size_t len) {
    size_t windows = (len - 1) / c.context;
    CUDA(cudaMemsetAsync(&state->score, 0, sizeof(float), stream));
    for (size_t w0 = 0; w0 < windows; w0 += SCORE_WINDOWS) {
      int rows = int(std::min<size_t>(SCORE_WINDOWS, windows - w0)) * c.context;
      read_windows<<<cdiv(rows, 256), 256, 0, stream>>>(text, w0 * c.context, rows, tokens, targets);
      forward(rows, rows, &state->score, false);
    }
    return read_state().score / double(windows * c.context);
  }

  /** Logits after `token` at position t, each block reading and filling its KV cache. */
  std::vector<float> step(int token, int t) {
    int d = c.width, V = c.vocab;
    CUDA(cudaMemcpyAsync(tokens, &token, sizeof(int), cudaMemcpyHostToDevice, stream));
    T* x = ys[0];
    embed<<<cdiv(d, 256), 256, 0, stream>>>(tn, tokens, x, 1, d);
    for (int b = 0; b < c.layers; ++b) {
      T* y = ys[(b + 1) % 2];
      linear(x, w(L.qkv[b]), scratch.qkv, 1, d, 3 * d);
      prepare_qk(scratch, b, 1, 1, t);
      attend_cache(b, scratch, t);
      finish_block(scratch, b, x, y, 1);
      x = y;
    }
    gemm(false, true, 1, V, d, x, TT, d, tn, TT, d, logits, CUDA_R_32F, V, 0);
    std::vector<float> z(V);
    CUDA(cudaMemcpyAsync(z.data(), logits, V * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    return z;
  }

  /** Empties the KV caches before a text is stepped through. */
  void start_steps() {
    CUDA(cudaMemsetAsync(cache, 0, size_t(c.layers) * 2 * c.heads * c.context * D.dh * sizeof(T), stream));
    normalize_table();
  }

  /** `n` characters drawn after a newline, through the KV cache. */
  std::string sample(const std::vector<uint8_t>& chars, int n, uint64_t seed) {
    start_steps();
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0, 1);
    int token = int(std::find(chars.begin(), chars.end(), '\n') - chars.begin());
    std::string text(1, '\n');
    for (int t = 0; t < n; ++t) {
      std::vector<float> z = step(token, t);
      double mx = *std::max_element(z.begin(), z.end()), sum = 0, u = uniform(rng);
      for (float zi : z) sum += std::exp(zi - mx);
      for (token = 0; token < int(z.size()) - 1 && (u -= std::exp(z[token] - mx) / sum) > 0; ++token) {}
      text += char(chars[token]);
    }
    return text;
  }
};

/** Capri-Initialization v1: N(0, 1/fan-in) for the table and the matrices, offsets 0, gains 1.
    In BF16 the masters start as BF16 values, as in the Python program. */
static std::vector<float> initial(const Layout& L, const Config& c, uint64_t seed, bool bf16_values) {
  std::vector<float> p(L.total, 0.f);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> normal(0, 1);
  auto draw = [&](size_t at, size_t n, double fan_in) {
    for (size_t i = 0; i < n; ++i) p[at + i] = float(normal(rng) / std::sqrt(fan_in));
  };
  size_t d = c.width, H = c.ffn;
  draw(L.table, c.vocab * d, d);
  for (int b = 0; b < c.layers; ++b)
    draw(L.qkv[b], 3 * d * d, d), draw(L.out[b], d * d, d), draw(L.up[b], H * d, d), draw(L.down[b], d * H, H);
  for (int b = 0; b < c.layers; ++b) std::fill_n(p.begin() + L.gain[b], c.heads, 1.f);
  if (bf16_values)
    for (size_t i = 0; i < L.decayed; ++i) p[i] = __bfloat162float(__float2bfloat16(p[i]));
  return p;
}

template <typename X> static std::vector<X> read_vector(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
  std::vector<X> v(bytes.size() / sizeof(X));
  std::copy(bytes.begin(), bytes.begin() + v.size() * sizeof(X), reinterpret_cast<char*>(v.data()));
  return v;
}
template <typename X> static void write_vector(const std::string& path, const X* data, size_t n) {
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data), n * sizeof(X));
}
template <typename X> static std::vector<X> download(const X* p, size_t n) {
  std::vector<X> v(n);
  CUDA(cudaMemcpy(v.data(), p, n * sizeof(X), cudaMemcpyDeviceToHost));
  return v;
}

static std::string fixed(double x) {
  char s[32];
  snprintf(s, sizeof s, "%.4f", x);
  return s;
}

/** The RMS of each kind of matrix, over every block, and of the table, as multiples of the initial
    1/sqrt(fan-in). */
template <typename T> static std::string norms(const Model<T>& model) {
  const Config& c = model.c;
  const Layout& L = model.L;
  std::vector<float> p = download(model.master, L.total);
  auto rms = [&](const std::vector<size_t>& at, size_t n) {
    double sq = 0;
    for (size_t a : at)
      for (size_t i = a; i < a + n; ++i) sq += double(p[i]) * p[i];
    return std::sqrt(sq / double(n * at.size()));
  };
  size_t d = c.width, H = c.ffn;
  return "rms/init table " + fixed(rms({L.table}, c.vocab * d) * std::sqrt(d)) +
         " qkv " + fixed(rms(L.qkv, 3 * d * d) * std::sqrt(d)) + " out " + fixed(rms(L.out, d * d) * std::sqrt(d)) +
         " up " + fixed(rms(L.up, H * d) * std::sqrt(d)) + " down " + fixed(rms(L.down, d * H) * std::sqrt(H));
}

/** c.updates updates on the windows that `draw` writes, `counted` rows of them with a target, replayed
    as one CUDA graph; every EVERY updates, the mean training loss and what `report` returns. */
template <typename T, typename Draw, typename Report>
static void run(Model<T>& model, int counted, Draw draw, Report report) {
  auto start = std::chrono::steady_clock::now();
  model.update(draw, counted);  // the first update runs eagerly, so cuBLAS picks its kernels before the capture
  cudaGraph_t graph;
  cudaGraphExec_t replay;
  CUDA(cudaStreamBeginCapture(model.stream, cudaStreamCaptureModeGlobal));
  model.update(draw, counted);
  CUDA(cudaStreamEndCapture(model.stream, &graph));
  CUDA(cudaGraphInstantiate(&replay, graph, 0));
  for (int step = 2; step <= model.c.updates; ++step) {
    CUDA(cudaGraphLaunch(replay, model.stream));
    if (step % EVERY == 0) {
      State st = model.read_state();
      double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::string scores = report();
      if (model.c.norms) scores += "  " + norms(model);
      printf("%6d  train %.4f  %s  %6.1f s\n", step, st.total / EVERY, scores.c_str(), seconds);
      fflush(stdout);
      CUDA(cudaMemsetAsync(&model.state->total, 0, sizeof(float), model.stream));
    }
  }
  CUDA(cudaGraphExecDestroy(replay));
  CUDA(cudaGraphDestroy(graph));
}

template <typename T> static void train(Config c, const std::string& path, uint64_t seed) {
  std::vector<uint8_t> bytes = read_vector<uint8_t>(path), chars = bytes, data(bytes.size());
  std::sort(chars.begin(), chars.end());
  chars.erase(std::unique(chars.begin(), chars.end()), chars.end());
  std::array<uint8_t, 256> index{};
  for (size_t i = 0; i < chars.size(); ++i) index[chars[i]] = uint8_t(i);
  for (size_t i = 0; i < bytes.size(); ++i) data[i] = index[bytes[i]];
  c.vocab = int(chars.size());
  size_t n = data.size(), valid = n * 9 / 10, test = n * 19 / 20;
  uint8_t* text = alloc<uint8_t>(n);
  CUDA(cudaMemcpy(text, data.data(), n, cudaMemcpyHostToDevice));
  Model<T> model(c, BATCH, SCORE_WINDOWS);
  model.load(initial(model.L, c, seed, std::is_same_v<T, bf16>));
  int rows = BATCH * c.context;
  run(model, rows, [&] {
    draw_windows<<<cdiv(rows, 256), 256, 0, model.stream>>>(text, valid, c.context, BATCH, seed, model.state, model.tokens,
                                                           model.targets);
  }, [&] { return "valid " + fixed(model.score(text + valid, test - valid)); });
  printf("test %.4f\n%s\n", model.score(text + test, n - test), model.sample(chars, 500, seed).c_str());
}

// N-Hop Lookup (stress_tests_for_gpt.md): TABLES tables of POOL rows, table t mapping pool t of
// fictional names onto pool t + 1, then questions: a hop count n and a name of pool 0, answered
// at the name by the name that n lookups reach. Tokens: the names, the bar that opens a table,
// and BAR + n for "n hops".
constexpr int NAMES = 60, POOL = 5, TABLES = 10, BAR = NAMES, LOOKUP_VOCAB = NAMES + 1 + TABLES;
constexpr int TABLE_TOKENS = TABLES * (1 + 2 * POOL);
constexpr uint64_t VALID_SEED = 0x76616c6964, TEST_SEED = 0x74657374;  // questions shared by every run

__device__ int below(uint64_t& s, int n) { return int(mix64(++s) % n); }

/** Lookup windows, a thread each, from `seed` and counter (*step or 0) * windows + first + w:
    pools of distinct names in random order, key i of pool t mapping to name i of pool t + 1,
    each table printed as a bar and its rows in a fresh random order, then questions to the end,
    of `fewest` to `hops` hops. In training (st given) the most hops asked rise from `fewest` to
    `hops` over the first `ramp` updates, or start there if ramp is 0. Only the questions' names
    have targets. */
__global__ void draw_lookups(int ctx, int windows, int fewest, int hops, int ramp, uint64_t seed, const State* st,
                             size_t first, int* tokens, int* targets) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= windows) return;
  uint64_t s = mix64(seed ^ mix64((st ? uint64_t(st->step) : 0) * windows + first + w));
  int span = hops - fewest + 1;  // the hop counts asked once the ramp is done
  int most = st && ramp > 0 ? min(hops, fewest + int(int64_t(st->step) * span / ramp)) : hops;
  uint8_t name[NAMES], next[NAMES], row[POOL];
  for (int i = 0; i < NAMES; ++i) name[i] = uint8_t(i);
  for (int i = 0; i < (TABLES + 1) * POOL; ++i) {  // a partial Fisher-Yates shuffle: pool p is name[p * POOL, ...]
    int j = i + below(s, NAMES - i);
    uint8_t x = name[i];
    name[i] = name[j], name[j] = x;
  }
  int *tok = tokens + size_t(w) * ctx, *tgt = targets + size_t(w) * ctx, at = 0;
  for (int t = 0; t < TABLES; ++t) {
    for (int i = 0; i < POOL; ++i) {
      int j = below(s, i + 1);
      row[i] = row[j], row[j] = uint8_t(i);
    }
    tok[at] = BAR, tgt[at++] = -1;
    for (int r = 0; r < POOL; ++r) {
      int key = name[t * POOL + row[r]], value = name[(t + 1) * POOL + row[r]];
      next[key] = uint8_t(value);
      tok[at] = key, tgt[at++] = -1, tok[at] = value, tgt[at++] = -1;
    }
  }
  if ((ctx - at) % 2) tok[at] = BAR, tgt[at++] = -1;
  while (at < ctx) {
    int n = fewest + below(s, most - fewest + 1), x = name[below(s, POOL)], y = x;
    for (int k = 0; k < n; ++k) y = next[y];
    tok[at] = BAR + n, tgt[at++] = -1, tok[at] = x, tgt[at++] = y;
  }
}

/** For each hop count n, the questions whose largest logit (the first, on ties) is the target,
    into hits[2n], and all questions, into hits[2n + 1]. A question's hop count is its first token. */
__global__ void lookup_hits(const float* logits, const int* tokens, const int* targets, int rows, int V, int* hits) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (row >= rows || targets[row] < 0) return;
  const float* z = logits + size_t(row) * V;
  float best = -INFINITY;
  int arg = V;
  for (int j = lane; j < V; j += 32)
    if (z[j] > best) best = z[j], arg = j;
  for (int o = 16; o; o >>= 1) {
    float b = __shfl_xor_sync(~0u, best, o);
    int a = __shfl_xor_sync(~0u, arg, o);
    if (b > best || (b == best && a < arg)) best = b, arg = a;
  }
  int n = tokens[row - 1] - BAR;
  if (lane == 0) atomicAdd(&hits[2 * n], arg == targets[row]), atomicAdd(&hits[2 * n + 1], 1);
}

/** Loss per question, and lookup_hits' counts in `counts`, on `windows` lookup windows from `seed`. */
template <typename T>
static double lookup_score(Model<T>& m, int windows, int fewest, int hops, uint64_t seed, int* hits,
                           std::vector<int>& counts) {
  int questions = (m.c.context - TABLE_TOKENS) / 2;
  CUDA(cudaMemsetAsync(&m.state->score, 0, sizeof(float), m.stream));
  CUDA(cudaMemsetAsync(hits, 0, 2 * (TABLES + 1) * sizeof(int), m.stream));
  for (int w0 = 0; w0 < windows; w0 += SCORE_WINDOWS) {
    int count = std::min(SCORE_WINDOWS, windows - w0), rows = count * m.c.context;
    draw_lookups<<<cdiv(count, 32), 32, 0, m.stream>>>(m.c.context, count, fewest, hops, 0, seed, nullptr, w0, m.tokens,
                                                       m.targets);
    m.forward(rows, count * questions, &m.state->score, false);
    lookup_hits<<<cdiv(size_t(rows) * 32, 256), 256, 0, m.stream>>>(m.logits, m.tokens, m.targets, rows, m.c.vocab, hits);
  }
  double loss = m.read_state().score / (double(windows) * questions);
  counts = download(hits, 2 * (TABLES + 1));
  return loss;
}

/** N-Hop Lookup on fresh windows for every update, of `fewest` to `hops` hops; every EVERY updates,
    the loss and accuracy on 1,024 validation windows of as many hops; at the end, accuracy by hop
    count, 1 to TABLES, on 8,192 test windows. */
template <typename T> static void train_lookup(Config c, int fewest, int hops, int ramp, uint64_t seed) {
  int questions = (c.context - TABLE_TOKENS) / 2;
  if (questions < 1 || fewest < 1 || hops < fewest || hops > TABLES) {
    fprintf(stderr, "N-Hop Lookup needs a context of at least %d and 1 <= fewest <= most <= %d hops\n", TABLE_TOKENS + 2,
            TABLES);
    exit(1);
  }
  if (ramp < 0) ramp = c.updates / 2;
  c.vocab = LOOKUP_VOCAB;
  Model<T> model(c, BATCH, SCORE_WINDOWS);
  model.load(initial(model.L, c, seed, std::is_same_v<T, bf16>));
  int* hits = alloc<int>(2 * (TABLES + 1));
  std::vector<int> counts;
  auto share = [&](int from, int to) {  // of the questions with from..to hops, the share answered
    int hit = 0, all = 0;
    for (int n = from; n <= to; ++n) hit += counts[2 * n], all += counts[2 * n + 1];
    return double(hit) / all;
  };
  run(model, BATCH * questions, [&] {
    draw_lookups<<<cdiv(BATCH, 32), 32, 0, model.stream>>>(c.context, BATCH, fewest, hops, ramp, seed, model.state, 0,
                                                           model.tokens, model.targets);
  }, [&] {
    double loss = lookup_score(model, 1024, fewest, hops, VALID_SEED, hits, counts);
    return "valid " + fixed(loss) + "  accuracy " + fixed(share(fewest, hops));
  });
  printf("test %.4f\n", lookup_score(model, 8192, 1, TABLES, TEST_SEED, hits, counts));
  for (int n = 1; n <= TABLES; ++n) printf("hops %2d  accuracy %.4f  of %d\n", n, share(n, n), counts[2 * n + 1]);
}

// (a / b + c) mod 97: every triple with b != 0 is a window of three tokens, a, b and c, answered at
// c by q = a b^(-1) + c mod 97. A seeded shuffle splits the 903,264 triples into two halves:
// training draws windows from the first, with replacement, and the second is held out. With
// --quotient-first, training asks first a b^(-1) at b of the same windows, an answer that causal
// attention keeps blind to c, until the model answers the share --learned (all) of the 9,312
// pairs (a, b); from the next update on it asks q at c.
constexpr int MODULUS = 97, DIVIDE_SCORE_WINDOWS = 4096;
constexpr size_t DIVIDE_SAMPLE = 16384;  // triples of each half scored every EVERY updates

/** Windows of the `count` triples [a, b, c, q] in `data`, a thread each: in training (st given)
    drawn with replacement from `seed` and the update's counter, else triples first, first + 1, ...
    A window's one target is q at c, or of a quotient window a b^(-1) = q - c at b: in training
    while st->quotient is 1, in scoring where `quotient` is. */
__global__ void triple_windows(const int* data, size_t count, int windows, uint64_t seed, const State* st, size_t first,
                               int quotient, int* tokens, int* targets) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= windows) return;
  size_t i = st ? mix64(seed ^ mix64(uint64_t(st->step) * windows + w)) % count : first + w;
  bool asks_quotient = (st ? st->quotient : quotient) != 0;
  const int* e = data + 4 * i;
  int *tok = tokens + 3 * size_t(w), *tgt = targets + 3 * size_t(w);
  for (int t = 0; t < 3; ++t) tok[t] = e[t];
  tgt[0] = -1;
  tgt[1] = asks_quotient ? (e[3] - e[2] + MODULUS) % MODULUS : -1;
  tgt[2] = asks_quotient ? -1 : e[3];
}

/** Of the rows with a target, those whose largest logit (the first, on ties) is the target, into *hits. */
__global__ void answer_hits(const float* logits, const int* targets, int rows, int V, int* hits) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (row >= rows || targets[row] < 0) return;
  const float* z = logits + size_t(row) * V;
  float best = -INFINITY;
  int arg = V;
  for (int j = lane; j < V; j += 32)
    if (z[j] > best) best = z[j], arg = j;
  for (int o = 16; o; o >>= 1) {
    float b = __shfl_xor_sync(~0u, best, o);
    int a = __shfl_xor_sync(~0u, arg, o);
    if (b > best || (b == best && a < arg)) best = b, arg = a;
  }
  if (lane == 0) atomicAdd(hits, arg == targets[row]);
}

/** Loss per window and the share answered, of the first `count` triples of `data`, asked q at c,
    or a b^(-1) at b where `quotient` is 1; the loss of each forward pass is summed on the host,
    in double. */
template <typename T>
static std::pair<double, double> divide_score(Model<T>& m, const int* data, size_t count, int quotient, int* hits) {
  double loss = 0;
  CUDA(cudaMemsetAsync(hits, 0, sizeof(int), m.stream));
  for (size_t w0 = 0; w0 < count; w0 += m.score_windows) {
    int n = int(std::min<size_t>(m.score_windows, count - w0)), rows = 3 * n;
    CUDA(cudaMemsetAsync(&m.state->score, 0, sizeof(float), m.stream));
    triple_windows<<<cdiv(n, 256), 256, 0, m.stream>>>(data, count, n, 0, nullptr, w0, quotient, m.tokens, m.targets);
    m.forward(rows, n, &m.state->score, false);
    answer_hits<<<cdiv(size_t(rows) * 32, 256), 256, 0, m.stream>>>(m.logits, m.targets, rows, m.c.vocab, hits);
    loss += m.read_state().score;
  }
  return {loss / double(count), double(download(hits, 1)[0]) / double(count)};
}

/** (a / b + c) mod 97 on `batch` windows of the training half for every update; every EVERY
    updates, loss and accuracy on the first DIVIDE_SAMPLE triples of each half, and on all of
    both at the end. With `quotient_first`, a b^(-1) at b first, scored on every pair each
    report, until the share answered reaches `learned`. */
template <typename T> static void train_divide(Config c, int batch, uint64_t seed, bool quotient_first, double learned) {
  c.vocab = MODULUS, c.context = 3;
  std::vector<int> inverse(MODULUS, 0);
  for (int b = 1; b < MODULUS; ++b)
    for (int x = 1; x < MODULUS; ++x)
      if (b * x % MODULUS == 1) inverse[b] = x;
  std::vector<std::array<int, 4>> triples, pairs;  // a pair (a, b) as the triple (a, b, 0, a b^(-1))
  for (int a = 0; a < MODULUS; ++a)
    for (int b = 1; b < MODULUS; ++b) {
      pairs.push_back({a, b, 0, a * inverse[b] % MODULUS});
      for (int s = 0; s < MODULUS; ++s) triples.push_back({a, b, s, (a * inverse[b] + s) % MODULUS});
    }
  uint64_t state = seed ^ 0x6469766964650001ull;  // a Fisher-Yates shuffle, then halves
  for (size_t i = triples.size() - 1; i > 0; --i) std::swap(triples[i], triples[mix64(++state) % (i + 1)]);
  size_t half = triples.size() / 2;
  int *data = alloc<int>(4 * triples.size()), *pair_data = alloc<int>(4 * pairs.size());
  CUDA(cudaMemcpy(data, triples.data(), triples.size() * sizeof(triples[0]), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(pair_data, pairs.data(), pairs.size() * sizeof(pairs[0]), cudaMemcpyHostToDevice));
  const int *seen = data, *held = data + 4 * half;
  printf("(a / b + c) mod %d: %zu triples, %zu in each half, %d windows an update\n", MODULUS, triples.size(), half,
         batch);
  if (quotient_first)
    printf("phase 1 asks a / b mod %d at b until %.4f of the %zu pairs are answered, phase 2 (a / b + c) at c\n",
           MODULUS, learned, pairs.size());
  Model<T> model(c, batch, DIVIDE_SCORE_WINDOWS);
  model.load(initial(model.L, c, seed, std::is_same_v<T, bf16>));
  int one = 1, switched = 0;  // switched: the last update of phase 1, once it ends
  if (quotient_first) CUDA(cudaMemcpyAsync(&model.state->quotient, &one, sizeof(int), cudaMemcpyHostToDevice, model.stream));
  CUDA(cudaStreamSynchronize(model.stream));
  int* hits = alloc<int>(1);
  auto scores = [&](size_t count) {
    std::string line;
    if (quotient_first) {
      auto [pl, pa] = divide_score(model, pair_data, pairs.size(), 1, hits);
      line = std::string(switched ? "phase 2  " : "phase 1  ") + "a/b " + fixed(pl) + " acc " + fixed(pa) + "  ";
      if (!switched && pa >= learned) {
        switched = model.read_state().step;
        CUDA(cudaMemsetAsync(&model.state->quotient, 0, sizeof(int), model.stream));
        line = "phase 1  a/b " + fixed(pl) + " acc " + fixed(pa) + " learned, phase 2 next  ";
      }
    }
    auto [sl, sa] = divide_score(model, seen, count, 0, hits);
    auto [hl, ha] = divide_score(model, held, count, 0, hits);
    return line + "seen " + fixed(sl) + " acc " + fixed(sa) + "  held-out " + fixed(hl) + " acc " + fixed(ha);
  };
  run(model, batch, [&] {
    triple_windows<<<cdiv(batch, 256), 256, 0, model.stream>>>(seen, half, batch, seed, model.state, 0, 0, model.tokens,
                                                               model.targets);
  }, [&] { return scores(std::min(DIVIDE_SAMPLE, half)); });
  printf("final  %s\n", scores(half).c_str());
  if (quotient_first) {
    if (switched) printf("phase 1 ended after update %d\n", switched);
    else printf("phase 1 never ended\n");
  }
}

/** One update on the weights and windows in `dir`, written back as <precision>.*.f32. */
template <typename T> static void check(const std::string& dir) {
  Config c;
  std::ifstream config(dir + "/config.txt");
  config >> c.vocab >> c.width >> c.heads >> c.ffn >> c.layers >> c.context >> c.row_eps >> c.qk_eps >>
      c.rotary_base;
  std::vector<int> windows = read_vector<int>(dir + "/tokens.i32"), tokens, targets;
  int count = int(windows.size()) / (c.context + 1), rows = count * c.context;
  for (int w = 0; w < count; ++w)
    for (int t = 0; t < c.context; ++t)
      tokens.push_back(windows[w * (c.context + 1) + t]), targets.push_back(windows[w * (c.context + 1) + t + 1]);
  Model<T> model(c, count, 1);
  std::vector<float> params = read_vector<float>(dir + "/params.f32");
  if (params.size() != model.L.total) { fprintf(stderr, "params.f32 holds %zu values, not %zu\n", params.size(), model.L.total); exit(1); }
  model.load(params);
  CUDA(cudaMemcpy(model.tokens, tokens.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(model.targets, targets.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
  CUDA(cudaMemsetAsync(model.grad, 0, model.L.total * sizeof(float), model.stream));
  model.forward(rows, rows, &model.state->loss, true);
  model.backward(rows);
  CUDA(cudaStreamSynchronize(model.stream));
  std::string out = dir + (std::is_same_v<T, bf16> ? "/bf16." : "/fp32.");
  float loss = model.read_state().loss / rows;
  write_vector(out + "loss.f32", &loss, 1);
  write_vector(out + "logits.f32", download(model.logits, size_t(rows) * c.vocab).data(), size_t(rows) * c.vocab);
  write_vector(out + "grads.f32", download(model.grad, model.L.total).data(), model.L.total);
  // The KV-cache path through the first window, whose logits must equal the forward pass's,
  // then on through the next window, past the cache's length.
  std::vector<float> steps;
  model.start_steps();
  for (int t = 0; t < std::min(2 * c.context, rows); ++t) {
    std::vector<float> z = model.step(tokens[t], t);
    if (t < c.context) steps.insert(steps.end(), z.begin(), z.end());
  }
  write_vector(out + "step.f32", steps.data(), steps.size());
  model.optimize(rows);
  CUDA(cudaStreamSynchronize(model.stream));
  write_vector(out + "params.f32", download(model.master, model.L.total).data(), model.L.total);
}

int main(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  bool fp32 = false, lookup = false, divide = false, quotient_first = false;
  double learned = 1.0;  // the share of the pairs a / b answered that ends phase 1 of --quotient-first
  int batch = 512;  // windows an update of --divide
  int hops = TABLES, ramp = -1, fewest = 1;  // the most hops asked in training, reached after `ramp` updates (-1: half),
                                             // and the fewest
  uint64_t seed = 0;  // of the initial weights, the windows and the sample
  std::string mode = "train", dir, text = "tinyshakespeare.txt";
  Config c;
  std::pair<std::string, int*> shape[] = {{"--width", &c.width},     {"--heads", &c.heads},     {"--ffn", &c.ffn},
                                          {"--context", &c.context}, {"--layers", &c.layers},   {"--updates", &c.updates},
                                          {"--hops", &hops},         {"--min-hops", &fewest}, {"--ramp", &ramp},
                                          {"--batch", &batch}};
  for (size_t i = 0; i < args.size(); ++i) {
    auto option = std::find_if(std::begin(shape), std::end(shape), [&](const auto& o) { return o.first == args[i]; });
    if (option != std::end(shape) && i + 1 < args.size()) *option->second = std::stoi(args[++i]);
    else if (args[i] == "--fp32") fp32 = true;
    else if (args[i] == "--lookup") lookup = true;
    else if (args[i] == "--divide") divide = true;
    else if (args[i] == "--quotient-first") quotient_first = true;
    else if (args[i] == "--learned" && i + 1 < args.size()) learned = std::stod(args[++i]);
    else if (args[i] == "--norms") c.norms = true;
    else if (args[i] == "--rate" && i + 1 < args.size()) c.rate = std::stod(args[++i]);
    else if (args[i] == "--decay" && i + 1 < args.size()) c.decay = std::stod(args[++i]);
    else if (args[i] == "--text" && i + 1 < args.size()) text = args[++i];
    else if (args[i] == "--seed" && i + 1 < args.size()) seed = std::stoull(args[++i]);
    else if (args[i] == "check" && i + 1 < args.size()) mode = "check", dir = args[++i];
    else if (args[i] != "train") {
      fprintf(stderr, "usage: %s [train] [--fp32] [--width D] [--heads H] [--ffn F] [--context C] [--layers L]\n"
                      "  [--updates N] [--rate R] [--decay W] [--norms] [--seed S]\n"
                      "  [--text PATH | --lookup [--min-hops N] [--hops H] [--ramp U]\n"
                      "   | --divide [--batch B] [--quotient-first [--learned A]]] | check DIR [--fp32]\n",
              argv[0]);
      return 2;
    }
  }
  if (mode == "check") fp32 ? check<float>(dir) : check<bf16>(dir);
  else if (lookup) fp32 ? train_lookup<float>(c, fewest, hops, ramp, seed) : train_lookup<bf16>(c, fewest, hops, ramp, seed);
  else if (divide) fp32 ? train_divide<float>(c, batch, seed, quotient_first, learned)
                  : train_divide<bf16>(c, batch, seed, quotient_first, learned);
  else fp32 ? train<float>(c, text, seed) : train<bf16>(c, text, seed);
  CUDA(cudaDeviceSynchronize());
  free_all();
  return 0;
}
