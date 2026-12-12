// centi-qkv-check: the fused projection kernels of v3_qkv.cu against an FP64 reference on the CPU. Step by
// step, the reference rounds the operands of the products to TF32 as the kernels do (to nearest, ties away)
// and takes the operands of dp W_qkvᵀ from the kernels' own dp, so that each output differs from the
// kernels' only by the order and precision of its sums: any slip in the fragments, the heads or the bands
// shows as a large gap. The plain FP64 definition then gives the error of TF32 itself. With --time, it
// times the kernels on the rows of half a micro-batch of forks.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <string>
#include <vector>

bool v3_qkv_fits(int d, int heads);
void v3_qkv_forward(const float *X, const float *W, const float *cosine, const float *sine, float *q, float *k, float *v,
                    long rows, int R, cudaStream_t stream);
void v3_qkv_backward(const float *X, const float *W, const float *theta, const float *cosine, const float *sine,
                     const float *dq, const float *dk, const float *dv, float *dX, float *dp, float *ddelta, long rows,
                     int R, cudaStream_t stream);

namespace {
constexpr int D = 64, H = 4, DH = 16, Bands = 8, N = 3 * D;
constexpr double Eps = 1e-5;

void ok(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "error: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
struct Dev {
    float *p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { ok(cudaMalloc(&p, n * sizeof(float)), "cudaMalloc"); }
    Dev(const std::vector<float> &h) : Dev(h.size()) {
        ok(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice), "upload");
    }
    ~Dev() { cudaFree(p); }
    std::vector<float> get() const {
        std::vector<float> h(n);
        ok(cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
        return h;
    }
};

// x rounded to TF32 as cvt.rna.tf32.f32 does it, or x itself.
double operand(float x, bool tf32) {
    if (!tf32)
        return x;
    uint32_t b;
    std::memcpy(&b, &x, 4);
    if ((b & 0x7f800000u) != 0x7f800000u)
        b = (b + 0x1000u) & 0xffffe000u;
    float r;
    std::memcpy(&r, &b, 4);
    return r;
}

struct Inputs {
    long B, R;
    std::vector<float> X, W, theta, cosine, sine, dq, dk, dv, dX, ddelta;
};
struct Outputs {
    std::vector<double> q, k, v, dp, dX, ddelta;
};
// The projection and its backward pass on the CPU in FP64. With gpuDp (the kernels' dp), the operands of
// the products are rounded to TF32 and dp W_qkvᵀ reads the kernels' dp; without, the plain definition.
Outputs reference(const Inputs &in, const std::vector<float> *gpuDp) {
    const bool tf32 = gpuDp != nullptr;
    const long rows = in.B * in.R;
    Outputs o;
    o.q.resize(rows * D), o.k.resize(rows * D), o.v.resize(rows * D), o.dp.resize(rows * N), o.dX.resize(rows * D);
    o.ddelta.assign(in.ddelta.begin(), in.ddelta.end());
    std::vector<double> w(D * N), p(N);
    for (int i = 0; i < D * N; ++i)
        w[i] = operand(in.W[i], tf32);
    for (long n = 0; n < rows; ++n) {
        const long b = n / in.R, r = n % in.R;
        for (int c = 0; c < N; ++c) {
            double s = 0;
            for (int i = 0; i < D; ++i)
                s += operand(in.X[n * D + i], tf32) * w[i * N + c];
            p[c] = s;
        }
        for (int h = 0; h < H; ++h) {
            const double *qq = &p[h * DH], *kk = &p[D + h * DH], *vv = &p[2 * D + h * DH];
            double ss = 0;
            for (int c = 0; c < DH; ++c)
                ss += qq[c] * qq[c] + kk[c] * kk[c];
            const double inv = 1 / std::sqrt(ss / (2 * DH) + Eps);
            const long at = ((b * H + h) * in.R + r) * DH;
            double sum = 0, dql[Bands], dqh[Bands], dkl[Bands], dkh[Bands];
            for (int j = 0; j < Bands; ++j) {
                const double c = in.cosine[r * Bands + j], s = in.sine[r * Bands + j];
                const double q1 = (c * qq[j] - s * qq[j + Bands]) * inv, q2 = (s * qq[j] + c * qq[j + Bands]) * inv;
                const double k1 = (c * kk[j] - s * kk[j + Bands]) * inv, k2 = (s * kk[j] + c * kk[j + Bands]) * inv;
                o.q[at + j] = q1, o.q[at + j + Bands] = q2, o.k[at + j] = k1, o.k[at + j + Bands] = k2;
                o.v[at + j] = vv[j], o.v[at + j + Bands] = vv[j + Bands];
                const double gq1 = in.dq[at + j], gq2 = in.dq[at + j + Bands], gk1 = in.dk[at + j],
                             gk2 = in.dk[at + j + Bands];
                dql[j] = c * gq1 + s * gq2, dqh[j] = c * gq2 - s * gq1, dkl[j] = c * gk1 + s * gk2,
                dkh[j] = c * gk2 - s * gk1;
                sum += dql[j] * qq[j] + dqh[j] * qq[j + Bands] + dkl[j] * kk[j] + dkh[j] * kk[j + Bands];
                o.ddelta[j] += (gq2 * q1 - gq1 * q2 + gk2 * k1 - gk1 * k2) * in.theta[r * Bands + j];
            }
            const double dss = -sum * inv * inv * inv / (4 * DH);
            double *dp = &o.dp[n * N];
            for (int j = 0; j < Bands; ++j) {
                dp[h * DH + j] = dql[j] * inv + 2 * qq[j] * dss;
                dp[h * DH + j + Bands] = dqh[j] * inv + 2 * qq[j + Bands] * dss;
                dp[D + h * DH + j] = dkl[j] * inv + 2 * kk[j] * dss;
                dp[D + h * DH + j + Bands] = dkh[j] * inv + 2 * kk[j + Bands] * dss;
                dp[2 * D + h * DH + j] = in.dv[at + j], dp[2 * D + h * DH + j + Bands] = in.dv[at + j + Bands];
            }
        }
        for (int i = 0; i < D; ++i) {
            double s = in.dX[n * D + i];
            for (int c = 0; c < N; ++c)
                s += (tf32 ? operand((*gpuDp)[n * N + c], true) : o.dp[n * N + c]) * w[i * N + c];
            o.dX[n * D + i] = s;
        }
    }
    return o;
}
// max |a − b| / max |b|.
double gap(const std::vector<float> &a, const std::vector<double> &b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < b.size(); ++i)
        num = std::max(num, std::abs(a[i] - b[i])), den = std::max(den, std::abs(b[i]));
    return num / den;
}

std::vector<float> normal(size_t n, double sd, std::mt19937 &rng) {
    std::normal_distribution<double> dist(0, sd);
    std::vector<float> v(n);
    for (auto &x : v)
        x = float(dist(rng));
    return v;
}
Inputs inputs(long B, long R, std::mt19937 &rng) {
    Inputs in{B, R};
    const long rows = B * R;
    in.X = normal(rows * D, 1, rng), in.W = normal(D * N, 1 / std::sqrt(double(D)), rng);
    in.theta = normal(R * Bands, 2, rng);
    for (float th : in.theta)
        in.cosine.push_back(std::cos(th)), in.sine.push_back(std::sin(th));
    in.dq = normal(rows * D, 1, rng), in.dk = normal(rows * D, 1, rng), in.dv = normal(rows * D, 1, rng);
    in.dX = normal(rows * D, 1, rng), in.ddelta = normal(Bands, 1, rng);
    return in;
}

bool check(long B, long R, std::mt19937 &rng) {
    const Inputs in = inputs(B, R, rng);
    const long rows = B * R;
    Dev X(in.X), W(in.W), theta(in.theta), cosine(in.cosine), sine(in.sine), dq(in.dq), dk(in.dk), dv(in.dv), dX(in.dX),
        ddelta(in.ddelta), q(rows * D), k(rows * D), v(rows * D), dp(rows * N);
    v3_qkv_forward(X.p, W.p, cosine.p, sine.p, q.p, k.p, v.p, rows, int(R), nullptr);
    ok(cudaGetLastError(), "qkv_forward");
    v3_qkv_backward(X.p, W.p, theta.p, cosine.p, sine.p, dq.p, dk.p, dv.p, dX.p, dp.p, ddelta.p, rows, int(R), nullptr);
    ok(cudaGetLastError(), "qkv_backward");
    ok(cudaDeviceSynchronize(), "kernels");
    const std::vector<float> out[6] = {q.get(), k.get(), v.get(), dp.get(), dX.get(), ddelta.get()};
    const char *names[6] = {"q", "k", "v", "dp", "dX", "ddelta"};
    bool pass = true;
    std::printf("%ld x %ld rows:", B, R);
    for (int rounded = 1; rounded >= 0; --rounded) {
        const Outputs ref = reference(in, rounded ? &out[3] : nullptr);
        const std::vector<double> *want[6] = {&ref.q, &ref.k, &ref.v, &ref.dp, &ref.dX, &ref.ddelta};
        std::printf(rounded ? " step by step, TF32 operands" : "; against FP64");
        for (int i = 0; i < 6; ++i) {
            const double g = gap(out[i], *want[i]);
            // Step by step only the FP32 sums differ; against FP64, the error of TF32 itself.
            const bool far = g > (rounded ? 2e-5 : 3e-3);
            pass = pass && !far;
            std::printf(" %s %.1e%s", names[i], g, far ? " (too far)" : "");
        }
    }
    std::printf("\n");
    return pass;
}

void time_kernels() {
    const long B = 16, R = 289 * 81, rows = B * R; // half a micro-batch of 32 images' forks
    std::mt19937 rng(5);
    Dev X(normal(rows * D, 1, rng)), W(normal(D * N, 0.125, rng)), theta(normal(R * Bands, 2, rng)),
        cosine(normal(R * Bands, 0.7, rng)), sine(normal(R * Bands, 0.7, rng)), dq(normal(rows * D, 1, rng)),
        dk(normal(rows * D, 1, rng)), dv(normal(rows * D, 1, rng)), dX(normal(rows * D, 1, rng)),
        ddelta(std::vector<float>(Bands, 0.f)), q(rows * D), k(rows * D), v(rows * D), dp(rows * N);
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    float fwd = 0, bwd = 0;
    const int reps = 20;
    for (int rep = 0; rep < reps + 2; ++rep) {
        float ms;
        cudaEventRecord(a);
        v3_qkv_forward(X.p, W.p, cosine.p, sine.p, q.p, k.p, v.p, rows, int(R), nullptr);
        cudaEventRecord(b), cudaEventSynchronize(b), cudaEventElapsedTime(&ms, a, b);
        fwd += rep >= 2 ? ms : 0;
        cudaEventRecord(a);
        v3_qkv_backward(X.p, W.p, theta.p, cosine.p, sine.p, dq.p, dk.p, dv.p, dX.p, dp.p, ddelta.p, rows, int(R), nullptr);
        cudaEventRecord(b), cudaEventSynchronize(b), cudaEventElapsedTime(&ms, a, b);
        bwd += rep >= 2 ? ms : 0;
    }
    ok(cudaGetLastError(), "timing");
    fwd /= reps, bwd /= reps;
    // Bytes each way: X in, q, k, v out; X, dq, dk, dv and ∂L/∂X in, ∂L/∂X and dp out.
    const double fb = rows * 4.0 * (D + 3 * D), bb = rows * 4.0 * (D + 3 * D + D + D + N);
    std::printf("%ld rows: forward %.3f ms (%.0f GB/s), backward %.3f ms (%.0f GB/s)\n", rows, fwd, fb / fwd / 1e6, bwd,
                bb / bwd / 1e6);
}
} // namespace

int main(int argc, char **argv) {
    if (argc > 1 && std::string(argv[1]) == "--time") {
        time_kernels();
        return 0;
    }
    if (!v3_qkv_fits(D, H) || v3_qkv_fits(32, H) || v3_qkv_fits(D, 8)) {
        std::printf("v3_qkv_fits is wrong\n");
        return 1;
    }
    std::mt19937 rng(23);
    bool pass = true;
    // A partial tile, one warp, tiles across sequences, and more tiles than one pass of the grid covers.
    for (const auto &[B, R] : {std::pair<long, long>{1, 5}, {1, 16}, {5, 37}, {4, 1531}})
        pass = check(B, R, rng) && pass;
    std::printf(pass ? "the fused kernels agree with the reference\n" : "MISMATCH\n");
    return pass ? 0 : 1;
}
