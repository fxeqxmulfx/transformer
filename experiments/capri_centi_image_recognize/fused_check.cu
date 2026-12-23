// centi-fused-check: the fused row kernels of centi-v3-cuda (v3_ffn.cu, v3_qkv.cu, v3_out.cu, v3_logits.cu)
// and its weight gradients (v3_wgrad.cu) against FP64 references on the CPU. Step by step, a reference rounds
// the operands of every product to TF32 as the kernels do (to nearest, ties away) and takes them from the
// kernels' own output of the step before, so that each output differs from the kernels' only by the order
// and precision of its sums: any slip in the fragments, heads or bands shows as a large gap. The plain FP64
// definition then gives the error of TF32 itself. With --time, it times the kernels on the rows of half a
// micro-batch of forks.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <string>
#include <utility>
#include <vector>

bool v3_ffn_fits(int d, int inner);
void v3_ffn_forward(const float *Y, const float *Wup, const float *Wdown, float *U, float *Xout, long R, float gamma,
                    bool bounded, cudaStream_t stream);
void v3_ffn_backward(const float *U, const float *Wup, const float *Wdown, float *dX, float *Su, float *T, float *dU,
                     long R, float gamma, bool bounded, cudaStream_t stream);
bool v3_qkv_fits(int d, int heads);
void v3_qkv_forward(const float *X, const float *W, const float *cosine, const float *sine, float *q, float *k, float *v,
                    long rows, int R, bool separate, cudaStream_t stream);
void v3_qkv_backward(const float *X, const float *W, const float *theta, const float *cosine, const float *sine,
                     const float *dq, const float *dk, const float *dv, float *dX, float *dp, float *ddelta, long rows,
                     int R, bool separate, cudaStream_t stream);
bool v3_out_fits(int d);
void v3_out_forward(const float *att, const float *X, const float *W, float *Y, long R, float gamma, cudaStream_t stream);
void v3_out_backward(const float *att, const float *W, const float *dY, float *T, float *dAtt, long R, float gamma,
                     cudaStream_t stream);
bool v3_wgrad_fits(int M, int N);
long v3_wgrad_work();
void v3_wgrad(const float *A, const float *B, float *C, int M, int N, long K, float *work, cudaStream_t stream);
bool v3_logits_fits(int d);
void v3_logits(const float *X, const float *table, const int *target, float *dZ, long R, float wText, float wImage,
               double *sums, cudaStream_t stream);

namespace {
constexpr int D = 64;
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
    Dev(const std::vector<float> &h) : Dev(h.size()) { put(h); }
    ~Dev() { cudaFree(p); }
    void put(const std::vector<float> &h) { ok(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice), "upload"); }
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

// Prints the gaps of the kernels' outputs to the step-by-step reference (bound 2e-5: only the FP32 sums
// differ) and to plain FP64 (bound 3e-3: the error of TF32 itself); false if one is too far.
template <int Count>
bool report(const std::vector<float> (&out)[Count], const std::vector<double> *(&stepwise)[Count],
            const std::vector<double> *(&plain)[Count], const char *(&names)[Count]) {
    bool pass = true;
    for (int rounded = 1; rounded >= 0; --rounded) {
        std::printf(rounded ? " step by step, TF32 operands" : "; against FP64");
        for (int i = 0; i < Count; ++i) {
            const double g = gap(out[i], rounded ? *stepwise[i] : *plain[i]);
            const bool far = g > (rounded ? 2e-5 : 3e-3);
            pass = pass && !far;
            std::printf(" %s %.1e%s", names[i], g, far ? " (too far)" : "");
        }
    }
    std::printf("\n");
    return pass;
}
// Milliseconds of run(), the mean of reps runs after two.
template <class Run> float milliseconds(Run run, int reps = 20) {
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    float total = 0;
    for (int rep = 0; rep < reps + 2; ++rep) {
        float ms;
        cudaEventRecord(a);
        run();
        cudaEventRecord(b), cudaEventSynchronize(b), cudaEventElapsedTime(&ms, a, b);
        total += rep >= 2 ? ms : 0;
    }
    ok(cudaGetLastError(), "timing");
    return total / reps;
}
constexpr long TimedRows = 16L * 289 * 81; // half a micro-batch of 32 images' forks, 16 sequences

// The feed-forward half: X' = Y + γ rms(silu(Y W_up) W_down) and its backward pass.
namespace ffn {
constexpr int I = 128;
double activate(double u, bool bounded) { return (bounded ? 6 * std::tanh(u / 6) : u) / (1 + std::exp(-u)); }
double slope(double u, bool bounded) {
    const double sg = 1 / (1 + std::exp(-u)), t = std::tanh(u / 6);
    return bounded ? sg * (1 - t * t + 6 * t * (1 - sg)) : sg * (1 + u * (1 - sg));
}

struct Outputs {
    std::vector<double> U, X, Su, T, dU, dY;
};
// The block on the CPU in FP64. Without gpu, the plain definition. With gpu (U, X', Su, t, dU, ∂L/∂Y of the
// kernels), each step rounds its operands to TF32 and takes them from the kernels' own output of the step
// before (silu and its derivative read their U, W_down's output their Su, t W_downᵀ their t, dU W_upᵀ their
// dU), so that a gap measures one step: only its sums differ from the kernels'.
Outputs reference(const std::vector<float> &Y, const std::vector<float> &Wup, const std::vector<float> &Wdown,
                  const std::vector<float> &dX, long R, float gamma, bool bounded,
                  const std::vector<float> *gpu) {
    const bool tf32 = gpu != nullptr;
    Outputs o;
    o.U.resize(R * I), o.X.resize(R * D), o.Su.resize(R * I), o.T.resize(R * D), o.dU.resize(R * I), o.dY.resize(R * D);
    std::vector<double> wu(D * I), wd(I * D);
    for (int i = 0; i < D * I; ++i)
        wu[i] = operand(Wup[i], tf32), wd[i] = operand(Wdown[i], tf32);
    std::vector<double> u(I), su(I), dn(D), t(D), du(I);
    for (long r = 0; r < R; ++r) {
        const float *y = &Y[r * D], *gx = &dX[r * D];
        for (int n = 0; n < I; ++n) {
            double s = 0;
            for (int k = 0; k < D; ++k)
                s += operand(y[k], tf32) * wu[k * I + n];
            o.U[r * I + n] = s;
            u[n] = tf32 ? gpu[0][r * I + n] : s;
            o.Su[r * I + n] = activate(u[n], bounded);
            su[n] = tf32 ? operand(gpu[2][r * I + n], true) : o.Su[r * I + n];
        }
        double ss = 0;
        for (int n = 0; n < D; ++n) {
            double s = 0;
            for (int k = 0; k < I; ++k)
                s += su[k] * wd[k * D + n];
            dn[n] = s, ss += s * s;
        }
        const double rr = 1 / std::sqrt(ss / D + Eps);
        double dot = 0;
        for (int n = 0; n < D; ++n)
            o.X[r * D + n] = y[n] + gamma * dn[n] * rr, dot += gx[n] * dn[n];
        for (int n = 0; n < D; ++n) {
            o.T[r * D + n] = gamma * (rr * gx[n] - dn[n] * rr * rr * rr * dot / D);
            t[n] = tf32 ? operand(gpu[3][r * D + n], true) : o.T[r * D + n];
        }
        for (int n = 0; n < I; ++n) {
            double s = 0;
            for (int k = 0; k < D; ++k)
                s += t[k] * wd[n * D + k];
            o.dU[r * I + n] = s * slope(u[n], bounded);
            du[n] = tf32 ? operand(gpu[4][r * I + n], true) : o.dU[r * I + n];
        }
        for (int n = 0; n < D; ++n) {
            double s = 0;
            for (int k = 0; k < I; ++k)
                s += du[k] * wu[n * I + k];
            o.dY[r * D + n] = gx[n] + s;
        }
    }
    return o;
}

bool check(long R, bool bounded, std::mt19937 &rng) {
    const float gamma = 0.35f;
    // Rows three times as large with bounded-silu, so that its bound shows.
    const auto Y = normal(R * D, bounded ? 3 : 1, rng), Wup = normal(D * I, 1 / std::sqrt(double(D)), rng),
               Wdown = normal(I * D, 1 / std::sqrt(double(I)), rng), dX = normal(R * D, 1, rng);
    Dev y(Y), wu(Wup), wd(Wdown), u(R * I), x(R * D), su(R * I), t(R * D), du(R * I), dx(dX);
    v3_ffn_forward(y.p, wu.p, wd.p, u.p, x.p, R, gamma, bounded, nullptr);
    ok(cudaGetLastError(), "ffn_forward");
    v3_ffn_backward(u.p, wu.p, wd.p, dx.p, su.p, t.p, du.p, R, gamma, bounded, nullptr);
    ok(cudaGetLastError(), "ffn_backward");
    ok(cudaDeviceSynchronize(), "kernels");
    const std::vector<float> out[6] = {u.get(), x.get(), su.get(), t.get(), du.get(), dx.get()};
    const Outputs a = reference(Y, Wup, Wdown, dX, R, gamma, bounded, out),
                  b = reference(Y, Wup, Wdown, dX, R, gamma, bounded, nullptr);
    const std::vector<double> *stepwise[6] = {&a.U, &a.X, &a.Su, &a.T, &a.dU, &a.dY},
                              *plain[6] = {&b.U, &b.X, &b.Su, &b.T, &b.dU, &b.dY};
    const char *names[6] = {"U", "X'", "Su", "t", "dU", "dY"};
    std::printf("feed-forward, %s, %ld rows:", bounded ? "bounded-silu" : "silu", R);
    return report(out, stepwise, plain, names);
}
bool checks() {
    std::mt19937 rng(17);
    bool pass = v3_ffn_fits(D, I) && !v3_ffn_fits(32, I) && !v3_ffn_fits(D, 48);
    // A partial tile, one warp, a partial block, more tiles than one pass of the grid covers.
    for (bool bounded : {false, true})
        for (long R : {5L, 16L, 371L, 16L * 8 * 16 * 3 + 9})
            pass = check(R, bounded, rng) && pass;
    return pass;
}
void time_kernels(bool bounded) {
    const long R = TimedRows;
    std::mt19937 rng(5);
    Dev y(normal(R * D, 1, rng)), wu(normal(D * I, 0.125, rng)), wd(normal(I * D, 0.09, rng)), u(R * I), x(R * D),
        su(R * I), t(R * D), du(R * I), dx(normal(R * D, 1, rng));
    const float fwd = milliseconds([&] { v3_ffn_forward(y.p, wu.p, wd.p, u.p, x.p, R, 0.35f, bounded, nullptr); });
    const float bwd = milliseconds(
        [&] { v3_ffn_backward(u.p, wu.p, wd.p, dx.p, su.p, t.p, du.p, R, 0.35f, bounded, nullptr); });
    // Bytes each way: Y in, U and X' out; U and ∂L/∂X' in, Su, t, dU and ∂L/∂Y out.
    const double fb = R * 4.0 * (D + I + D), bb = R * 4.0 * (I + D + I + D + I + D);
    std::printf("feed-forward, %s, %ld rows: forward %.3f ms (%.0f GB/s), backward %.3f ms (%.0f GB/s)\n",
                bounded ? "bounded-silu" : "silu", R, fwd,
                fb / fwd / 1e6, bwd, bb / bwd / 1e6);
}
} // namespace ffn

// The projection: q, k, v from X W_qkv, and the backward pass to dp, ∂L/∂X and the gradient of δ.
namespace qkv {
constexpr int H = 4, DH = 16, Bands = 8, N = 3 * D;
struct Inputs {
    long B, R;
    std::vector<float> X, W, theta, cosine, sine, dq, dk, dv, dX, ddelta;
};
struct Outputs {
    std::vector<double> q, k, v, dp, dX, ddelta;
};
// The projection and its backward pass on the CPU in FP64. With gpuDp (the kernels' dp), the operands of
// the products are rounded to TF32 and dp W_qkvᵀ reads the kernels' dp; without, the plain definition.
Outputs reference(const Inputs &in, bool separate, const std::vector<float> *gpuDp) {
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
            double sq = 0, sk = 0;
            for (int c = 0; c < DH; ++c)
                sq += qq[c] * qq[c], sk += kk[c] * kk[c];
            const double both = 1 / std::sqrt((sq + sk) / (2 * DH) + Eps);
            const double iq = separate ? 1 / std::sqrt(sq / DH + Eps) : both, ik = separate ? 1 / std::sqrt(sk / DH + Eps) : both;
            const long at = ((b * H + h) * in.R + r) * DH;
            double sumq = 0, sumk = 0, dql[Bands], dqh[Bands], dkl[Bands], dkh[Bands];
            for (int j = 0; j < Bands; ++j) {
                const double c = in.cosine[r * Bands + j], s = in.sine[r * Bands + j];
                const double q1 = (c * qq[j] - s * qq[j + Bands]) * iq, q2 = (s * qq[j] + c * qq[j + Bands]) * iq;
                const double k1 = (c * kk[j] - s * kk[j + Bands]) * ik, k2 = (s * kk[j] + c * kk[j + Bands]) * ik;
                o.q[at + j] = q1, o.q[at + j + Bands] = q2, o.k[at + j] = k1, o.k[at + j + Bands] = k2;
                o.v[at + j] = vv[j], o.v[at + j + Bands] = vv[j + Bands];
                const double gq1 = in.dq[at + j], gq2 = in.dq[at + j + Bands], gk1 = in.dk[at + j],
                             gk2 = in.dk[at + j + Bands];
                dql[j] = c * gq1 + s * gq2, dqh[j] = c * gq2 - s * gq1, dkl[j] = c * gk1 + s * gk2,
                dkh[j] = c * gk2 - s * gk1;
                sumq += dql[j] * qq[j] + dqh[j] * qq[j + Bands], sumk += dkl[j] * kk[j] + dkh[j] * kk[j + Bands];
                o.ddelta[j] += (gq2 * q1 - gq1 * q2 + gk2 * k1 - gk1 * k2) * in.theta[r * Bands + j];
            }
            const double shared = -(sumq + sumk) * both * both * both / (4 * DH);
            const double dsq = separate ? -sumq * iq * iq * iq / (2 * DH) : shared,
                         dsk = separate ? -sumk * ik * ik * ik / (2 * DH) : shared;
            double *dp = &o.dp[n * N];
            for (int j = 0; j < Bands; ++j) {
                dp[h * DH + j] = dql[j] * iq + 2 * qq[j] * dsq;
                dp[h * DH + j + Bands] = dqh[j] * iq + 2 * qq[j + Bands] * dsq;
                dp[D + h * DH + j] = dkl[j] * ik + 2 * kk[j] * dsk;
                dp[D + h * DH + j + Bands] = dkh[j] * ik + 2 * kk[j + Bands] * dsk;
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


bool check(long B, long R, bool separate, std::mt19937 &rng) {
    const Inputs in = inputs(B, R, rng);
    const long rows = B * R;
    Dev X(in.X), W(in.W), theta(in.theta), cosine(in.cosine), sine(in.sine), dq(in.dq), dk(in.dk), dv(in.dv), dX(in.dX),
        ddelta(in.ddelta), q(rows * D), k(rows * D), v(rows * D), dp(rows * N);
    v3_qkv_forward(X.p, W.p, cosine.p, sine.p, q.p, k.p, v.p, rows, int(R), separate, nullptr);
    ok(cudaGetLastError(), "qkv_forward");
    v3_qkv_backward(X.p, W.p, theta.p, cosine.p, sine.p, dq.p, dk.p, dv.p, dX.p, dp.p, ddelta.p, rows, int(R), separate,
                    nullptr);
    ok(cudaGetLastError(), "qkv_backward");
    ok(cudaDeviceSynchronize(), "kernels");
    const std::vector<float> out[6] = {q.get(), k.get(), v.get(), dp.get(), dX.get(), ddelta.get()};
    const Outputs a = reference(in, separate, &out[3]), b = reference(in, separate, nullptr);
    const std::vector<double> *stepwise[6] = {&a.q, &a.k, &a.v, &a.dp, &a.dX, &a.ddelta},
                              *plain[6] = {&b.q, &b.k, &b.v, &b.dp, &b.dX, &b.ddelta};
    const char *names[6] = {"q", "k", "v", "dp", "dX", "ddelta"};
    std::printf("projection, %s RMS, %ld x %ld rows:", separate ? "separate" : "joint", B, R);
    return report(out, stepwise, plain, names);
}
bool checks() {
    std::mt19937 rng(23);
    bool pass = v3_qkv_fits(D, H) && !v3_qkv_fits(32, H) && !v3_qkv_fits(D, 8);
    // A partial tile, one warp, tiles across sequences, and more tiles than one pass of the grid covers.
    for (bool separate : {false, true})
        for (const auto &[B, R] : {std::pair<long, long>{1, 5}, {1, 16}, {5, 37}, {4, 1531}})
            pass = check(B, R, separate, rng) && pass;
    return pass;
}
void time_kernels(bool separate) {
    const long R = 289 * 81, rows = TimedRows, B = rows / R;
    std::mt19937 rng(5);
    Dev X(normal(rows * D, 1, rng)), W(normal(D * N, 0.125, rng)), theta(normal(R * Bands, 2, rng)),
        cosine(normal(R * Bands, 0.7, rng)), sine(normal(R * Bands, 0.7, rng)), dq(normal(rows * D, 1, rng)),
        dk(normal(rows * D, 1, rng)), dv(normal(rows * D, 1, rng)), dX(normal(rows * D, 1, rng)),
        ddelta(std::vector<float>(Bands, 0.f)), q(rows * D), k(rows * D), v(rows * D), dp(rows * N);
    const float fwd = milliseconds(
        [&] { v3_qkv_forward(X.p, W.p, cosine.p, sine.p, q.p, k.p, v.p, rows, int(R), separate, nullptr); });
    const float bwd = milliseconds([&] {
        v3_qkv_backward(X.p, W.p, theta.p, cosine.p, sine.p, dq.p, dk.p, dv.p, dX.p, dp.p, ddelta.p, rows, int(R), separate,
                        nullptr);
    });
    // Bytes each way: X in, q, k, v out; X, dq, dk, dv and ∂L/∂X in, ∂L/∂X and dp out.
    const double fb = rows * 4.0 * (D + 3 * D), bb = rows * 4.0 * (D + 3 * D + D + D + N);
    std::printf("projection, %s RMS, %ld sequences of %ld rows: forward %.3f ms (%.0f GB/s), backward %.3f ms (%.0f GB/s)\n",
                separate ? "separate" : "joint", B, R, fwd, fb / fwd / 1e6, bwd, bb / bwd / 1e6);
}
} // namespace qkv

// The attention's output: Y = X + γ rms(att W_O), and the backward pass to t and ∂L/∂att.
namespace out {
struct Outputs {
    std::vector<double> Y, T, dAtt;
};
// On the CPU in FP64. With gpuT (the kernels' t), the operands of the products are rounded to TF32 and
// t W_Oᵀ reads the kernels' t; without, the plain definition.
Outputs reference(const std::vector<float> &att, const std::vector<float> &X, const std::vector<float> &W,
                  const std::vector<float> &dY, long R, float gamma, const std::vector<float> *gpuT) {
    const bool tf32 = gpuT != nullptr;
    Outputs o;
    o.Y.resize(R * D), o.T.resize(R * D), o.dAtt.resize(R * D);
    std::vector<double> w(D * D), x(D);
    for (int i = 0; i < D * D; ++i)
        w[i] = operand(W[i], tf32);
    for (long r = 0; r < R; ++r) {
        double ss = 0, dot = 0;
        for (int n = 0; n < D; ++n) {
            double s = 0;
            for (int k = 0; k < D; ++k)
                s += operand(att[r * D + k], tf32) * w[k * D + n];
            x[n] = s, ss += s * s, dot += dY[r * D + n] * s;
        }
        const double rr = 1 / std::sqrt(ss / D + Eps);
        for (int n = 0; n < D; ++n) {
            o.Y[r * D + n] = X[r * D + n] + gamma * x[n] * rr;
            o.T[r * D + n] = gamma * (rr * dY[r * D + n] - x[n] * rr * rr * rr * dot / D);
        }
        for (int n = 0; n < D; ++n) {
            double s = 0;
            for (int k = 0; k < D; ++k)
                s += (tf32 ? operand((*gpuT)[r * D + k], true) : o.T[r * D + k]) * w[n * D + k];
            o.dAtt[r * D + n] = s;
        }
    }
    return o;
}
bool check(long R, std::mt19937 &rng) {
    const float gamma = 0.35f;
    const auto att = normal(R * D, 1, rng), X = normal(R * D, 1, rng), W = normal(D * D, 1 / std::sqrt(double(D)), rng),
               dY = normal(R * D, 1, rng);
    Dev a(att), x(X), w(W), dy(dY), y(R * D), t(R * D), da(R * D);
    v3_out_forward(a.p, x.p, w.p, y.p, R, gamma, nullptr);
    ok(cudaGetLastError(), "out_forward");
    v3_out_backward(a.p, w.p, dy.p, t.p, da.p, R, gamma, nullptr);
    ok(cudaGetLastError(), "out_backward");
    ok(cudaDeviceSynchronize(), "kernels");
    const std::vector<float> out[3] = {y.get(), t.get(), da.get()};
    const Outputs s = reference(att, X, W, dY, R, gamma, &out[1]), p = reference(att, X, W, dY, R, gamma, nullptr);
    const std::vector<double> *stepwise[3] = {&s.Y, &s.T, &s.dAtt}, *plain[3] = {&p.Y, &p.T, &p.dAtt};
    const char *names[3] = {"Y", "t", "datt"};
    std::printf("attention output, %ld rows:", R);
    return report(out, stepwise, plain, names);
}
bool checks() {
    std::mt19937 rng(29);
    bool pass = v3_out_fits(D) && !v3_out_fits(32);
    for (long R : {5L, 16L, 371L, 16L * 8 * 16 * 6 + 9})
        pass = check(R, rng) && pass;
    return pass;
}
void time_kernels() {
    const long R = TimedRows;
    std::mt19937 rng(5);
    Dev a(normal(R * D, 1, rng)), x(normal(R * D, 1, rng)), w(normal(D * D, 0.125, rng)), dy(normal(R * D, 1, rng)),
        y(R * D), t(R * D), da(R * D);
    const float fwd = milliseconds([&] { v3_out_forward(a.p, x.p, w.p, y.p, R, 0.35f, nullptr); });
    const float bwd = milliseconds([&] { v3_out_backward(a.p, w.p, dy.p, t.p, da.p, R, 0.35f, nullptr); });
    // Bytes each way: att and X in, Y out; att and ∂L/∂Y in, t and ∂L/∂att out.
    const double fb = R * 4.0 * 3 * D, bb = R * 4.0 * 4 * D;
    std::printf("attention output, %ld rows: forward %.3f ms (%.0f GB/s), backward %.3f ms (%.0f GB/s)\n", R, fwd,
                fb / fwd / 1e6, bwd, bb / bwd / 1e6);
}
} // namespace out

// The weight gradients: C += Aᵀ B over K rows.
namespace wg {
// C0 + Aᵀ B on the CPU in FP64, with operands rounded to TF32 or not.
std::vector<double> reference(const std::vector<float> &A, const std::vector<float> &B, const std::vector<float> &C0,
                              int M, int N, long K, bool tf32) {
    std::vector<double> c(C0.begin(), C0.end()), a(M), b(N);
    for (long r = 0; r < K; ++r) {
        for (int m = 0; m < M; ++m)
            a[m] = operand(A[r * M + m], tf32);
        for (int n = 0; n < N; ++n)
            b[n] = operand(B[r * N + n], tf32);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                c[m * N + n] += a[m] * b[n];
    }
    return c;
}
bool check(int M, int N, long K, Dev &work, std::mt19937 &rng) {
    const auto A = normal(K * M, 1, rng), B = normal(K * N, 1, rng), C0 = normal(M * N, 10, rng);
    Dev a(A), b(B), c(C0);
    v3_wgrad(a.p, b.p, c.p, M, N, K, work.p, nullptr);
    ok(cudaGetLastError(), "wgrad");
    ok(cudaDeviceSynchronize(), "kernels");
    const std::vector<float> out[1] = {c.get()};
    const auto s = reference(A, B, C0, M, N, K, true), p = reference(A, B, C0, M, N, K, false);
    const std::vector<double> *stepwise[1] = {&s}, *plain[1] = {&p};
    const char *names[1] = {"C"};
    std::printf("weight gradient %d x %d, %ld rows:", M, N, K);
    return report(out, stepwise, plain, names);
}
bool checks() {
    std::mt19937 rng(31);
    Dev work(static_cast<size_t>(v3_wgrad_work()));
    bool pass = v3_wgrad_fits(64, 192) && v3_wgrad_fits(64, 64) && v3_wgrad_fits(64, 128) && v3_wgrad_fits(128, 64) &&
                !v3_wgrad_fits(32, 96) && !v3_wgrad_fits(128, 128) && !v3_wgrad_fits(192, 64);
    // Less than a stage, a partial stage, fewer rows than blocks, many stages per block.
    for (const auto &[M, N] : {std::pair<int, int>{64, 192}, {64, 64}, {64, 128}, {128, 64}})
        for (long K : {5L, 37L, 333L, 20011L})
            pass = check(M, N, K, work, rng) && pass;
    return pass;
}
void time_kernels() {
    const long K = TimedRows;
    std::mt19937 rng(5);
    Dev a(normal(K * 128, 1, rng)), b(normal(K * 192, 1, rng)), c(std::vector<float>(192 * 64, 0.f)),
        work(static_cast<size_t>(v3_wgrad_work()));
    for (const auto &[M, N] : {std::pair<int, int>{64, 192}, {64, 64}, {64, 128}, {128, 64}}) {
        const float t = milliseconds([&] { v3_wgrad(a.p, b.p, c.p, M, N, K, work.p, nullptr); });
        std::printf("weight gradient %d x %d, %ld rows: %.3f ms (%.0f GB/s)\n", M, N, K, t, K * 4.0 * (M + N) / t / 1e6);
    }
}
} // namespace wg

// The output of the forks: dZ = w (softmax(X tableᵀ) − onehot) and the cross-entropies.
namespace lg {
constexpr int V = 272, TextEnd = 11; // text targets 0 < t < 11, as in v3_cuda.hpp
struct Outputs {
    std::vector<double> dZ, sums;
};
// On the CPU in FP64, with the operands of the product rounded to TF32 or not.
Outputs reference(const std::vector<float> &X, const std::vector<float> &table, const std::vector<int> &target, long R,
                  float wText, float wImage, bool tf32) {
    Outputs o;
    o.dZ.assign(R * V, 0), o.sums.assign(2, 0);
    std::vector<double> z(V);
    for (long r = 0; r < R; ++r) {
        const int goal = target[r];
        if (goal < 0)
            continue;
        double m = -INFINITY;
        for (int n = 0; n < V; ++n) {
            double s = 0;
            for (int k = 0; k < D; ++k)
                s += operand(X[r * D + k], tf32) * operand(table[n * D + k], tf32);
            z[n] = s, m = std::max(m, s);
        }
        double e = 0;
        for (int n = 0; n < V; ++n)
            e += std::exp(z[n] - m);
        const double lse = m + std::log(e);
        const bool text = 0 < goal && goal < TextEnd;
        const double w = text ? wText : wImage;
        for (int n = 0; n < V; ++n)
            o.dZ[r * V + n] = w * (std::exp(z[n] - lse) - (n == goal ? 1 : 0));
        o.sums[text ? 0 : 1] += lse - z[goal];
    }
    return o;
}
bool check(long R, std::mt19937 &rng) {
    const float wText = 0.7f, wImage = 1.3f;
    const auto X = normal(R * D, 1, rng), table = normal(V * D, 1 / std::sqrt(double(D)), rng);
    std::vector<int> target(R);
    std::uniform_int_distribution<int> pick(-1, V - 1);
    for (long r = 0; r < R; ++r)
        target[r] = r % 7 == 3 ? 1 + int(r / 7 % 10) : pick(rng); // text targets too, and some without a target
    Dev x(X), tb(table), dz(std::vector<float>(R * V, 9.f));
    int *tg;
    double *sums;
    ok(cudaMalloc(&tg, R * sizeof(int)), "cudaMalloc"), ok(cudaMalloc(&sums, 2 * sizeof(double)), "cudaMalloc");
    ok(cudaMemcpy(tg, target.data(), R * sizeof(int), cudaMemcpyHostToDevice), "upload");
    ok(cudaMemset(sums, 0, 2 * sizeof(double)), "memset");
    v3_logits(x.p, tb.p, tg, dz.p, R, wText, wImage, sums, nullptr);
    ok(cudaGetLastError(), "logits");
    ok(cudaDeviceSynchronize(), "kernels");
    double got[2];
    ok(cudaMemcpy(got, sums, sizeof got, cudaMemcpyDeviceToHost), "download");
    cudaFree(tg), cudaFree(sums);
    const std::vector<float> out[3] = {dz.get(), {float(got[0])}, {float(got[1])}};
    const Outputs s = reference(X, table, target, R, wText, wImage, true),
                  p = reference(X, table, target, R, wText, wImage, false);
    const std::vector<double> st = {s.sums[0]}, si = {s.sums[1]}, pt = {p.sums[0]}, pi = {p.sums[1]};
    const std::vector<double> *stepwise[3] = {&s.dZ, &st, &si}, *plain[3] = {&p.dZ, &pt, &pi};
    const char *names[3] = {"dZ", "text_ce", "image_ce"};
    std::printf("fork output, %ld rows:", R);
    return report(out, stepwise, plain, names);
}
bool checks() {
    std::mt19937 rng(37);
    bool pass = v3_logits_fits(D) && !v3_logits_fits(32);
    for (long R : {5L, 16L, 371L, 20011L})
        pass = check(R, rng) && pass;
    return pass;
}
void time_kernels() {
    const long R = TimedRows / 2; // the forks of a micro-batch of 8 images
    std::mt19937 rng(5);
    Dev x(normal(R * D, 1, rng)), tb(normal(V * D, 0.125, rng)), dz(R * V);
    int *tg;
    double *sums;
    ok(cudaMalloc(&tg, R * sizeof(int)), "cudaMalloc"), ok(cudaMalloc(&sums, 2 * sizeof(double)), "cudaMalloc");
    ok(cudaMemset(tg, 0, R * sizeof(int)), "memset"), ok(cudaMemset(sums, 0, 2 * sizeof(double)), "memset");
    const float t = milliseconds([&] { v3_logits(x.p, tb.p, tg, dz.p, R, 0.7f, 1.3f, sums, nullptr); });
    cudaFree(tg), cudaFree(sums);
    // Bytes: X and the targets in, dZ out.
    std::printf("fork output, %ld rows: %.3f ms (%.0f GB/s)\n", R, t, R * 4.0 * (D + 1 + V) / t / 1e6);
}
} // namespace lg
} // namespace

int main(int argc, char **argv) {
    if (argc > 1 && std::string(argv[1]) == "--time") {
        ffn::time_kernels(false), ffn::time_kernels(true), qkv::time_kernels(false), qkv::time_kernels(true), out::time_kernels(), wg::time_kernels(), lg::time_kernels();
        return 0;
    }
    const bool pass = ffn::checks() & qkv::checks() & out::checks() & wg::checks() & lg::checks();
    std::printf(pass ? "the fused kernels agree with the references\n" : "MISMATCH\n");
    return pass ? 0 : 1;
}
