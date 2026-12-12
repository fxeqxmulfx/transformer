// centi-ffn-check: the fused feed-forward kernels of v3_ffn.cu against an FP64 reference on the CPU. Step
// by step, the reference rounds the operands of every product to TF32 as the kernels do (to nearest, ties
// away) and takes them from the kernels' own output of the step before, so that each output differs from
// the kernels' only by the order and precision of its sums: any slip in the fragments shows as a large gap.
// The plain FP64 definition then gives the error of TF32 itself. With --time, it times the kernels on the
// rows of half a micro-batch of forks.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <string>
#include <vector>

bool v3_ffn_fits(int d, int inner);
void v3_ffn_forward(const float *Y, const float *Wup, const float *Wdown, float *U, float *Xout, long R, float gamma,
                    cudaStream_t stream);
void v3_ffn_backward(const float *U, const float *Wup, const float *Wdown, float *dX, float *Su, float *T, float *dU,
                     long R, float gamma, cudaStream_t stream);

namespace {
constexpr int D = 64, I = 128;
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
double silu(double u) { return u / (1 + std::exp(-u)); }

struct Outputs {
    std::vector<double> U, X, Su, T, dU, dY;
};
// The block on the CPU in FP64. Without gpu, the plain definition. With gpu (U, X', Su, t, dU, ∂L/∂Y of the
// kernels), each step rounds its operands to TF32 and takes them from the kernels' own output of the step
// before (silu and its derivative read their U, W_down's output their Su, t W_downᵀ their t, dU W_upᵀ their
// dU), so that a gap measures one step: only its sums differ from the kernels'.
Outputs reference(const std::vector<float> &Y, const std::vector<float> &Wup, const std::vector<float> &Wdown,
                  const std::vector<float> &dX, long R, float gamma, const std::vector<float> *gpu) {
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
            o.Su[r * I + n] = silu(u[n]);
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
            const double sg = 1 / (1 + std::exp(-u[n]));
            o.dU[r * I + n] = s * sg * (1 + u[n] * (1 - sg));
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

bool check(long R, std::mt19937 &rng) {
    const float gamma = 0.35f;
    const auto Y = normal(R * D, 1, rng), Wup = normal(D * I, 1 / std::sqrt(double(D)), rng),
               Wdown = normal(I * D, 1 / std::sqrt(double(I)), rng), dX = normal(R * D, 1, rng);
    Dev y(Y), wu(Wup), wd(Wdown), u(R * I), x(R * D), su(R * I), t(R * D), du(R * I), dx(dX);
    v3_ffn_forward(y.p, wu.p, wd.p, u.p, x.p, R, gamma, nullptr);
    ok(cudaGetLastError(), "ffn_forward");
    v3_ffn_backward(u.p, wu.p, wd.p, dx.p, su.p, t.p, du.p, R, gamma, nullptr);
    ok(cudaGetLastError(), "ffn_backward");
    ok(cudaDeviceSynchronize(), "kernels");
    const std::vector<float> out[6] = {u.get(), x.get(), su.get(), t.get(), du.get(), dx.get()};
    const char *names[6] = {"U", "X'", "Su", "t", "dU", "dY"};
    bool pass = true;
    std::printf("R = %ld:", R);
    for (int rounded = 1; rounded >= 0; --rounded) {
        const Outputs ref = reference(Y, Wup, Wdown, dX, R, gamma, rounded ? out : nullptr);
        const std::vector<double> *want[6] = {&ref.U, &ref.X, &ref.Su, &ref.T, &ref.dU, &ref.dY};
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
    const long R = 32L * 289 * 81 / 2; // half a micro-batch of 32 images' forks
    std::mt19937 rng(5);
    Dev y(normal(R * D, 1, rng)), wu(normal(D * I, 0.125, rng)), wd(normal(I * D, 0.09, rng)), u(R * I), x(R * D),
        su(R * I), t(R * D), du(R * I), dx(normal(R * D, 1, rng));
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    float fwd = 0, bwd = 0;
    const int reps = 20;
    for (int rep = 0; rep < reps + 2; ++rep) {
        float ms;
        cudaEventRecord(a);
        v3_ffn_forward(y.p, wu.p, wd.p, u.p, x.p, R, 0.35f, nullptr);
        cudaEventRecord(b), cudaEventSynchronize(b), cudaEventElapsedTime(&ms, a, b);
        fwd += rep >= 2 ? ms : 0;
        cudaEventRecord(a);
        v3_ffn_backward(u.p, wu.p, wd.p, dx.p, su.p, t.p, du.p, R, 0.35f, nullptr);
        cudaEventRecord(b), cudaEventSynchronize(b), cudaEventElapsedTime(&ms, a, b);
        bwd += rep >= 2 ? ms : 0;
    }
    ok(cudaGetLastError(), "timing");
    fwd /= reps, bwd /= reps;
    // Bytes each way: Y in, U and X' out; U and ∂L/∂X' in, Su, t, dU and ∂L/∂Y out.
    const double fb = R * 4.0 * (D + I + D), bb = R * 4.0 * (I + D + I + D + I + D);
    std::printf("%ld rows: forward %.3f ms (%.0f GB/s), backward %.3f ms (%.0f GB/s)\n", R, fwd, fb / fwd / 1e6, bwd,
                bb / bwd / 1e6);
}
} // namespace

int main(int argc, char **argv) {
    if (argc > 1 && std::string(argv[1]) == "--time") {
        time_kernels();
        return 0;
    }
    if (!v3_ffn_fits(D, I) || v3_ffn_fits(32, I) || v3_ffn_fits(D, 48)) {
        std::printf("v3_ffn_fits is wrong\n");
        return 1;
    }
    std::mt19937 rng(17);
    bool pass = true;
    // A partial tile, one warp, a partial block, more tiles than one pass of the grid covers.
    for (long R : {5L, 16L, 371L, 16L * 8 * 16 * 3 + 9})
        pass = check(R, rng) && pass;
    std::printf(pass ? "the fused kernels agree with the reference\n" : "MISMATCH\n");
    return pass ? 0 : 1;
}
