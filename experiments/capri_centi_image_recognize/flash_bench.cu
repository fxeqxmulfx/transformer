// centi-flash-bench: the attention alone, with the scores divided by their RMS (two_pass_mma.cu, the model
// of model_v3.md) or by √16 in one pass (flash_mma.cu). First the one-pass kernels against an FP64
// reference of their formula with TF32 operands, on the edge cases of centi-attention-check and at gains
// large enough to overflow without the online maximum; then both are timed, alternating, on the shapes of
// a training update of centi-v3-cuda (--time).
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

void two_pass_mma_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                          const float *gain, const float *lam, const float *cnt, const int *visible, int vis0, float *out,
                          float *lse, float *f, float *s2, int BH, int H, int T, int P, int Lp, int os,
                          cudaStream_t stream);
void two_pass_mma_backward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                           const float *lam, const float *cnt, const int *visible, int vis0, const float *out,
                           const float *dout, const float *lse, const float *f, const float *s2, float *dq, float *dk,
                           float *dv, float *ds, float *D, float *dgainPart, float *dkpPart, float *dvpPart, int chunks,
                           int BH, int H, int T, int P, int Lp, int os, cudaStream_t stream);
void flash_mma_forward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                       const float *gain, const float *lam, const int *visible, int vis0, float *out, float *lse,
                       float *f, int BH, int H, int T, int P, int Lp, int os, cudaStream_t stream);
void flash_mma_backward(const float *q, const float *k, const float *v, const float *kp, const float *vp,
                        const float *lam, const int *visible, int vis0, const float *out, const float *dout,
                        const float *lse, const float *f, float *dq, float *dk, float *dv, float *D, float *dgainPart,
                        float *dkpPart, float *dvpPart, int chunks, int BH, int H, int T, int P, int Lp, int os,
                        cudaStream_t stream);

namespace {
constexpr int DH = 16;

void ok(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <class T> struct Dev {
    T *p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(std::max<size_t>(count, 1)) { ok(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc"); }
    Dev(const std::vector<T> &h) : Dev(h.size()) {
        ok(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    ~Dev() { cudaFree(p); }
    void fill() { ok(cudaMemset(p, 0xff, n * sizeof(T)), "memset"); } // a NaN in every float never written
    std::vector<T> get() const {
        std::vector<T> h(n);
        ok(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return h;
    }
};

// One attention call: B·H heads of T groups of P rows after visible[j] of Lp prefix rows, out and dout in
// rows [B, T·P, H·DH] (rows) or heads first [B·H, T·P, DH].
struct Case {
    std::string name;
    int B, H, T, P, Lp;
    std::vector<int> visible; // empty: every group sees vis0 = 0 rows
    std::vector<float> gains;
    bool rows = true;
};

// Rows of unit RMS, as the projection leaves q and k, or of normal entries.
std::vector<float> rows(std::mt19937 &rng, size_t count, bool unit) {
    std::normal_distribution<float> normal(0, 1);
    std::vector<float> x(count * DH);
    for (size_t r = 0; r < count; ++r) {
        float s = 0;
        for (int d = 0; d < DH; ++d)
            x[r * DH + d] = normal(rng), s += x[r * DH + d] * x[r * DH + d];
        if (unit)
            for (int d = 0; d < DH; ++d)
                x[r * DH + d] /= std::sqrt(s / DH + 1e-5f);
    }
    return x;
}

// x rounded to TF32 to nearest, ties away from zero, as cvt.rna.tf32.f32.
double tf32(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    b = (b + 0x1000u) & 0xffffe000u;
    float r;
    std::memcpy(&r, &b, 4);
    return r;
}

struct Run {
    const Case &c;
    int BH, chunks, vis0, os;
    std::vector<float> hq, hk, hv, hkp, hvp, hdout, hlam;
    Dev<float> q, k, v, kp, vp, gain, lam, cnt, dout;
    Dev<int> visible;
    Dev<float> out, lse, f, s2, dq, dk, dv, ds, D, dgain, dkp, dvp;
    Run(const Case &c_, std::mt19937 &rng)
        : c(c_), BH(c.B * c.H), chunks(std::min(c.T, 16)), vis0(c.visible.empty() ? 0 : c.visible[0]),
          os(c.rows ? c.H * DH : DH), hq(rows(rng, size_t(BH) * c.T * c.P, true)),
          hk(rows(rng, size_t(BH) * c.T * c.P, true)), hv(rows(rng, size_t(BH) * c.T * c.P, false)),
          hkp(rows(rng, size_t(BH) * c.Lp, true)), hvp(rows(rng, size_t(BH) * c.Lp, false)),
          hdout(rows(rng, size_t(BH) * c.T * c.P, false)), hlam(table(true)), q(hq), k(hk), v(hv), kp(hkp), vp(hvp),
          gain(c.gains), lam(hlam), cnt(table(false)), dout(hdout),
          visible(c.visible.empty() ? std::vector<int>{0} : c.visible), out(size_t(BH) * c.T * c.P * DH),
          lse(size_t(BH) * c.T * c.P), f(size_t(BH) * c.T * c.P), s2(size_t(BH) * c.T * c.P),
          dq(size_t(BH) * c.T * c.P * DH), dk(size_t(BH) * c.T * c.P * DH), dv(size_t(BH) * c.T * c.P * DH),
          ds(size_t(BH) * c.T * c.P), D(size_t(BH) * c.T * c.P), dgain(size_t(BH) * c.T),
          dkp(size_t(chunks) * BH * c.Lp * DH), dvp(size_t(chunks) * BH * c.Lp * DH) {}
    // ln(t + e) or t + 1 for the causal index t of row p of group j.
    std::vector<float> table(bool lambda) const {
        std::vector<float> x(size_t(c.T) * c.P);
        for (int j = 0; j < c.T; ++j)
            for (int p = 0; p < c.P; ++p) {
                const int t = vis_of(j) + p;
                x[size_t(j) * c.P + p] = lambda ? float(std::log(t + std::exp(1.0))) : float(t + 1);
            }
        return x;
    }
    int vis_of(int j) const { return c.visible.empty() ? 0 : c.visible[j]; }
    const int *vis() const { return c.visible.size() > 1 ? visible.p : nullptr; }
    // Element (b·H + h, r, i) of a tensor heads first, at its place in the layout of out and dout.
    size_t at(int bh, size_t r, int i) const {
        const size_t R = size_t(c.T) * c.P;
        return c.rows ? ((bh / c.H * R + r) * c.H + bh % c.H) * DH + i : (bh * R + r) * DH + i;
    }
    void forward(bool flash) {
        const float *kpp = c.Lp ? kp.p : k.p, *vpp = c.Lp ? vp.p : v.p;
        if (flash)
            flash_mma_forward(q.p, k.p, v.p, kpp, vpp, gain.p, lam.p, vis(), vis0, out.p, lse.p, f.p, BH, c.H, c.T, c.P,
                              c.Lp, os, nullptr);
        else
            two_pass_mma_forward(q.p, k.p, v.p, kpp, vpp, gain.p, lam.p, cnt.p, vis(), vis0, out.p, lse.p, f.p, s2.p,
                                 BH, c.H, c.T, c.P, c.Lp, os, nullptr);
    }
    void backward(bool flash) {
        const float *kpp = c.Lp ? kp.p : k.p, *vpp = c.Lp ? vp.p : v.p;
        if (flash)
            flash_mma_backward(q.p, k.p, v.p, kpp, vpp, lam.p, vis(), vis0, out.p, dout.p, lse.p, f.p, dq.p, dk.p, dv.p,
                               D.p, dgain.p, dkp.p, dvp.p, chunks, BH, c.H, c.T, c.P, c.Lp, os, nullptr);
        else
            two_pass_mma_backward(q.p, k.p, v.p, kpp, vpp, lam.p, cnt.p, vis(), vis0, out.p, dout.p, lse.p, f.p, s2.p,
                                  dq.p, dk.p, dv.p, ds.p, D.p, dgain.p, dkp.p, dvp.p, chunks, BH, c.H, c.T, c.P, c.Lp,
                                  os, nullptr);
    }
};

// The outputs of the one-pass attention, named: out and dq, dk, dv by row of a head, lse by row, the gain
// gradient by head, dkp and dvp by prefix row.
struct Outputs {
    std::vector<std::string> names{"out", "lse", "dq", "dk", "dv", "dgain", "dkp", "dvp"};
    std::vector<std::vector<double>> all = std::vector<std::vector<double>>(8);
};

// The one-pass attention in FP64 with q, k, v and do rounded to TF32: a = softmax(f r) over the visible
// keys, f = κ ln(t + e) / 4, and its gradients from do.
Outputs reference(const Run &run) {
    const Case &c = run.c;
    const size_t R = size_t(c.T) * c.P;
    Outputs o;
    auto &out = o.all[0], &lse = o.all[1], &dq = o.all[2], &dk = o.all[3], &dv = o.all[4], &dgain = o.all[5],
         &dkp = o.all[6], &dvp = o.all[7];
    out.assign(run.BH * R * DH, 0), lse.assign(run.BH * R, 0), dq.assign(run.BH * R * DH, 0);
    dk.assign(run.BH * R * DH, 0), dv.assign(run.BH * R * DH, 0), dgain.assign(c.H, 0);
    dkp.assign(size_t(run.BH) * c.Lp * DH, 0), dvp.assign(size_t(run.BH) * c.Lp * DH, 0);
    std::vector<double> z, a, da;
    for (int bh = 0; bh < run.BH; ++bh)
        for (int j = 0; j < c.T; ++j) {
            const int vis = run.vis_of(j);
            const size_t grp = size_t(bh) * c.T + j;
            // Key u of the group: the prefix below vis, then the own rows.
            auto key = [&](const std::vector<float> &pre, const std::vector<float> &own, int u, int i) {
                return tf32(u < vis ? pre[(size_t(bh) * c.Lp + u) * DH + i] : own[(grp * c.P + u - vis) * DH + i]);
            };
            for (int p = 0; p < c.P; ++p) {
                const size_t row = grp * c.P + p, r = size_t(j) * c.P + p;
                const int n = vis + p + 1;
                const double fr = c.gains[bh % c.H] * double(run.hlam[r]) / 4;
                z.assign(n, 0), a.assign(n, 0), da.assign(n, 0);
                double top = -INFINITY;
                for (int u = 0; u < n; ++u) {
                    double s = 0;
                    for (int i = 0; i < DH; ++i)
                        s += tf32(run.hq[row * DH + i]) * key(run.hkp, run.hk, u, i);
                    z[u] = s, top = std::max(top, fr * s);
                }
                double den = 0;
                for (int u = 0; u < n; ++u)
                    a[u] = std::exp(fr * z[u] - top), den += a[u];
                lse[row] = top + std::log(den);
                double D = 0, g[DH];
                for (int i = 0; i < DH; ++i) {
                    double x = 0;
                    for (int u = 0; u < n; ++u)
                        x += a[u] / den * key(run.hvp, run.hv, u, i);
                    out[row * DH + i] = x;
                    g[i] = tf32(run.hdout[run.at(bh, r, i)]);
                    D += g[i] * x;
                }
                double df = 0;
                for (int u = 0; u < n; ++u) {
                    double dau = 0;
                    for (int i = 0; i < DH; ++i)
                        dau += g[i] * key(run.hvp, run.hv, u, i);
                    const double au = a[u] / den, gu = au * (dau - D);
                    df += gu * z[u];
                    for (int i = 0; i < DH; ++i) {
                        dq[row * DH + i] += fr * gu * key(run.hkp, run.hk, u, i);
                        const double dki = fr * gu * tf32(run.hq[row * DH + i]), dvi = au * g[i];
                        if (u < vis)
                            dkp[(size_t(bh) * c.Lp + u) * DH + i] += dki, dvp[(size_t(bh) * c.Lp + u) * DH + i] += dvi;
                        else
                            dk[(grp * c.P + u - vis) * DH + i] += dki, dv[(grp * c.P + u - vis) * DH + i] += dvi;
                    }
                }
                dgain[bh % c.H] += df * run.hlam[r] / 4;
            }
        }
    return o;
}

// The same outputs from the one-pass kernels: dgain summed over the groups of each head, dkp and dvp over
// the chunks, out heads first.
Outputs kernels(Run &run) {
    for (auto *b : {&run.out, &run.lse, &run.f, &run.dq, &run.dk, &run.dv, &run.D, &run.dgain, &run.dkp, &run.dvp})
        b->fill();
    run.forward(true);
    run.backward(true);
    ok(cudaDeviceSynchronize(), "run");
    const Case &c = run.c;
    const size_t R = size_t(c.T) * c.P;
    Outputs o;
    const std::vector<float> out = run.out.get(), lse = run.lse.get(), dq = run.dq.get(), dk = run.dk.get(),
                             dv = run.dv.get(), dgain = run.dgain.get(), dkp = run.dkp.get(), dvp = run.dvp.get();
    o.all[0].resize(run.BH * R * DH);
    for (int bh = 0; bh < run.BH; ++bh)
        for (size_t r = 0; r < R; ++r)
            for (int i = 0; i < DH; ++i)
                o.all[0][(bh * R + r) * DH + i] = out[run.at(bh, r, i)];
    o.all[1].assign(lse.begin(), lse.end()), o.all[2].assign(dq.begin(), dq.end());
    o.all[3].assign(dk.begin(), dk.end()), o.all[4].assign(dv.begin(), dv.end());
    o.all[5].assign(c.H, 0);
    for (int bh = 0; bh < run.BH; ++bh)
        for (int j = 0; j < c.T; ++j)
            o.all[5][bh % c.H] += dgain[size_t(bh) * c.T + j];
    const size_t P = size_t(run.BH) * c.Lp * DH;
    o.all[6].assign(P, 0), o.all[7].assign(P, 0);
    for (int ch = 0; ch < (c.Lp ? run.chunks : 0); ++ch)
        for (size_t e = 0; e < P; ++e)
            o.all[6][e] += dkp[ch * P + e], o.all[7][e] += dvp[ch * P + e];
    return o;
}

// Whether every output of the kernels lies within tolerance[i] · max |reference| of the reference; prints
// the largest gap of each relative to that maximum.
bool near(const Outputs &a, const Outputs &b, const std::vector<double> &tolerance) {
    bool within = true;
    for (size_t i = 0; i < a.all.size(); ++i) {
        const auto &x = a.all[i], &y = b.all[i];
        if (y.empty())
            continue;
        double gap = 0, scale = 0;
        for (size_t e = 0; e < x.size(); ++e) {
            gap = std::max(gap, std::isfinite(x[e]) ? std::abs(x[e] - y[e]) : INFINITY);
            scale = std::max(scale, std::abs(y[e]));
        }
        const double rel = scale > 0 ? gap / scale : gap;
        const bool fine = rel <= tolerance[i];
        within = within && fine;
        std::printf(" %s %.1e%s", a.names[i].c_str(), rel, fine ? "" : " (too far)");
    }
    return within;
}

// out, lse, dq, dk, dv, dgain, dkp, dvp: the tolerances of the tensor kernels in centi-attention-check.
const std::vector<double> tolerance{1e-2, 1e-3, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2};

std::vector<int> fork_visible(int T, int first) {
    std::vector<int> v(T);
    for (int j = 0; j < T; ++j)
        v[j] = first + j;
    return v;
}

// The gains of the heads: positive, and one negative, as in centi-attention-check.
std::vector<float> gains_of(int H) {
    std::vector<float> g(H);
    for (int h = 0; h < H; ++h)
        g[h] = h == 1 ? -0.7f : 0.8f + 0.3f * h;
    return g;
}

float time_ms(Run &run, bool flash, bool backward) {
    cudaEvent_t a, b;
    ok(cudaEventCreate(&a), "event"), ok(cudaEventCreate(&b), "event");
    ok(cudaEventRecord(a), "record");
    backward ? run.backward(flash) : run.forward(flash);
    ok(cudaEventRecord(b), "record");
    ok(cudaEventSynchronize(b), "sync");
    float ms = 0;
    ok(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a), cudaEventDestroy(b);
    return ms;
}

void bench(const Case &c, std::mt19937 &rng, int repeats) {
    Run run(c, rng);
    // Warm up for a second: the clock of this laptop GPU rises about 20% some 100 ms into a load.
    for (float spent = 0; spent < 1000;)
        for (bool flash : {false, true})
            spent += time_ms(run, flash, false) + time_ms(run, flash, true);
    std::vector<float> t[2][2];
    for (int r = 0; r < repeats; ++r)
        for (int flash = 0; flash < 2; ++flash)
            for (int backward = 0; backward < 2; ++backward) {
                if (backward) // the backward pass reads the forward's outputs of its own kernels
                    time_ms(run, flash, false);
                t[flash][backward].push_back(time_ms(run, flash, backward));
            }
    auto median = [](std::vector<float> x) {
        std::sort(x.begin(), x.end());
        return x[x.size() / 2];
    };
    const float rf = median(t[0][0]), ff = median(t[1][0]), rb = median(t[0][1]), fb = median(t[1][1]);
    std::printf("%-20s RMS -> 1/4: forward %6.3f -> %6.3f ms (%.2fx)   backward %6.3f -> %6.3f ms (%.2fx)   "
                "both %6.3f -> %6.3f ms (%.2fx)\n",
                c.name.c_str(), rf, ff, rf / ff, rb, fb, rb / fb, rf + rb, ff + fb, (rf + rb) / (ff + fb));
}
} // namespace

int main(int argc, char **argv) {
    const bool timing = argc > 1 && std::string(argv[1]) == "--time";
    std::mt19937 rng(17);
    if (timing) {
        // centi-v3-cuda at width 64, 4 heads, micro 8 (centi-attention-check --time).
        const std::vector<Case> train{{"fork, recognition", 8, 4, 289, 81, 295, fork_visible(289, 2), gains_of(4)},
                                      {"fork, drawing", 8, 4, 289, 81, 295, fork_visible(289, 5), gains_of(4)},
                                      {"pass 1", 2048, 4, 1, 81, 0, {}, gains_of(4)}};
        for (const Case &c : train)
            bench(c, rng, 9);
        return 0;
    }
    const std::vector<Case> cases{
        {"fork, b1, T 40", 1, 4, 40, 81, 60, fork_visible(40, 5), gains_of(4)},
        {"fork, heads first", 1, 4, 12, 81, 30, fork_visible(12, 2), gains_of(4), false},
        {"pass 1, 40 tiles", 40, 4, 1, 81, 0, {}, gains_of(4)},
        {"groups of 96", 2, 3, 7, 96, 40, {0, 3, 3, 9, 20, 33, 40}, gains_of(3)},
        {"groups of 95", 1, 2, 5, 95, 64, {1, 2, 30, 31, 64}, gains_of(2)},
        {"groups of 50, 17 chunks", 1, 2, 17, 50, 70, fork_visible(17, 3), gains_of(2)},
        {"groups of 1", 3, 2, 4, 1, 6, {0, 2, 4, 6}, gains_of(2)},
        {"groups of 2, no prefix", 5, 2, 1, 2, 0, {}, gains_of(2)},
        // f r reaches 8 · ln(370) / 4 · 16 ≈ 190: e^190 overflows FP32 without the running maximum.
        {"gains 8 and -6", 1, 2, 20, 81, 40, fork_visible(20, 3), {8.f, -6.f}},
    };
    bool all = true;
    for (const Case &c : cases) {
        Run run(c, rng);
        std::printf("%-26s", c.name.c_str());
        const bool fine = near(kernels(run), reference(run), tolerance);
        std::printf("\n");
        all = all && fine;
    }
    std::printf(all ? "the one-pass kernels within tolerance of FP64\n" : "MISMATCH\n");
    return all ? 0 : 1;
}
