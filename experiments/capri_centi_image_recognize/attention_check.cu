// centi-attention-check: the grouped attention kernels of two_pass_attention.cu against the one-row
// kernels, and the tensor-core kernels of two_pass_mma.cu against the grouped ones, on the shapes of
// centi-v3-cuda (the forks of both orders and pass 1) and on edge cases, with out and dout heads first and
// in rows. The one-row and grouped kernels must agree bit for bit, the grouped and the tensor kernels each
// across the two layouts, and the tensor kernels within tensorTolerance of the grouped ones. Then the
// grouped and tensor kernels are timed, alternating, on the shapes of a training update.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern bool two_pass_attention_grouped, two_pass_attention_tensor;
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
int two_pass_attention_row_blocks(int P);

namespace {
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

// One attention call: B·H heads of T groups of P rows after visible[j] of Lp prefix rows.
struct Case {
    std::string name;
    int B, H, T, P, Lp, dh;
    std::vector<int> visible; // empty: none, every group sees vis0 = 0 rows
};

// Rows of unit RMS, as the projection leaves q and k.
std::vector<float> rows(std::mt19937 &rng, size_t count, int dh, bool unit) {
    std::normal_distribution<float> normal(0, 1);
    std::vector<float> x(count * dh);
    for (size_t r = 0; r < count; ++r) {
        float s = 0;
        for (int d = 0; d < dh; ++d)
            x[r * dh + d] = normal(rng), s += x[r * dh + d] * x[r * dh + d];
        if (unit)
            for (int d = 0; d < dh; ++d)
                x[r * dh + d] /= std::sqrt(s / dh + 1e-5f);
    }
    return x;
}

enum Kernels { OneRow, Grouped, Tensor };
const char *const kernelNames[] = {"one-row", "grouped", "tensor"};

struct Outputs {
    std::vector<std::vector<float>> all;
    std::vector<std::string> names;
};

struct Run {
    const Case &c;
    int BH, chunks, vis0;
    bool inRows = false;          // out and dout in rows [B, T·P, H·dh] instead of heads first
    std::vector<float> doutHeads; // dout heads first
    Dev<float> q, k, v, kp, vp, gain, lam, cnt, dout;
    Dev<int> visible;
    Dev<float> out, lse, f, s2, dq, dk, dv, ds, D, dgain, dkp, dvp;
    Run(const Case &c_, std::mt19937 &rng, const std::vector<float> &gains)
        : c(c_), BH(c.B * c.H), chunks(std::min(c.T, 16)), vis0(c.visible.empty() ? 0 : c.visible[0]),
          q(rows(rng, size_t(BH) * c.T * c.P, c.dh, true)), k(rows(rng, size_t(BH) * c.T * c.P, c.dh, true)),
          v(rows(rng, size_t(BH) * c.T * c.P, c.dh, false)), kp(rows(rng, size_t(BH) * c.Lp, c.dh, true)),
          vp(rows(rng, size_t(BH) * c.Lp, c.dh, false)), gain(gains), lam(table(true)), cnt(table(false)),
          dout(rows(rng, size_t(BH) * c.T * c.P, c.dh, false)), visible(c.visible.empty() ? std::vector<int>{0} : c.visible),
          out(size_t(BH) * c.T * c.P * c.dh), lse(size_t(BH) * c.T * c.P), f(size_t(BH) * c.T * c.P),
          s2(size_t(BH) * c.T * c.P), dq(size_t(BH) * c.T * c.P * c.dh), dk(size_t(BH) * c.T * c.P * c.dh),
          dv(size_t(BH) * c.T * c.P * c.dh), ds(size_t(BH) * c.T * c.P), D(size_t(BH) * c.T * c.P),
          dgain(size_t(BH) * c.T * two_pass_attention_row_blocks(c.P)), dkp(size_t(chunks) * BH * c.Lp * c.dh),
          dvp(size_t(chunks) * BH * c.Lp * c.dh) {
        doutHeads = dout.get();
    }
    // Element (b, h, r, i) of a tensor heads first, at its place in rows: R = T·P rows a head.
    size_t in_rows(size_t o) const {
        const size_t R = size_t(c.T) * c.P, i = o % c.dh, r = o / c.dh % R, bh = o / c.dh / R;
        return ((bh / c.H * R + r) * c.H + bh % c.H) * c.dh + i;
    }
    void layout(bool rowsLayout) {
        inRows = rowsLayout;
        std::vector<float> x(doutHeads.size());
        for (size_t o = 0; o < x.size(); ++o)
            x[inRows ? in_rows(o) : o] = doutHeads[o];
        ok(cudaMemcpy(dout.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    }
    // ln(t + e) or t + 1 for the causal index t of row p of group j.
    std::vector<float> table(bool lambda) const {
        std::vector<float> x(size_t(c.T) * c.P);
        for (int j = 0; j < c.T; ++j)
            for (int p = 0; p < c.P; ++p) {
                const int t = (c.visible.empty() ? 0 : c.visible[j]) + p;
                x[size_t(j) * c.P + p] = lambda ? float(std::log(t + std::exp(1.0))) : float(t + 1);
            }
        return x;
    }
    const int *vis() const { return c.visible.size() > 1 ? visible.p : nullptr; }
    void forward() {
        two_pass_attention_forward(q.p, k.p, v.p, c.Lp ? kp.p : k.p, c.Lp ? vp.p : v.p, gain.p, lam.p, cnt.p, vis(), vis0,
                                   out.p, lse.p, f.p, s2.p, BH, c.H, c.T, c.P, c.Lp, c.dh, inRows, nullptr);
    }
    void backward() {
        two_pass_attention_backward(q.p, k.p, v.p, c.Lp ? kp.p : k.p, c.Lp ? vp.p : v.p, lam.p, cnt.p, vis(), vis0, out.p,
                                    dout.p, lse.p, f.p, s2.p, dq.p, dk.p, dv.p, ds.p, D.p, dgain.p, dkp.p, dvp.p, chunks,
                                    BH, c.H, c.T, c.P, c.Lp, c.dh, inRows, nullptr);
    }
    static void use(Kernels kernels) {
        two_pass_attention_grouped = kernels != OneRow;
        two_pass_attention_tensor = kernels == Tensor;
    }
    Outputs both(Kernels kernels) {
        for (auto *b : {&out, &lse, &f, &s2, &dq, &dk, &dv, &ds, &D, &dgain, &dkp, &dvp})
            b->fill();
        use(kernels);
        forward();
        backward();
        ok(cudaDeviceSynchronize(), "run");
        use(Grouped);
        Outputs o;
        o.names = {"out", "lse", "f", "s2", "dq", "dk", "dv", "ds", "D", "dgain"};
        for (auto *b : {&out, &lse, &f, &s2, &dq, &dk, &dv, &ds, &D, &dgain})
            o.all.push_back(b->get());
        if (inRows) { // out heads first, to compare the layouts
            std::vector<float> x(o.all[0].size());
            for (size_t e = 0; e < x.size(); ++e)
                x[e] = o.all[0][in_rows(e)];
            o.all[0] = x;
        }
        if (c.Lp > 0) {
            o.names.insert(o.names.end(), {"dkp", "dvp"});
            o.all.push_back(dkp.get()), o.all.push_back(dvp.get());
        }
        return o;
    }
};

// The gains of the heads: positive, and one negative to take the branch of f < 0.
std::vector<float> gains_of(int H) {
    std::vector<float> g(H);
    for (int h = 0; h < H; ++h)
        g[h] = h == 1 ? -0.7f : 0.8f + 0.3f * h;
    return g;
}

std::vector<int> fork_visible(int T, int first) {
    std::vector<int> v(T);
    for (int j = 0; j < T; ++j)
        v[j] = first + j;
    return v;
}

// Whether every output of a and b agrees bit for bit; prints those that do not.
bool agree(const Outputs &a, const Outputs &b, const char *what) {
    bool same = true;
    for (size_t i = 0; i < a.all.size(); ++i) {
        const auto &x = a.all[i], &y = b.all[i];
        size_t bad = 0, first = x.size();
        for (size_t e = 0; e < x.size(); ++e)
            if (std::memcmp(&x[e], &y[e], sizeof(float)))
                bad += 1, first = std::min(first, e);
        if (bad) {
            same = false;
            std::printf("\n  %s, %s: %zu of %zu differ, first at %zu: %.9g vs %.9g", what, a.names[i].c_str(), bad,
                        x.size(), first, double(x[first]), double(y[first]));
        }
    }
    return same;
}

// Whether every output of a (tensor cores) lies within tolerance[i] · max |b| of b (FP32): prints the
// largest gap of each output relative to max |b|. f = g λ / RMS of the scores turns the rounding of scores
// near 0 into large changes of f, lse and ds (the first row of a tile in pass 1 sees one key, whose score
// alone sets the RMS): these three are compared on the rows whose scores have an RMS of 0.1 or more.
bool near(const Outputs &a, const Outputs &b, const std::vector<double> &tolerance) {
    bool within = true;
    const std::vector<float> &s2 = b.all[3];
    for (size_t i = 0; i < a.all.size(); ++i) {
        const auto &x = a.all[i], &y = b.all[i];
        const bool conditioned = a.names[i] == "lse" || a.names[i] == "f" || a.names[i] == "ds";
        double gap = 0, scale = 0;
        for (size_t e = 0; e < x.size(); ++e) {
            if (conditioned && s2[e] < 1e-2f)
                continue;
            gap = std::max(gap, std::isfinite(x[e]) ? std::abs(double(x[e]) - y[e]) : INFINITY);
            scale = std::max(scale, std::abs(double(y[e])));
        }
        const double rel = scale > 0 ? gap / scale : gap;
        const bool fine = rel <= tolerance[i];
        within = within && fine;
        std::printf(" %s %.1e%s", a.names[i].c_str(), rel, fine ? "" : " (too far)");
    }
    return within;
}

// The tolerances of the tensor kernels: out, lse, f, s2, dq, dk, dv, ds, D, dgain, dkp, dvp.
const std::vector<double> tensorTolerance{1e-2, 1e-3, 2e-2, 1e-3, 1e-2, 1e-2, 1e-2, 2e-2, 1e-2, 1e-2, 1e-2, 1e-2};

// The one-row and the grouped kernels, heads first and in rows, bit for bit; the grouped and the tensor
// kernels in both layouts bit for bit; the tensor kernels within tensorTolerance of the grouped ones.
bool compare(const Case &c, std::mt19937 &rng) {
    Run run(c, rng, gains_of(c.H));
    std::printf("%-26s", c.name.c_str());
    run.layout(false);
    const Outputs heads = run.both(Grouped), tensorHeads = run.both(Tensor);
    bool same = agree(run.both(OneRow), heads, "heads first");
    run.layout(true);
    const Outputs rows = run.both(Grouped), tensorRows = run.both(Tensor);
    same = agree(run.both(OneRow), rows, "rows") && same;
    same = agree(heads, rows, "grouped, heads first against rows") && same;
    same = agree(tensorHeads, tensorRows, "tensor, heads first against rows") && same;
    std::printf(same ? " identical;" : "\n  ");
    std::printf(" tensor against grouped:");
    same = near(tensorRows, rows, tensorTolerance) && same;
    std::printf("\n");
    return same;
}

float time_ms(Run &run, Kernels kernels, bool backward) {
    Run::use(kernels);
    cudaEvent_t a, b;
    ok(cudaEventCreate(&a), "event"), ok(cudaEventCreate(&b), "event");
    ok(cudaEventRecord(a), "record");
    backward ? run.backward() : run.forward();
    ok(cudaEventRecord(b), "record");
    ok(cudaEventSynchronize(b), "sync");
    float ms = 0;
    ok(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a), cudaEventDestroy(b);
    Run::use(Grouped);
    return ms;
}

void bench(const Case &c, std::mt19937 &rng, int repeats) {
    Run run(c, rng, gains_of(c.H));
    run.layout(true); // as centi-v3-cuda calls them
    const Kernels kernels[2] = {Grouped, Tensor};
    for (Kernels k : kernels) // warm up
        time_ms(run, k, false), time_ms(run, k, true);
    std::vector<float> t[2][2];
    for (int r = 0; r < repeats; ++r)
        for (int i = 0; i < 2; ++i)
            for (int backward = 0; backward < 2; ++backward) {
                if (backward) // the backward pass reads the forward's outputs of its own kernels
                    time_ms(run, kernels[i], false);
                t[i][backward].push_back(time_ms(run, kernels[i], backward));
            }
    auto median = [](std::vector<float> x) {
        std::sort(x.begin(), x.end());
        return x[x.size() / 2];
    };
    std::printf("%-26s %s -> %s: forward %7.3f -> %7.3f ms   backward %7.3f -> %7.3f ms   (median of %d, "
                "alternating)\n",
                c.name.c_str(), kernelNames[kernels[0]], kernelNames[kernels[1]], median(t[0][0]), median(t[1][0]), median(t[0][1]), median(t[1][1]), repeats);
}
} // namespace

int main(int argc, char **argv) {
    const bool timing = argc > 1 && std::string(argv[1]) == "--time";
    std::mt19937 rng(17);
    // centi-v3-cuda at width 64, 4 heads, micro 8: 289 tiles of 81 rows after the main stream of 295 rows,
    // the fork of tile j reading its first N + 1 + j rows (N = 1 recognizing, 4 drawing); pass 1 reads
    // 2,048 distinct tiles alone.
    const std::vector<Case> train{{"fork, recognition", 8, 4, 289, 81, 295, 16, fork_visible(289, 2)},
                                  {"fork, drawing", 8, 4, 289, 81, 295, 16, fork_visible(289, 5)},
                                  {"pass 1", 2048, 4, 1, 81, 0, 16, {}}};
    if (timing) {
        for (const Case &c : train)
            bench(c, rng, 7);
        return 0;
    }
    std::vector<Case> cases{{"fork, recognition, b2", 2, 4, 289, 81, 295, 16, fork_visible(289, 2)},
                            {"fork, drawing, b1", 1, 4, 289, 81, 295, 16, fork_visible(289, 5)},
                            {"pass 1, 300 tiles", 300, 4, 1, 81, 0, 16, {}},
                            {"pass 1, dh 8", 37, 8, 1, 81, 0, 8, {}},
                            {"groups of 96, dh 8", 2, 3, 7, 96, 40, 8, {0, 3, 3, 9, 20, 33, 40}},
                            {"groups of 95", 1, 2, 5, 95, 64, 16, {1, 2, 30, 31, 64}},
                            {"groups of 50, 17 chunks", 1, 2, 17, 50, 70, 16, fork_visible(17, 3)},
                            {"groups of 1", 3, 2, 4, 1, 6, 16, {0, 2, 4, 6}},
                            {"groups of 2, no prefix", 5, 2, 1, 2, 0, 8, {}},
                            {"main stream (one-row)", 2, 4, 1, 295, 0, 16, {}}};
    bool all = true;
    for (const Case &c : cases)
        all = compare(c, rng) && all;
    std::printf(all ? "all identical, the tensor kernels within tolerance\n" : "MISMATCH\n");
    return all ? 0 : 1;
}
