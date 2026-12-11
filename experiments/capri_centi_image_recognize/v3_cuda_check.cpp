// centi-v3-cuda-check: centi-v3-cuda (v3_cuda.hpp, plain CUDA) against centi-v3 (v3.hpp, LibTorch) in
// FP64. The same weights and images go to both: the canvas and the rows of both orders, the batch gradient
// with and without modality normalization, the losses of both orders, recognition, one AdamW step and a
// checkpoint read back.
#include "records.hpp"
#include "v3.hpp"
#include "v3_cuda.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>

using centi::require;

namespace {
// Images [B, H, W] of a few byte values, their top rows background: many tiles repeat.
torch::Tensor sparse_images(int64_t B, int64_t H, int64_t W) {
    auto images = torch::randint(0, 4, {B, H, W}, torch::kUInt8) * 85;
    images.narrow(1, 0, (3 * H) / 4).fill_(255);
    return images;
}
std::vector<int> ints(const torch::Tensor &t) {
    auto c = t.to(torch::kCPU, torch::kInt64).contiguous().view({-1});
    return std::vector<int>(c.data_ptr<int64_t>(), c.data_ptr<int64_t>() + c.numel());
}
template <class T> std::vector<int> widen(const std::vector<T> &v) { return std::vector<int>(v.begin(), v.end()); }
// The parameters of a model, flattened in their order, as floats.
std::vector<float> flat(const std::vector<torch::Tensor> &tensors) {
    std::vector<torch::Tensor> parts;
    for (const auto &t : tensors)
        parts.push_back(t.detach().reshape({-1}).to(torch::kCPU, torch::kFloat32));
    auto all = torch::cat(parts);
    return std::vector<float>(all.data_ptr<float>(), all.data_ptr<float>() + all.numel());
}
std::vector<double> flat64(const std::vector<torch::Tensor> &tensors) {
    std::vector<torch::Tensor> parts;
    for (const auto &t : tensors)
        parts.push_back(t.detach().reshape({-1}).to(torch::kCPU, torch::kFloat64));
    auto all = torch::cat(parts);
    return std::vector<double>(all.data_ptr<double>(), all.data_ptr<double>() + all.numel());
}
double max_abs(const std::vector<double> &x) {
    double m = 0;
    for (double v : x)
        m = std::max(m, std::abs(v));
    return m;
}
double max_gap(const std::vector<float> &a, const std::vector<double> &b) {
    require(a.size() == b.size(), "Sizes differ");
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::abs(double(a[i]) - b[i]));
    return m;
}

// The host canvas and orders against those of centi-v3.
void check_canvas() {
    for (auto [H, W] : std::vector<std::pair<int, int>>{{128, 128}, {20, 27}, {17, 24}, {1, 1}, {9, 40}, {40, 9}}) {
        centi_v3::Canvas t(H, W, torch::kCPU);
        v3cuda::Canvas c(H, W);
        require(c.Hc == t.Hc && c.Wc == t.Wc && c.ay == t.ay && c.ax == t.ax && c.tiles == t.tiles, "Canvas sizes differ");
        require(c.at == ints(t.at) && c.yx == ints(t.yx) && c.walk == ints(t.walk) && c.local == ints(t.local) &&
                    widen(c.fresh) == ints(t.fresh),
                "Canvas walks differ");
        auto images = sparse_images(1, H, W);
        std::vector<uint8_t> mine(size_t(c.tiles) * v3cuda::P);
        c.tiles_of(images.data_ptr<uint8_t>(), mine.data());
        require(widen(mine) == ints(t.tiles_of(images)), "Tiles differ");
        for (bool drawing : {false, true}) {
            centi_v3::Layout lay(t, drawing, torch::kFloat64);
            v3cuda::Order o(c, drawing);
            require(o.N == lay.N && o.L == lay.L && o.text == lay.text && widen(lay.tokens) == o.tokens &&
                        o.imageTargets == lay.imageTargets,
                    "Orders differ");
            require(o.pos == ints(lay.posMain) && o.posPix == ints(lay.posPix), "Positions differ");
            // centi-v3 lists the rows that predict a token; the others predict the pixel a tile starts with.
            auto rows = ints(lay.rows), targets = ints(lay.targets);
            std::vector<int> listed(o.L, 0);
            for (size_t i = 0; i < rows.size(); ++i)
                require(o.target[rows[i]] == targets[i], "Targets differ"), listed[rows[i]] = 1;
            for (int r = 0; r < o.L; ++r)
                require(listed[r] || (o.target[r] == v3cuda::Tile && o.N <= r && r < o.N + c.tiles), "Targets differ");
        }
    }
    std::cout << "canvas and orders agree with centi-v3 on six sizes\n";
}

struct Case {
    centi_v3::Config cfg;
    int H, W, B, micro, chunk;
};

// One case: the reference in FP64 and centi-v3-cuda in FP32 from the same weights.
void check_case(const Case &k) {
    auto o64 = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    torch::manual_seed(13);
    centi_v3::Model m(k.cfg, o64);
    {
        torch::NoGradGuard guard;
        m.delta.normal_(0, 0.3);
        for (auto &g : m.gain)
            g.uniform_(0.5, 1.5);
    }
    centi_v3::Canvas c(k.H, k.W, torch::kCUDA);
    centi_v3::Layout rec(c, false, o64), drawing(c, true, o64);
    auto images = sparse_images(k.B, k.H, k.W);
    auto labels = torch::randint(0, 10, {k.B}, torch::kInt64);
    const std::vector<int> labelInts = ints(labels);
    v3cuda::Config cfg{int(k.cfg.d), int(k.cfg.heads), int(k.cfg.depth), int(k.cfg.inner), int(k.cfg.loops)};
    v3cuda::Net *net = v3cuda::create(cfg, k.H, k.W, k.micro, k.chunk, 1);
    auto params = m.parameters();
    v3cuda::set_parameters(net, flat(params));
    std::cout << "d=" << cfg.d << " heads=" << cfg.heads << " depth=" << cfg.depth << " loops=" << cfg.loops << " "
              << k.H << "x" << k.W << " B=" << k.B << ":";
    for (bool modalityNorm : {false, true})
        for (bool tf32 : {false, true}) {
            for (auto &p : params)
                p.mutable_grad() = torch::Tensor();
            auto ref = centi_v3::accumulate_update(m, c, rec, drawing, images.to(torch::kCUDA), labels.to(torch::kCUDA),
                                                   2, modalityNorm, 5);
            std::vector<torch::Tensor> grads;
            for (auto &p : params)
                grads.push_back(p.grad());
            const auto want = flat64(grads);
            auto sums = ref.sums.cpu();
            v3cuda::tf32(net, tf32);
            auto got = v3cuda::gradient(net, images.data_ptr<uint8_t>(), labelInts.data(), k.B, modalityNorm);
            const double gap = max_gap(v3cuda::gradient_values(net), want), scale = max_abs(want);
            double lossGap = 0, normGap = 0; // relative: the four losses, the two gradient norms
            for (int i = 0; i < (modalityNorm ? 6 : 4); ++i) {
                const double want = sums[i].item<double>(), gap = std::abs(got.sums[i] - want) / std::abs(want);
                (i < 4 ? lossGap : normGap) = std::max(i < 4 ? lossGap : normGap, gap);
            }
            std::cout << " [modality_norm=" << modalityNorm << " tf32=" << tf32 << " gradient " << gap << " of " << scale
                      << ", losses " << lossGap << ", norms " << normGap << ", distinct " << got.distinct << "/" << ref.distinct << "]";
            require(got.distinct == ref.distinct, "Distinct tiles differ");
            require(gap < (tf32 ? 3e-2 : 1e-4) * scale && lossGap < (tf32 ? 3e-3 : 1e-5) && normGap < (tf32 ? 3e-2 : 1e-4),
                    "Batch gradient differs from FP64");
        }
    v3cuda::tf32(net, false);
    // Losses of both orders and recognition.
    double worst = 0;
    {
        torch::NoGradGuard guard;
        auto tiles = c.tiles_of(images.to(torch::kCUDA));
        auto rows = centi_v3::tile_rows(m, c, tiles, 5);
        auto y = labels.to(torch::kCUDA);
        for (const centi_v3::Layout *lay : {&rec, &drawing}) {
            auto want = centi_v3::losses(m, *lay, centi_v3::stream(m, *lay, tiles, y, rows, true), tiles, y);
            auto got = v3cuda::losses(net, images.data_ptr<uint8_t>(), labelInts.data(), k.B, lay->drawing);
            const double t = want.text.sum().item<double>(), i = want.image.sum().item<double>();
            worst = std::max({worst, std::abs(got.first - t) / t, std::abs(got.second - i) / i});
        }
        std::cout << " losses " << worst;
        require(worst < 1e-5, "Losses differ from FP64");
        auto want = centi_v3::recognize(m, c, rec, images.to(torch::kCUDA), 5).cpu();
        auto got = v3cuda::recognize(net, images.data_ptr<uint8_t>(), k.B);
        auto flatWant = want.view({-1});
        double gap = 0, scale = 0;
        for (int64_t i = 0; i < flatWant.numel(); ++i) {
            const double w = flatWant[i].item<double>();
            gap = std::max(gap, std::abs(double(got[i]) - w)), scale = std::max(scale, std::abs(w));
        }
        std::cout << ", recognition ln p " << gap << " of " << scale;
        require(gap < 1e-5 * scale, "Recognition differs from FP64");
    }
    // One AdamW step from zero moments, by its formula in FP64.
    {
        auto p0 = v3cuda::parameters(net), g = v3cuda::gradient_values(net);
        const auto sizes = v3cuda::parameter_sizes(net);
        const double lr = 0.01;
        v3cuda::adamw(net, lr);
        auto p1 = v3cuda::parameters(net);
        double gap = 0;
        size_t at = 0;
        for (const auto &[name, count] : sizes) {
            const bool decays = name != "delta" && !name.starts_with("gain");
            for (int64_t i = 0; i < count; ++i, ++at) {
                const double m = 0.1 * g[at], v = 0.02 * double(g[at]) * g[at];
                const double want = p0[at] * (decays ? 1 - lr * 0.1 : 1) - lr / 0.1 * m / (std::sqrt(v / 0.02) + 1e-8);
                gap = std::max(gap, std::abs(p1[at] - want));
            }
        }
        std::cout << ", adamw " << gap;
        require(gap < 1e-6 && v3cuda::adam_steps(net) == 1, "AdamW step differs");
        // A checkpoint read back.
        const auto path = (std::filesystem::temp_directory_path() / "centi-v3-cuda-check.ckpt").string();
        const std::vector<int64_t> options{cfg.d, cfg.heads, cfg.depth, cfg.inner, cfg.loops, 7};
        v3cuda::save(net, path, options);
        v3cuda::Net *back = v3cuda::create(cfg, k.H, k.W, k.micro, k.chunk, 2);
        v3cuda::load(back, path, options, true);
        require(v3cuda::parameters(back) == p1 && v3cuda::adam_steps(back) == 1, "Checkpoint differs");
        v3cuda::destroy(back);
        std::filesystem::remove(path);
    }
    std::cout << '\n';
    v3cuda::destroy(net);
}
} // namespace

int main() try {
    require(torch::cuda::is_available(), "CUDA device unavailable");
    check_canvas();
    for (const Case &k : {Case{{64, 4, 4, 128, 1}, 20, 27, 6, 2, 7}, Case{{32, 4, 3, 48, 2}, 20, 27, 5, 3, 4},
                          Case{{64, 4, 4, 128, 1}, 128, 128, 2, 1, 64}, Case{{16, 2, 2, 32, 1}, 9, 9, 3, 2, 1}})
        check_case(k);
    std::cout << "centi-v3-cuda agrees with centi-v3 in FP64\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
