// centi-v5-check: centi-v5 (v5.hpp, plain CUDA) against centi-v3 (v3.hpp, LibTorch) in
// FP64. The same weights and images go to both: the canvas and the rows of both orders, the batch gradient
// with and without modality normalization, the losses of both orders, recognition, one AdamW step and a
// checkpoint read back; and the drawings of the sampler reread by the reference. All of it for versions 3, 4 and 5 of
// the model, whose block the reference has too (centi_v3::Model::version).
#include "records.hpp"
#include "v3.hpp"
#include "v5.hpp"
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
        centi_v5::Canvas c(H, W);
        require(c.Hc == t.Hc && c.Wc == t.Wc && c.ay == t.ay && c.ax == t.ax && c.tiles == t.tiles, "Canvas sizes differ");
        require(c.at == ints(t.at) && c.yx == ints(t.yx) && c.walk == ints(t.walk) && c.local == ints(t.local) &&
                    widen(c.fresh) == ints(t.fresh),
                "Canvas walks differ");
        auto images = sparse_images(1, H, W);
        std::vector<uint8_t> mine(size_t(c.tiles) * centi_v5::P);
        c.tiles_of(images.data_ptr<uint8_t>(), mine.data());
        require(widen(mine) == ints(t.tiles_of(images)), "Tiles differ");
        for (bool drawing : {false, true}) {
            centi_v3::Layout lay(t, drawing, torch::kFloat64);
            centi_v5::Order o(c, drawing);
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
                require(listed[r] || (o.target[r] == centi_v5::Tile && o.N <= r && r < o.N + c.tiles), "Targets differ");
        }
    }
    std::cout << "canvas and orders agree with centi-v3 on six sizes\n";
}

struct Case {
    centi_v3::Config cfg;
    int H, W, B, micro, chunk, forkTiles = 0;
};

// One case: the reference in FP64 and centi-v5 in FP32 from the same weights.
void check_case(const Case &k, int version) {
    auto o64 = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    torch::manual_seed(13);
    centi_v3::Model m(k.cfg, o64);
    m.version = version;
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
    centi_v5::Config cfg{int(k.cfg.d), int(k.cfg.heads), int(k.cfg.depth), int(k.cfg.inner), int(k.cfg.loops),
                       version};
    centi_v5::Net *net = centi_v5::create(cfg, k.H, k.W, k.micro, k.chunk, 1, k.forkTiles);
    auto params = m.parameters();
    centi_v5::set_parameters(net, flat(params));
    std::cout << "version=" << version << " d=" << cfg.d << " heads=" << cfg.heads << " depth=" << cfg.depth << " loops=" << cfg.loops << " "
              << k.H << "x" << k.W << " B=" << k.B << " fork_tiles=" << k.forkTiles << ":";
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
            centi_v5::tf32(net, tf32);
            auto got = centi_v5::gradient(net, images.data_ptr<uint8_t>(), labelInts.data(), k.B, modalityNorm);
            const double gap = max_gap(centi_v5::gradient_values(net), want), scale = max_abs(want);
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
    // The same products in BF16: the error of the format, 2⁻⁹ an operand.
    centi_v5::tf32(net, true), centi_v5::bf16(net, true);
    {
        for (auto &p : params)
            p.mutable_grad() = torch::Tensor();
        auto ref = centi_v3::accumulate_update(m, c, rec, drawing, images.to(torch::kCUDA), labels.to(torch::kCUDA), 2, false, 5);
        std::vector<torch::Tensor> grads;
        for (auto &p : params)
            grads.push_back(p.grad());
        const auto want = flat64(grads);
        centi_v5::gradient(net, images.data_ptr<uint8_t>(), labelInts.data(), k.B, false);
        const auto got = centi_v5::gradient_values(net);
        double error = 0, square = 0;
        for (size_t i = 0; i < want.size(); ++i)
            error += (got[i] - want[i]) * (got[i] - want[i]), square += want[i] * want[i];
        const double gap = max_gap(got, want), scale = max_abs(want);
        std::cout << " [bf16 gradient " << gap << " of " << scale << ", ‖error‖/‖gradient‖ " << std::sqrt(error / square) << "]";
        require(gap < 0.1 * scale && error < 0.01 * square, "The gradient in BF16 is far from FP64");
    }
    centi_v5::bf16(net, false), centi_v5::tf32(net, false);
    // Losses of both orders and recognition.
    double worst = 0;
    {
        torch::NoGradGuard guard;
        auto tiles = c.tiles_of(images.to(torch::kCUDA));
        auto rows = centi_v3::tile_rows(m, c, tiles, 5);
        auto y = labels.to(torch::kCUDA);
        for (const centi_v3::Layout *lay : {&rec, &drawing}) {
            auto want = centi_v3::losses(m, *lay, centi_v3::stream(m, *lay, tiles, y, rows, true), tiles, y);
            auto got = centi_v5::losses(net, images.data_ptr<uint8_t>(), labelInts.data(), k.B, lay->drawing);
            const double t = want.text.sum().item<double>(), i = want.image.sum().item<double>();
            worst = std::max({worst, std::abs(got.first - t) / t, std::abs(got.second - i) / i});
        }
        std::cout << " losses " << worst;
        require(worst < 1e-5, "Losses differ from FP64");
        auto want = centi_v3::recognize(m, c, rec, images.to(torch::kCUDA), 5).cpu();
        auto got = centi_v5::recognize(net, images.data_ptr<uint8_t>(), k.B);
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
        auto p0 = centi_v5::parameters(net), g = centi_v5::gradient_values(net);
        const auto sizes = centi_v5::parameter_sizes(net);
        const double lr = 0.01;
        centi_v5::adamw(net, lr);
        auto p1 = centi_v5::parameters(net);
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
        require(gap < 1e-6 && centi_v5::adam_steps(net) == 1, "AdamW step differs");
        // A checkpoint read back.
        const auto path = (std::filesystem::temp_directory_path() / "centi-v5-check.ckpt").string();
        const std::vector<int64_t> options{cfg.d, cfg.heads, cfg.depth, cfg.inner, cfg.loops, 7};
        centi_v5::save(net, path, options);
        centi_v5::Net *back = centi_v5::create(cfg, k.H, k.W, k.micro, k.chunk, 2);
        centi_v5::load(back, path, options, true);
        require(centi_v5::parameters(back) == p1 && centi_v5::adam_steps(back) == 1, "Checkpoint differs");
        centi_v5::destroy(back);
        // Another version does not take the checkpoint: its weights have the same shapes and another meaning.
        cfg.version = version == 5 ? 4 : 5, cfg.loops = 1;
        centi_v5::Net *other = centi_v5::create(cfg, k.H, k.W, k.micro, k.chunk, 2);
        bool refused = false;
        try {
            centi_v5::load(other, path, options, false);
        } catch (const std::exception &) {
            refused = true;
        }
        require(refused, "A checkpoint of another version was read");
        centi_v5::destroy(other);
        std::filesystem::remove(path);
    }
    std::cout << '\n';
    centi_v5::destroy(net);
}

// The sampler (centi_v5::draw) reread by the reference in FP64, which reads the drawn images in the drawing order: the
// ln p it reports against those of the reference at the pixels it sampled, and the sum of ln p + entropy over all
// pixels against its spread, whose mean is 0 only if each pixel is drawn from the distribution it was charged for.
void check_draw(const centi_v3::Config &shape, int version, int H, int W, bool tf32) {
    torch::NoGradGuard guard;
    auto o64 = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    torch::manual_seed(11);
    centi_v3::Model m(shape, o64);
    m.version = version;
    m.delta.normal_(0, 0.3);
    for (auto &gain : m.gain)
        gain.uniform_(0.5, 1.5);
    // Pixel rows close together: at initialization a row's own token dominates its logits, and the sampler would
    // only copy the pixel before.
    auto rows = m.emb.narrow(0, centi_v3::pixel(0), 256);
    rows.copy_(rows[0] + 0.1 * rows);
    const centi_v5::Config config{int(shape.d), int(shape.heads), int(shape.depth), int(shape.inner), int(shape.loops), version};
    centi_v5::Net *net = centi_v5::create(config, H, W, 4, 16, 1);
    centi_v5::set_parameters(net, flat(m.parameters()));
    centi_v5::tf32(net, tf32);
    const std::vector<int> digits{3, 7, 0, 7, 9};
    const int64_t count = digits.size();
    const auto drawn = centi_v5::draw(net, digits, 5), again = centi_v5::draw(net, digits, 5), other = centi_v5::draw(net, digits, 6);
    require(drawn.images == again.images && drawn.images != other.images, "The seed decides the drawings");
    centi_v5::destroy(net);
    centi_v3::Canvas c(H, W, torch::kCUDA);
    centi_v3::Layout layout(c, true, o64);
    auto images = torch::from_blob(const_cast<uint8_t *>(drawn.images.data()), {count, H, W}, torch::kUInt8).to(torch::kCUDA);
    auto labels = torch::tensor(std::vector<int64_t>(digits.begin(), digits.end()), torch::kInt64).to(torch::kCUDA);
    auto tiles = c.tiles_of(images);
    auto out = centi_v3::stream(m, layout, tiles, labels, centi_v3::tile_rows(m, c, tiles, 16), true);
    // The rows that predict pixel k of tile j: the size token for the first of the canvas, else row k − 1 of the fork.
    auto before = torch::cat({out.main.narrow(1, layout.N, c.tiles).unsqueeze(2), out.forks.narrow(2, 0, centi_v3::P - 1)}, 2);
    auto table = twopass::rms(m.emb).narrow(0, centi_v3::pixel(0), 256).t();
    auto logp = torch::matmul(before, table).log_softmax(-1); // [count, T, P, 256]
    auto fresh = c.fresh.to(torch::kFloat64);
    auto paid = logp.gather(-1, tiles.to(torch::kInt64).unsqueeze(-1)).squeeze(-1);
    auto entropy = -(logp.exp() * logp).sum(-1);
    auto variance = (logp.exp() * logp.square()).sum(-1) - entropy.square();
    auto want = (paid * fresh).sum({1, 2}).cpu();
    double gap = 0;
    for (int64_t i = 0; i < count; ++i)
        gap = std::max(gap, std::abs(drawn.logp[i] / want[i].item<double>() - 1));
    const double deviation = ((paid + entropy) * fresh).sum().item<double>() / std::sqrt((variance * fresh).sum().item<double>());
    std::cout << "draw version=" << version << " dh=" << shape.d / shape.heads << " " << H << "x" << W << " tf32=" << tf32
              << " ln_p_per_pixel=" << want.mean().item<double>() / (H * W) << " gap=" << gap
              << " standard_deviations=" << deviation << '\n';
    require(gap < (tf32 ? 1e-3 : 1e-5), "The sampler charges other probabilities than the reference");
    require(std::abs(deviation) < 4, "The sampler does not draw from its distribution");
}
} // namespace

int main(int argc, char **argv) try {
    // The parts, which can run side by side: canvas, attention, gradient, wide or draw; all of them without a name.
    const std::string only = argc > 1 ? argv[1] : "";
    auto runs = [&](const char *part) { return only.empty() || only == part; };
    for (const char *part : {"canvas", "attention", "gradient", "wide", "draw", ""})
        if (only == part)
            break;
        else
            require(*part, "Unknown part " + only);
    require(torch::cuda::is_available(), "CUDA device unavailable");
    if (runs("canvas"))
        check_canvas();
    if (runs("attention"))
        twopass::check_attention();
    if (runs("gradient"))
        for (const Case &k : {Case{{64, 4, 4, 128, 1}, 20, 27, 6, 2, 7}, Case{{32, 4, 3, 48, 2}, 20, 27, 5, 3, 4},
                          Case{{64, 4, 4, 128, 1}, 128, 128, 2, 1, 64}, Case{{16, 2, 2, 32, 1}, 9, 9, 3, 2, 1}})
            for (int version : {3, 4, 5})
                if (version == 3 || k.cfg.loops == 1)
                    check_case(k, version);
    if (runs("wide")) {
        check_case(Case{{32, 4, 3, 48, 1}, 20, 27, 5, 3, 4}, 5); // heads of 8 channels
    // The forks a few tiles at a time, the last group smaller, one tile at a time, and with rows wider than the
    // fused kernels take.
    check_case(Case{{64, 4, 4, 128, 1}, 20, 27, 5, 2, 7, 4}, 3);
    check_case(Case{{64, 4, 4, 128, 1}, 20, 27, 5, 2, 7, 4}, 5);
    check_case(Case{{64, 4, 2, 128, 1}, 20, 27, 3, 2, 7, 1}, 5);
    check_case(Case{{256, 16, 4, 512, 1}, 20, 27, 5, 2, 7, 4}, 5);
    }
    if (runs("draw")) {
        // Images with padding and, at 25 x 25 and 9 x 9, without: the first pixel is then drawn too.
        for (auto [H, W] : std::vector<std::pair<int, int>>{{17, 24}, {25, 25}, {9, 9}})
            for (bool tf32 : {false, true})
                for (int version : {3, 5})
                    check_draw({64, 4, 4, 128, 1}, version, H, W, tf32);
        check_draw({32, 4, 3, 48, 1}, 5, 20, 27, true);
    }
    std::cout << "centi-v5 agrees with centi-v3 in FP64 on versions 3, 4 and 5" << (only.empty() ? "" : ": " + only)
              << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
