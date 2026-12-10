#include "v2.hpp"
#include "records.hpp"
#include <iostream>
#include <set>

namespace centi_v2 {
using centi::require;
using Vars = torch::autograd::variable_list;

namespace {
// A model with δ and the gains away from their initial values, so that their gradients matter.
void perturb(Model &m) {
    torch::NoGradGuard guard;
    m.delta.normal_(0, 0.3);
    for (auto &g : m.gain)
        g.uniform_(0.5, 1.5);
}
double norm(const std::vector<Tensor> &grads) {
    double total = 0;
    for (const auto &g : grads)
        total += g.to(torch::kFloat64).square().sum().item<double>();
    return std::sqrt(total);
}
} // namespace

// §1 on the canvas of SD19 and on small ones: the snake visits every pixel of the canvas, steps to a
// neighbour, starts each tile at the last pixel of the one before, walks each tile over an s × s
// square in the order its pattern gives, with pixel (P − 1)/2 at its center, and ends at the bottom
// right corner; draw samples each pixel of the image once; the positions of both orders are
// continuous, and the tile rows sit at the centers of their tiles, no two at one position. §6: the
// targets of the main stream in both orders.
void check_canvas() {
    const std::vector<std::pair<int64_t, int64_t>> sizes{{128, 128}, {20, 27}, {17, 24}, {1, 1}, {9, 40}, {40, 9}};
    for (auto [H, W] : sizes) {
        Canvas c(H, W, torch::kCPU);
        auto yx = c.yx.accessor<int64_t, 3>();
        auto local = c.local.accessor<int64_t, 3>();
        auto pattern = c.pattern.accessor<int64_t, 1>();
        std::vector<int64_t> visits(c.Hc * c.Wc);
        for (int64_t j = 0; j < c.tiles; ++j) {
            std::set<int64_t> own, ys, xs;
            for (int64_t k = 0; k < P; ++k) {
                const int64_t y = yx[j][k][0], x = yx[j][k][1];
                ++visits[y * c.Wc + x];
                own.insert(y * c.Wc + x), ys.insert(y), xs.insert(x);
                const bool step = k > 0 ? std::abs(y - yx[j][k - 1][0]) + std::abs(x - yx[j][k - 1][1]) == 1
                                        : j == 0 || (y == yx[j - 1][P - 1][0] && x == yx[j - 1][P - 1][1]);
                require(step, "The snake steps to a neighbour and starts a tile at the last pixel of the one before");
                require(y - yx[j][0][0] == local[pattern[j]][k][0] && x - yx[j][0][1] == local[pattern[j]][k][1],
                        "The pattern of a tile fixes the walk inside it");
            }
            require(int64_t(own.size()) == P && *ys.rbegin() - *ys.begin() == s - 1 && *xs.rbegin() - *xs.begin() == s - 1,
                    "A tile is an s x s square");
            require(yx[j][(P - 1) / 2][0] == *ys.begin() + (s - 1) / 2 && yx[j][(P - 1) / 2][1] == *xs.begin() + (s - 1) / 2,
                    "Pixel (P - 1)/2 of a tile is its center");
        }
        require(std::ranges::all_of(visits, [](int64_t v) { return v > 0; }), "The snake visits every pixel of the canvas");
        require(c.fresh.sum().item<int64_t>() == H * W, "draw samples each pixel of the image once");
        require(c.ny % 2 == 1 && c.nx % 2 == 1 && yx[c.tiles - 1][P - 1][0] == c.Hc - 1 && yx[c.tiles - 1][P - 1][1] == c.Wc - 1,
                "The snake ends at the bottom right corner of the canvas");
        // The cursor: the first row sits at (0, 0), every next row enters at (1, 1) past where the one
        // before left, a tile at the last pixel of the tile before it.
        for (bool order : {false, true}) {
            Layout lay(c, order, torch::kFloat64);
            auto main = lay.posMain.accessor<int64_t, 2>();
            auto pix = lay.posPix.accessor<int64_t, 3>();
            auto at = [&](int64_t r, bool enter, int64_t i) {
                const int64_t j = r - lay.N - 1;
                return lay.tokens[r] == Tile ? pix[j][enter ? 0 : P - 1][i] : main[r][i];
            };
            require(main[0][0] == 0 && main[0][1] == 0, "The first row sits at (0, 0)");
            for (int64_t r = 1; r < lay.L; ++r) {
                const int64_t gap = lay.tokens[r] == Tile && lay.tokens[r - 1] == Tile ? 0 : 1;
                require(at(r, true, 0) - at(r - 1, false, 0) == gap && at(r, true, 1) - at(r - 1, false, 1) == gap,
                        "Every row enters at (1, 1) past where the one before left");
            }
            std::set<std::pair<int64_t, int64_t>> tileRows;
            for (int64_t j = 0; j < c.tiles; ++j) {
                const int64_t r = lay.N + 1 + j;
                require(main[r][0] == pix[j][(P - 1) / 2][0] && main[r][1] == pix[j][(P - 1) / 2][1],
                        "A tile row sits at pixel (P - 1)/2 of its tile");
                tileRows.insert({main[r][0], main[r][1]});
            }
            require(int64_t(tileRows.size()) == c.tiles, "No two tile rows sit at one position");
        }
        const int64_t forkTargets = c.tiles * (P - 1);
        std::cout << "canvas image=" << H << "x" << W << " canvas=" << c.Hc << "x" << c.Wc << " tiles=" << c.ny << "x"
                  << c.nx << " offset=" << c.ay << "," << c.ax << " fork_targets=" << forkTargets
                  << " repeated=" << forkTargets - (c.Hc * c.Wc - 1) << '\n';
    }
    Canvas sd19(128, 128, torch::kCPU);
    require(sd19.Hc == 137 && sd19.Wc == 137 && sd19.tiles == 289 && sd19.ay == 4 && sd19.ax == 4,
            "The canvas of SD19 is 137 x 137 with 289 tiles");
    auto list = [](const Tensor &t) { return std::vector<int64_t>(t.data_ptr<int64_t>(), t.data_ptr<int64_t>() + t.numel()); };
    Layout rec(sd19, false, torch::kFloat64), drawing(sd19, true, torch::kFloat64);
    require(rec.L == 295 && rec.N == 1 && rec.text == 292 && list(rec.rows) == std::vector<int64_t>{0, 290, 291, 292, 293} &&
                list(rec.targets) == std::vector<int64_t>{MEDIUM_IMAGE, END_IMAGE, TEXT, Digit, END_TEXT},
            "The targets of the recognition order");
    require(drawing.L == 295 && drawing.N == 4 && drawing.text == 0 && list(drawing.rows) == std::vector<int64_t>{0, 1, 2, 3, 293} &&
                list(drawing.targets) == std::vector<int64_t>{Digit, END_TEXT, IMAGE, MEDIUM_IMAGE, END_IMAGE},
            "The targets of the drawing order");
    // With Emb = 0 every target costs ln V: one in L_text, and in L_img four tokens and every pixel of
    // every tile once, pixel 0 from the row before the tile and pixel k ≥ 1 from row k − 1 of its fork.
    torch::manual_seed(3);
    Model m(Config{8, 2, 1, 8, 1}, torch::kFloat64);
    torch::NoGradGuard guard;
    m.emb.zero_();
    auto images = torch::randint(0, 256, {1, 128, 128}, torch::kUInt8);
    auto labels = torch::tensor({4}, torch::kInt64);
    auto tiles = sd19.tiles_of(images);
    auto rows = encode_tiles(m, sd19, tiles, 64);
    const double lnV = std::log(double(V));
    for (const Layout *lay : {&rec, &drawing}) {
        auto loss = losses(m, *lay, stream(m, *lay, tiles, labels, rows, true), tiles, labels);
        std::cout << "zero_emb order=" << (lay->drawing ? "drawing" : "recognition") << " L_text/lnV="
                  << loss.text.item<double>() / lnV << " L_img/lnV=" << loss.image.item<double>() / lnV << '\n';
        require(lay->imageTargets == 4 + sd19.tiles * P && std::abs(loss.text.item<double>() / lnV - 1) < 1e-12 &&
                    std::abs(loss.image.item<double>() / lnV - lay->imageTargets) < 1e-9,
                "Every pixel of every tile is the target of one term");
    }
}

// The batch gradient against plain autograd, in FP64: every tile encoded at its own position without
// classes, the attention from its definition, both parts of the loss differentiated directly. The
// blank rows of the 20 × 27 images give equal tiles in different patterns.
void check_update() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    torch::manual_seed(5);
    const Config cfg{16, 2, 4, 24, 2};
    Model m(cfg, opt);
    perturb(m);
    Canvas c(20, 27, opt.device());
    Layout rec(c, false, opt), drawing(c, true, opt);
    const int64_t B = 6, T = c.tiles;
    auto images = torch::randint(0, 4, {B, 20, 27}, opt.dtype(torch::kUInt8)) * 85;
    images.narrow(1, 0, 15).fill_(255);
    auto labels = torch::randint(0, 10, {B}, opt.dtype(torch::kInt64));
    auto params = m.parameters();
    for (bool modalityNorm : {true, false}) {
        m.zero_grad();
        auto stats = accumulate_update(m, c, rec, drawing, images, labels, 2, modalityNorm, 5);
        std::vector<Tensor> mine;
        for (auto &p : params)
            mine.push_back(p.grad().clone());
        m.referenceAttention = true;
        auto tiles = c.tiles_of(images);
        Tensor text = torch::zeros({}, opt), image = torch::zeros({}, opt);
        for (const Layout *lay : {&rec, &drawing}) {
            auto ex = torch::arange(lay->drawing ? 1 : 0, B, 2, labels.options());
            const int64_t b = ex.size(0);
            auto t = tiles.index_select(0, ex), y = labels.index_select(0, ex);
            auto rows = encode(m, t.reshape({b * T, P}).to(torch::kInt64), lay->posPix.repeat({b, 1, 1})).view({b, T, cfg.d});
            auto loss = losses(m, *lay, stream(m, *lay, t, y, rows, true), t, y);
            text = text + loss.text.sum() / B;
            image = image + loss.image.sum() / B;
        }
        m.referenceAttention = false;
        Vars inputs(params.begin(), params.end());
        auto full = [&](const Vars &g) {
            std::vector<Tensor> out;
            for (size_t i = 0; i < params.size(); ++i)
                out.push_back(g[i].defined() ? g[i] : torch::zeros_like(params[i]));
            return out;
        };
        std::vector<Tensor> ref;
        if (modalityNorm) {
            auto gt = full(torch::autograd::grad({text}, inputs, {}, true, false, true));
            auto gi = full(torch::autograd::grad({image}, inputs, {}, false, false, true));
            const double nt = norm(gt), ni = norm(gi);
            for (size_t i = 0; i < params.size(); ++i)
                ref.push_back(gt[i] / nt + gi[i] / ni);
        } else
            ref = full(torch::autograd::grad({text + image}, inputs, {}, false, false, true));
        double worst = 0, scale = 0;
        for (size_t i = 0; i < params.size(); ++i) {
            worst = std::max(worst, (mine[i] - ref[i]).abs().max().item<double>());
            scale = std::max(scale, ref[i].abs().max().item<double>());
        }
        auto sums = stats.sums.cpu();
        const double lossGap = std::abs((sums[0] + sums[2]).item<double>() / B - text.item<double>()) +
                              std::abs((sums[1] + sums[3]).item<double>() / B - image.item<double>());
        std::cout << "update modality_norm=" << modalityNorm << " distinct=" << stats.distinct << "/" << B * T
                  << " L_text=" << text.item<double>() << " L_img=" << image.item<double>()
                  << " max_difference=" << worst << " max_gradient=" << scale << '\n';
        require(worst < 1e-10 * std::max(1.0, scale) && lossGap < 1e-10 * image.item<double>(),
                "Batch gradient differs from autograd");
    }
}

// The sampler against teacher forcing, in FP64 on the CPU through LibTorch and in FP32 on the GPU
// through the kernels: a drawing reread in the drawing order, each prediction the sampler made taken as
// a softmax over the pixel tokens, costs what the sampler paid; the padding stays 255.
void check_draw() {
    struct Case {
        torch::TensorOptions opt;
        Config cfg;
        double tolerance;
    };
    const std::vector<Case> cases{{torch::TensorOptions().dtype(torch::kFloat64), Config{16, 2, 4, 24, 2}, 1e-12},
                                  {torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA),
                                   Config{64, 4, 4, 128, 1}, 2e-5}};
    for (const auto &k : cases)
        for (auto [H, W] : std::vector<std::pair<int64_t, int64_t>>{{17, 24}, {20, 27}}) {
            torch::manual_seed(11);
            Model m(k.cfg, k.opt);
            perturb(m);
            {
                // Pixel rows close together: at initialization a row's own token dominates its logits,
                // and the sampler would only copy the pixel before.
                torch::NoGradGuard guard;
                auto pixels = m.emb.narrow(0, pixel(0), 256);
                pixels.copy_(pixels[0] + 0.1 * pixels);
            }
            Canvas c(H, W, k.opt.device());
            Layout lay(c, true, k.opt);
            auto digits = torch::tensor({3, 7, 0}, torch::kInt64).to(k.opt.device());
            const int64_t b = digits.size(0), T = c.tiles;
            auto drawn = draw(m, c, lay, digits);
            torch::NoGradGuard guard;
            auto tiles = drawn.canvas.index_select(1, c.at.reshape({-1})).view({b, T, P});
            auto rows = encode(m, tiles.reshape({b * T, P}), lay.posPix.repeat({b, 1, 1})).view({b, T, k.cfg.d});
            auto read = stream(m, lay, tiles, digits, rows, true);
            auto pixels = rms(m.emb).narrow(0, pixel(0), 256).t();
            auto logp = [&](const Tensor &o, const Tensor &v) {
                return torch::matmul(o, pixels).log_softmax(-1).gather(-1, v.unsqueeze(-1)).squeeze(-1);
            };
            auto fresh = c.fresh.to(k.opt.dtype());
            auto paid = logp(read.main.select(1, lay.N), tiles.select(1, 0).select(1, 0)) * fresh[0][0] +
                        (logp(read.forks, tiles.narrow(2, 1, P - 1)) * fresh.narrow(1, 1, P - 1)).sum({1, 2});
            const double worst = ((paid - drawn.logp).abs().max() / drawn.logp.abs().max().clamp_min(1)).item<double>();
            auto padding = drawn.canvas.view({b, c.Hc, c.Wc}).clone();
            padding.narrow(1, c.ay, H).narrow(2, c.ax, W).fill_(255);
            std::cout << "draw " << (k.opt.device().is_cuda() ? "cuda" : "cpu") << ' ' << k.opt.dtype() << " image=" << H
                      << "x" << W << " log_p_per_pixel=" << drawn.logp.mean().item<double>() / (H * W)
                      << " max_relative_difference=" << worst
                      << '\n';
            require(worst < k.tolerance, "A drawing reread in the drawing order costs a different amount");
            require(!c.fresh.select(1, 0).narrow(0, 1, T - 1).any().item<bool>(),
                    "Every tile after the first starts at a pixel already drawn");
            require(padding.eq(255).all().item<bool>(), "The padding stays background");
        }
}

// A whole batch gradient in FP32 through every kernel against the same in FP64 through LibTorch: the
// kernels' layouts as the model uses them, in enc, the main stream and the forks, both orders.
void check_fused_update() {
    auto o64 = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA), o32 = o64.dtype(torch::kFloat32);
    for (Config cfg : {Config{64, 4, 4, 128, 1}, Config{32, 4, 3, 48, 2}}) {
        torch::manual_seed(13);
        Model m64(cfg, o64), m32(cfg, o32);
        perturb(m64);
        auto p64 = m64.parameters(), p32 = m32.parameters();
        {
            torch::NoGradGuard guard;
            for (size_t i = 0; i < p64.size(); ++i)
                p32[i].copy_(p64[i]);
        }
        Canvas c(20, 27, o64.device());
        Layout rec64(c, false, o64), draw64(c, true, o64), rec32(c, false, o32), draw32(c, true, o32);
        const int64_t B = 6;
        auto images = torch::randint(0, 4, {B, 20, 27}, o64.dtype(torch::kUInt8)) * 85;
        images.narrow(1, 0, 15).fill_(255);
        auto labels = torch::randint(0, 10, {B}, o64.dtype(torch::kInt64));
        auto s64 = accumulate_update(m64, c, rec64, draw64, images, labels, 2, true, 5);
        auto s32 = accumulate_update(m32, c, rec32, draw32, images, labels, 2, true, 5);
        double worst = 0, scale = 0;
        for (size_t i = 0; i < p64.size(); ++i) {
            worst = std::max(worst, (p32[i].grad().to(torch::kFloat64) - p64[i].grad()).abs().max().item<double>());
            scale = std::max(scale, p64[i].grad().abs().max().item<double>());
        }
        const double lossGap = ((s32.sums - s64.sums).abs() / s64.sums.abs().clamp_min(1e-30)).max().item<double>();
        std::cout << "update cuda fp32 against libtorch fp64 d=" << cfg.d << " heads=" << cfg.heads
                  << " max_gradient_difference=" << worst << " max_gradient=" << scale
                  << " max_relative_loss_difference=" << lossGap << '\n';
        require(worst < 1e-4 * scale && lossGap < 1e-5, "Fused batch gradient differs from FP64");
    }
}
} // namespace centi_v2
