#include "v3.hpp"
#include "records.hpp"
#include <iostream>
#include <set>

namespace centi_v3 {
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
// Images [B, H, W] of a few byte values, their top rows background: many tiles repeat.
Tensor sparse_images(int64_t B, int64_t H, int64_t W, torch::TensorOptions opt) {
    auto images = torch::randint(0, 4, {B, H, W}, opt.dtype(torch::kUInt8)) * 85;
    images.narrow(1, 0, (3 * H) / 4).fill_(255);
    return images;
}
} // namespace

// §1 on the canvas of SD19 and on small ones: the snake visits every pixel of the canvas, steps to a
// neighbour, starts each tile at the last pixel of the one before, covers an s × s square with each
// tile, pixel (P − 1)/2 at its center, walks it as its walk from the corner says, and ends at the bottom
// right corner; draw samples each pixel of the image once; the positions of both orders are continuous,
// and the tile rows sit at the centers of their tiles, no two at one position. §1 target: the targets
// of the main stream in both orders, EOS last.
void check_canvas() {
    const std::vector<std::pair<int64_t, int64_t>> sizes{{128, 128}, {20, 27}, {17, 24}, {1, 1}, {9, 40}, {40, 9}};
    for (auto [H, W] : sizes) {
        Canvas c(H, W, torch::kCPU);
        auto yx = c.yx.accessor<int64_t, 3>();
        auto local = c.local.accessor<int64_t, 3>();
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
            }
            require(int64_t(own.size()) == P && *ys.rbegin() - *ys.begin() == s - 1 && *xs.rbegin() - *xs.begin() == s - 1,
                    "A tile is an s x s square");
            require(yx[j][(P - 1) / 2][0] == *ys.begin() + (s - 1) / 2 && yx[j][(P - 1) / 2][1] == *xs.begin() + (s - 1) / 2,
                    "Pixel (P - 1)/2 of a tile is its center");
            const int64_t w = c.walks[j];
            for (int64_t k = 0; k < P; ++k)
                require(yx[j][k][0] - *ys.begin() == local[w][k][0] && yx[j][k][1] - *xs.begin() == local[w][k][1],
                        "A tile is walked as its walk from the corner says");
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
        // Pixel targets: the row before each tile, rows 0 … P − 2 of each fork, and the row of the last pixel
        // of every fork but the last; each pixel of the canvas is new at one of them.
        const int64_t pixelTargets = c.tiles * (P + 1) - 1;
        std::cout << "canvas image=" << H << "x" << W << " canvas=" << c.Hc << "x" << c.Wc << " tiles=" << c.ny << "x"
                  << c.nx << " offset=" << c.ay << "," << c.ax << " pixel_targets=" << pixelTargets
                  << " repeated=" << pixelTargets - c.Hc * c.Wc << '\n';
    }
    Canvas sd19(128, 128, torch::kCPU);
    require(sd19.Hc == 137 && sd19.Wc == 137 && sd19.tiles == 289 && sd19.ay == 4 && sd19.ax == 4,
            "The canvas of SD19 is 137 x 137 with 289 tiles");
    auto list = [](const Tensor &t) { return std::vector<int64_t>(t.data_ptr<int64_t>(), t.data_ptr<int64_t>() + t.numel()); };
    Layout rec(sd19, false, torch::kFloat64), drawing(sd19, true, torch::kFloat64);
    require(rec.L == 295 && rec.N == 1 && rec.text == 292 &&
                list(rec.rows) == std::vector<int64_t>{0, 290, 291, 292, 293, 294} &&
                list(rec.targets) == std::vector<int64_t>{MEDIUM_IMAGE, END_IMAGE, TEXT, Digit, END_TEXT, EOS},
            "The targets of the recognition order");
    require(drawing.L == 295 && drawing.N == 4 && drawing.text == 0 &&
                list(drawing.rows) == std::vector<int64_t>{0, 1, 2, 3, 293, 294} &&
                list(drawing.targets) == std::vector<int64_t>{Digit, END_TEXT, IMAGE, MEDIUM_IMAGE, END_IMAGE, EOS},
            "The targets of the drawing order");
    // With Emb = 0 every target costs ln V: one in L_text, and in L_img five tokens and every pixel of
    // every tile once, the pixel a tile starts with from the row before the tile and pixel k ≥ 1 from
    // row k − 1 of its fork, and once more the target of each tile row, from the row of the last pixel of
    // its fork.
    torch::manual_seed(3);
    Model m(Config{8, 2, 1, 8, 1}, torch::kFloat64);
    torch::NoGradGuard guard;
    m.emb.zero_();
    auto images = torch::randint(0, 256, {1, 128, 128}, torch::kUInt8);
    auto labels = torch::tensor({4}, torch::kInt64);
    auto tiles = sd19.tiles_of(images);
    const double lnV = std::log(double(V));
    auto rows = tile_rows(m, sd19, tiles, 64);
    for (const Layout *lay : {&rec, &drawing}) {
        auto loss = losses(m, *lay, stream(m, *lay, tiles, labels, rows, true), tiles, labels);
        std::cout << "zero_emb order=" << (lay->drawing ? "drawing" : "recognition") << " L_text/lnV="
                  << loss.text.item<double>() / lnV << " L_img/lnV=" << loss.image.item<double>() / lnV << '\n';
        require(lay->imageTargets == 5 + sd19.tiles * (P + 1) && std::abs(loss.text.item<double>() / lnV - 1) < 1e-12 &&
                    std::abs(loss.image.item<double>() / lnV - lay->imageTargets) < 1e-9,
                "Every pixel of every tile is the target of one term, and every tile row's target of one more");
    }
    // The row of the last pixel of the fork of tile j predicts what tile row j does: its own last pixel,
    // which tile j + 1 starts with, and after the last tile END_IMAGE. Its terms are what L_img loses when
    // that row is zero, and each then costs ln V.
    torch::manual_seed(4);
    Model random(Config{8, 2, 2, 8, 1}, torch::kFloat64);
    Canvas small(20, 27, torch::kCPU);
    for (bool order : {false, true}) {
        Layout lay(small, order, torch::kFloat64);
        auto pictures = torch::randint(0, 256, {2, 20, 27}, torch::kUInt8);
        auto digits = torch::tensor({4, 7}, torch::kInt64);
        auto t = small.tiles_of(pictures);
        auto out = stream(random, lay, t, digits, tile_rows(random, small, t, 64), true);
        auto blank = out.forks.clone();
        blank.select(2, P - 1).zero_();
        auto gap = losses(random, lay, out, t, digits).image - losses(random, lay, Outputs{out.main, blank}, t, digits).image;
        auto own = t.select(2, P - 1).to(torch::kInt64) + pixel(0);
        own.select(1, small.tiles - 1).fill_(END_IMAGE);
        auto z = torch::matmul(out.forks.select(2, P - 1), rms(random.emb).t());
        auto want = (z.logsumexp(-1) - z.gather(-1, own.unsqueeze(-1)).squeeze(-1)).sum(1) - small.tiles * lnV;
        const double worst = (gap - want).abs().max().item<double>();
        std::cout << "last_fork_row order=" << (order ? "drawing" : "recognition") << " max_difference=" << worst << '\n';
        require(worst < 1e-10, "The row of the last pixel of a fork predicts its own last pixel, END_IMAGE after the last tile");
    }
}

namespace {
// §4: enc(T) of every tile of tiles [b, T, P] as its definition has it: step over pixels(T) at the
// tile's positions in the order `lay`, one sequence per tile, read at its last row. [b, T, d].
Tensor enc_by_sequence(Model &m, const Layout &lay, const Tensor &tiles) {
    const int64_t b = tiles.size(0), T = tiles.size(1), d = m.cfg.d;
    auto table = rms(m.emb);
    std::vector<Tensor> rows;
    for (int64_t j = 0; j < T; ++j) {
        Cache sequence(m, b, P, table.options());
        auto pixels = table.index_select(0, (tiles.select(1, j).to(torch::kInt64) + pixel(0)).reshape({-1})).view({b, P, d});
        rows.push_back(rms(advance(m, sequence, pixels, lay.posPix[j]).select(1, P - 1)));
    }
    return torch::stack(rows, 1);
}
} // namespace

// Pass 1 and the batch gradient against their definitions, in FP64. First the tile rows, each distinct
// tile once at positions from its corner, three tiles a call, against enc_by_sequence at the positions of
// both orders with the attention from its definition; then the batch gradient against plain autograd
// through enc_by_sequence, every tile read, both parts of the loss differentiated directly.
void check_update() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    torch::manual_seed(5);
    const Config cfg{16, 2, 4, 24, 2};
    Model m(cfg, opt);
    perturb(m);
    Canvas c(20, 27, opt.device());
    Layout rec(c, false, opt), drawing(c, true, opt);
    const int64_t B = 6, T = c.tiles;
    auto images = sparse_images(B, 20, 27, opt);
    auto labels = torch::randint(0, 10, {B}, opt.dtype(torch::kInt64));
    auto tiles = c.tiles_of(images);
    {
        torch::NoGradGuard guard;
        const int64_t count = distinct(c, tiles).bytes.size(0);
        auto mine = tile_rows(m, c, tiles, 3);
        m.referenceAttention = true;
        for (const Layout *lay : {&rec, &drawing}) {
            auto ref = enc_by_sequence(m, *lay, tiles);
            const double worst = (mine - ref).abs().max().item<double>();
            std::cout << "enc order=" << (lay->drawing ? "drawing" : "recognition") << " tiles=" << B * T
                      << " distinct=" << count << " max_difference=" << worst << '\n';
            require(count < B * T && worst < 1e-12, "enc differs from step over the pixels of the tile");
        }
        m.referenceAttention = false;
    }
    auto params = m.parameters();
    for (bool modalityNorm : {true, false}) {
        m.zero_grad();
        auto sums = accumulate_update(m, c, rec, drawing, images, labels, 2, modalityNorm, 5).sums.cpu();
        std::vector<Tensor> mine;
        for (auto &p : params)
            mine.push_back(p.grad().clone());
        m.referenceAttention = true;
        Tensor text = torch::zeros({}, opt), image = torch::zeros({}, opt);
        for (const Layout *lay : {&rec, &drawing}) {
            auto ex = torch::arange(lay->drawing ? 1 : 0, B, 2, labels.options());
            auto t = tiles.index_select(0, ex), y = labels.index_select(0, ex);
            auto loss = losses(m, *lay, stream(m, *lay, t, y, enc_by_sequence(m, *lay, t), true), t, y);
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
        const double lossGap = std::abs((sums[0] + sums[2]).item<double>() / B - text.item<double>()) +
                               std::abs((sums[1] + sums[3]).item<double>() / B - image.item<double>());
        std::cout << "update modality_norm=" << modalityNorm << " L_text=" << text.item<double>()
                  << " L_img=" << image.item<double>() << " max_difference=" << worst << " max_gradient=" << scale << '\n';
        require(worst < 1e-10 * std::max(1.0, scale) && lossGap < 1e-10 * image.item<double>(),
                "Batch gradient differs from autograd");
    }
}

// The sampler against teacher forcing, in FP64 on the CPU through LibTorch and in FP32 on the GPU
// through the kernels: a drawing reread in the drawing order, each prediction the sampler made taken as
// a softmax over the pixel tokens, costs what the sampler paid; the padding stays 255. The image sizes
// include canvases without padding, where the size row draws the first pixel.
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
        for (auto [H, W] : std::vector<std::pair<int64_t, int64_t>>{{17, 24}, {20, 27}, {9, 9}, {25, 25}}) {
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
            auto read = stream(m, lay, tiles, digits, tile_rows(m, c, tiles, 64), true);
            auto pixels = rms(m.emb).narrow(0, pixel(0), 256).t();
            auto logp = [&](const Tensor &o, const Tensor &v) {
                return torch::matmul(o, pixels).log_softmax(-1).gather(-1, v.unsqueeze(-1)).squeeze(-1);
            };
            auto fresh = c.fresh.to(k.opt.dtype());
            auto paid = logp(read.main.select(1, lay.N), tiles.select(1, 0).select(1, 0)) * fresh[0][0] +
                        (logp(read.forks.narrow(2, 0, P - 1), tiles.narrow(2, 1, P - 1)) * fresh.narrow(1, 1, P - 1)).sum({1, 2});
            const double worst = ((paid - drawn.logp).abs().max() / drawn.logp.abs().max().clamp_min(1)).item<double>();
            auto padding = drawn.canvas.view({b, c.Hc, c.Wc}).clone();
            padding.narrow(1, c.ay, H).narrow(2, c.ax, W).fill_(255);
            std::cout << "draw " << (k.opt.device().is_cuda() ? "cuda" : "cpu") << ' ' << k.opt.dtype() << " image=" << H
                      << "x" << W << " canvas=" << c.Hc << "x" << c.Wc << " first_pixel_drawn=" << c.fresh[0][0].item<bool>()
                      << " log_p_per_pixel=" << drawn.logp.mean().item<double>() / (H * W)
                      << " max_relative_difference=" << worst << '\n';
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
        auto images = sparse_images(B, 20, 27, o64);
        auto labels = torch::randint(0, 10, {B}, o64.dtype(torch::kInt64));
        auto s64 = accumulate_update(m64, c, rec64, draw64, images, labels, 2, true, 7).sums;
        auto s32 = accumulate_update(m32, c, rec32, draw32, images, labels, 2, true, 7).sums;
        double worst = 0, scale = 0;
        for (size_t i = 0; i < p64.size(); ++i) {
            worst = std::max(worst, (p32[i].grad().to(torch::kFloat64) - p64[i].grad()).abs().max().item<double>());
            scale = std::max(scale, p64[i].grad().abs().max().item<double>());
        }
        const double lossGap = ((s32 - s64).abs() / s64.abs().clamp_min(1e-30)).max().item<double>();
        std::cout << "update cuda fp32 against libtorch fp64 d=" << cfg.d << " heads=" << cfg.heads
                  << " max_gradient_difference=" << worst << " max_gradient=" << scale
                  << " max_relative_loss_difference=" << lossGap << '\n';
        require(worst < 1e-4 * scale && lossGap < 1e-5, "Fused batch gradient differs from FP64");
    }
}
} // namespace centi_v3
