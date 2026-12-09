#include "two_pass.hpp"
#include "records.hpp"
#include <iostream>

namespace twopass {
std::pair<Tensor, Tensor> fresh_predictions(const Geometry &g) {
    auto pix = g.pix.cpu();
    auto at = pix.accessor<int64_t, 2>();
    std::vector<bool> drawn(g.padded * g.padded);
    auto main = torch::zeros({g.tiles}, torch::kBool), fork = torch::zeros({g.tiles, g.pixels - 1}, torch::kBool);
    for (int64_t j = 0; j < g.tiles; ++j)
        for (int64_t k = 0; k < g.pixels; ++k) {
            const auto p = at[j][k];
            if (!drawn[p])
                (k == 0 ? main[j] : fork[j][k - 1]).fill_(true);
            drawn[p] = true;
        }
    return {main.to(g.pix.device()), fork.to(g.pix.device())};
}

// Tiles one after another; inside a tile, pixel by pixel through its fork. A pixel drawn by an
// earlier tile is taken from the canvas; only pixel (0, 0) comes from the main stream. A finished
// tile is read alone (enc) and its row joins the main stream.
Drawn draw(Model &m, const Geometry &g, const Layout &lay, const Tensor &given, int64_t b) {
    torch::NoGradGuard guard;
    const auto floats = m.emb.options();
    const auto longs = floats.dtype(torch::kInt64);
    const int64_t T = g.tiles, P = g.pixels, N = lay.N;
    auto embn = rms(m.emb);
    auto pixelRows = embn.narrow(0, 0, Bytes).t(), controlRows = embn.narrow(0, TextId, Controls).t();
    auto token = [&](int64_t id) { return embn[id].view({1, 1, m.cfg.d}).expand({b, 1, m.cfg.d}); };
    Cache main(m, b, g.rows, floats);
    std::vector<Tensor> opening;
    for (int64_t r = 0; r <= N; ++r)
        opening.push_back(lay.tokens[r] == -2 ? embn.index_select(0, given + Digit0).unsqueeze(1) : token(lay.tokens[r]));
    auto last = advance(m, main, torch::cat(opening, 1), lay.posMain.narrow(0, 0, N + 1)).select(1, N);
    Drawn out{torch::full({b, g.padded * g.padded}, -1, longs), torch::zeros({b}, floats), Tensor(), Tensor()};
    auto [mainFresh, forkFresh] = fresh_predictions(g);
    auto mf = mainFresh.cpu(), ff = forkFresh.cpu();
    auto pix = g.pix.cpu();
    auto pixAt = pix.accessor<int64_t, 2>();
    // The pixel at canvas address p: sampled from `logits` if fresh, else read from the canvas.
    auto next = [&](const Tensor &logits, bool fresh, int64_t p) {
        if (!fresh)
            return out.canvas.select(1, p).clone();
        auto logp = logits.log_softmax(-1);
        auto value = torch::multinomial(logp.exp(), 1).squeeze(1);
        out.cost -= logp.gather(1, value.unsqueeze(1)).squeeze(1);
        out.canvas.select(1, p).copy_(value);
        return value;
    };
    for (int64_t j = 0; j < T; ++j) {
        auto fork = main.fork(P);
        std::vector<Tensor> pixels{next(torch::matmul(last, pixelRows), mf[j].item<bool>(), pixAt[j][0])};
        for (int64_t k = 0; k < P; ++k) {
            auto x = embn.index_select(0, pixels.back()).unsqueeze(1);
            auto y = advance(m, fork, x, lay.posPix[j].narrow(0, k, 1)).select(1, 0);
            if (k + 1 < P)
                pixels.push_back(next(torch::matmul(y, pixelRows), ff[j][k].item<bool>(), pixAt[j][k + 1]));
        }
        auto row = encode(m, g, torch::stack(pixels, 1));
        last = advance(m, main, row.unsqueeze(1), lay.posMain.narrow(0, N + 1 + j, 1)).select(1, 0);
    }
    out.closure = -torch::matmul(last, controlRows).log_softmax(-1).select(1, EndImageId - TextId);
    if (!lay.labelFirst) {
        auto rows = torch::cat({token(EndImageId), token(TextId)}, 1);
        auto y = advance(m, main, rows, lay.posMain.narrow(0, N + 1 + T, 2));
        out.digits = torch::matmul(y.select(1, 1), embn.narrow(0, Digit0, 10).t());
    }
    return out;
}

// A drawing reread by teacher forcing in its own order must cost what the sampler paid, close
// with the same END_IMAGE loss and name the same digit. FP64 on the CPU, a 20 × 20 image.
void check_draw() {
    auto opt = torch::TensorOptions().dtype(torch::kFloat64);
    torch::manual_seed(11);
    Model m(Config{16, 2, 4, 24, 2}, opt);
    m.delta.data().normal_(0, 0.3);
    Geometry g(20, opt);
    auto [mainFresh, forkFresh] = fresh_predictions(g);
    const int64_t b = 3;
    for (bool first : {false, true}) {
        Layout lay(g, first, opt);
        auto given = torch::tensor({3, 7, 0}, torch::kInt64);
        auto drawn = draw(m, g, lay, given, b);
        torch::NoGradGuard guard;
        auto tiles = drawn.canvas.index_select(1, g.pix.reshape({-1})).view({b, g.tiles, g.pixels});
        auto rows = encode(m, g, tiles.reshape({-1, g.pixels})).view({b, g.tiles, m.cfg.d});
        auto read = stream(m, g, lay, tiles, given, rows, true);
        auto cost = (read.mainPixelCE * mainFresh).sum(1) + (read.forkPixelCE * forkFresh).sum({1, 2});
        double worst = std::max((cost - drawn.cost).abs().max().item<double>(),
                                (read.endImage - drawn.closure).abs().max().item<double>());
        if (!first)
            worst = std::max(worst, (read.digitLogits - drawn.digits).abs().max().item<double>());
        std::cout << "draw label_first=" << first << " cost=" << drawn.cost[0].item<double>()
                  << " fresh_pixels=" << mainFresh.sum().item<int64_t>() + forkFresh.sum().item<int64_t>()
                  << " max_difference=" << worst << '\n';
        centi::require(worst < 1e-9, "A drawing reread in its own order costs a different amount");
        centi::require(mainFresh.sum().item<int64_t>() + forkFresh.sum().item<int64_t>() == g.padded * g.padded,
                       "Every padded pixel is sampled once");
    }
}
} // namespace twopass
