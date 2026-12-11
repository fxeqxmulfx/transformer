#include "v3.hpp"
#include "records.hpp"

namespace centi_v3 {
// §13: the rows of the drawing order made piece by piece over the KV cache of the rows before them. The
// prompt TEXT, D_c, END_TEXT, IMAGE, MEDIUM_IMAGE goes in one step, then the tiles one after another. A
// step of the fork of a tile takes its pixels up to the next one to draw, which is drawn from the output
// of the step's last row over the pixel tokens; a pixel of the padding is given, 255, and a pixel shared
// with an earlier tile is taken from the canvas. The rows from the last drawn pixel of a tile on predict
// nothing drawn and no other row sees the fork, so it stops before them. A finished tile is read alone
// (enc), and its row joins the main stream at the tile's center, the last tile's too.
Drawn draw(Model &m, const Canvas &c, const Layout &lay, const Tensor &digits) {
    centi::require(lay.drawing, "draw reads in the drawing order");
    torch::NoGradGuard guard;
    const auto floats = m.emb.options();
    const int64_t b = digits.size(0), T = c.tiles, N = lay.N, d = m.cfg.d;
    auto table = rms(m.emb);
    auto pixels = table.narrow(0, pixel(0), 256).t(); // Ê of the pixel tokens, in the order of bytes
    Cache main(m, b, N + 1 + T, floats); // the prompt and the rows of the tiles
    std::vector<Tensor> prompt;
    for (int64_t r = 0; r <= N; ++r)
        prompt.push_back(lay.tokens[r] == Digit ? table.index_select(0, digits + D(0)).unsqueeze(1)
                                                : table[lay.tokens[r]].view({1, 1, d}).expand({b, 1, d}));
    // The size token predicts the first pixel of the canvas.
    auto o = advance(m, main, torch::cat(prompt, 1), lay.posMain.narrow(0, 0, N + 1)).select(1, N);
    Drawn out{torch::full({b, c.Hc * c.Wc}, 255, floats.dtype(torch::kInt64)), torch::zeros({b}, floats)};
    auto fresh = c.fresh.cpu(), atHost = c.at.cpu();
    auto freshAt = fresh.accessor<bool, 2>();
    auto atAt = atHost.accessor<int64_t, 2>();
    for (int64_t j = 0; j < T; ++j) {
        auto fork = main.fork(P - 1); // the fork of tile j reads S[0 : N + 1 + j]
        auto at = c.at[j];
        int64_t start = 0;
        for (int64_t k = 0; k < P; ++k) {
            if (!freshAt[j][k])
                continue;
            if (k > start) { // the pixels start … k − 1, known by now, in one step
                auto known = out.canvas.index_select(1, at.narrow(0, start, k - start)) + pixel(0);
                auto x = table.index_select(0, known.reshape({-1})).view({b, k - start, d});
                o = advance(m, fork, x, lay.posPix[j].narrow(0, start, k - start)).select(1, k - start - 1);
            }
            auto logp = torch::matmul(o, pixels).log_softmax(-1);
            auto v = torch::multinomial(logp.exp(), 1);
            out.logp += logp.gather(1, v).squeeze(1);
            out.canvas.select(1, atAt[j][k]).copy_(v.squeeze(1));
            start = k;
        }
        auto row = encode(m, c, out.canvas.index_select(1, at), c.walks[j]).unsqueeze(1);
        // Only its keys and values, for the rows after it: it predicts the last pixel of tile j, on the
        // canvas, or after the last tile END_IMAGE, which the layout gives.
        advance(m, main, row, lay.posMain.narrow(0, N + 1 + j, 1));
    }
    return out;
}
} // namespace centi_v3
