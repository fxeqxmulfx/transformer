#include "v2.hpp"
#include "records.hpp"

namespace centi_v2 {
// The rows of the drawing order made one after another over the KV cache of the rows before each. A
// pixel of the image not yet chosen is drawn from the softmax over the pixel tokens; a pixel of the
// padding is given, 255; a pixel shared with an earlier tile is taken from the canvas. A finished tile
// is read alone (enc) and its row joins the main stream at the tile's center, except the last, which no
// fork reads.
Drawn draw(Model &m, const Canvas &c, const Layout &lay, const Tensor &digits) {
    centi::require(lay.drawing, "draw reads in the drawing order");
    torch::NoGradGuard guard;
    const auto floats = m.emb.options();
    const int64_t b = digits.size(0), T = c.tiles, N = lay.N, d = m.cfg.d;
    auto table = rms(m.emb);
    auto pixels = table.narrow(0, pixel(0), 256).t(); // Ê of the pixel tokens, in the order of bytes
    Cache main(m, b, N + T, floats);
    std::vector<Tensor> opening;
    for (int64_t r = 0; r <= N; ++r)
        opening.push_back(lay.tokens[r] == Digit ? table.index_select(0, digits + D(0)).unsqueeze(1)
                                                 : table[lay.tokens[r]].view({1, 1, d}).expand({b, 1, d}));
    // The size token predicts the first pixel of the canvas.
    auto o = advance(m, main, torch::cat(opening, 1), lay.posMain.narrow(0, 0, N + 1)).select(1, N);
    Drawn out{torch::full({b, c.Hc * c.Wc}, 255, floats.dtype(torch::kInt64)), torch::zeros({b}, floats)};
    auto fresh = c.fresh.cpu(), at = c.at.cpu();
    auto freshAt = fresh.accessor<bool, 2>();
    auto atAt = at.accessor<int64_t, 2>();
    for (int64_t j = 0; j < T; ++j) {
        auto fork = main.fork(P - 1); // the fork of tile j reads S[0 : N + 1 + j]
        std::vector<Tensor> tile;
        for (int64_t k = 0; k < P; ++k) {
            auto pixelOnCanvas = out.canvas.select(1, atAt[j][k]);
            if (freshAt[j][k]) {
                auto logp = torch::matmul(o, pixels).log_softmax(-1);
                auto v = torch::multinomial(logp.exp(), 1);
                out.logp += logp.gather(1, v).squeeze(1);
                pixelOnCanvas.copy_(v.squeeze(1));
            }
            tile.push_back(pixelOnCanvas.clone());
            if (k + 1 < P) // the fork reads the first P − 1 pixels: the last has no next one in its tile
                o = advance(m, fork, table.index_select(0, tile.back() + pixel(0)).unsqueeze(1),
                            lay.posPix[j].narrow(0, k, 1))
                        .select(1, 0);
        }
        if (j + 1 < T) {
            auto row = encode(m, torch::stack(tile, 1), lay.posPix[j].unsqueeze(0).expand({b, P, 2}));
            advance(m, main, row.unsqueeze(1), lay.posMain.narrow(0, N + 1 + j, 1));
        }
    }
    return out;
}
} // namespace centi_v2
