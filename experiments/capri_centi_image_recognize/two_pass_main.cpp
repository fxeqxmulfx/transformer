// centi-two-pass: train and evaluate the two-pass Capri-Centi of model_en.md on NIST SD19 digits.
#include "sd19.hpp"
#include "two_pass.hpp"
#include <chrono>
#include <cmath>
#include <iostream>

using namespace twopass;
using centi::require;
using Clock = std::chrono::steady_clock;

namespace {
struct Options {
    std::string data, run, output;
    Config cfg;
    int64_t batch = 256, micro = 4, updates = 0, steps = -1, logEvery = 10, saveEvery = 50, evalBatch = 16,
            evalImages = -1, evalLimit = 0, encodeChunk = 1024;
    double lr = 0.003;
    int seed = 17;
    bool modalityNorm = false, bothOrders = false, resume = false, givenDigits = false;
};
Options parse(int argc, char **argv) {
    Options o;
    for (int i = 2; i < argc; ++i) {
        std::string key = argv[i];
        auto value = [&]() -> std::string {
            require(i + 1 < argc, "Missing value for " + key);
            return argv[++i];
        };
        auto integer = [&] { return std::stoll(value()); };
        if (key == "--data") o.data = value();
        else if (key == "--run") o.run = value();
        else if (key == "--width") o.cfg.d = integer();
        else if (key == "--heads") o.cfg.heads = integer();
        else if (key == "--depth") o.cfg.depth = integer();
        else if (key == "--ffn") o.cfg.inner = integer();
        else if (key == "--middle-loops") o.cfg.loops = integer();
        else if (key == "--batch") o.batch = integer();
        else if (key == "--micro") o.micro = integer();
        else if (key == "--updates") o.updates = integer();
        else if (key == "--steps") o.steps = integer();
        else if (key == "--log-every") o.logEvery = integer();
        else if (key == "--save-every") o.saveEvery = integer();
        else if (key == "--eval-batch") o.evalBatch = integer();
        else if (key == "--eval-images") o.evalImages = integer();
        else if (key == "--limit") o.evalLimit = integer();
        else if (key == "--encode-chunk") o.encodeChunk = integer();
        else if (key == "--lr") o.lr = std::stod(value());
        else if (key == "--seed") o.seed = int(integer());
        else if (key == "--modality-norm") o.modalityNorm = true;
        else if (key == "--both-orders") o.bothOrders = true;
        else if (key == "--resume") o.resume = true;
        else if (key == "--given-digits") o.givenDigits = true;
        else if (key == "--output") o.output = value();
        else throw std::runtime_error("Unknown option " + key);
    }
    return o;
}
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// §10: linear warmup over ⌊K/100⌋ updates, cosine cooldown over the last ⌊K/10⌋.
double rate(double peak, int64_t K, int64_t k) {
    const int64_t warm = std::max<int64_t>(1, K / 100), cool = K / 10, start = K - cool;
    if (k <= start || cool == 0)
        return peak * std::min(1.0, double(k) / warm);
    return peak / 2 * (1 + std::cos(M_PI * double(std::min(k, K) - start) / cool));
}
struct Adam {
    std::vector<Tensor> m, v;
    int64_t k = 0;
    explicit Adam(Model &model) {
        for (auto &p : model.parameters())
            m.push_back(torch::zeros_like(p)), v.push_back(torch::zeros_like(p));
    }
    // §10: δ's gradient clipped to norm 1; decay on every parameter except δ.
    void step(Model &model, double lr) {
        torch::NoGradGuard guard;
        auto freq = model.delta.mutable_grad();
        freq.div_(freq.norm().clamp_min(1));
        ++k;
        auto params = model.parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            auto &p = params[i];
            auto grad = p.grad();
            m[i].mul_(0.9).add_(grad, 0.1);
            v[i].mul_(0.98).addcmul_(grad, grad, 0.02);
            if (!p.is_same(model.delta))
                p.mul_(1 - lr * 0.1);
            auto den = v[i].sqrt().div_(std::sqrt(1 - std::pow(0.98, k))).add_(1e-8);
            p.addcdiv_(m[i], den, -lr / (1 - std::pow(0.9, k)));
        }
    }
};
Tensor config_tensor(const Options &o) {
    return torch::tensor({o.cfg.d, o.cfg.heads, o.cfg.depth, o.cfg.inner, o.cfg.loops, o.batch, o.updates,
                          int64_t(o.modalityNorm), int64_t(o.bothOrders), int64_t(o.seed), int64_t(std::llround(o.lr * 1e6))});
}
void save(const std::string &path, Model &model, const Adam &adam, const Options &o) {
    torch::serialize::OutputArchive ar;
    for (const auto &item : model.named_parameters())
        ar.write(item.key(), item.value());
    for (size_t i = 0; i < adam.m.size(); ++i)
        ar.write("adam_m_" + std::to_string(i), adam.m[i]), ar.write("adam_v_" + std::to_string(i), adam.v[i]);
    ar.write("k", torch::tensor(adam.k));
    ar.write("config", config_tensor(o));
    ar.save_to(path + ".tmp");
    std::filesystem::rename(path + ".tmp", path);
}
void load(const std::string &path, Model &model, Adam *adam, const Options *o) {
    torch::serialize::InputArchive ar;
    ar.load_from(path, torch::kCUDA);
    torch::NoGradGuard guard;
    auto get = [&](const std::string &key) {
        Tensor t;
        ar.read(key, t);
        return t;
    };
    for (auto &item : model.named_parameters())
        item.value().copy_(get(item.key()));
    if (o) {
        auto saved = get("config").cpu();
        require(saved.narrow(0, 0, 5).equal(config_tensor(*o).narrow(0, 0, 5)), "Architecture differs from checkpoint");
        if (adam)
            require(saved.equal(config_tensor(*o)), "Training options differ from checkpoint");
    }
    if (adam) {
        for (size_t i = 0; i < adam->m.size(); ++i)
            adam->m[i].copy_(get("adam_m_" + std::to_string(i))), adam->v[i].copy_(get("adam_v_" + std::to_string(i)));
        adam->k = get("k").item<int64_t>();
    }
}

struct Images {
    Tensor images, labels;
};
Images upload(const std::vector<centi::DigitExample> &rows, const centi::DigitPixels &pixels, int64_t first, int64_t count) {
    constexpr int64_t side = centi::digitSide;
    auto host = torch::empty({count, side, side}, torch::kUInt8);
    auto labels = torch::empty({count}, torch::kInt64);
    for (int64_t i = 0; i < count; ++i) {
        const auto &ex = rows[first + i];
        std::memcpy(host[i].data_ptr<uint8_t>(), pixels.at(ex.slot), side * side);
        labels[i] = ex.label;
    }
    return {host.to(torch::kCUDA), labels.to(torch::kCUDA)};
}

Tensor encode_batch(Model &model, const Geometry &g, const Tensor &tiles, int64_t chunk) {
    const int64_t b = tiles.size(0);
    auto [distinct, inverse, counts] = at::unique_dim(tiles.view({b * g.tiles, g.pixels}), 0, false, true, false);
    distinct = distinct.to(torch::kInt64);
    auto rows = torch::empty({distinct.size(0), model.cfg.d}, model.emb.options());
    for (int64_t c0 = 0; c0 < distinct.size(0); c0 += chunk) {
        const int64_t c = std::min(chunk, distinct.size(0) - c0);
        rows.narrow(0, c0, c).copy_(encode(model, g, distinct.narrow(0, c0, c)));
    }
    return rows.index_select(0, inverse).view({b, g.tiles, model.cfg.d});
}

// Accuracy and digit CE over every image of the split in the recognition order; with images, the
// pixel and END_IMAGE losses of the first `images` of them in both orders (all when negative).
void evaluate(Model &model, const Geometry &g, const Layout &rec, const Layout &draw,
              const std::vector<centi::DigitExample> &rows, const centi::DigitPixels &pixels, const Options &o,
              const std::string &split) {
    torch::NoGradGuard guard;
    const auto start = Clock::now();
    const int64_t total = o.evalLimit ? std::min<int64_t>(o.evalLimit, rows.size()) : int64_t(rows.size());
    const int64_t withImages = o.evalImages < 0 ? total : std::min(o.evalImages, total);
    double correct = 0, digit = 0, recPix = 0, recEnd = 0, givPix = 0, givEnd = 0, recCtl = 0, givCtl = 0, prior = 0;
    for (int64_t first = 0; first < total; first += o.evalBatch) {
        const int64_t count = std::min(o.evalBatch, total - first);
        auto [images, labels] = upload(rows, pixels, first, count);
        auto tiles = g.tiles_of(images);
        auto tileRows = encode_batch(model, g, tiles, o.encodeChunk);
        const bool forks = first < withImages;
        auto r = stream(model, g, rec, tiles, labels, tileRows, forks);
        correct += r.digitLogits.argmax(1).eq(labels).sum().item<double>();
        digit += r.digit.sum().item<double>();
        if (forks) {
            auto d = stream(model, g, draw, tiles, labels, tileRows, true);
            recPix += (r.mainPixels + r.forkPixels).sum().item<double>();
            recEnd += r.endImage.sum().item<double>();
            recCtl += r.controls.sum().item<double>();
            givPix += (d.mainPixels + d.forkPixels).sum().item<double>();
            givEnd += d.endImage.sum().item<double>();
            givCtl += d.controls.sum().item<double>();
            prior += d.digit.sum().item<double>();
        }
    }
    const double n = total, ni = std::max<int64_t>(1, std::min(withImages, total)), predicted = g.tiles * g.pixels;
    std::cout << "split=" << split << " examples=" << total << " correct=" << int64_t(correct)
              << " accuracy=" << correct / n << " class_ce=" << digit / n;
    if (withImages > 0)
        std::cout << " image_examples=" << int64_t(ni) << " byte_loss=" << recPix / ni << " byte_ce=" << recPix / ni / predicted
                  << " end_image_ce=" << recEnd / ni << " controls_ce=" << recCtl / ni << " given_byte_loss=" << givPix / ni
                  << " given_byte_ce=" << givPix / ni / predicted << " given_end_image_ce=" << givEnd / ni
                  << " given_controls_ce=" << givCtl / ni << " prior_digit_ce=" << prior / ni
                  << " label_gain=" << (recPix + recEnd - givPix - givEnd) / ni;
    std::cout << " seconds=" << seconds_since(start) << std::endl;
}

void write_png(const std::string &file, const Tensor &gray) {
    auto rgb = gray.cpu().unsqueeze(-1).expand({-1, -1, 3}).contiguous();
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = rgb.size(1);
    image.height = rgb.size(0);
    image.format = PNG_FORMAT_RGB;
    require(png_image_write_to_file(&image, file.c_str(), 0, rgb.data_ptr(), 0, nullptr), image.message);
}
// Draw --limit images (16 by default), --eval-batch at a time, into --output: in rows of eight from
// an empty stream, or with --given-digits image k after the digit k mod 10, in rows of ten. Each
// drawing is reread in its own order (read_byte_loss: the predictions the sampler made) and, cut
// to 128 × 128, recognized by the same model.
int draw_sheet(Model &model, const Geometry &g, const Layout &rec, const Layout &drawing, const std::string &checkpoint,
               const Options &o) {
    require(!o.output.empty(), "Supply --output PNG");
    load(checkpoint, model, nullptr, &o);
    torch::NoGradGuard guard;
    auto [mainFresh, forkFresh] = fresh_predictions(g);
    const int64_t count = o.evalLimit ? o.evalLimit : 16, columns = std::min<int64_t>(o.givenDigits ? 10 : 8, count);
    const int64_t side = centi::digitSide, gap = 4, rows = (count + columns - 1) / columns;
    auto sheet = torch::full({rows * (side + gap) - gap, columns * (side + gap) - gap}, 128, torch::kUInt8);
    const auto &lay = o.givenDigits ? drawing : rec;
    int64_t agree = 0;
    for (int64_t first = 0; first < count; first += o.evalBatch) {
        const int64_t b = std::min(o.evalBatch, count - first);
        const auto start = Clock::now();
        auto given = torch::arange(first, first + b, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA))
                         .remainder(10);
        auto drawn = draw(model, g, lay, given, b);
        const double seconds = seconds_since(start);
        auto tiles = drawn.canvas.index_select(1, g.pix.reshape({-1})).view({b, g.tiles, g.pixels});
        auto images = drawn.canvas.view({b, g.padded, g.padded}).narrow(1, 0, side).narrow(2, 0, side).to(torch::kUInt8);
        // Reread and recognize 16 drawings at a time: the forks of 100 drawings do not fit in 4 GB.
        std::vector<Tensor> costs, names;
        for (int64_t c0 = 0; c0 < b; c0 += 16) {
            const int64_t n = std::min<int64_t>(16, b - c0);
            auto part = tiles.narrow(0, c0, n), asked = given.narrow(0, c0, n);
            auto tileRows = encode(model, g, part.reshape({-1, g.pixels})).view({n, g.tiles, model.cfg.d});
            auto read = stream(model, g, lay, part, asked, tileRows, true);
            costs.push_back((read.mainPixelCE * mainFresh).sum(1) + (read.forkPixelCE * forkFresh).sum({1, 2}));
            auto shown = g.tiles_of(images.narrow(0, c0, n));
            names.push_back(stream(model, g, rec, shown, asked, encode_batch(model, g, shown, o.encodeChunk), false)
                                .digitLogits.softmax(-1));
        }
        auto readCost = torch::cat(costs), named = torch::cat(names).cpu();
        auto host = images.cpu();
        for (int64_t i = 0; i < b; ++i) {
            const int64_t k = first + i, y = k / columns * (side + gap), x = k % columns * (side + gap);
            sheet.narrow(0, y, side).narrow(1, x, side).copy_(host[i]);
            std::cout << "image=" << k;
            if (o.givenDigits)
                std::cout << " asked=" << k % 10;
            std::cout << " byte_loss=" << drawn.cost[i].item<double>() << " read_byte_loss=" << readCost[i].item<double>()
                      << " end_image_ce=" << drawn.closure[i].item<double>();
            if (!o.givenDigits) {
                auto p = drawn.digits[i].softmax(0);
                std::cout << " digit=" << p.argmax().item<int64_t>() << " p=" << p.max().item<double>();
            }
            const int64_t reading = named[i].argmax().item<int64_t>();
            agree += o.givenDigits && reading == k % 10;
            std::cout << " read_digit=" << reading << " read_p=" << named[i].max().item<double>()
                      << " ink=" << host[i].lt(128).sum().item<int64_t>() << '\n';
        }
        std::cout << "drew=" << b << " seconds=" << seconds << std::endl;
    }
    if (o.givenDigits)
        std::cout << "recognized_as_asked=" << agree << "/" << count << std::endl;
    write_png(o.output, sheet);
    return 0;
}

int run(const std::string &mode, const Options &o) {
    auto floats = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    Geometry g(centi::digitSide, floats);
    Layout rec(g, false, floats), drawing(g, true, floats);
    torch::manual_seed(o.seed);
    Model model(o.cfg, floats);
    require(!o.run.empty(), "Supply --run DIR");
    std::filesystem::create_directories(o.run);
    const auto checkpoint = o.run + "/model.pt";
    if (mode == "draw")
        return draw_sheet(model, g, rec, drawing, checkpoint, o);
    require(!o.data.empty(), "Supply --data pointing to the extracted SD19 directory");
    const auto loading = Clock::now();
    auto holdout = centi::digit_holdout(o.data, o.seed);
    auto test = centi::digit_split(o.data, false, o.seed);
    auto pixels = centi::decode_digits({&holdout.train, &holdout.validation, &test});
    int64_t parameters = 0;
    for (auto &p : model.parameters())
        parameters += p.numel();
    std::cout << "train=" << holdout.train.size() << " validation=" << holdout.validation.size()
              << " hsf_4=" << test.size() << " padded=" << g.padded << " tiles=" << g.tiles << " tile=" << TileSide
              << " overlap=" << Overlap << " rows=" << g.rows << " parameters=" << parameters
              << " decode_seconds=" << seconds_since(loading) << std::endl;
    if (mode == "eval") {
        load(checkpoint, model, nullptr, &o);
        evaluate(model, g, rec, drawing, holdout.validation, pixels, o, "validation");
        evaluate(model, g, rec, drawing, test, pixels, o, "hsf_4");
        return 0;
    }
    require(o.bothOrders, "§9 trains both orders: pass --both-orders");
    auto &examples = holdout.train;
    const int64_t rows = examples.size(), perEpoch = (rows - 1) / o.batch + 1;
    require(o.updates > 0, "--updates must be positive");
    Adam adam(model);
    if (o.resume)
        load(checkpoint, model, &adam, &o);
    else
        require(!std::filesystem::exists(checkpoint), "Checkpoint exists: pass --resume");
    const int64_t K = o.updates;
    const int64_t last = o.steps < 0 ? K : std::min(K, adam.k + o.steps);
    std::cout << "updates=" << K << " start=" << adam.k << " stop=" << last << " batch=" << o.batch
              << " micro=" << o.micro << " peak_lr=" << o.lr << " modality_norm=" << o.modalityNorm
              << " updates_per_epoch=" << perEpoch << std::endl;
    const auto start = Clock::now();
    int64_t seen = 0;
    // As digit-train: epoch 0 in the split's order, then a reshuffle with seed + e at the start of epoch e,
    // each acting on the order before it; a resumed run replays them.
    int64_t shuffled = 0;
    for (; adam.k < last;) {
        const int64_t epoch = adam.k / perEpoch, within = adam.k % perEpoch;
        while (shuffled < epoch)
            centi::shuffle_digits(examples, uint32_t(o.seed) + uint32_t(++shuffled));
        const int64_t first = within * o.batch, count = std::min(o.batch, rows - first);
        auto [images, labels] = upload(examples, pixels, first, count);
        for (auto &p : model.parameters())
            p.mutable_grad() = Tensor();
        auto stats = accumulate_update(model, g, rec, drawing, images, labels, o.micro, o.modalityNorm, o.encodeChunk);
        const double lr = rate(o.lr, K, adam.k + 1);
        adam.step(model, lr);
        seen += count;
        if (adam.k == 1 || adam.k % o.logEvery == 0 || adam.k == last) {
            auto s = stats.sums.cpu();
            auto at = [&](int i) { return s[i].item<double>(); };
            const double half = count / 2.0, predicted = g.tiles * g.pixels;
            const double elapsed = seconds_since(start);
            std::cout << "step=" << adam.k << " epoch=" << epoch << " examples=" << first + count << "/" << rows
                      << " class_ce=" << at(0) / half << " byte_ce=" << (at(1) + at(2)) / half / predicted
                      << " end_image_ce=" << at(3) / half << " controls_ce=" << at(4) / half
                      << " prior_digit_ce=" << at(5) / half << " given_byte_ce=" << (at(6) + at(7)) / half / predicted
                      << " given_end_image_ce=" << at(8) / half << " given_controls_ce=" << at(9) / half
                      << " digit_grad_norm=" << at(10) << " image_grad_norm=" << at(11) << " lr=" << lr
                      << " seconds=" << elapsed << " images_per_second=" << seen / elapsed
                      << " distinct_tiles=" << stats.distinct << "/" << count * g.tiles << std::endl;
            require(std::isfinite(at(0)) && std::isfinite(at(1)), "Nonfinite loss");
        }
        if (adam.k % o.saveEvery == 0 || adam.k == last)
            save(checkpoint, model, adam, o);
    }
    std::cout << "training_complete=" << (adam.k == K) << std::endl;
    if (adam.k == K) {
        evaluate(model, g, rec, drawing, holdout.validation, pixels, o, "validation");
        evaluate(model, g, rec, drawing, test, pixels, o, "hsf_4");
    }
    return 0;
}
} // namespace

int main(int argc, char **argv) try {
    require(argc >= 2, "Usage: centi-two-pass check | train | eval | draw [options]");
    std::string mode = argv[1];
    require(torch::cuda::is_available(), "CUDA device unavailable");
    if (mode == "check") {
        check_attention();
        check_rows();
        check_update();
        check_draw();
        check_fused_update();
        std::cout << "Passed the attention backward, the row kernels and the batch gradient against autograd, the sampler against\n"
                     "teacher forcing, and the FP32 kernels in a whole update against LibTorch in FP64\n";
        return 0;
    }
    // §12.4: matrix products in TF32 with FP32 accumulation; everything else FP32.
    at::globalContext().setFloat32MatmulPrecision("high");
    auto o = parse(argc, argv);
    require(mode == "train" || mode == "eval" || mode == "draw", "Unknown mode " + mode);
    return run(mode, o);
} catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
