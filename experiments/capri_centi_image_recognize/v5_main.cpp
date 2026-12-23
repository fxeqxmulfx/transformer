// centi-v5: train, evaluate and draw with Capri-Centi v5, the two-pass model of model_v5.md, on NIST SD19 digits in
// plain CUDA, with the schedule, batches and log of centi-v3 (v3_main.cpp). --model 3 and --model 4 take the models
// of model_v3.md and model_v4.md, which differ in the block alone (v5.hpp).
#include "sd19.hpp"
#include "sheet.hpp"
#include "v5.hpp"
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>

using namespace centi_v5;
using centi::require;
using Clock = std::chrono::steady_clock;

namespace {
struct Options {
    std::string data, run, output;
    Config cfg;
    int64_t batch = 256, micro = 1, updates = 0, steps = -1, logEvery = 10, saveEvery = 50, evalBatch = 16,
            evalImages = 0, evalLimit = 0, encodeChunk = 72, forkTiles = 72;
    double lr = 0.003;
    int seed = 17;
    bool modalityNorm = false, resume = false;
    std::string precision; // fp32, tf32 or bf16
};
std::string value(int argc, char **argv, int &i) {
    require(i + 1 < argc, std::string("Missing value for ") + argv[i]);
    return argv[++i];
}
Options parse(int argc, char **argv) {
    Options o;
    for (int i = 2; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--modality-norm")
            o.modalityNorm = true;
        else if (key == "--precision")
            o.precision = value(argc, argv, i);
        else if (key == "--resume")
            o.resume = true;
        else if (key == "--data")
            o.data = value(argc, argv, i);
        else if (key == "--run")
            o.run = value(argc, argv, i);
        else if (key == "--output")
            o.output = value(argc, argv, i);
        else if (key == "--lr")
            o.lr = std::stod(value(argc, argv, i));
        else {
            const int64_t x = std::stoll(value(argc, argv, i));
            if (key == "--model") o.cfg.version = int(x);
            else if (key == "--width") o.cfg.d = int(x);
            else if (key == "--heads") o.cfg.heads = int(x);
            else if (key == "--depth") o.cfg.depth = int(x);
            else if (key == "--ffn") o.cfg.inner = int(x);
            else if (key == "--middle-loops") o.cfg.loops = int(x);
            else if (key == "--batch") o.batch = x;
            else if (key == "--micro") o.micro = x;
            else if (key == "--updates") o.updates = x;
            else if (key == "--steps") o.steps = x;
            else if (key == "--log-every") o.logEvery = x;
            else if (key == "--save-every") o.saveEvery = x;
            else if (key == "--eval-batch") o.evalBatch = x;
            else if (key == "--eval-images") o.evalImages = x;
            else if (key == "--limit") o.evalLimit = x;
            else if (key == "--encode-chunk") o.encodeChunk = x;
            else if (key == "--fork-tiles") o.forkTiles = x;
            else if (key == "--seed") o.seed = int(x);
            else throw std::runtime_error("Unknown option " + key);
        }
    }
    // BF16 is the precision of model_v5.md and of Capri-Milli v3; the runs of model 3 were in TF32.
    if (o.precision.empty())
        o.precision = o.cfg.version == 5 ? "bf16" : "tf32";
    require(o.precision == "fp32" || o.precision == "tf32" || o.precision == "bf16", "--precision is fp32, tf32 or bf16");
    require(o.cfg.version != 5 || !o.modalityNorm,
            "Model 5 has one loss, L_text + L_img, and one backward pass: no --modality-norm");
    require(0 < o.encodeChunk && 0 < o.micro && 0 < o.evalBatch, "--encode-chunk, --micro and --eval-batch must be positive");
    return o;
}
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// §9: linear warmup over ⌊K/100⌋ updates, cosine cooldown over the last ⌊K/10⌋ that would reach 0 at
// update K + 1.
double rate(double peak, int64_t K, int64_t k) {
    const int64_t warm = std::max<int64_t>(1, K / 100), cool = K / 10, start = K - cool;
    if (k <= start)
        return peak * std::min(1.0, double(k) / warm);
    return peak / 2 * (1 + std::cos(M_PI * double(k - start) / double(cool + 1)));
}
std::vector<int64_t> config_of(const Options &o) {
    return {o.cfg.d, o.cfg.heads, o.cfg.depth, o.cfg.inner, o.cfg.loops, o.batch, o.updates, int64_t(o.modalityNorm),
            int64_t(o.seed), int64_t(std::llround(o.lr * 1e6))};
}

// §12: the training examples without end, epoch e in the order of shuffle_digits with seed + e; a batch
// may take the end of one epoch and the start of the next.
struct Epochs {
    std::vector<centi::DigitExample> order;
    uint32_t seed;
    int64_t epoch = -1;
};
const centi::DigitExample &example(Epochs &epochs, int64_t i) {
    const int64_t n = epochs.order.size(), e = i / n;
    if (e != epochs.epoch) // shuffle_digits sorts by file first: the order of epoch e depends on e alone
        centi::shuffle_digits(epochs.order, epochs.seed + uint32_t(e)), epochs.epoch = e;
    return epochs.order[i % n];
}

// The pixels [count·side²] and digits of examples rows[first …].
void gather(const std::vector<centi::DigitExample> &rows, int64_t first, int64_t count, const centi::DigitPixels &pixels,
            std::vector<uint8_t> &images, std::vector<int> &labels) {
    constexpr int64_t side = centi::digitSide;
    images.resize(count * side * side), labels.resize(count);
    for (int64_t i = 0; i < count; ++i) {
        std::memcpy(images.data() + i * side * side, pixels.at(rows[first + i].slot), side * side);
        labels[i] = rows[first + i].label;
    }
}

// §12: the accuracy and the mean −ln p(D_c) by recognition (§10) over every example of the split (the
// first --limit when given); with --eval-images, also the mean L_text and L_img per example of the first
// of them, read in both orders.
void evaluate(Net *net, const std::vector<centi::DigitExample> &rows, const centi::DigitPixels &pixels, const Options &o,
              const std::string &split) {
    const auto start = Clock::now();
    const int64_t total = o.evalLimit ? std::min<int64_t>(o.evalLimit, rows.size()) : int64_t(rows.size());
    const int64_t withImages = std::min(o.evalImages, total);
    double correct = 0, digit = 0, recImage = 0, drawText = 0, drawImage = 0, ni = 0;
    std::vector<uint8_t> images;
    std::vector<int> labels;
    for (int64_t first = 0; first < total; first += o.evalBatch) {
        const int64_t count = std::min(o.evalBatch, total - first);
        gather(rows, first, count, pixels, images, labels);
        const auto logp = recognize(net, images.data(), int(count));
        for (int64_t i = 0; i < count; ++i) {
            const float *p = logp.data() + i * V + D(0);
            correct += std::max_element(p, p + 10) - p == labels[i];
            digit -= p[labels[i]];
        }
        if (first < withImages) {
            recImage += losses(net, images.data(), labels.data(), int(count), false).second;
            const auto d = losses(net, images.data(), labels.data(), int(count), true);
            drawText += d.first, drawImage += d.second, ni += count;
        }
    }
    const double n = total;
    std::cout << "split=" << split << " examples=" << total << " correct=" << int64_t(correct)
              << " accuracy=" << correct / n << " digit_ce=" << digit / n;
    if (withImages > 0) {
        const int rec = order(net, false).imageTargets, drawing = order(net, true).imageTargets;
        std::cout << " image_examples=" << int64_t(ni) << " image_loss=" << recImage / ni
                  << " image_ce=" << recImage / ni / rec << " given_image_loss=" << drawImage / ni
                  << " given_image_ce=" << drawImage / ni / drawing << " prior_digit_ce=" << drawText / ni
                  << " label_gain=" << (recImage - drawImage) / ni;
    }
    std::cout << " seconds=" << seconds_since(start) << std::endl;
}

// §13: --limit drawings (20 by default), drawing k of digit k mod 10, --eval-batch at a time, in rows of ten into
// --output. The same model then recognizes each drawing (§10).
int draw_sheet(const Options &o) {
    require(!o.output.empty(), "Supply --output PNG");
    Net *net = create(o.cfg, centi::digitSide, centi::digitSide, int(o.micro), int(o.encodeChunk), uint32_t(o.seed),
                      int(o.forkTiles));
    tf32(net, o.precision != "fp32"), bf16(net, o.precision == "bf16");
    load(net, o.run + "/model.bin", config_of(o), false);
    const Canvas &c = canvas(net);
    const int64_t count = o.evalLimit ? o.evalLimit : 20, cells = int64_t(c.H) * c.W;
    centi::Sheet sheet(count, c.H, c.W);
    int64_t agree = 0;
    const int64_t together = std::min<int64_t>(o.evalBatch, drawable(net));
    for (int64_t first = 0; first < count; first += together) {
        const int64_t batch = std::min(together, count - first);
        std::vector<int> asked;
        for (int64_t k = first; k < first + batch; ++k)
            asked.push_back(int(k % 10));
        const auto start = Clock::now();
        // Each batch of a sheet takes its own uniforms, set by --seed and its first drawing.
        const auto drawn = draw(net, asked, (uint64_t(o.seed) << 32) + uint64_t(first));
        const double seconds = seconds_since(start);
        const auto read = recognize(net, drawn.images.data(), int(batch));
        for (int64_t i = 0; i < batch; ++i) {
            const uint8_t *image = drawn.images.data() + i * cells;
            sheet.put(first + i, image);
            const float *p = read.data() + i * V + D(0);
            const int64_t reading = std::max_element(p, p + 10) - p;
            agree += reading == asked[i];
            std::cout << "image=" << first + i << " asked=" << asked[i] << " log_p=" << drawn.logp[i]
                      << " read_digit=" << reading << " read_p=" << std::exp(p[reading])
                      << " ink=" << std::count_if(image, image + cells, [](uint8_t v) { return v < 128; }) << '\n';
        }
        std::cout << "drew=" << batch << " seconds=" << seconds << std::endl;
    }
    std::cout << "recognized_as_asked=" << agree << "/" << count << std::endl;
    sheet.write(o.output);
    destroy(net);
    return 0;
}

int run(const std::string &mode, const Options &o) {
    require(!o.run.empty(), "Supply --run DIR");
    if (mode == "draw")
        return draw_sheet(o);
    require(!o.data.empty(), "Supply --data pointing to the extracted SD19 directory");
    std::filesystem::create_directories(o.run);
    const auto checkpoint = o.run + "/model.bin";
    Net *net = create(o.cfg, centi::digitSide, centi::digitSide, int(o.micro), int(o.encodeChunk), uint32_t(o.seed),
                      int(o.forkTiles));
    tf32(net, o.precision != "fp32"), bf16(net, o.precision == "bf16");
    const auto loading = Clock::now();
    auto holdout = centi::digit_holdout(o.data, o.seed);
    auto test = centi::digit_split(o.data, false, o.seed);
    auto pixels = centi::decode_digits({&holdout.train, &holdout.validation, &test});
    int64_t parameters = 0;
    for (const auto &[name, count] : parameter_sizes(net))
        parameters += count;
    const Canvas &c = canvas(net);
    std::cout << "train=" << holdout.train.size() << " validation=" << holdout.validation.size()
              << " hsf_4=" << test.size() << " canvas=" << c.Hc << "x" << c.Wc << " tiles=" << c.tiles
              << " rows=" << order(net, false).L << " parameters=" << parameters
              << " decode_seconds=" << seconds_since(loading) << std::endl;
    if (mode == "eval") {
        load(net, checkpoint, config_of(o), false);
        evaluate(net, holdout.validation, pixels, o, "validation");
        evaluate(net, test, pixels, o, "hsf_4");
        destroy(net);
        return 0;
    }
    require(o.updates > 0, "--updates must be positive");
    if (o.resume)
        load(net, checkpoint, config_of(o), true);
    else
        require(!std::filesystem::exists(checkpoint), "Checkpoint exists: pass --resume");
    const int64_t K = o.updates, B = o.batch, n = holdout.train.size();
    const int64_t last = o.steps < 0 ? K : std::min(K, adam_steps(net) + o.steps);
    std::cout << "model=" << o.cfg.version << " updates=" << K << " start=" << adam_steps(net) << " stop=" << last << " batch=" << B
              << " micro=" << o.micro << " peak_lr=" << o.lr << " modality_norm=" << o.modalityNorm
              << " encode_chunk=" << o.encodeChunk << " fork_tiles=" << o.forkTiles << " precision=" << o.precision << std::endl;
    Epochs epochs{holdout.train, uint32_t(o.seed)};
    std::vector<centi::DigitExample> batch;
    std::vector<uint8_t> images;
    std::vector<int> labels;
    const auto start = Clock::now();
    int64_t seen = 0;
    while (adam_steps(net) < last) {
        const int64_t k = adam_steps(net);
        batch.clear();
        for (int64_t i = k * B; i < (k + 1) * B; ++i)
            batch.push_back(example(epochs, i));
        gather(batch, 0, B, pixels, images, labels);
        const auto update = gradient(net, images.data(), labels.data(), int(B), o.modalityNorm);
        const double lr = rate(o.lr, K, k + 1);
        adamw(net, lr);
        seen += B;
        const int64_t done = k + 1;
        if (done == 1 || done % o.logEvery == 0 || done == last) {
            const double *s = update.sums;
            const double recognizing = (B + 1) / 2, drawingExamples = B / 2, elapsed = seconds_since(start);
            std::cout << "step=" << done << " epoch=" << double(done * B) / n << " L_text=" << (s[0] + s[2]) / B
                      << " L_img=" << (s[1] + s[3]) / B << " digit_ce=" << s[0] / recognizing
                      << " image_ce=" << s[1] / recognizing / order(net, false).imageTargets
                      << " prior_digit_ce=" << s[2] / drawingExamples
                      << " given_image_ce=" << s[3] / drawingExamples / order(net, true).imageTargets
                      << " text_grad_norm=" << s[4] << " image_grad_norm=" << s[5] << " distinct_tiles=" << update.distinct
                      << " lr=" << lr << " seconds=" << elapsed << " images_per_second=" << seen / elapsed << std::endl;
            require(std::isfinite(s[0]) && std::isfinite(s[1]), "Nonfinite loss");
        }
        if (done % o.saveEvery == 0 || done == last)
            save(net, checkpoint, config_of(o));
    }
    std::cout << "training_complete=" << (adam_steps(net) == K) << std::endl;
    if (adam_steps(net) == K) {
        evaluate(net, holdout.validation, pixels, o, "validation");
        evaluate(net, test, pixels, o, "hsf_4");
    }
    destroy(net);
    return 0;
}
} // namespace

int main(int argc, char **argv) try {
    require(argc >= 2, "Usage: centi-v5 train | eval | draw [options]");
    const std::string mode = argv[1];
    require(mode == "train" || mode == "eval" || mode == "draw", "Unknown mode " + mode);
    return run(mode, parse(argc, argv));
} catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
