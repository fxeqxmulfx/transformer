#include "model.hpp"
#include "rgb.hpp"
#include "sd19.hpp"
#include <iterator>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <optional>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace centi;
using torch::serialize::InputArchive;
using torch::serialize::OutputArchive;

static std::u32string scalars(const std::string &text) {
    std::u32string result;
    for (size_t i = 0; i < text.size();) {
        const auto lead = static_cast<uint8_t>(text[i++]);
        if (lead < 0x80) {
            result.push_back(lead);
            continue;
        }
        require(lead >= 0xc2 && lead <= 0xf4, "Invalid UTF-8 lead byte");
        const int extra = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        char32_t cp = lead & (0x7f >> (extra + 1));
        require(text.size() - i >= size_t(extra), "Truncated UTF-8 instruction");
        for (int j = 0; j < extra; ++j) {
            const auto next = static_cast<uint8_t>(text[i++]);
            require((next & 0xc0) == 0x80, "Invalid UTF-8 continuation");
            cp = (cp << 6) | (next & 0x3f);
        }
        const char32_t minimum[] = {0, 0x80, 0x800, 0x10000};
        require(cp >= minimum[extra] && cp <= 0x10ffff && !(cp >= 0xd800 && cp <= 0xdfff),
                "Invalid Unicode scalar");
        result.push_back(cp);
    }
    return result;
}
class CheckpointLock {
    int fd_;

  public:
    explicit CheckpointLock(const fs::path &path) {
        if (!path.parent_path().empty())
            fs::create_directories(path.parent_path());
        fd_ = open((path.string() + ".lock").c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0666);
        require(fd_ >= 0, "Cannot open checkpoint lock");
        if (flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            close(fd_);
            throw std::runtime_error("Another process is writing this checkpoint");
        }
    }
    CheckpointLock(const CheckpointLock &) = delete;
    ~CheckpointLock() {
        close(fd_);
    }
};
struct Alphabet {
    std::map<char32_t, int64_t> ids;
    std::vector<int64_t> ordered;
    explicit Alphabet(std::u32string_view chars) {
        for (auto c : chars) {
            ids[c] = TextBase + ordered.size();
            ordered.push_back(c);
        }
    }
    explicit Alphabet(const Data &train) {
        for (const auto &row : train.rows)
            for (auto c : scalars(row.text))
                if (!ids.count(c)) {
                    ids[c] = TextBase + ordered.size();
                    ordered.push_back(c);
                }
    }
    std::optional<Tensor> encode(const std::string &text) const {
        std::vector<int64_t> tokens;
        for (auto c : scalars(text)) {
            auto it = ids.find(c);
            if (it == ids.end())
                return std::nullopt;
            tokens.push_back(it->second);
        }
        return torch::tensor(tokens, torch::kLong).to(torch::kCUDA);
    }
};
struct Options {
    Config cfg;
    int budget = 100, steps = 1, batch = 1, seed = 17, limit = 0;
    int epochs = 0, evalBatch = 256, logEvery = 100;
    bool resume = false, explicitSteps = false;
    fs::path data, checkpoint, output, source;
    std::optional<std::string> instruction;
    std::optional<double> peakRate;
};
static Options parse(int argc, char **argv) {
    Options o;
    bool explicitBudget = false;
    for (int i = 2; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--resume") {
            o.resume = true;
            continue;
        }
        if (key == "--fp32") {
            o.cfg.precision = Precision::Fp32;
            continue;
        }
        if (key == "--unfused") {
            o.cfg.fused = false;
            continue;
        }
        if (key == "--all-tiles") {
            o.cfg.distinct = false;
            continue;
        }
        if (key == "--store-blocks") {
            o.cfg.recompute = false;
            continue;
        }
        require(i + 1 < argc, "Missing value for " + key);
        std::string s = argv[++i];
        if (key == "--data")
            o.data = s;
        else if (key == "--checkpoint")
            o.checkpoint = s;
        else if (key == "--output")
            o.output = s;
        else if (key == "--source")
            o.source = s;
        else if (key == "--instruction")
            o.instruction = s;
        else if (key == "--lr") {
            size_t end = 0;
            double peak = std::stod(s, &end);
            require(end == s.size() && std::isfinite(peak) && peak >= 0, "Invalid peak learning rate");
            o.peakRate = peak;
        } else if (key == "--steps") {
            o.steps = number(s);
            o.explicitSteps = true;
        } else if (key == "--epochs")
            o.epochs = number(s);
        else if (key == "--budget") {
            o.budget = number(s);
            explicitBudget = true;
        } else if (key == "--batch")
            o.batch = number(s);
        else if (key == "--seed")
            o.seed = number(s);
        else if (key == "--limit")
            o.limit = number(s);
        else if (key == "--width")
            o.cfg.d = number(s);
        else if (key == "--heads")
            o.cfg.heads = number(s);
        else if (key == "--depth")
            o.cfg.depth = number(s);
        else if (key == "--ffn")
            o.cfg.inner = number(s);
        else if (key == "--passes")
            o.cfg.passes = number(s);
        else if (key == "--tile")
            o.cfg.tile = number(s, 128);
        else if (key == "--precision")
            o.cfg.precision = parse_precision(s);
        else if (key == "--summary-norm") {
            require(s == "rms" || s == "raw", "--summary-norm takes rms or raw");
            o.cfg.summaryNorm = s == "rms";
        } else if (key == "--chunk")
            o.cfg.chunk = number(s, 1u << 30);
        else if (key == "--eval-batch")
            o.evalBatch = number(s);
        else if (key == "--log-every")
            o.logEvery = number(s);
        else
            throw std::runtime_error("Unknown option: " + key);
    }
    o.cfg.validate();
    require(!o.epochs || std::string_view(argv[1]).starts_with("digit-"),
            "--epochs requires a digit operation");
    require(!o.epochs || !explicitBudget, "Choose either --epochs or --budget");
    return o;
}
static Tensor picture(const std::vector<uint8_t> &v, const Geometry &g) {
    return torch::from_blob(const_cast<uint8_t *>(v.data()), {g.h, g.w, 3}, torch::kUInt8)
        .to(torch::kCUDA);
}
static Tensor loss(EditModel &m, const Geometry &g, const Sample &ex, Tensor text) {
    auto y = picture(ex.target, g);
    auto scores = m.pixel_logits(picture(ex.source, g), y, text, g).reshape({-1, 256});
    return torch::nn::functional::cross_entropy(
        scores, g.tiles(y).flatten(),
        torch::nn::functional::CrossEntropyFuncOptions().ignore_index(Pad));
}
struct AdamWProfile {
    int version, warmupPercent, cooldownPercent;
    double beta2, weightDecay;
    static constexpr double beta1 = 0.9;
    double peak = 0.001;

    double rate(int64_t budget, int64_t k) const {
        int64_t warm = std::max<int64_t>(1, budget * warmupPercent / 100);
        int64_t cooldown = budget * cooldownPercent / 100;
        int64_t start = budget - cooldown;
        if (cooldown > 0 && k > start)
            return peak / 2 * (1 + std::cos(std::acos(-1.) * (std::min(k, budget) - start) / cooldown));
        return peak * std::min(1., double(k) / warm);
    }
};
constexpr AdamWProfile centiProfile{2, 1, 10, 0.98, 0.1};
constexpr AdamWProfile pilotProfile{1, 2, 20, 0.95, 0.0001};

struct Adam {
    AdamWProfile profile = centiProfile;
    std::vector<Tensor> m, v;
    int64_t k = 0, epochSize = 0;
    explicit Adam(EditModel &model) {
        for (auto &p : model.parameters()) {
            m.push_back(torch::zeros_like(p));
            v.push_back(torch::zeros_like(p));
        }
    }
    void step(EditModel &model, int64_t budget) {
        torch::NoGradGuard guard;
        auto parameters = model.parameters();
        require(k < budget, "Update budget exhausted");
        std::vector<Tensor> finite;
        for (const auto &p : parameters) {
            require(p.grad().defined(), "Missing parameter gradient");
            finite.push_back(p.grad().isfinite().all());
        }
        require(torch::stack(finite).all().item<bool>(), "Nonfinite gradient");
        auto freq = model.delta.grad();
        freq.div_(freq.norm().clamp_min(1));
        const double lr = profile.rate(budget, ++k);
        finite.clear();
        for (size_t i = 0; i < m.size(); ++i) {
            auto p = parameters[i], grad = p.grad();
            m[i].mul_(profile.beta1).add_(grad, 1 - profile.beta1);
            v[i].mul_(profile.beta2).addcmul_(grad, grad, 1 - profile.beta2);
            if (!p.is_same(model.delta))
                p.mul_(1 - lr * profile.weightDecay);
            auto den = v[i].sqrt().div_(std::sqrt(1 - std::pow(profile.beta2, k))).add_(1e-8);
            p.addcdiv_(m[i], den, -lr / (1 - std::pow(profile.beta1, k)));
            finite.push_back(v[i].isfinite().all() & m[i].isfinite().all() & p.isfinite().all());
        }
        require(torch::stack(finite).all().item<bool>(), "Nonfinite AdamW state");
    }
};
static void check_optimizer() {
    auto close = [](double actual, double expected) { return std::abs(actual - expected) < 1e-7; };
    require(close(centiProfile.rate(1000, 1), .0001) && close(centiProfile.rate(1000, 10), .001) &&
                close(centiProfile.rate(1000, 900), .001) &&
                close(centiProfile.rate(1000, 950), .0005) && centiProfile.rate(1000, 1000) == 0 &&
                close(centiProfile.rate(9, 9), .001),
            "Unexpected Centi WSD phase boundary");
    constexpr int64_t longBudget = 3443070000LL;
    require(close(centiProfile.rate(longBudget, longBudget / 100), .001) &&
                close(centiProfile.rate(longBudget, longBudget * 95 / 100), .0005) &&
                centiProfile.rate(longBudget, longBudget) == 0,
            "Unexpected multi-billion-update schedule");
    torch::NoGradGuard guard;
    Config cfg;
    cfg.d = 16;
    cfg.heads = 2;
    cfg.inner = 32;
    cfg.depth = 3;
    EditModel model(cfg, 1);
    for (auto &p : model.parameters()) {
        p.fill_(2);
        p.mutable_grad() = torch::zeros_like(p);
    }
    model.table.grad()[0][0].fill_(2);
    Adam adam(model);
    adam.profile.peak = .02;
    adam.step(model, 1000);
    const double decayed = 2 * (1 - .002 * .1);
    require(close(adam.m.front()[0][0].item<double>(), .2) &&
                close(adam.v.front()[0][0].item<double>(), .08) &&
                close(model.table[0][1].item<double>(), decayed) &&
                close(model.table[0][0].item<double>(), decayed - .002 * 2 / (2 + 1e-8)) &&
                model.delta[0].item<double>() == 2,
            "Unexpected AdamW moment, bias correction or grouped decay");
}
static Tensor identity(const Options &o, int width, int height, int task) {
    const auto &c = o.cfg;
    std::vector<int64_t> fields{task,           c.d,    c.heads, c.depth,
                                c.inner,        c.passes, c.tile, int64_t(c.precision),
                                width,          height, o.epochs ? o.epochs : o.budget,
                                o.batch,        o.seed};
    // Later architecture switches are appended only when they differ from the original model.
    if (!c.summaryNorm)
        fields.push_back(1000);
    return torch::tensor(fields, torch::kLong);
}
static void save(const fs::path &path, EditModel &model, const Adam &adam, Tensor identity,
                 const Alphabet &a) {
    OutputArchive ar, weights;
    model.save(weights);
    ar.write("model", weights);
    ar.write("config", identity);
    ar.write("optimizer_version", torch::tensor(adam.profile.version, torch::kLong));
    ar.write("peak_rate", torch::tensor(adam.profile.peak, torch::kFloat64));
    ar.write("alphabet", torch::tensor(a.ordered, torch::kLong));
    ar.write("step", torch::tensor(adam.k, torch::kLong));
    if (adam.epochSize)
        ar.write("epoch_size", torch::tensor(adam.epochSize, torch::kLong));
    for (size_t i = 0; i < adam.m.size(); ++i) {
        ar.write("m" + std::to_string(i), adam.m[i]);
        ar.write("v" + std::to_string(i), adam.v[i]);
    }
    if (!path.parent_path().empty())
        fs::create_directories(path.parent_path());
    auto tmp = path.string() + ".tmp." + std::to_string(getpid());
    try {
        ar.save_to(tmp);
        fs::rename(tmp, path);
    } catch (...) {
        fs::remove(tmp);
        throw;
    }
}
static void load(const fs::path &path, EditModel &model, Adam &adam, Tensor identity,
                 const Alphabet &a) {
    InputArchive ar, weights;
    ar.load_from(path.string());
    Tensor cfg, alphabet, k;
    ar.read("config", cfg);
    ar.read("alphabet", alphabet);
    ar.read("step", k);
    require(cfg.cpu().equal(identity) && alphabet.cpu().equal(torch::tensor(a.ordered, torch::kLong)),
            "Checkpoint geometry, architecture, optimizer settings or training alphabet mismatch");
    Tensor version;
    int profileId =
        ar.try_read("optimizer_version", version) ? version.item<int>() : pilotProfile.version;
    require(profileId == centiProfile.version || profileId == pilotProfile.version,
            "Unknown checkpoint optimizer version");
    adam.profile = profileId == centiProfile.version ? centiProfile : pilotProfile;
    if (version.defined()) {
        Tensor peak;
        ar.read("peak_rate", peak);
        adam.profile.peak = peak.item<double>();
        require(std::isfinite(adam.profile.peak) && adam.profile.peak >= 0,
                "Invalid checkpoint peak LR");
    }
    ar.read("model", weights);
    model.load(weights);
    adam.k = k.item<int64_t>();
    Tensor epochSize;
    if (ar.try_read("epoch_size", epochSize))
        adam.epochSize = epochSize.item<int64_t>();
    for (size_t i = 0; i < adam.m.size(); ++i) {
        ar.read("m" + std::to_string(i), adam.m[i]);
        ar.read("v" + std::to_string(i), adam.v[i]);
    }
}
static void prepare_checkpoint(const Options &o, bool training, EditModel &model, Adam &adam,
                               Tensor config, const Alphabet &alphabet) {
    if (o.resume || !training) {
        load(o.checkpoint, model, adam, config, alphabet);
        require(!o.peakRate || *o.peakRate == adam.profile.peak, "--lr differs from checkpoint peak LR");
    } else {
        require(!fs::exists(o.checkpoint), "Checkpoint already exists; use --resume");
        if (o.peakRate)
            adam.profile.peak = *o.peakRate;
    }
}
static void write_png(const fs::path &file, Tensor rgb) {
    rgb = rgb.to(torch::kCPU).contiguous();
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = rgb.size(1);
    image.height = rgb.size(0);
    image.format = PNG_FORMAT_RGB;
    if (!file.parent_path().empty())
        fs::create_directories(file.parent_path());
    require(png_image_write_to_file(&image, file.c_str(), 0, rgb.data_ptr(), 0, nullptr), image.message);
}
static std::pair<Tensor, Tensor> digit_batch(const std::vector<DigitExample> &examples,
                                             const DigitPixels &pixels, size_t first, int count) {
    const int side = pixels.side;
    auto images = torch::empty({count, side, side}, torch::TensorOptions(torch::kUInt8).pinned_memory(true));
    auto labels = torch::empty({count}, torch::TensorOptions(torch::kLong).pinned_memory(true));
    for (int i = 0; i < count; ++i) {
        const auto &sample = examples[(first + i) % examples.size()];
        std::copy_n(pixels.at(sample.slot), side * side, images.data_ptr<uint8_t>() + size_t(i) * side * side);
        labels.data_ptr<int64_t>()[i] = sample.label;
    }
    return {images.to(torch::kCUDA, true), labels.to(torch::kCUDA, true)};
}
using Clock = std::chrono::steady_clock;
static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
static void evaluate_digits(EditModel &model, const Geometry &g, const std::vector<DigitExample> &examples,
                            const DigitPixels &pixels, int batch, int limit, std::string_view split) {
    torch::NoGradGuard guard;
    const auto start = Clock::now();
    int count = examples.size();
    if (limit)
        count = std::min(count, limit);
    auto total = torch::zeros({}, torch::TensorOptions(torch::kFloat64).device(torch::kCUDA));
    auto correct = torch::zeros({}, torch::TensorOptions(torch::kLong).device(torch::kCUDA));
    for (int first = 0; first < count; first += batch) {
        int n = std::min(batch, count - first);
        auto [images, labels] = digit_batch(examples, pixels, first, n);
        auto logits = model.digit_logits(images, g);
        total += torch::nn::functional::cross_entropy(
                     logits, labels, torch::nn::functional::CrossEntropyFuncOptions().reduction(torch::kSum))
                     .to(torch::kFloat64);
        correct += logits.argmax(1).eq(labels).sum();
    }
    const double loss = total.item<double>();
    const int64_t right = correct.item<int64_t>();
    require(count > 0 && std::isfinite(loss), "Invalid digit evaluation");
    std::cout << "split=" << split << " examples=" << count << " correct=" << right
              << " accuracy=" << double(right) / count << " mean_loss=" << loss / count
              << " seconds=" << seconds_since(start) << std::endl;
}
static int run_digits(const std::string &mode, const Options &o) {
    const bool training = mode == "digit-train", predicting = mode == "digit-predict";
    const bool validating = mode == "digit-validation";
    require(!validating || o.epochs, "digit-validation requires an epoch-mode checkpoint");
    require(!o.checkpoint.empty(), "Supply --checkpoint");
    require(!o.instruction && o.output.empty(), "Digit recognition returns one character on stdout");
    require(predicting == !o.source.empty(), "Use --source PNG with digit-predict");
    require(predicting || !o.data.empty(), "Supply --data pointing to the extracted SD19 directory");
    std::optional<CheckpointLock> writer;
    if (training)
        writer.emplace(o.checkpoint);
    Alphabet alphabet(U"0123456789");
    EditModel model(o.cfg, alphabet.ordered.size());
    Adam adam(model);
    Geometry g(digitSide, digitSide, o.cfg.tile, torch::kCUDA, 1);
    auto config = identity(o, g.w, g.h, o.epochs ? 3 : 2);
    prepare_checkpoint(o, training, model, adam, config, alphabet);
    if (predicting) {
        torch::NoGradGuard guard;
        auto pixels = read_digit_png(o.source);
        auto image = torch::from_blob(pixels.data(), {1, digitSide, digitSide}, torch::kUInt8).to(torch::kCUDA);
        std::cout << char('0' + model.digit_logits(image, g).argmax(1).item<int>()) << '\n';
        return 0;
    }
    const auto loading = Clock::now();
    DigitHoldout holdout;
    std::vector<DigitExample> examples;
    DigitPixels pixels;
    if (o.epochs && (training || validating)) {
        holdout = digit_holdout(o.data, o.seed);
        std::cout << "train=" << holdout.train.size() << " validation=" << holdout.validation.size()
                  << '\n';
        if (training)
            pixels = decode_digits({&holdout.train, &holdout.validation});
        else
            pixels = decode_digits({&holdout.validation});
        examples = training ? std::move(holdout.train) : std::move(holdout.validation);
    } else {
        examples = digit_split(o.data, training, o.seed);
        if (o.limit && !training)
            examples.resize(std::min<size_t>(examples.size(), o.limit));
        pixels = decode_digits({&examples});
    }
    std::string_view split = training ? "train" : validating ? "validation" : "hsf_4";
    std::cout << "geometry=" << g.w << "x" << g.h << " tiles=" << g.count << " tile=" << o.cfg.tile
              << " split=" << split << " available=" << examples.size()
              << " parameters=" << model.parameter_count() << " precision=" << precision_name(o.cfg.precision)
              << " summary_norm=" << (o.cfg.summaryNorm ? "rms" : "raw")
              << " decode_seconds=" << seconds_since(loading) << std::endl;
    if (training) {
        const int64_t rows = examples.size(), perEpoch = (rows - 1) / o.batch + 1;
        const int64_t horizon = o.epochs ? perEpoch * o.epochs : o.budget;
        if (o.epochs) {
            require(!o.resume || adam.epochSize == rows, "Training split size differs from checkpoint");
            adam.epochSize = rows;
            std::cout << "epochs=" << o.epochs << " updates_per_epoch=" << perEpoch
                      << " total_updates=" << horizon << " peak_lr=" << adam.profile.peak << std::endl;
        }
        const int64_t steps = o.epochs && !o.explicitSteps ? horizon - adam.k : o.steps;
        require(steps >= 0 && steps <= horizon - adam.k, "Requested updates exceed remaining budget");
        const auto start = Clock::now();
        int64_t seen = 0;
        for (int64_t step = 0; step < steps; ++step) {
            const int64_t epoch = adam.k / perEpoch, within = adam.k % perEpoch;
            if (o.epochs && epoch > 0 && (step == 0 || within == 0))
                shuffle_digits(examples, uint32_t(o.seed) + uint32_t(epoch));
            const int64_t first = o.epochs ? within * o.batch : adam.k * o.batch % rows;
            const int count = o.epochs ? std::min<int64_t>(o.batch, rows - first) : o.batch;
            auto [images, labels] = digit_batch(examples, pixels, first, count);
            model.zero_grad();
            double mean = model.backward_digits(images, labels, g);
            require(std::isfinite(mean), "Nonfinite digit loss");
            adam.step(model, horizon);
            seen += count;
            if (!o.epochs || adam.k == 1 || adam.k % o.logEvery == 0 || within + 1 == perEpoch ||
                step + 1 == steps) {
                save(o.checkpoint, model, adam, config, alphabet);
                if (o.epochs)
                    std::cout << "epoch=" << epoch + 1 << " examples=" << first + count << "/" << rows
                              << " ";
                const double elapsed = seconds_since(start);
                std::cout << "step=" << adam.k << " loss=" << mean
                          << " lr=" << adam.profile.rate(horizon, adam.k) << " seconds=" << elapsed
                          << " images_per_second=" << seen / elapsed
                          << " distinct_tiles=" << model.lastDistinct << "/" << count * g.count << std::endl;
            }
            if (o.epochs && within + 1 == perEpoch)
                evaluate_digits(model, g, holdout.validation, pixels, o.evalBatch, 0, "validation");
        }
    } else
        evaluate_digits(model, g, examples, pixels, o.evalBatch, o.limit, split);
    return 0;
}
int main(int argc, char **argv) try {
    require(argc >= 2,
            "Usage: centi-recognize "
            "digit-train|digit-validation|digit-eval|digit-predict|train|eval|generate|check [options]");
    std::string mode = argv[1];
    auto o = parse(argc, argv);
    require(torch::cuda::is_available(), "CUDA device unavailable");
    at::globalContext().setFloat32MatmulPrecision("highest");
    torch::manual_seed(o.seed);
    if (mode == "digit-train" || mode == "digit-validation" || mode == "digit-eval" ||
        mode == "digit-predict")
        return run_digits(mode, o);
    if (mode == "check") {
        check_optimizer();
        for (auto p : {Precision::Fp32, Precision::Mixed, Precision::Tf32, Precision::Bf16})
            check_projection(p);
        check_attention();
        check_edit_model();
        check_digits();
        require(scalars("한글日本語").size() == 5, "Unicode scalar count mismatch");
        std::cout << "Passed AdamW, WSD, projections, fused attention, gradients, tile feedback, RGB loss, digit "
                     "gradients and Unicode checks\n";
        return 0;
    }
    require(mode == "train" || mode == "eval" || mode == "generate", "Unknown operation");
    require(o.source.empty() == !o.instruction.has_value(),
            "Supply --source and --instruction together");
    require(o.source.empty() || mode == "generate", "Custom inputs require generate");
    if (mode == "generate")
        require(!o.output.empty() && !fs::exists(o.output), "Specify a new --output PNG path");
    require(!o.data.empty() && !o.checkpoint.empty(), "Specify --data and --checkpoint");
    std::optional<CheckpointLock> writer;
    if (mode == "train")
        writer.emplace(o.checkpoint);
    auto train = read_data(o.data / "train.cen");
    Alphabet alphabet(train);
    EditModel model(o.cfg, alphabet.ordered.size());
    Adam adam(model);
    Geometry g(train.width, train.height, o.cfg.tile, torch::kCUDA);
    auto config = identity(o, train.width, train.height, 1);
    prepare_checkpoint(o, mode == "train", model, adam, config, alphabet);
    std::cout << "geometry=" << g.w << "x" << g.h << " tiles=" << g.count
              << " alphabet=" << alphabet.ordered.size() << " width=" << o.cfg.d
              << " depth=" << o.cfg.depth << " passes=" << o.cfg.passes << "\n";
    if (mode == "train") {
        std::cout << "AdamW beta1=" << adam.profile.beta1 << " beta2=" << adam.profile.beta2
                  << " wd=" << adam.profile.weightDecay
                  << " frequency_wd=0 warmup=" << adam.profile.warmupPercent
                  << "% cooldown=" << adam.profile.cooldownPercent << "% peak_lr=" << adam.profile.peak
                  << "\n";
        require(o.steps <= o.budget - adam.k, "Requested updates exceed remaining budget");
        for (int step = 0; step < o.steps; ++step) {
            model.zero_grad();
            double mean = 0;
            for (int j = 0; j < o.batch; ++j) {
                const auto &sample = train.rows[(size_t(adam.k) * o.batch + j) % train.rows.size()];
                auto l = loss(model, g, sample, alphabet.encode(sample.text).value()) / o.batch;
                mean += l.item<double>();
                l.backward();
            }
            require(std::isfinite(mean), "Nonfinite loss");
            adam.step(model, o.budget);
            save(o.checkpoint, model, adam, config, alphabet);
            std::cout << "step=" << adam.k << " loss=" << mean
                      << " lr=" << adam.profile.rate(o.budget, adam.k) << std::endl;
        }
    } else {
        torch::NoGradGuard guard;
        if (o.instruction) {
            auto text = alphabet.encode(*o.instruction);
            require(text.has_value(), "Instruction contains a character outside the training alphabet");
            std::ifstream input(o.source, std::ios::binary);
            require(input.good(), "Cannot open source PNG: " + o.source.string());
            std::string bytes(std::istreambuf_iterator<char>{input}, {});
            auto pixels = resized_png(bytes, g.w, g.h);
            write_png(o.output, model.generate(picture(pixels, g), *text, g));
            return 0;
        }
        auto test = read_data(o.data / "test.cen");
        require(test.width == g.w && test.height == g.h, "Split geometry mismatch");
        int used = 0, unknown = 0;
        double total = 0;
        for (auto &sample : test.rows) {
            auto text = alphabet.encode(sample.text);
            if (!text) {
                ++unknown;
                continue;
            }
            if (mode == "generate") {
                write_png(o.output, model.generate(picture(sample.source, g), *text, g));
                return 0;
            }
            double value = loss(model, g, sample, *text).item<double>();
            require(std::isfinite(value), "Nonfinite evaluation loss");
            total += value;
            ++used;
            if (o.limit && used >= o.limit)
                break;
        }
        require(used > 0, "No encodable evaluation examples");
        std::cout << "examples=" << used << " unseen=" << unknown << " mean_loss=" << total / used
                  << "\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
