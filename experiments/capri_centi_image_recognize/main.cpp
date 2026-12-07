#include "norm_eps.hpp"
#include "model.hpp"
#include "rgb.hpp"
#include "sd19.hpp"
#include <iterator>
#include <chrono>
#include <future>
#include <string_view>
#include <unordered_map>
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
    int epochs = 0, evalBatch = 256, logEvery = 100, evalEvery = 1;
    int64_t updates = 0;           // digit training: total updates, ending inside the last of --epochs
    bool givenDigits = false;      // digit-sample: draw image k of the digit k mod 10
    bool resume = false, explicitSteps = false, testEachEpoch = false, trainSplit = false;
    bool explicitMiddleLoops = false;
    fs::path data, checkpoint, output, source;
    std::optional<std::string> instruction;
    std::optional<double> peakRate, weightDecay;
    int micro = 32;                // examples per arithmetic forward and backward call
    int loaders = 8;               // threads rendering arithmetic batches
    std::optional<bool> graphs;    // replay each arithmetic micro-batch as a CUDA graph
    int64_t rowsPerCall = 1 << 20; // regional rows per sampling call
    int panelSide = 32;
    int64_t splitSeed = 11, renderSeed = 17, sampleSeed = 17;
};
static Options parse(int argc, char **argv) {
    Options o;
    const bool arithmetic = std::string_view(argv[1]).starts_with("arithmetic-");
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
        if (key == "--no-kv-cache") {
            o.cfg.kvCache = false;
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
        if (key == "--test-each-epoch") {
            o.testEachEpoch = true;
            continue;
        }
        if (key == "--train-split") {
            o.trainSplit = true;
            continue;
        }
        if (key == "--text-first") {
            o.cfg.textFirst = true;
            continue;
        }
        if (key == "--modality-norm") {
            o.cfg.modalityNorm = true;
            continue;
        }
        if (key == "--both-orders") {
            o.cfg.bothOrders = true;
            continue;
        }
        if (key == "--given-digits") {
            o.givenDigits = true;
            continue;
        }
        require(key != "--operands", "Division replies contain only the quotient and drawing. For --operands use revision b92fb6b7c.");
        if (key == "--graph" || key == "--no-graph") {
            o.graphs = key == "--graph";
            continue;
        }
        if (key == "--store-blocks") {
            o.cfg.recompute = false;
            continue;
        }
        require(i + 1 < argc, "Missing value for " + key);
        std::string s = argv[++i];
        if (key == "--panel-side") {
            require(arithmetic, key + " requires an arithmetic operation");
            o.panelSide = number(s, 128);
            require(o.panelSide >= 9, "Panel side must be 9..128");
        } else if (key == "--split-seed" || key == "--render-seed" || key == "--sample-seed") {
            require(arithmetic, key + " requires an arithmetic operation");
            size_t end = 0;
            auto value = std::stoll(s, &end);
            require(end == s.size() && value >= 0 && (key != "--split-seed" || value <= UINT32_MAX),
                    "Invalid division seed");
            if (key == "--split-seed")
                o.splitSeed = value;
            else if (key == "--render-seed")
                o.renderSeed = value;
            else
                o.sampleSeed = value;
        } else if (key == "--data")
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
        } else if (key == "--wd") {
            size_t end = 0;
            double wd = std::stod(s, &end);
            require(end == s.size() && std::isfinite(wd) && wd >= 0, "Invalid weight decay");
            o.weightDecay = wd;
        } else if (key == "--image-weight") {
            size_t end = 0;
            double w = std::stod(s, &end);
            require(end == s.size() && std::isfinite(w) && w >= 0, "Invalid image weight");
            o.cfg.imageWeight = w;
        } else if (key == "--micro")
            o.micro = number(s);
        else if (key == "--loaders")
            o.loaders = number(s, 256);
        else if (key == "--rows-per-call")
            o.rowsPerCall = number(s, 1u << 30);
        else if (key == "--steps") {
            o.steps = number(s);
            o.explicitSteps = true;
        } else if (key == "--epochs")
            o.epochs = number(s);
        else if (key == "--updates")
            o.updates = number(s);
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
        else if (key == "--middle-loops") {
            o.cfg.middleLoops = number(s);
            o.explicitMiddleLoops = true;
        } else if (key == "--depth")
            o.cfg.depth = number(s);
        else if (key == "--ffn")
            o.cfg.inner = number(s);
        else if (key == "--tile")
            o.cfg.tile = number(s, 128);
        else if (key == "--tile-overlap")
            o.cfg.tileOverlap = s == "0" ? 0 : number(s, 127);
        else if (key == "--tile-rows")
            o.cfg.tileRows = number(s);
        else if (key == "--tile-cols")
            o.cfg.tileCols = number(s);
        else if (key == "--precision")
            o.cfg.precision = parse_precision(s);
        else if (key == "--tile-encoder")
            require(s == "prefix", "Only the prefix tile encoder is supported");
        else if (key == "--chunk")
            o.cfg.chunk = number(s, 1u << 30);
        else if (key == "--eval-batch")
            o.evalBatch = number(s);
        else if (key == "--eval-every")
            o.evalEvery = number(s);
        else if (key == "--log-every")
            o.logEvery = number(s);
        else
            throw std::runtime_error("Unknown option: " + key);
    }
    o.cfg.validate();
    if (o.cfg.depth < 3)
        o.cfg.middleLoops = 1; // The same single traversal has one checkpoint identity.
    require(!o.epochs || arithmetic || std::string_view(argv[1]).starts_with("digit-"),
            "--epochs requires a digit or arithmetic operation");
    require(!o.epochs || !explicitBudget, "Choose either --epochs or --budget");
    require(!explicitBudget || !arithmetic, "Division uses --epochs with optional --steps");
    require(!o.cfg.textFirst || arithmetic, "--text-first applies to the division operations");
    require(!o.cfg.modalityNorm || std::string_view(argv[1]).starts_with("digit-"),
            "--modality-norm applies to the digit operations");
    require(!o.cfg.bothOrders || std::string_view(argv[1]).starts_with("digit-"),
            "--both-orders applies to the digit operations");
    require(!o.givenDigits || std::string_view(argv[1]) == "digit-sample", "--given-digits applies to digit-sample");
    require(!o.updates || (o.epochs && std::string_view(argv[1]).starts_with("digit-")),
            "--updates applies to digit training with --epochs");
    require(o.cfg.imageWeight == 1 || arithmetic, "--image-weight applies to the division operations");
    // An image-first quotient follows the drawing, which weight 0 neither trains nor samples.
    require(o.cfg.imageWeight > 0 || o.cfg.textFirst, "--image-weight 0 needs --text-first");
    if (arithmetic && !o.epochs)
        o.epochs = 1;
    require(o.evalEvery > 0, "--eval-every must be positive");
    return o;
}
static Tensor picture(const std::vector<uint8_t> &v, const Geometry &g) {
    require(v.size() == size_t(g.h) * g.w * 3, "RGB byte count does not match the configured image size");
    return torch::from_blob(const_cast<uint8_t *>(v.data()), {g.h, g.w, 3}, torch::kUInt8)
        .to(torch::kCUDA);
}
static Tensor loss(EditModel &m, const Geometry &g, const Sample &ex, Tensor text) {
    auto y = picture(ex.target, g);
    Tensor auxiliary;
    auto scores = m.pixel_logits(picture(ex.source, g), y, text, g, nullptr, &auxiliary);
    auto output = m.byte_losses(scores, g.tiles(y).masked_fill(~g.targets, Pad)).sum();
    return m.cfg.prefixTiles ? output + auxiliary.squeeze(0) : output / y.numel();
}
struct AdamWProfile {
    int version, warmupPercent, cooldownPercent;
    double beta2, weightDecay;
    static constexpr double beta1 = 0.9;
    double peak = 0.001;
    int64_t warmupCap = INT64_MAX;

    double rate(int64_t budget, int64_t k) const {
        auto fraction = [budget](int percent) {
            return budget / 100 * percent + budget % 100 * percent / 100;
        };
        int64_t warm = std::clamp<int64_t>(fraction(warmupPercent), 1, warmupCap);
        int64_t cooldown = fraction(cooldownPercent);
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
    int64_t updates = 0; // a schedule shorter than its epochs, or 0
    Tensor healthy; // on the device: every gradient and moment finite since verify()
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
        auto gradients = torch::stack(finite).all();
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
            auto den = v[i].sqrt().div_(std::sqrt(1 - std::pow(profile.beta2, k))).add_(centi::adamEpsilon);
            p.addcdiv_(m[i], den, -lr / (1 - std::pow(profile.beta1, k)));
            finite.push_back(v[i].isfinite().all() & m[i].isfinite().all() & p.isfinite().all());
        }
        auto ok = gradients & torch::stack(finite).all();
        healthy = healthy.defined() ? healthy & ok : ok;
    }
    // The finiteness checks stay on the device between saves; a nonfinite update is never saved.
    void verify() {
        if (healthy.defined())
            require(healthy.item<bool>(), "Nonfinite gradient or AdamW state");
        healthy = Tensor();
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
    adam.verify();
    const double decayed = 2 * (1 - .002 * .1);
    require(close(adam.m.front()[0][0].item<double>(), .2) &&
                close(adam.v.front()[0][0].item<double>(), .08) &&
                close(model.table[0][1].item<double>(), decayed) &&
                close(model.table[0][0].item<double>(), decayed - .002 * 2 / (2 + 1e-8)) &&
                model.delta[0].item<double>() == 2,
            "Unexpected AdamW moment, bias correction or grouped decay");
}
static int ring_version(int64_t loops) {
    return loops > 1 ? 4000 : 0;
}
static std::vector<int64_t> model_shape(const Config &c, const Geometry &g, int task) {
    // The first field versions the stream semantics even when every weight shape matches.
    // Families 3300 and 3700 anchor the summary grid to each image opening.
    // Multi-turn rings with execution-count scaling have a distinct checkpoint family.
    const bool customGrid = c.overlap() || c.tileRows || c.tileCols;
    const bool adaptive = c.prefixTiles && c.overlap() && (g.ny > 1 || g.nx > 1);
    const int streamVersion = (customGrid ? 3700 : c.prefixTiles ? 3300 : 0)
                            + (c.prefixTiles ? 48000 : 0) + (adaptive ? 8000 : 0) + (g.mixedBorder ? 16000 : 0);
    std::vector<int64_t> fields{task + streamVersion + ring_version(c.middleLoops),
            c.d,
            c.heads,
            c.depth,
            c.inner,
            c.middleLoops,
            c.tile,
            int64_t(c.precision),
            g.w,
            g.h};
    if (customGrid)
        fields.insert(fields.end(), {c.overlap(), c.tileRows, c.tileCols});
    return fields;
}
static Tensor identity(const Options &o, const Geometry &g, int task) {
    auto fields = model_shape(o.cfg, g, task);
    fields.insert(fields.end(), {o.epochs ? o.epochs : o.budget, o.batch, o.seed});
    return torch::tensor(fields, torch::kLong);
}
static void save(const fs::path &path, EditModel &model, const Adam &adam, Tensor identity,
                 const std::vector<int64_t> &vocabulary) {
    OutputArchive ar, weights;
    model.save(weights);
    ar.write("model", weights);
    ar.write("config", identity);
    ar.write("residual_gain", torch::tensor(model.stack_gain(), torch::kFloat64));
    ar.write("optimizer_version", torch::tensor(adam.profile.version, torch::kLong));
    ar.write("peak_rate", torch::tensor(adam.profile.peak, torch::kFloat64));
    ar.write("weight_decay", torch::tensor(adam.profile.weightDecay, torch::kFloat64));
    ar.write("alphabet", torch::tensor(vocabulary, torch::kLong));
    ar.write("step", torch::tensor(adam.k, torch::kLong));
    if (adam.epochSize)
        ar.write("epoch_size", torch::tensor(adam.epochSize, torch::kLong));
    if (model.cfg.modalityNorm)
        ar.write("modality_norm", torch::tensor(int64_t(1), torch::kLong));
    if (model.cfg.bothOrders)
        ar.write("both_orders", torch::tensor(int64_t(1), torch::kLong));
    if (adam.updates)
        ar.write("updates", torch::tensor(adam.updates, torch::kLong));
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
static void check_stream_protocol(Tensor config) {
    const auto tag = config[0].item<int64_t>();
    const auto family = tag / 100;
    require(family != 0 && family != 40, "Isolated SUMMARY checkpoint: use revision 643a7c301");
    const bool rgb = tag % 100 == 1 || tag % 100 == 8;
    require(!(rgb && (family == 33 || family == 35 || family == 37 || family == 39 || family == 73 || family == 77)),
            "Two-pass RGB checkpoint: use revision 875cb3c15 or train a single-pass RGB checkpoint");
    require(tag < 16000 || tag >= 32000,
            "Hilbert tile checkpoint: use revision 76f466356 or train a checkerboard checkpoint");
    const bool localChecker = family == 433 || family == 437 || family == 473 || family == 477;
    require(!localChecker, "Local checkerboard pixel checkpoint: use revision 46db2cf2f for this stream order");
    const bool grayPlanes = !rgb && (family == 353 || family == 357 || family == 393 || family == 397);
    require(!grayPlanes, "Two-pass grayscale checkpoint: use revision ea46fa5de or train a single-pass checkpoint");
    const bool rowMajorRGB = family == 113 || family == 117 || family == 153 || family == 157;
    const bool rowMajorGray = !rgb && (family == 33 || family == 35 || family == 37 || family == 39 ||
                                       family == 73 || family == 77);
    require(!(rowMajorRGB || rowMajorGray),
            "Row-major tile checkpoint: use revision 30bc37db0 or train a checkerboard checkpoint");
    require(!(family >= 5 && family <= 15 && family % 2 == 1),
            "Historical rotary convention: use revision b7633e028 to load this checkpoint");
    require(!(family >= 17 && family <= 23 && family % 2 == 1),
            "Diagonal tile-summary checkpoint: use revision b0838e760 or train a 2D-grid checkpoint");
    require(!(family >= 25 && family <= 31 && family % 2 == 1),
            "Zero-origin tile grid: use revision 18f4cc48c or train an image-anchored checkpoint");
}
// A checkpoint records the training schedule. Inference may override its traversal count.
static void check_model_config(Tensor stored, Tensor expected, bool training) {
    require(stored.dim() == 1 && stored.numel() > 5, "Invalid checkpoint configuration");
    check_stream_protocol(stored);
    const auto family = stored[0].item<int64_t>() / 100;
    const auto turns = stored[5].item<int64_t>();
    require(turns > 0, "Invalid checkpoint middle-loop count");
    const bool legacyRing = family == 2 || family == 35 || family == 39;
    if (!training) {
        expected = expected.clone();
        expected[0] += (legacyRing && turns > 1 ? 200 : ring_version(turns))
                       - ring_version(expected[5].item<int64_t>());
        expected[5] = turns;
    } else {
        require(!legacyRing, "Multi-turn checkpoint with stored-depth residual scaling: resume at revision 76164d8b8");
    }
    if (family == 597 || family == 637)
        require(expected[0].item<int64_t>() - stored[0].item<int64_t>() != 16000,
                "Historical partial-side border order: use revision 2104888f5 for this geometry");
    if (family == 517 || family == 557)
        require(expected[0].item<int64_t>() - stored[0].item<int64_t>() != 8000,
                "Fixed snake entry checkpoint: use revision 1fda9547d for overlapping windows");
    require(stored.equal(expected), "Checkpoint geometry, architecture or training configuration mismatch");
}
static void load_model(InputArchive &archive, EditModel &model, Tensor stored, const Options &o, bool training) {
    if (!training) {
        if (!o.explicitMiddleLoops)
            model.cfg.middleLoops = stored[5].item<int64_t>();
        Tensor gamma;
        if (archive.try_read("residual_gain", gamma))
            model.inferenceGamma = gamma.item<double>();
        else {
            require(stored[0].item<int64_t>() < 4000, "Missing checkpoint residual gain");
            model.inferenceGamma = 1 / std::sqrt(2. * model.cfg.depth); // Historical checkpoints used physical depth.
        }
        require(std::isfinite(*model.inferenceGamma) && *model.inferenceGamma > 0, "Invalid checkpoint residual gain");
    }
    InputArchive weights;
    archive.read("model", weights);
    model.load(weights);
}
static void load(const Options &o, bool training, EditModel &model, Adam &adam, Tensor identity,
                 const std::vector<int64_t> &vocabulary) {
    InputArchive ar;
    ar.load_from(o.checkpoint.string());
    Tensor cfg, alphabet, k;
    ar.read("config", cfg);
    ar.read("alphabet", alphabet);
    ar.read("step", k);
    cfg = cfg.cpu();
    require(cfg.dim() == 1 && cfg.numel() > 5, "Invalid checkpoint configuration");
    const auto tag = cfg[0].item<int64_t>();
    require(tag / 100 != 1 && tag / 100 != 3, "This checkpoint uses four-axis contextual tiles (revision aa377fce5)");
    require(cfg[5].item<int64_t>() == 1 || tag >= 200,
            "This checkpoint uses the historical additive replay");
    check_model_config(cfg, identity, training);
    require(alphabet.cpu().equal(torch::tensor(vocabulary, torch::kLong)), "Checkpoint training alphabet mismatch");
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
        Tensor decay;
        if (ar.try_read("weight_decay", decay))
            adam.profile.weightDecay = decay.item<double>();
        require(std::isfinite(adam.profile.peak) && adam.profile.peak >= 0,
                "Invalid checkpoint peak LR");
    }
    Tensor modalityNorm;
    require(!training || ar.try_read("modality_norm", modalityNorm) == o.cfg.modalityNorm,
            "--modality-norm differs from the checkpoint");
    // Evaluation and drawing follow the stored objective: a two-order model also reads labels first.
    Tensor bothOrders;
    model.cfg.bothOrders = ar.try_read("both_orders", bothOrders);
    require(!training || model.cfg.bothOrders == o.cfg.bothOrders, "--both-orders differs from the checkpoint");
    Tensor updates;
    if (ar.try_read("updates", updates))
        adam.updates = updates.item<int64_t>();
    require(!training || adam.updates == o.updates, "--updates differs from the checkpoint");
    load_model(ar, model, cfg, o, training);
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
                               Tensor config, const std::vector<int64_t> &vocabulary) {
    if (o.resume || !training) {
        load(o, training, model, adam, config, vocabulary);
        require(!o.peakRate || *o.peakRate == adam.profile.peak, "--lr differs from checkpoint peak LR");
        require(!o.weightDecay || *o.weightDecay == adam.profile.weightDecay, "--wd differs from checkpoint");
    } else {
        require(!fs::exists(o.checkpoint), "Checkpoint already exists; use --resume");
        if (o.weightDecay)
            adam.profile.weightDecay = *o.weightDecay;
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
// The pixel offset of every slot of every tile ([count * slots], -1 outside the image).
struct TileLayout {
    int count, slots;
    std::vector<int64_t> offsets;
    explicit TileLayout(const Geometry &g) : count(g.count), slots(g.slots) {
        auto index = g.indices.cpu().contiguous();
        offsets.assign(index.data_ptr<int64_t>(), index.data_ptr<int64_t>() + index.numel());
    }
};
// A digit batch on the host, in pinned memory. Tiles with equal tokens share one row:
// the local encoder sees nothing else of a tile, so they have equal summaries.
struct HostBatch {
    Tensor distinct, inverse, labels;
    DigitBatch upload() const {
        return {distinct.to(torch::kCUDA, true), inverse.to(torch::kCUDA, true),
                labels.to(torch::kCUDA, true)};
    }
};
static HostBatch host_batch(const std::vector<DigitExample> &examples, const DigitPixels &pixels,
                            const TileLayout &layout, size_t first, int count, bool distinct) {
    const auto pinned = torch::TensorOptions(torch::kLong).pinned_memory(true);
    const int slots = layout.slots;
    const size_t perImage = size_t(layout.count) * slots, total = size_t(count) * layout.count;
    std::vector<uint16_t> tokens(size_t(count) * perImage);
    auto labels = torch::empty({count}, pinned);
    for (int i = 0; i < count; ++i) {
        const auto &sample = examples[(first + i) % examples.size()];
        const uint8_t *image = pixels.at(sample.slot);
        uint16_t *out = tokens.data() + i * perImage;
        for (size_t t = 0; t < perImage; ++t)
            out[t] = layout.offsets[t] < 0 ? uint16_t(Pad) : image[layout.offsets[t]];
        labels.data_ptr<int64_t>()[i] = sample.label;
    }
    auto inverse = torch::empty({int64_t(total)}, pinned);
    auto *row = inverse.data_ptr<int64_t>();
    std::vector<size_t> owners; // first tile of each distinct row
    std::unordered_map<std::string_view, int64_t> seen;
    seen.reserve(distinct ? total / 4 : 0);
    for (size_t t = 0; t < total; ++t) {
        if (!distinct) {
            row[t] = int64_t(t);
            owners.push_back(t);
            continue;
        }
        std::string_view key(reinterpret_cast<const char *>(tokens.data() + t * slots),
                             slots * sizeof(uint16_t));
        auto [at, fresh] = seen.try_emplace(key, int64_t(owners.size()));
        if (fresh)
            owners.push_back(t);
        row[t] = at->second;
    }
    auto rows = torch::empty({int64_t(owners.size()), slots}, pinned);
    auto *ids = rows.data_ptr<int64_t>();
    for (size_t r = 0; r < owners.size(); ++r)
        std::copy_n(tokens.data() + owners[r] * slots, slots, ids + r * slots);
    return {rows, inverse, labels};
}
// Host-built batches against encoding every tile of the same images on the device.
static void check_host_batch() {
    Config c;
    c.prefixTiles = false;
    c.d = 16;
    c.heads = 2;
    c.inner = 32;
    c.depth = 3;
    c.precision = Precision::Fp32;
    EditModel model(c, 10);
    Geometry g(digitSide, digitSide, c.tile, torch::kCUDA, 1);
    DigitPixels pixels{std::vector<uint8_t>(3 * digitSide * digitSide)};
    std::mt19937 rng(5);
    for (auto &p : pixels.data)
        p = rng() % 64 == 0 ? 0 : 255; // mostly blank tiles, as in SD19
    std::vector<DigitExample> rows{{"a", 3, 0}, {"b", 7, 1}, {"c", 0, 2}};
    auto host = host_batch(rows, pixels, TileLayout(g), 0, 3, true).upload();
    require(host.distinct.size(0) < 3 * g.count && host.labels.cpu().equal(torch::tensor({3, 7, 0})),
            "Host digit batch layout");
    auto images = torch::from_blob(pixels.data.data(), {3, digitSide, digitSide}, torch::kUInt8).to(torch::kCUDA);
    torch::NoGradGuard guard;
    auto onDevice = model.digit_logits(images, g);
    model.cfg.distinct = false;
    auto every = model.digit_logits(images, g);
    model.cfg.distinct = true;
    auto viaHost = model.digit_logits(host, g);
    require(torch::allclose(viaHost, every, 1e-5, 1e-6) && torch::allclose(onDevice, every, 1e-5, 1e-6),
            "Distinct tiles change the digit logits");
}
using Clock = std::chrono::steady_clock;
static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
// Means in nats per example, with one additional resolution-independent byte metric: the digit
// CE, then the byte and closure losses, the two gradient norms when `norms`, and the byte and
// closure losses of label-first streams when `given`.
static void print_digit_metrics(const Tensor &means, const Geometry &g, bool norms, bool given) {
    auto values = means.cpu();
    std::cout << " class_ce=" << values[0].item<double>();
    if (values.numel() < 3)
        return;
    const double bytes = values[1].item<double>();
    std::cout << " source_byte_loss=" << bytes << " byte_ce=" << bytes / (g.h * g.w)
              << " end_image_ce=" << values[2].item<double>();
    if (norms)
        std::cout << " digit_grad_norm=" << values[3].item<double>() << " image_grad_norm=" << values[4].item<double>();
    if (given) {
        const double givenBytes = values[norms ? 5 : 3].item<double>();
        std::cout << " given_byte_loss=" << givenBytes << " given_byte_ce=" << givenBytes / (g.h * g.w)
                  << " given_end_image_ce=" << values[norms ? 6 : 4].item<double>();
    }
}
static void evaluate_digits(EditModel &model, const Geometry &g, const std::vector<DigitExample> &examples,
                            const DigitPixels &pixels, int batch, int limit, std::string_view split) {
    torch::NoGradGuard guard;
    const auto start = Clock::now();
    const TileLayout layout(g);
    int count = examples.size();
    if (limit)
        count = std::min(count, limit);
    const bool given = model.cfg.prefixTiles && model.cfg.bothOrders;
    auto totals = torch::zeros({model.cfg.prefixTiles ? given ? 5 : 3 : 1},
                               torch::TensorOptions(torch::kFloat64).device(torch::kCUDA));
    auto correct = torch::zeros({}, torch::TensorOptions(torch::kLong).device(torch::kCUDA));
    auto load = [&](int first) {
        return host_batch(examples, pixels, layout, first, std::min(batch, count - first), model.cfg.distinct);
    };
    auto next = std::async(std::launch::async, load, 0);
    for (int first = 0; first < count; first += batch) {
        auto batchOnHost = next.get();
        if (first + batch < count)
            next = std::async(std::launch::async, load, first + batch);
        auto data = batchOnHost.upload();
        Tensor logits;
        if (model.cfg.prefixTiles) {
            SourceLoss source;
            logits = model.prefix_digits(data, g, &source);
            totals[1] += source.bytes.sum(torch::kFloat64);
            totals[2] += source.closure.sum(torch::kFloat64);
            if (given) {
                auto drawn = model.prefix_given_digits(data, g);
                totals[3] += drawn.bytes.sum(torch::kFloat64);
                totals[4] += drawn.closure.sum(torch::kFloat64);
            }
        } else {
            logits = model.digit_logits(data, g);
        }
        totals[0] += torch::nn::functional::cross_entropy(
                         logits, data.labels,
                         torch::nn::functional::CrossEntropyFuncOptions().reduction(torch::kNone))
                         .sum(torch::kFloat64);
        correct += logits.argmax(1).eq(data.labels).sum();
    }
    // The recognition objective; label-first losses are reported beside it.
    const double loss = totals.narrow(0, 0, std::min<int64_t>(3, totals.numel())).sum().item<double>();
    const int64_t right = correct.item<int64_t>();
    require(count > 0 && std::isfinite(loss) && totals.isfinite().all().item<bool>(), "Invalid digit evaluation");
    std::cout << "split=" << split << " examples=" << count << " correct=" << right
              << " accuracy=" << double(right) / count << " mean_loss=" << loss / count;
    print_digit_metrics(totals / count, g, false, given);
    if (given) // Nats per image that naming the digit first saves on its bytes and END_IMAGE.
        std::cout << " label_gain=" << ((totals[1] + totals[2] - totals[3] - totals[4]) / count).item<double>();
    std::cout << " seconds=" << seconds_since(start) << std::endl;
}
// Draw --limit images (16 by default), --eval-batch at a time, from the empty stream at
// temperature 1, and write them to --output in rows of eight. The training pass's forward half
// then reads each drawn image as an input: its byte loss must match the sampler's, which checks
// that drawing and reading follow the same stream. With --given-digits image k is drawn after
// the stream names the digit k mod 10, in rows of ten, and the same model then recognizes it.
static void draw_digits(EditModel &model, const Geometry &g, const Options &o) {
    torch::NoGradGuard guard;
    const int64_t count = o.limit ? o.limit : 16, columns = std::min<int64_t>(o.givenDigits ? 10 : 8, count);
    const int64_t rows = (count + columns - 1) / columns, side = digitSide, gap = 4;
    auto sheet = torch::full({rows * (side + gap) - gap, columns * (side + gap) - gap}, 128, torch::kUInt8);
    int64_t agree = 0;
    for (int64_t first = 0; first < count; first += o.evalBatch) {
        const int64_t b = std::min<int64_t>(o.evalBatch, count - first);
        const auto start = Clock::now();
        auto given = o.givenDigits ? torch::arange(first, first + b, g.indices.options()).remainder(10) : Tensor();
        auto drawn = model.draw_images(b, g, sample_token, given);
        auto images = drawn.canvas.reshape({b, g.h, g.w}).to(torch::kUInt8);
        const double seconds = seconds_since(start);
        SourceLoss read;
        auto readDigits = model.prefix_digits(model.digit_batch(images, Tensor(), g), g, &read);
        if (o.givenDigits) // The same stream as the drawing: the losses must agree.
            read = model.prefix_given_digits(model.digit_batch(images, given, g), g);
        auto host = images.cpu();
        for (int64_t i = 0; i < b; ++i) {
            const int64_t k = first + i, y = k / columns * (side + gap), x = k % columns * (side + gap);
            sheet.narrow(0, y, side).narrow(1, x, side).copy_(host[i]);
            const auto recognized = readDigits[i].softmax(0);
            std::cout << "image=" << k;
            if (o.givenDigits)
                std::cout << " asked=" << k % 10;
            std::cout << " byte_loss=" << drawn.bytes[i].item<double>()
                      << " read_byte_loss=" << read.bytes[i].item<double>()
                      << " end_image_ce=" << drawn.closure[i].item<double>();
            if (!o.givenDigits) {
                auto p = drawn.digits[i].softmax(0);
                std::cout << " digit=" << p.argmax().item<int64_t>() << " p=" << p.max().item<double>();
            }
            const int64_t named = recognized.argmax().item<int64_t>();
            agree += o.givenDigits && named == k % 10;
            std::cout << " read_digit=" << named << " read_p=" << recognized.max().item<double>()
                      << " ink=" << host[i].lt(128).sum().item<int64_t>() << '\n';
        }
        std::cout << "drew=" << b << " seconds=" << seconds << std::endl;
    }
    if (o.givenDigits)
        std::cout << "recognized_as_asked=" << agree << "/" << count << std::endl;
    write_png(o.output, sheet.unsqueeze(-1).expand({-1, -1, 3}));
}
static int run_digits(const std::string &mode, const Options &o) {
    const bool training = mode == "digit-train", predicting = mode == "digit-predict";
    const bool validating = mode == "digit-validation", sampling = mode == "digit-sample";
    require(!validating || o.epochs, "digit-validation requires an epoch-mode checkpoint");
    require(!o.checkpoint.empty(), "Supply --checkpoint");
    require(!o.instruction, "Digit recognition reads no instruction");
    require(sampling != o.output.empty(), "Use --output PNG with digit-sample, and only there");
    require(predicting == !o.source.empty(), "Use --source PNG with digit-predict");
    require(predicting || sampling || !o.data.empty(), "Supply --data pointing to the extracted SD19 directory");
    std::optional<CheckpointLock> writer;
    if (training)
        writer.emplace(o.checkpoint);
    Alphabet alphabet(U"0123456789");
    EditModel model(o.cfg, alphabet.ordered.size());
    Adam adam(model);
    Geometry g(digitSide, digitSide, o.cfg, torch::kCUDA, 1);
    auto config = identity(o, g, o.epochs ? 3 : 2);
    prepare_checkpoint(o, training, model, adam, config, alphabet.ordered);
    if (predicting) {
        torch::NoGradGuard guard;
        auto pixels = read_digit_png(o.source);
        auto image = torch::from_blob(pixels.data(), {1, digitSide, digitSide}, torch::kUInt8).to(torch::kCUDA);
        std::cout << char('0' + model.digit_logits(image, g).argmax(1).item<int>()) << '\n';
        return 0;
    }
    if (sampling) {
        require(model.cfg.prefixTiles, "Only a prefix-stream checkpoint draws digits");
        require(!o.givenDigits || model.cfg.bothOrders, "--given-digits needs a --both-orders checkpoint");
        draw_digits(model, g, o);
        return 0;
    }
    const auto loading = Clock::now();
    DigitHoldout holdout;
    std::vector<DigitExample> examples, test;
    DigitPixels pixels;
    if (o.epochs && (training || validating)) {
        holdout = digit_holdout(o.data, o.seed);
        std::cout << "train=" << holdout.train.size() << " validation=" << holdout.validation.size()
                  << '\n';
        if (training && o.testEachEpoch) {
            test = digit_split(o.data, false, o.seed);
            pixels = decode_digits({&holdout.train, &holdout.validation, &test});
        } else if (training)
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
              << " middle_loops=" << model.cfg.middleLoops << " split=" << split << " available=" << examples.size()
              << " parameters=" << model.parameter_count()
              << " precision=" << precision_name(o.cfg.precision) << " tile_encoder=prefix"
              << " decode_seconds=" << seconds_since(loading) << std::endl;
    if (training) {
        const int64_t rows = examples.size(), perEpoch = (rows - 1) / o.batch + 1;
        require(!o.updates || (o.updates > perEpoch * (o.epochs - 1) && o.updates <= perEpoch * o.epochs),
                "--updates must end inside the last of --epochs");
        const int64_t horizon = o.updates ? o.updates : o.epochs ? perEpoch * o.epochs : o.budget;
        adam.updates = o.updates;
        if (o.epochs) {
            require(!o.resume || adam.epochSize == rows, "Training split size differs from checkpoint");
            adam.epochSize = rows;
            std::cout << "epochs=" << o.epochs << " updates_per_epoch=" << perEpoch
                      << " total_updates=" << horizon << " peak_lr=" << adam.profile.peak << std::endl;
        }
        const int64_t remaining = horizon - adam.k;
        const int64_t requested = o.epochs && !o.explicitSteps ? remaining : o.steps;
        const int64_t steps = o.resume ? std::min(requested, remaining) : requested;
        require(steps >= 0 && steps <= remaining, "Requested updates exceed remaining budget");
        const auto start = Clock::now();
        const TileLayout layout(g);
        const int64_t startUpdate = adam.k;
        struct Planned {
            HostBatch batch;
            int64_t epoch, within, first;
            int count;
        };
        // Batches are prepared one update ahead on another thread, which alone touches
        // `examples` during training: it reshuffles at each epoch boundary as before.
        auto plan = [&](int64_t k) {
            const int64_t epoch = k / perEpoch, within = k % perEpoch;
            if (o.epochs && epoch > 0 && (k == startUpdate || within == 0))
                shuffle_digits(examples, uint32_t(o.seed) + uint32_t(epoch));
            const int64_t first = o.epochs ? within * o.batch : k * o.batch % rows;
            const int count = o.epochs ? std::min<int64_t>(o.batch, rows - first) : o.batch;
            return Planned{host_batch(examples, pixels, layout, first, count, o.cfg.distinct), epoch, within,
                           first, count};
        };
        std::future<Planned> next;
        if (steps > 0)
            next = std::async(std::launch::async, plan, adam.k);
        int64_t seen = 0;
        for (int64_t step = 0; step < steps; ++step) {
            auto planned = next.get();
            if (step + 1 < steps)
                next = std::async(std::launch::async, plan, adam.k + 1);
            const auto [epoch, within, first, count] =
                std::tuple{planned.epoch, planned.within, planned.first, planned.count};
            model.zero_grad();
            const bool log = !o.epochs || adam.k == 0 || (adam.k + 1) % o.logEvery == 0 ||
                             within + 1 == perEpoch || step + 1 == steps;
            Tensor streamMeans;
            auto loss = model.backward_digits(planned.batch.upload(), g, log ? &streamMeans : nullptr);
            adam.step(model, horizon);
            seen += count;
            if (log) {
                const double mean = loss.item<double>();
                require(std::isfinite(mean), "Nonfinite digit loss");
                adam.verify();
                save(o.checkpoint, model, adam, config, alphabet.ordered);
                if (o.epochs)
                    std::cout << "epoch=" << epoch + 1 << " examples=" << first + count << "/" << rows
                              << " ";
                const double elapsed = seconds_since(start);
                std::cout << "step=" << adam.k << " loss=" << mean;
                print_digit_metrics(streamMeans.defined() ? streamMeans : loss.reshape({1}), g, model.cfg.modalityNorm,
                                    model.cfg.bothOrders);
                std::cout << " lr=" << adam.profile.rate(horizon, adam.k)
                          << " seconds=" << elapsed << " images_per_second=" << seen / elapsed
                          << (o.cfg.prefixTiles ? " unique_input_tiles=" : " distinct_tiles=") << model.lastDistinct
                          << "/" << count * g.count << std::endl;
            }
            if (o.epochs && (adam.k == horizon || (within + 1 == perEpoch && (epoch + 1) % o.evalEvery == 0))) {
                    evaluate_digits(model, g, holdout.validation, pixels, o.evalBatch, 0, "validation");
                if (o.testEachEpoch)
                    evaluate_digits(model, g, test, pixels, o.evalBatch, 0, "hsf_4");
            }
        }
        std::cout << "training_complete=" << (adam.k == horizon) << std::endl;
    } else
        evaluate_digits(model, g, examples, pixels, o.evalBatch, o.limit, split);
    return 0;
}
#ifdef CENTI_ARITHMETIC
#include "arithmetic.hpp"
#endif
int main(int argc, char **argv) try {
    require(argc >= 2,
            "Usage: centi-recognize "
#ifdef CENTI_ARITHMETIC
            "arithmetic-plan|arithmetic-train|arithmetic-eval|arithmetic-predict|arithmetic-bench|"
#endif
            "digit-train|digit-validation|digit-eval|digit-predict|digit-sample|train|eval|eval-generated|generate|check-prefix|check [options] | "
            "bench-attention SEQUENCES N HEADS DH FIRST REPEAT");
    std::string mode = argv[1];
    if (mode == "bench-attention") {
        require(argc == 8, "bench-attention SEQUENCES N HEADS DH FIRST REPEAT");
        bench_attention(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
                        std::stoi(argv[6]), std::stoi(argv[7]));
        return 0;
    }
    auto o = parse(argc, argv);
#ifdef CENTI_ARITHMETIC
    if (mode == "arithmetic-plan")
        return run_arithmetic(mode, o);
#endif
    require(torch::cuda::is_available(), "CUDA device unavailable");
    at::globalContext().setFloat32MatmulPrecision("highest");
    torch::manual_seed(o.seed);
#ifdef CENTI_ARITHMETIC
    if (mode.starts_with("arithmetic-"))
        return run_arithmetic(mode, o);
#endif
    if (mode == "digit-train" || mode == "digit-validation" || mode == "digit-eval" ||
        mode == "digit-predict" || mode == "digit-sample")
        return run_digits(mode, o);
    if (mode == "check-prefix") {
        check_attention();
        check_prefix_tiles();
#ifdef CENTI_ARITHMETIC
        for (bool textFirst : {false, true})
            check_prefix_division(textFirst);
#endif
        std::cout << "Passed paired rotary angles, checkerboard tiles, connected border layers and serpentine entries, overlap ownership, single-pass RGB and grayscale byte causality, fixed-border replay and global/local KV cache checks\n";
        return 0;
    }
    if (mode == "check") {
#ifdef CENTI_ARITHMETIC
        for (bool textFirst : {false, true}) {
            check_arithmetic_learning(textFirst);
            check_prefix_division(textFirst);
        }
        std::cout << "Passed typed division controls, summed losses, gradients, image weights and sampled-prefix "
                     "replay of the quotient and drawing in both reply orders\n";
#endif
        check_optimizer();
        for (auto p : {Precision::Fp32, Precision::Mixed, Precision::Tf32, Precision::Bf16})
            check_projection(p);
        check_attention();
        check_branch();
        check_short_block();
        check_cell_losses();
        check_gather();
        check_sample_token();
        check_edit_model();
        check_prefix_tiles();
        std::cout << "Passed contextual tile logits, losses, normalized feedback and typed reply replay\n";
        check_digits();
        check_host_batch();
        require(scalars("한글日本語").size() == 5, "Unicode scalar count mismatch");
        std::cout << "Passed AdamW, WSD, projections, fused attention, middle-block ring outputs and shared gradients, cell losses, gathers and sampling, "
                     "gradients, tile feedback, RGB loss, digit gradients and Unicode checks\n";
        return 0;
    }
    require(mode == "train" || mode == "eval" || mode == "eval-generated" || mode == "generate",
            "Unknown operation");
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
    Geometry g(train.width, train.height, o.cfg, torch::kCUDA);
    auto config = identity(o, g, 1);
    prepare_checkpoint(o, mode == "train", model, adam, config, alphabet.ordered);
    std::cout << "geometry=" << g.w << "x" << g.h << " tiles=" << g.count
              << " alphabet=" << alphabet.ordered.size() << " width=" << o.cfg.d
              << " depth=" << o.cfg.depth << " middle_loops=" << model.cfg.middleLoops
              << " gamma=" << model.stack_gain() << "\n";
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
            adam.verify();
            save(o.checkpoint, model, adam, config, alphabet.ordered);
            std::cout << "step=" << adam.k << " loss=" << mean
                      << " lr=" << adam.profile.rate(o.budget, adam.k) << std::endl;
        }
    } else {
        torch::NoGradGuard guard;
        int generatedClosures = 0;
        auto draw = [&](Tensor src, Tensor text) {
            Tensor closing;
            auto pixels = model.generate(src, text, g, nullptr, most_likely_token, &closing);
            if (closing.defined()) {
                auto id = closing.item<int64_t>();
                generatedClosures += id == EndImage;
                if (mode == "generate")
                    std::cout << "closing_token=" << id << " image_closed=" << (id == EndImage) << '\n';
            }
            return pixels;
        };
        if (o.instruction) {
            auto text = alphabet.encode(*o.instruction);
            require(text.has_value(), "Instruction contains a character outside the training alphabet");
            std::ifstream input(o.source, std::ios::binary);
            require(input.good(), "Cannot open source PNG: " + o.source.string());
            std::string bytes(std::istreambuf_iterator<char>{input}, {});
            auto pixels = resized_png(bytes, g.w, g.h);
            write_png(o.output, draw(picture(pixels, g), *text));
            return 0;
        }
        auto test = read_data(o.data / "test.cen");
        require(test.width == g.w && test.height == g.h, "Split geometry mismatch");
        int used = 0, unknown = 0;
        double total = 0;
        int exact = 0;
        int64_t intersection = 0, inkUnion = 0, predictedInk = 0, targetInk = 0;
        for (auto &sample : test.rows) {
            auto text = alphabet.encode(sample.text);
            if (!text) {
                ++unknown;
                continue;
            }
            if (mode == "generate") {
                write_png(o.output, draw(picture(sample.source, g), *text));
                return 0;
            }
            if (mode == "eval-generated") {
                auto output = draw(picture(sample.source, g), *text).cpu().contiguous();
                const auto *bytes = output.data_ptr<uint8_t>();
                exact += std::equal(sample.target.begin(), sample.target.end(), bytes);
                for (size_t i = 0; i < sample.target.size(); i += 3) {
                    auto ink = [](const uint8_t *rgb) {
                        return 299 * rgb[0] + 587 * rgb[1] + 114 * rgb[2] < 128000;
                    };
                    const bool a = ink(bytes + i), b = ink(sample.target.data() + i);
                    predictedInk += a;
                    targetInk += b;
                    intersection += a && b;
                    inkUnion += a || b;
                }
            } else {
                double value = loss(model, g, sample, *text).item<double>();
                require(std::isfinite(value), "Nonfinite evaluation loss");
                total += value;
            }
            ++used;
            if (o.limit && used >= o.limit)
                break;
        }
        require(used > 0, "No encodable evaluation examples");
        std::cout << "examples=" << used << " unseen=" << unknown;
        if (mode == "eval-generated" && o.cfg.prefixTiles)
            std::cout << " closed_images=" << generatedClosures;
        if (mode == "eval-generated")
            std::cout << " exact_images=" << exact << " predicted_ink=" << predictedInk
                      << " target_ink=" << targetInk
                      << " ink_iou=" << (inkUnion ? double(intersection) / inkUnion : 1.);
        else
            std::cout << " mean_loss=" << total / used;
        std::cout << "\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
