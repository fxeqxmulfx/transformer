// centi-v3: train and evaluate Capri-Centi as model_v3.md of the capri_centi notes describes it, the
// two-pass model, on NIST SD19 digits.
#include "sd19.hpp"
#include "v3.hpp"
#include <cctype>
#include <chrono>
#include <cmath>
#include <iostream>

using namespace centi_v3;
using centi::require;
using Clock = std::chrono::steady_clock;

namespace {
struct Options {
    std::string data, run, output;
    Config cfg;
    int64_t batch = 256, micro = 4, updates = 0, steps = -1, logEvery = 10, saveEvery = 50, evalBatch = 16,
            evalImages = 0, evalLimit = 0, encodeChunk = 1024;
    double lr = 0.003;
    int seed = 17;
    bool modalityNorm = false, resume = false;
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
        else if (key == "--output") o.output = value();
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
        else if (key == "--resume") o.resume = true;
        else throw std::runtime_error("Unknown option " + key);
    }
    // Pass 1 reads about --encode-chunk distinct tiles a call, in training, recognition and evaluation.
    require(0 < o.encodeChunk, "--encode-chunk must be positive");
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
// §9: AdamW with β1 = 0.9, β2 = 0.98, ε = 10⁻⁸ and decay λ = 0.1 on every parameter but δ and the gains κ.
struct Adam {
    std::vector<Tensor> m, v;
    std::vector<bool> decays;
    int64_t k = 0;
    explicit Adam(Model &model) {
        for (auto &p : model.parameters()) {
            m.push_back(torch::zeros_like(p)), v.push_back(torch::zeros_like(p));
            decays.push_back(!p.is_same(model.delta) &&
                             std::none_of(model.gain.begin(), model.gain.end(), [&](const Tensor &g) { return p.is_same(g); }));
        }
    }
    void step(Model &model, double lr) {
        torch::NoGradGuard guard;
        ++k;
        auto params = model.parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            auto &p = params[i];
            auto grad = p.grad();
            m[i].mul_(0.9).add_(grad, 0.1);
            v[i].mul_(0.98).addcmul_(grad, grad, 0.02);
            if (decays[i])
                p.mul_(1 - lr * 0.1);
            auto den = v[i].sqrt().div_(std::sqrt(1 - std::pow(0.98, k))).add_(1e-8);
            p.addcdiv_(m[i], den, -lr / (1 - std::pow(0.9, k)));
        }
    }
};
Tensor config_tensor(const Options &o) {
    return torch::tensor({o.cfg.d, o.cfg.heads, o.cfg.depth, o.cfg.inner, o.cfg.loops, o.batch, o.updates,
                          int64_t(o.modalityNorm), int64_t(o.seed), int64_t(std::llround(o.lr * 1e6))});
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
void load(const std::string &path, Model &model, Adam *adam, const Options &o) {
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
    auto saved = get("config").cpu();
    require(saved.narrow(0, 0, 5).equal(config_tensor(o).narrow(0, 0, 5)), "Architecture differs from checkpoint");
    if (adam) {
        require(saved.equal(config_tensor(o)), "Training options differ from checkpoint");
        for (size_t i = 0; i < adam->m.size(); ++i)
            adam->m[i].copy_(get("adam_m_" + std::to_string(i))), adam->v[i].copy_(get("adam_v_" + std::to_string(i)));
        adam->k = get("k").item<int64_t>();
    }
}

// The next numel() floats of `in` into each of `tensors`, in their order.
void read_floats(std::ifstream &in, const std::vector<Tensor> &tensors, const std::string &path) {
    for (const auto &t : tensors) {
        auto host = torch::empty({t.numel()}, torch::kFloat32);
        in.read(reinterpret_cast<char *>(host.data_ptr<float>()), t.numel() * sizeof(float));
        require(bool(in), "Truncated checkpoint " + path);
        t.view({-1}).copy_(host);
    }
}
// A checkpoint of centi-v3-cuda, run/model.bin, as run/model.pt: the same options, step count,
// parameters and AdamW moments. centi-v3-cuda keeps its parameters and moments as floats in the order of
// Model::parameters(), each flattened, after "CV3C", the number of options, the options and the step count.
int import_checkpoint(const Options &o) {
    require(!o.run.empty(), "Supply --run DIR");
    const auto from = o.run + "/model.bin", to = o.run + "/model.pt";
    require(!std::filesystem::exists(to), "Checkpoint exists: " + to);
    std::ifstream in(from, std::ios::binary);
    char magic[4];
    in.read(magic, 4);
    require(in && std::string(magic, 4) == "CV3C", "Not a centi-v3-cuda checkpoint: " + from);
    int64_t count = 0;
    in.read(reinterpret_cast<char *>(&count), 8);
    require(in && count == 10, "Unexpected options in " + from);
    std::vector<int64_t> saved(count);
    in.read(reinterpret_cast<char *>(saved.data()), count * 8);
    Options s = o;
    s.cfg = {saved[0], saved[1], saved[2], saved[3], saved[4]};
    s.batch = saved[5], s.updates = saved[6], s.modalityNorm = saved[7] != 0, s.seed = int(saved[8]), s.lr = saved[9] / 1e6;
    require(config_tensor(s).equal(torch::tensor(saved)), "Options do not survive the import");
    Model model(s.cfg, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    Adam adam(model);
    in.read(reinterpret_cast<char *>(&adam.k), 8);
    torch::NoGradGuard guard;
    read_floats(in, model.parameters(), from);
    read_floats(in, adam.m, from);
    read_floats(in, adam.v, from);
    require(in.peek() == std::ifstream::traits_type::eof(), "Checkpoint longer than its model: " + from);
    save(to, model, adam, s);
    std::cout << "imported=" << from << " into=" << to << " steps=" << adam.k << std::endl;
    return 0;
}

// §12: the training examples without end, epoch e in the order of shuffle_digits with seed + e; a batch
// may take the end of one epoch and the start of the next.
struct Epochs {
    std::vector<centi::DigitExample> order;
    uint32_t seed;
    int64_t epoch = -1;
    const centi::DigitExample &at(int64_t i) {
        const int64_t n = order.size(), e = i / n;
        if (e != epoch) // shuffle_digits sorts by file first: the order of epoch e depends on e alone
            centi::shuffle_digits(order, seed + uint32_t(e)), epoch = e;
        return order[i % n];
    }
};

struct Images {
    Tensor images, labels;
};
Images upload(const std::vector<centi::DigitExample> &rows, const centi::DigitPixels &pixels) {
    constexpr int64_t side = centi::digitSide;
    const int64_t count = rows.size();
    auto host = torch::empty({count, side, side}, torch::kUInt8);
    auto labels = torch::empty({count}, torch::kInt64);
    for (int64_t i = 0; i < count; ++i) {
        std::memcpy(host[i].data_ptr<uint8_t>(), pixels.at(rows[i].slot), side * side);
        labels[i] = rows[i].label;
    }
    return {host.to(torch::kCUDA), labels.to(torch::kCUDA)};
}

// §12: the accuracy and the mean −ln p(D_c) by recognition (§10) over every example of the split (the
// first --limit when given); with --eval-images, also the mean L_text and L_img per example of the first
// of them, read in both orders.
void evaluate(Model &model, const Canvas &c, const Layout &rec, const Layout &drawing,
              const std::vector<centi::DigitExample> &rows, const centi::DigitPixels &pixels, const Options &o,
              const std::string &split) {
    torch::NoGradGuard guard;
    const auto start = Clock::now();
    const int64_t total = o.evalLimit ? std::min<int64_t>(o.evalLimit, rows.size()) : int64_t(rows.size());
    const int64_t withImages = std::min(o.evalImages, total);
    double correct = 0, digit = 0, recImage = 0, drawText = 0, drawImage = 0, ni = 0;
    for (int64_t first = 0; first < total; first += o.evalBatch) {
        const int64_t count = std::min(o.evalBatch, total - first);
        auto [images, labels] = upload({rows.begin() + first, rows.begin() + first + count}, pixels);
        auto digits = recognize(model, c, rec, images, o.encodeChunk).narrow(1, D(0), 10); // ln p(D_c)
        correct += digits.argmax(1).eq(labels).sum().item<double>();
        digit -= digits.gather(1, labels.unsqueeze(1)).sum().item<double>();
        if (first < withImages) {
            auto tiles = c.tiles_of(images);
            // Pass 1 reads each tile alone, so both orders take the same tile rows.
            auto rowsOfTiles = tile_rows(model, c, tiles, o.encodeChunk);
            auto read = [&](const Layout &lay) {
                return losses(model, lay, stream(model, lay, tiles, labels, rowsOfTiles, true), tiles, labels);
            };
            auto r = read(rec), d = read(drawing);
            recImage += r.image.sum().item<double>();
            drawText += d.text.sum().item<double>();
            drawImage += d.image.sum().item<double>();
            ni += count;
        }
    }
    const double n = total;
    std::cout << "split=" << split << " examples=" << total << " correct=" << int64_t(correct)
              << " accuracy=" << correct / n << " digit_ce=" << digit / n;
    if (withImages > 0)
        std::cout << " image_examples=" << int64_t(ni) << " image_loss=" << recImage / ni
                  << " image_ce=" << recImage / ni / rec.imageTargets << " given_image_loss=" << drawImage / ni
                  << " given_image_ce=" << drawImage / ni / drawing.imageTargets << " prior_digit_ce=" << drawText / ni
                  << " label_gain=" << (recImage - drawImage) / ni;
    std::cout << " seconds=" << seconds_since(start) << std::endl;
}

// A 5 × 7 bitmap font for the labels of a sheet: per glyph seven rows, bit 4 the leftmost column.
constexpr int GlyphW = 5, GlyphH = 7;
constexpr uint8_t Digits[10][GlyphH] = {
    {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}, {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},
    {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F}, {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E},
    {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}, {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},
    {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}, {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},
    {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}, {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}};
constexpr uint8_t Letters[26][GlyphH] = {
    {0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F}, {0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E}, // a b
    {0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E}, {0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F}, // c d
    {0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E}, {0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08}, // e f
    {0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E}, {0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11}, // g h
    {0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E}, {0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C}, // i j
    {0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12}, {0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}, // k l
    {0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11}, {0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11}, // m n
    {0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E}, {0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10}, // o p
    {0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01}, {0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10}, // q r
    {0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E}, {0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06}, // s t
    {0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D}, {0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04}, // u v
    {0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A}, {0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11}, // w x
    {0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E}, {0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F}}; // y z
constexpr int64_t TextScale = 3, TextH = GlyphH * TextScale, Margin = 8;

// The width in pixels of `text` at TextScale: GlyphW columns and one blank per character.
int64_t text_width(const std::string &text) { return std::max<int64_t>(0, int64_t(text.size()) * (GlyphW + 1) - 1) * TextScale; }
// `text` (digits, lowercase letters and spaces) in black into the sheet [height, width], its top left
// corner at (y, x). Upright it reads left to right; turned, it reads bottom to top from (y, x) as its top
// left corner after the turn.
void put_text(Tensor &sheet, const std::string &text, int64_t y, int64_t x, bool turned) {
    auto at = sheet.accessor<uint8_t, 2>();
    const int64_t w = text_width(text);
    for (size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        require(ch == ' ' || std::isdigit(ch) || std::islower(ch), std::string("No glyph for ") + ch);
        if (ch == ' ')
            continue;
        const uint8_t *glyph = std::isdigit(ch) ? Digits[ch - '0'] : Letters[ch - 'a'];
        for (int64_t gy = 0; gy < TextH; ++gy)
            for (int64_t gx = 0; gx < GlyphW * TextScale; ++gx) {
                if (!(glyph[gy / TextScale] >> (GlyphW - 1 - gx / TextScale) & 1))
                    continue;
                const int64_t tx = int64_t(i) * (GlyphW + 1) * TextScale + gx; // in the upright text
                at[turned ? y + w - 1 - tx : y + gy][turned ? x + gy : x + tx] = 0;
            }
    }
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
// §13: --limit drawings (20 by default), drawing k of digit k mod 10, --eval-batch at a time, in rows of
// ten into --output. The same model then recognizes each drawing (§10).
int draw_sheet(Model &model, const Canvas &c, const Layout &rec, const Layout &drawing, const std::string &checkpoint,
               const Options &o) {
    require(!o.output.empty(), "Supply --output PNG");
    load(checkpoint, model, nullptr, o);
    torch::NoGradGuard guard;
    const int64_t count = o.evalLimit ? o.evalLimit : 20, columns = std::min<int64_t>(10, count);
    const int64_t gap = 4, rows = (count + columns - 1) / columns;
    // The grid of drawings, gray between them, under the digit asked for in each column and after the
    // number of each row's sample, in white margins.
    const std::string across = "asked digit", down = "sample";
    const int64_t gridH = rows * (c.H + gap) - gap, gridW = columns * (c.W + gap) - gap;
    const int64_t top = 2 * (Margin + TextH) + Margin;
    const int64_t left = Margin + TextH + Margin + text_width(std::to_string(rows)) + Margin;
    auto sheet = torch::full({top + std::max(gridH, text_width(down)) + Margin, left + std::max(gridW, text_width(across)) + Margin},
                             255, torch::kUInt8);
    sheet.narrow(0, top, gridH).narrow(1, left, gridW).fill_(128);
    put_text(sheet, across, Margin, left + std::max<int64_t>(0, gridW - text_width(across)) / 2, false);
    for (int64_t j = 0; j < columns; ++j) {
        const auto digit = std::to_string(j);
        put_text(sheet, digit, 2 * Margin + TextH, left + j * (c.W + gap) + (c.W - text_width(digit)) / 2, false);
    }
    put_text(sheet, down, top + std::max<int64_t>(0, gridH - text_width(down)) / 2, Margin, true);
    for (int64_t r = 0; r < rows; ++r) {
        const auto number = std::to_string(r + 1);
        put_text(sheet, number, top + r * (c.H + gap) + (c.H - TextH) / 2, left - Margin - text_width(number), false);
    }
    int64_t agree = 0;
    for (int64_t first = 0; first < count; first += o.evalBatch) {
        const int64_t b = std::min(o.evalBatch, count - first);
        const auto start = Clock::now();
        auto asked = torch::arange(first, first + b, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA)).remainder(10);
        auto drawn = draw(model, c, drawing, asked);
        const double seconds = seconds_since(start);
        auto images = c.image_of(drawn.canvas).to(torch::kUInt8);
        auto read = recognize(model, c, rec, images, o.encodeChunk).narrow(1, D(0), 10).exp().cpu();
        auto host = images.cpu();
        for (int64_t i = 0; i < b; ++i) {
            const int64_t k = first + i, y = top + k / columns * (c.H + gap), x = left + k % columns * (c.W + gap);
            sheet.narrow(0, y, c.H).narrow(1, x, c.W).copy_(host[i]);
            const int64_t reading = read[i].argmax().item<int64_t>();
            agree += reading == k % 10;
            std::cout << "image=" << k << " asked=" << k % 10 << " log_p=" << drawn.logp[i].item<double>()
                      << " read_digit=" << reading << " read_p=" << read[i].max().item<double>()
                      << " ink=" << host[i].lt(128).sum().item<int64_t>() << '\n';
        }
        std::cout << "drew=" << b << " seconds=" << seconds << std::endl;
    }
    std::cout << "recognized_as_asked=" << agree << "/" << count << std::endl;
    write_png(o.output, sheet);
    return 0;
}

int run(const std::string &mode, const Options &o) {
    auto floats = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    Canvas c(centi::digitSide, centi::digitSide, torch::kCUDA);
    Layout rec(c, false, floats), drawing(c, true, floats);
    torch::manual_seed(o.seed);
    Model model(o.cfg, floats);
    require(!o.run.empty(), "Supply --run DIR");
    std::filesystem::create_directories(o.run);
    const auto checkpoint = o.run + "/model.pt";
    if (mode == "draw")
        return draw_sheet(model, c, rec, drawing, checkpoint, o);
    require(!o.data.empty(), "Supply --data pointing to the extracted SD19 directory");
    const auto loading = Clock::now();
    auto holdout = centi::digit_holdout(o.data, o.seed);
    auto test = centi::digit_split(o.data, false, o.seed);
    auto pixels = centi::decode_digits({&holdout.train, &holdout.validation, &test});
    int64_t parameters = 0;
    for (auto &p : model.parameters())
        parameters += p.numel();
    std::cout << "train=" << holdout.train.size() << " validation=" << holdout.validation.size()
              << " hsf_4=" << test.size() << " canvas=" << c.Hc << "x" << c.Wc << " tiles=" << c.tiles
              << " rows=" << rec.L << " parameters=" << parameters << " decode_seconds=" << seconds_since(loading)
              << std::endl;
    if (mode == "eval") {
        load(checkpoint, model, nullptr, o);
        evaluate(model, c, rec, drawing, holdout.validation, pixels, o, "validation");
        evaluate(model, c, rec, drawing, test, pixels, o, "hsf_4");
        return 0;
    }
    require(o.updates > 0, "--updates must be positive");
    Adam adam(model);
    if (o.resume)
        load(checkpoint, model, &adam, o);
    else
        require(!std::filesystem::exists(checkpoint), "Checkpoint exists: pass --resume");
    const int64_t K = o.updates, B = o.batch, n = holdout.train.size();
    const int64_t last = o.steps < 0 ? K : std::min(K, adam.k + o.steps);
    std::cout << "updates=" << K << " start=" << adam.k << " stop=" << last << " batch=" << B << " micro=" << o.micro
              << " peak_lr=" << o.lr << " modality_norm=" << o.modalityNorm << " encode_chunk=" << o.encodeChunk << std::endl;
    Epochs epochs{holdout.train, uint32_t(o.seed)};
    const auto start = Clock::now();
    int64_t seen = 0;
    while (adam.k < last) {
        std::vector<centi::DigitExample> batch;
        for (int64_t i = adam.k * B; i < (adam.k + 1) * B; ++i)
            batch.push_back(epochs.at(i));
        auto [images, labels] = upload(batch, pixels);
        for (auto &p : model.parameters())
            p.mutable_grad() = Tensor();
        auto update = accumulate_update(model, c, rec, drawing, images, labels, o.micro, o.modalityNorm, o.encodeChunk);
        const double lr = rate(o.lr, K, adam.k + 1);
        adam.step(model, lr);
        seen += B;
        if (adam.k == 1 || adam.k % o.logEvery == 0 || adam.k == last) {
            auto s = update.sums.cpu();
            auto at = [&](int i) { return s[i].item<double>(); };
            const double recognizing = (B + 1) / 2, drawingExamples = B / 2, elapsed = seconds_since(start);
            std::cout << "step=" << adam.k << " epoch=" << double(adam.k * B) / n << " L_text=" << (at(0) + at(2)) / B
                      << " L_img=" << (at(1) + at(3)) / B << " digit_ce=" << at(0) / recognizing
                      << " image_ce=" << at(1) / recognizing / rec.imageTargets
                      << " prior_digit_ce=" << at(2) / drawingExamples
                      << " given_image_ce=" << at(3) / drawingExamples / drawing.imageTargets
                      << " text_grad_norm=" << at(4) << " image_grad_norm=" << at(5) << " distinct_tiles=" << update.distinct
                      << " lr=" << lr
                      << " seconds=" << elapsed << " images_per_second=" << seen / elapsed << std::endl;
            require(std::isfinite(at(0)) && std::isfinite(at(1)), "Nonfinite loss");
        }
        if (adam.k % o.saveEvery == 0 || adam.k == last)
            save(checkpoint, model, adam, o);
    }
    std::cout << "training_complete=" << (adam.k == K) << std::endl;
    if (adam.k == K) {
        evaluate(model, c, rec, drawing, holdout.validation, pixels, o, "validation");
        evaluate(model, c, rec, drawing, test, pixels, o, "hsf_4");
    }
    return 0;
}
} // namespace

int main(int argc, char **argv) try {
    require(argc >= 2, "Usage: centi-v3 check | train | eval | draw | import [options]");
    std::string mode = argv[1];
    require(torch::cuda::is_available(), "CUDA device unavailable");
    if (mode == "check") {
        twopass::check_attention();
        twopass::check_rows();
        check_canvas();
        check_update();
        check_draw();
        check_fused_update();
        std::cout << "Passed the attention and row kernels, the canvas and the targets, pass 1 against step over the pixels\n"
                     "of each tile alone, the batch gradient against autograd,\n"
                     "the sampler against teacher forcing, and the FP32 kernels in a whole update against LibTorch in FP64\n";
        return 0;
    }
    // Matrix products in TF32 with FP32 accumulation; everything else FP32.
    at::globalContext().setFloat32MatmulPrecision("high");
    auto o = parse(argc, argv);
    if (mode == "import")
        return import_checkpoint(o);
    require(mode == "train" || mode == "eval" || mode == "draw", "Unknown mode " + mode);
    return run(mode, o);
} catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
