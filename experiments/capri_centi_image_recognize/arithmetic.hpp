// Included by the native CLI to use its checkpoint, optimizer and alphabet.
#pragma once
#include "arithmetic_data.hpp"
#include <iomanip>

namespace {
using Context = std::pair<Tensor, Tensor>;
constexpr std::u32string_view arithmeticAlphabet = U"0123456789 deilmorstuv";

// Label the visible drawing independently of the prompt, operands and intended number.
struct Numerals {
    static constexpr int Variants = 8;
    Tensor masks, area;
    explicit Numerals(const std::vector<uint8_t> &gallery, int side) {
        require(gallery.size() == size_t(Modulus * Variants * side * side), "Invalid numeral gallery");
        masks = torch::from_blob(const_cast<uint8_t *>(gallery.data()), {Modulus, Variants, side, side},
                                 torch::kUInt8).to(torch::kCUDA).lt(128);
        area = masks.sum({2, 3});
    }
    int match(Tensor img) const {
        auto rgb = img.to(torch::kInt32);
        auto ink = (299 * rgb.select(2, 0) + 587 * rgb.select(2, 1) + 114 * rgb.select(2, 2)).lt(128000);
        // Gallery ink is confined to the central panel. Stray ink elsewhere still counts in the union.
        auto intersection = (masks & ink.narrow(1, img.size(0), img.size(0))).sum({2, 3});
        auto iou = intersection.to(torch::kFloat) / (area + ink.sum() - intersection).clamp_min(1);
        auto [values, indices] = std::get<0>(iou.max(1)).topk(2);
        auto top = values.cpu();
        return top[0].item<float>() >= .85f && top[0].item<float>() > top[1].item<float>()
                   ? indices[0].item<int>()
                   : Modulus;
    }
};
struct WrittenAnswer {
    std::string text;
    bool closed;
    Tensor image;
};
struct ArithmeticTask {
    EditModel &model;
    const Geometry &g;
    const Alphabet &alphabet;
    Tensor choices, boundary;
    Numerals numerals;
    ArithmeticTask(EditModel &m, const Geometry &geometry, const Alphabet &a, const std::vector<uint8_t> &gallery)
        : model(m), g(geometry), alphabet(a), numerals(gallery, g.h) {
        auto opt = g.indices.options();
        choices = torch::cat({torch::arange(TextBase, TextBase + int64_t(a.ordered.size()), opt),
                              torch::full({1}, EndTxt, opt)});
        boundary = torch::tensor({EndTxt, Txt}, opt);
    }
    WrittenAnswer draw(const Context &context, Tensor image, Tensor instruction) {
        torch::NoGradGuard noGrad;
        auto prefix = instruction.narrow(0, 0, 0);
        std::string text;
        bool closed = false;
        // Reserve one further prediction for the terminator after the longest valid caption.
        auto maxText = std::string_view("result 96").size();
        for (size_t pos = 0; pos <= maxText; ++pos) {
            auto scores = model.answer_text_logits(context, prefix, choices);
            int id = scores[-1].argmax().item<int>();
            if (id == int(alphabet.ordered.size())) {
                closed = true;
                break;
            }
            if (pos == maxText)
                break;
            text.push_back(static_cast<char>(alphabet.ordered[id]));
            prefix = torch::cat({prefix, choices.narrow(0, id, 1)});
        }
        auto reply = model.generate(image, torch::cat({instruction, boundary, prefix}), g);
        return {text, closed, reply};
    }

    std::array<Tensor, 3> losses(const Sample &sample, int expected) {
        auto x = picture(sample.source, g), y = picture(sample.target, g);
        auto mod = alphabet.encode(sample.text).value();
        auto context = model.prompt(x, mod, g);
        auto gold = alphabet.encode("result " + std::to_string(expected)).value();
        auto scores = model.answer_text_logits(context, gold, choices);
        auto ids =
            torch::cat({gold - TextBase, torch::full({1}, int64_t(alphabet.ordered.size()), mod.options())});
        auto textLoss = torch::nn::functional::cross_entropy(scores, ids);
        auto pixels = model.pixel_logits(x, y, torch::cat({mod, boundary, gold}), g);
        auto imageLoss = torch::nn::functional::cross_entropy(
            pixels.reshape({-1, 256}), g.tiles(y).flatten(),
            torch::nn::functional::CrossEntropyFuncOptions().ignore_index(Pad));

        auto output = draw(context, x, mod);
        int visible = output.image.equal(y) ? expected : numerals.match(output.image);
        // The second pass starts from each raster alone. Clean images ground the reader
        // when its generator is still producing blanks or incomplete glyphs.
        auto reads = model.readback_logits(torch::stack({output.image, y}), g, Modulus + 1);
        auto readLoss =
            torch::nn::functional::cross_entropy(reads, torch::tensor({visible, expected}, mod.options()));
        return {textLoss, imageLoss, readLoss};
    }
    int read(Tensor image) {
        return model.readback_logits(image.unsqueeze(0), g, Modulus + 1).argmax(-1).item<int>();
    }
    std::string reading(int value) const { return value == Modulus ? "unreadable" : std::to_string(value); }
};

static void check_arithmetic_learning() {
    torch::NoGradGuard guard;
    Config cfg;
    cfg.d = 16;
    cfg.heads = 2;
    cfg.depth = 3;
    cfg.inner = 32;
    cfg.passes = 1;
    cfg.tile = 3;
    cfg.precision = Precision::Fp32;
    Geometry g(27, 9, cfg.tile, torch::kCUDA);
    Alphabet alphabet(arithmeticAlphabet);
    EditModel model(cfg, alphabet.ordered.size() + Modulus + 1);
    // Distinct binary ink patterns exercise all 97 class slots without a dataset dependency.
    std::vector<uint8_t> gallery(Modulus * Numerals::Variants * g.h * g.h, 255);
    for (int v = 0; v < Modulus; ++v)
        for (int k = 0; k < Numerals::Variants; ++k)
            for (int bit = 0; bit < 7; ++bit)
                if ((v + 1) & (1 << bit))
                    gallery[(v * Numerals::Variants + k) * g.h * g.h + bit] = 0;
    ArithmeticTask task(model, g, alphabet, gallery);
    std::vector<uint8_t> pixels(9 * 9 * 9, 255);
    require(task.numerals.match(picture(pixels, g)) == Modulus, "Blank answer acquired a number");
    for (int v = 0; v < Modulus; ++v) {
        for (int bit = 0; bit < 7; ++bit)
            std::fill_n(pixels.begin() + 3 * (g.h + bit), 3, ((v + 1) & (1 << bit)) ? 0 : 255);
        require(task.numerals.match(picture(pixels, g)) == v, "Incorrect visible number label");
    }
    auto image = picture(pixels, g);
    auto context = model.prompt(image, alphabet.encode(ArithmeticInstruction).value(), g);
    auto prefix = alphabet.encode("result 96").value();
    auto all = model.answer_text_logits(context, prefix, task.choices);
    for (int i : {0, 7, 8, 9}) {
        auto partial = model.answer_text_logits(context, prefix.narrow(0, 0, i), task.choices);
        require(torch::allclose(all[i], partial[-1], 1e-4, 1e-4), "Text prediction used future characters");
    }
}

static int run_arithmetic(const std::string &mode, const Options &o) {
    const bool plan = mode == "arithmetic-plan", train = mode == "arithmetic-train",
               eval = mode == "arithmetic-eval", predict = mode == "arithmetic-predict";
    require(plan || train || eval || predict, "Unknown arithmetic operation");
    require(!o.data.empty(), "Supply --data with the extracted SD19 root");
    require(!o.instruction && predict == !o.source.empty() && predict == !o.output.empty(),
            "arithmetic-predict takes --source and a new --output PNG for division modulo 97");
    require(!predict || !fs::exists(o.output), "Output PNG already exists");
    require(train || (!o.resume && !o.explicitSteps), "--resume and --steps apply to arithmetic-train");
    require(!o.limit || eval, "--limit applies to arithmetic-eval");
    DivisionCorpus corpus(o.data, false, o.panelSide, o.splitSeed, o.renderSeed);
    const int64_t perEpoch = (corpus.size - 1) / o.batch + 1;
    const int64_t updates = o.epochs * perEpoch;
    std::cout << "operation=field_division modulus=" << Modulus << " train_equations=" << corpus.size
              << " epochs=" << o.epochs << " updates=" << updates << " batch=" << o.batch
              << " split_seed=" << o.splitSeed << " render_seed=" << o.renderSeed << std::endl;
    if (plan)
        return 0;
    require(!o.checkpoint.empty(), "Supply --checkpoint");
    std::optional<CheckpointLock> writer;
    if (train)
        writer.emplace(o.checkpoint);
    Alphabet alphabet(arithmeticAlphabet);
    EditModel model(o.cfg, alphabet.ordered.size() + Modulus + 1);
    Adam adam(model);
    Geometry g(3 * o.panelSide, o.panelSide, o.cfg.tile, torch::kCUDA);
    std::vector<int64_t> dataConfig{int64_t(corpus.size), static_cast<int64_t>(corpus.fingerprint),
                                    Modulus, o.splitSeed, o.renderSeed};
    auto config = torch::cat({identity(o, g.w, g.h, 5), torch::tensor(dataConfig, torch::kLong)});
    prepare_checkpoint(o, train, model, adam, config, alphabet);
    adam.profile.warmupCap = 1000;
    ArithmeticTask task(model, g, alphabet, corpus.gallery(Numerals::Variants));

    if (train) {
        auto count = o.explicitSteps ? int64_t(o.steps) : updates - adam.k;
        require(count >= 0 && count <= updates - adam.k,
                "Requested updates exceed remaining arithmetic examples");
        corpus.skip(adam.k, o.batch);
        for (int64_t step = 0; step < count; ++step) {
            int64_t first = (adam.k / perEpoch) * int64_t(corpus.size) + (adam.k % perEpoch) * o.batch;
            const int n = corpus.batch(o.batch);
            model.zero_grad();
            std::array<double, 3> means{};
            for (int j = 0; j < n; ++j) {
                auto e = corpus.example(j);
                auto components = task.losses(e.sample, e.equation[2]);
                auto total = torch::stack({components[0], components[1], components[2]});
                auto values = total.detach().cpu();
                for (int k = 0; k < 3; ++k) {
                    auto v = values[k].item<double>();
                    require(std::isfinite(v), "Nonfinite arithmetic loss");
                    means[k] += v / n;
                }
                (total.sum() / n).backward();
            }
            adam.step(model, updates);
            if (adam.k == 1 || adam.k % o.logEvery == 0 || step + 1 == count) {
                adam.verify();
                save(o.checkpoint, model, adam, config, alphabet);
                std::cout << "step=" << adam.k << " seen=" << first + n << " text_loss=" << means[0]
                          << " image_loss=" << means[1] << " readback_loss=" << means[2]
                          << " joint_loss=" << means[0] + means[1] + means[2] << std::endl;
            }
        }
        return 0;
    }
    torch::NoGradGuard guard;
    auto generate = [&](Tensor source, const std::string &instruction) {
        auto text = alphabet.encode(instruction);
        require(text.has_value(), "Unencodable arithmetic instruction");
        return task.draw(model.prompt(source, *text, g), source, *text);
    };
    if (predict) {
        std::ifstream in(o.source, std::ios::binary);
        require(in.good(), "Cannot open arithmetic source PNG");
        std::string bytes(std::istreambuf_iterator<char>{in}, {});
        auto output = generate(picture(resized_png(bytes, g.w, g.h), g), ArithmeticInstruction);
        write_png(o.output, output.image);
        auto read = task.read(output.image);
        std::cout << "text=" << std::quoted(output.text) << " closed=" << output.closed
                  << " readback=" << task.reading(read)
                  << " text_readback_agree=" << (output.closed && read != Modulus &&
                                                   output.text == "result " + std::to_string(read))
                  << " gallery_match=" << task.reading(task.numerals.match(output.image)) << '\n';
        return 0;
    }
    DivisionCorpus held(o.data, true, o.panelSide, o.splitSeed, o.renderSeed);
    int64_t count = o.limit ? std::min<size_t>(o.limit, held.size) : held.size;
    int textCorrect = 0, exact = 0, readCorrect = 0, verified = 0, jointCorrect = 0, cleanCorrect = 0, rejected = 0;
    size_t batchCount = 0, slot = 0;
    for (int64_t i = 0; i < count; ++i) {
        if (slot == batchCount) {
            batchCount = held.batch(o.batch);
            slot = 0;
        }
        auto e = held.example(slot++);
        auto [a, b, expected] = e.equation;
        auto output = generate(picture(e.sample.source, g), e.sample.text);
        auto gold = picture(e.sample.target, g);
        auto read = task.read(output.image), visual = task.numerals.match(output.image);
        bool caption = output.closed && output.text == "result " + std::to_string(expected);
        bool sameImage = output.image.equal(gold);
        bool checked = read == expected && (sameImage || visual == expected);
        textCorrect += caption;
        exact += sameImage;
        readCorrect += read == expected;
        verified += checked;
        jointCorrect += caption && checked;
        cleanCorrect += task.read(gold) == expected;
        rejected += read == Modulus;
        std::cout << "test=" << i << " a=" << a << " b=" << b << " modulus=" << Modulus
                  << " expected=" << expected << " text=" << std::quoted(output.text)
                  << " closed=" << output.closed << " readback=" << task.reading(read)
                  << " gallery_match=" << task.reading(visual) << '\n';
    }
    std::cout << "split=hsf_4 examples=" << count << " text_correct=" << textCorrect
              << " exact_images=" << exact << " readback_correct=" << readCorrect
              << " verified_readback_correct=" << verified << " joint_correct=" << jointCorrect
              << " readback_rejected=" << rejected
              << " target_readback_correct=" << cleanCorrect << std::endl;
    return 0;
}
} // namespace
