// Included by the native CLI to use its checkpoint, optimizer and alphabet.
#pragma once
#include "arithmetic_data.hpp"
#include <iomanip>

namespace {
using Context = std::pair<Tensor, Tensor>;
constexpr std::u32string_view arithmeticAlphabet = U"01234567mod result";

// Label the visible drawing independently of the prompt, operands and intended number.
struct Numerals {
    Tensor masks;
    explicit Numerals(const Geometry &g) {
        std::vector<Tensor> refs;
        std::vector<uint8_t> rgb(g.w * g.h * 3);
        for (int v = 0; v < Modulus; ++v) {
            centi_numeral_rgb(v, g.h, rgb.data());
            refs.push_back(picture(rgb, g).select(2, 0).lt(128).flatten());
        }
        masks = torch::stack(refs);
    }
    int match(Tensor img) const {
        auto rgb = img.to(torch::kInt32);
        auto ink =
            (299 * rgb.select(2, 0) + 587 * rgb.select(2, 1) + 114 * rgb.select(2, 2)).lt(128000).flatten();
        auto iou = (masks & ink).sum(1).to(torch::kFloat) / (masks | ink).sum(1);
        auto [values, indices] = iou.topk(2);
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
    ArithmeticTask(EditModel &m, const Geometry &geometry, const Alphabet &a)
        : model(m), g(geometry), alphabet(a), numerals(g) {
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
        auto maxText = std::string_view("result 6").size();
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
        int visible = numerals.match(output.image);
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
    ArithmeticTask task(model, g, alphabet);
    std::vector<uint8_t> pixels(9 * 9 * 9, 255);
    require(task.numerals.match(picture(pixels, g)) == Modulus, "Blank answer acquired a number");
    for (int v = 0; v < Modulus; ++v) {
        centi_numeral_rgb(v, g.h, pixels.data());
        require(task.numerals.match(picture(pixels, g)) == v, "Incorrect visible number label");
    }
    auto damaged = picture(pixels, g);
    damaged[0][0].fill_(0);
    require(task.numerals.match(damaged) == 6, "Small raster error changed a readable label");
    auto image = picture(pixels, g);
    auto context = model.prompt(image, alphabet.encode(ArithmeticInstruction).value(), g);
    auto prefix = alphabet.encode("result 6").value();
    auto all = model.answer_text_logits(context, prefix, task.choices);
    for (int i : {0, 7, 8}) {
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
            "arithmetic-predict takes --source and a new --output PNG; the instruction is fixed at mod 7");
    require(!predict || !fs::exists(o.output), "Output PNG already exists");
    require(train || (!o.resume && !o.explicitSteps), "--resume and --steps apply to arithmetic-train");
    require(!o.limit || eval, "--limit applies to arithmetic-eval");
    ArithmeticCorpus corpus(digit_split(o.data, true, o.seed), o.seed, o.data);
    int64_t updates = (corpus.size - 1) / o.batch + 1;
    std::cout << "train_scans=" << corpus.scans.size() << " nonzero_divisors=" << corpus.nonzero.size()
              << " examples=" << corpus.size << " updates=" << updates << " batch=" << o.batch
              << " modulus=" << Modulus << std::endl;
    if (plan) {
        for (int op = 0; op < 4; ++op) {
            std::set<int> values;
            for (int a = 0; a <= 9; ++a)
                for (int b = 0; b <= 9; ++b)
                    if (op != 3 || b != 0)
                        values.insert(residue(a, b, op));
            std::cout << "op=" << Operators[op] << " reachable=" << values.size() << "/" << Modulus
                      << std::endl;
        }
        return 0;
    }
    require(!o.checkpoint.empty(), "Supply --checkpoint");
    std::optional<CheckpointLock> writer;
    if (train)
        writer.emplace(o.checkpoint);
    Alphabet alphabet(arithmeticAlphabet);
    EditModel model(o.cfg, alphabet.ordered.size() + Modulus + 1);
    Adam adam(model);
    Geometry g(3 * o.panelSide, o.panelSide, o.cfg.tile, torch::kCUDA);
    std::vector<int64_t> dataConfig{corpus.size, static_cast<int64_t>(corpus.fingerprint), Modulus};
    auto config = torch::cat({identity(o, g.w, g.h, 4), torch::tensor(dataConfig, torch::kLong)});
    prepare_checkpoint(o, train, model, adam, config, alphabet);
    adam.profile.warmupCap = 1000;
    ArithmeticTask task(model, g, alphabet);

    if (train) {
        auto count = o.explicitSteps ? int64_t(o.steps) : updates - adam.k;
        require(count >= 0 && count <= updates - adam.k,
                "Requested updates exceed remaining arithmetic examples");
        for (int64_t step = 0; step < count; ++step) {
            int64_t first = adam.k * o.batch;
            int n = std::min<int64_t>(o.batch, corpus.size - first);
            model.zero_grad();
            std::array<double, 3> means{};
            for (int j = 0; j < n; ++j) {
                auto e = corpus.at(first + j);
                int expected = residue(corpus.scans[e.left].label, corpus.scans[e.right].label, e.op);
                auto components = task.losses(corpus.example(e, o.panelSide), expected);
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
        std::cout << "text=" << std::quoted(output.text) << " closed=" << output.closed
                  << " readback=" << task.reading(task.read(output.image))
                  << " font_match=" << task.reading(task.numerals.match(output.image)) << '\n';
        return 0;
    }
    ArithmeticCorpus held(digit_split(o.data, false, o.seed), uint64_t(o.seed) ^ 0x48534634, o.data);
    int64_t count = std::min<int64_t>(o.limit ? o.limit : 32, held.size);
    int textCorrect = 0, exact = 0, readCorrect = 0, verified = 0, cleanCorrect = 0, rejected = 0;
    for (int64_t i = 0; i < count; ++i) {
        auto e = held.at(i);
        int expected = residue(held.scans[e.left].label, held.scans[e.right].label, e.op);
        auto sample = held.example(e, o.panelSide);
        auto output = generate(picture(sample.source, g), sample.text);
        auto gold = picture(sample.target, g);
        auto read = task.read(output.image), visual = task.numerals.match(output.image);
        textCorrect += output.closed && output.text == "result " + std::to_string(expected);
        exact += output.image.equal(gold);
        readCorrect += read == expected;
        verified += read == expected && visual == expected;
        cleanCorrect += task.read(gold) == expected;
        rejected += read == Modulus;
        std::cout << "test=" << i << " op=" << Operators[e.op] << " modulus=" << Modulus
                  << " expected=" << expected << " text=" << std::quoted(output.text)
                  << " closed=" << output.closed << " readback=" << task.reading(read)
                  << " font_match=" << task.reading(visual) << '\n';
    }
    std::cout << "split=hsf_4 examples=" << count << " text_correct=" << textCorrect
              << " exact_images=" << exact << " readback_correct=" << readCorrect
              << " verified_readback_correct=" << verified << " readback_rejected=" << rejected
              << " target_readback_correct=" << cleanCorrect << std::endl;
    return 0;
}
} // namespace
