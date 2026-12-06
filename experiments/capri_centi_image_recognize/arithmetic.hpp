// Included by the native CLI to use its checkpoint, optimizer and alphabet.
#pragma once
#include "arithmetic_data.hpp"
#include <iomanip>

namespace {
constexpr std::u32string_view arithmeticAlphabet = U"0123456789 result";

struct WrittenAnswer {
    Tensor image;
    std::string text;
    bool closed;
};
struct ArithmeticTask {
    EditModel &model;
    const Geometry &g;
    const Alphabet &alphabet;
    Tensor choices;
    ArithmeticTask(EditModel &m, const Geometry &geometry, const Alphabet &a)
        : model(m), g(geometry), alphabet(a) {
        auto opt = g.indices.options();
        choices = torch::cat({torch::arange(TextBase, TextBase + int64_t(a.ordered.size()), opt),
                              torch::full({1}, EndTxt, opt)});
    }
    WrittenAnswer draw(Tensor source) {
        torch::NoGradGuard guard;
        RegionContext afterImage;
        auto image = model.generate(source, {}, g, &afterImage, sample_token);
        auto prefix = torch::empty({0}, choices.options());
        std::string text;
        const auto maxText = std::string_view("result 96").size();
        for (size_t i = 0; i <= maxText; ++i) {
            auto scores = model.caption_logits(afterImage, prefix, choices);
            auto id = sample_token(scores[-1]).item<int64_t>();
            if (id == int64_t(alphabet.ordered.size()))
                return {image, text, true};
            if (i < maxText) {
                text.push_back(static_cast<char>(alphabet.ordered[id]));
                prefix = torch::cat({prefix, choices.narrow(0, id, 1)});
            }
        }
        return {image, text, false};
    }

    Tensor losses(const Sample &sample, int expected) {
        auto x = picture(sample.source, g), y = picture(sample.target, g);
        RegionContext afterImage;
        auto pixels = model.pixel_logits(x, y, {}, g, &afterImage);
        auto imageLoss = torch::nn::functional::cross_entropy(
            pixels.reshape({-1, 256}), g.tiles(y).flatten(),
            torch::nn::functional::CrossEntropyFuncOptions().ignore_index(Pad));
        auto gold = alphabet.encode("result " + std::to_string(expected)).value();
        auto scores = model.caption_logits(afterImage, gold, choices);
        auto ids = torch::cat({gold - TextBase, torch::full({1}, int64_t(alphabet.ordered.size()), gold.options())});
        auto textLoss = torch::nn::functional::cross_entropy(scores, ids);
        return torch::stack({imageLoss, textLoss});
    }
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
    Geometry g(6, 2, cfg.tile, torch::kCUDA); // Multiple tiles, including padding.
    Alphabet alphabet(arithmeticAlphabet);
    EditModel model(cfg, alphabet.ordered.size());
    ArithmeticTask task(model, g, alphabet);
    auto source = torch::randint(256, {g.h, g.w, 3}, g.indices.options().dtype(torch::kUInt8));
    auto [base, points] = model.prompt(source, {}, g);
    require(base.size(0) == g.count + 3, "Image-only prompt has an extra segment");
    auto markers = model.embedding(torch::tensor({Src, EndSrc, Image}, g.indices.options()));
    require(torch::equal(base[0], markers[0]) && torch::equal(base[-2], markers[1]) &&
                torch::equal(base[-1], markers[2]), "Image-only prompt markers differ");

    RegionContext generated, teacher, changed;
    torch::manual_seed(23);
    auto image = model.generate(source, {}, g, &generated, sample_token);
    auto pixels = model.pixel_logits(source, image, {}, g, &teacher);
    torch::manual_seed(23);
    require(task.draw(source).image.equal(image), "The same seed must replay sampled RGB bytes");
    require(torch::allclose(generated.first, teacher.first, 1e-4, 1e-4) &&
                generated.second.equal(teacher.second) && generated.first.size(0) == base.size(0) + g.count,
            "The caption must continue after every actual output tile");
    auto prefix = alphabet.encode("result 96").value();
    auto all = model.caption_logits(teacher, prefix, task.choices);
    for (int i : {0, 7, 8, 9}) {
        auto partial = model.caption_logits(generated, prefix.narrow(0, 0, i), task.choices);
        require(torch::allclose(all[i], partial[-1], 1e-4, 1e-4), "Caption used a future character");
    }
    // A two-class distribution with 3:1 odds must produce both classes in those proportions.
    auto scores = torch::tensor({0.f, std::log(3.f)}, pixels.options()).expand({4096, 2});
    torch::manual_seed(91);
    auto draws = sample_token(scores);
    double frequency = draws.to(torch::kFloat32).mean().item<double>();
    require(frequency > 0.71 && frequency < 0.79, "Token sampling disagrees with softmax odds");
    auto other = image.clone();
    other.narrow(1, 3, 3).bitwise_not_();
    auto otherPixels = model.pixel_logits(source, other, {}, g, &changed);
    require(torch::allclose(pixels[0], otherPixels[0], 1e-4, 1e-4), "Earlier tile used a future tile");
    auto otherText = model.caption_logits(changed, prefix, task.choices);
    require(!torch::allclose(all[0], otherText[0], 1e-5, 1e-5), "Caption ignored the last output tile");

    model.table.zero_();
    torch::manual_seed(31);
    auto uniform = task.draw(source);
    require(uniform.image.ne(0).any().item<bool>() &&
                (uniform.closed || uniform.text.find_first_not_of('0') != std::string::npos),
            "Both the image and caption must sample their uniform logits");
}

static int predict_arithmetic(const Options &o, Tensor layout, const Alphabet &alphabet) {
    torch::NoGradGuard guard;
    InputArchive ar, weights;
    ar.load_from(o.checkpoint.string());
    Tensor config, chars;
    ar.read("config", config);
    ar.read("alphabet", chars);
    require(config.dim() == 1 && config.size(0) >= layout.numel() &&
                config.cpu().narrow(0, 0, layout.numel()).equal(layout) &&
                chars.cpu().equal(torch::tensor(alphabet.ordered, torch::kLong)),
            "Checkpoint image-caption protocol, geometry or alphabet mismatch");
    EditModel model(o.cfg, alphabet.ordered.size());
    ar.read("model", weights);
    model.load(weights);
    Geometry g(3 * o.panelSide, o.panelSide, o.cfg.tile, torch::kCUDA);
    ArithmeticTask task(model, g, alphabet);
    std::ifstream in(o.source, std::ios::binary);
    require(in.good(), "Cannot open arithmetic source PNG");
    std::string bytes(std::istreambuf_iterator<char>{in}, {});
    torch::manual_seed(o.sampleSeed);
    auto output = task.draw(picture(resized_png(bytes, g.w, g.h), g));
    write_png(o.output, output.image);
    std::cout << "image=" << o.output << " text=" << std::quoted(output.text) << " closed=" << output.closed << " sample_seed=" << o.sampleSeed << '\n';
    return 0;
}

static int run_arithmetic(const std::string &mode, const Options &o) {
    const bool plan = mode == "arithmetic-plan", train = mode == "arithmetic-train",
               eval = mode == "arithmetic-eval", predict = mode == "arithmetic-predict";
    require(plan || train || eval || predict, "Unknown arithmetic operation");
    require(predict || !o.data.empty(), "Supply --data with the extracted SD19 root");
    require(!o.instruction && predict == !o.source.empty() && predict == !o.output.empty(),
            "arithmetic-predict takes --source and a new --output PNG for division modulo 97");
    require(!predict || !fs::exists(o.output), "Output PNG already exists");
    require(train || (!o.resume && !o.explicitSteps), "--resume and --steps apply to arithmetic-train");
    require(!o.limit || eval, "--limit applies to arithmetic-eval");
    require(plan || !o.checkpoint.empty(), "Supply --checkpoint");
    Alphabet alphabet(arithmeticAlphabet);
    auto fields = model_shape(o.cfg, 3 * o.panelSide, o.panelSide, 6);
    fields.push_back(o.cfg.summaryNorm);
    auto layout = torch::tensor(fields, torch::kLong);
    if (predict)
        return predict_arithmetic(o, layout, alphabet);
    DivisionCorpus corpus(o.data, false, o.panelSide, o.splitSeed, o.renderSeed);
    const int64_t perEpoch = (corpus.size - 1) / o.batch + 1;
    const int64_t updates = o.epochs * perEpoch;
    std::cout << "operation=field_division modulus=" << Modulus << " train_equations=" << corpus.size
              << " epochs=" << o.epochs << " updates=" << updates << " batch=" << o.batch
              << " split_seed=" << o.splitSeed << " render_seed=" << o.renderSeed << std::endl;
    if (plan)
        return 0;
    std::optional<CheckpointLock> writer;
    if (train)
        writer.emplace(o.checkpoint);
    EditModel model(o.cfg, alphabet.ordered.size());
    Adam adam(model);
    Geometry g(3 * o.panelSide, o.panelSide, o.cfg.tile, torch::kCUDA);
    std::vector<int64_t> dataConfig{o.epochs, o.batch, o.seed, int64_t(corpus.size),
                                    static_cast<int64_t>(corpus.fingerprint), Modulus, o.splitSeed, o.renderSeed};
    auto config = torch::cat({layout, torch::tensor(dataConfig, torch::kLong)});
    prepare_checkpoint(o, train, model, adam, config, alphabet);
    adam.profile.warmupCap = 1000;
    ArithmeticTask task(model, g, alphabet);

    if (train) {
        auto count = o.explicitSteps ? int64_t(o.steps) : updates - adam.k;
        require(count >= 0 && count <= updates - adam.k,
                "Requested updates exceed remaining arithmetic examples");
        corpus.skip(adam.k, o.batch);
        for (int64_t step = 0; step < count; ++step) {
            int64_t first = (adam.k / perEpoch) * int64_t(corpus.size) + (adam.k % perEpoch) * o.batch;
            const int n = corpus.batch(o.batch);
            model.zero_grad();
            std::array<double, 2> means{};
            for (int j = 0; j < n; ++j) {
                auto e = corpus.example(j);
                auto total = task.losses(e.sample, e.equation[2]);
                auto values = total.detach().cpu();
                for (size_t k = 0; k < means.size(); ++k) {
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
                std::cout << "step=" << adam.k << " seen=" << first + n << " image_loss=" << means[0]
                          << " text_loss=" << means[1] << " joint_loss=" << means[0] + means[1] << std::endl;
            }
        }
        return 0;
    }
    torch::NoGradGuard guard;
    torch::manual_seed(o.sampleSeed);
    DivisionCorpus held(o.data, true, o.panelSide, o.splitSeed, o.renderSeed);
    int64_t count = o.limit ? std::min<size_t>(o.limit, held.size) : held.size;
    int textCorrect = 0, exact = 0, jointExact = 0;
    size_t batchCount = 0, slot = 0;
    for (int64_t i = 0; i < count; ++i) {
        if (slot == batchCount) {
            batchCount = held.batch(o.batch);
            slot = 0;
        }
        auto e = held.example(slot++);
        auto [a, b, expected] = e.equation;
        auto output = task.draw(picture(e.sample.source, g));
        auto gold = picture(e.sample.target, g);
        bool caption = output.closed && output.text == "result " + std::to_string(expected);
        bool sameImage = output.image.equal(gold);
        textCorrect += caption;
        exact += sameImage;
        jointExact += caption && sameImage;
        std::cout << "test=" << i << " a=" << a << " b=" << b << " modulus=" << Modulus
                  << " expected=" << expected << " image_exact=" << sameImage
                  << " text=" << std::quoted(output.text) << " closed=" << output.closed << " sample_seed=" << o.sampleSeed << '\n';
    }
    std::cout << "split=hsf_4 examples=" << count << " text_correct=" << textCorrect
              << " exact_images=" << exact << " joint_exact=" << jointExact << std::endl;
    return 0;
}
} // namespace
