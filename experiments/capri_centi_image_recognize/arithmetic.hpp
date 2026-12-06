// Included by the native CLI to use its checkpoint, optimizer and alphabet.
#pragma once
#include "arithmetic_data.hpp"
#include <ATen/cuda/CUDAGraph.h>
#include <atomic>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <shared_mutex>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <condition_variable>
#include <deque>
#include <iomanip>
#include <mutex>
#include <thread>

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

    // The two mean losses of every example, [b, 2], as `losses` computes them one by one.
    Tensor batch_losses(Tensor src, Tensor dst, Tensor captions, Tensor lengths) {
        return reply_losses(model.reply_logits(src, dst, captions, choices, g), dst, captions, lengths);
    }
    // The same from precomputed distinct tiles (see EditModel::reply_logits).
    Tensor batch_losses(Tensor distinct, Tensor inverse, Tensor dst, Tensor captions, Tensor lengths) {
        return reply_losses(model.reply_logits(distinct, inverse, dst, captions, choices, g), dst, captions, lengths);
    }
    Tensor reply_losses(const ReplyLogits &out, Tensor dst, Tensor captions, Tensor lengths) {
        namespace F = torch::nn::functional;
        const auto b = dst.size(0);
        auto bytes = batch_tiles(dst, g).view({b, -1});
        auto pixel = F::cross_entropy(out.pixels.view({-1, 256}), bytes.flatten(),
                                      F::CrossEntropyFuncOptions().ignore_index(Pad).reduction(torch::kNone))
                         .view({b, -1});
        auto imageLoss = pixel.sum(1) / bytes.ne(Pad).sum(1);
        // Caption characters, then the terminator, then nothing for shorter captions.
        auto t = torch::arange(captions.size(1) + 1, lengths.options()).unsqueeze(0);
        auto chars = torch::constant_pad_nd(captions - TextBase, {0, 1}, 0);
        auto ids = torch::where(t < lengths.unsqueeze(1), chars,
                                torch::where(t == lengths.unsqueeze(1), torch::full_like(chars, choices.size(0) - 1),
                                             torch::full_like(chars, -100)));
        auto text = F::cross_entropy(out.caption.reshape({-1, choices.size(0)}), ids.flatten(),
                                     F::CrossEntropyFuncOptions().reduction(torch::kNone))
                        .view({b, -1});
        return torch::stack({imageLoss, text.sum(1) / (lengths + 1)}, 1);
    }
    // Decoded captions of sampled replies: the characters before the terminator.
    std::vector<std::string> captions(const SampledReplies &r, int64_t maxText) const {
        auto picked = r.choices.cpu();
        std::vector<std::string> out(picked.size(0));
        const auto end = int64_t(alphabet.ordered.size());
        for (int64_t i = 0; i < picked.size(0); ++i)
            for (int64_t t = 0; t < maxText; ++t) {
                auto id = picked[i][t].item<int64_t>();
                if (id < 0 || id == end)
                    break;
                out[i].push_back(static_cast<char>(alphabet.ordered[id]));
            }
        return out;
    }
};

constexpr int64_t captionLimit = std::string_view("result 96").size();
// Held exclusively while a CUDA graph is captured: no other thread may allocate pinned
// host memory then.
std::shared_mutex hostAllocation;
// Held-out examples are always drawn in batches of 512, so their renders do not depend on
// the training batch.
constexpr size_t heldOutDraw = 512;
// A batch of division examples on the device.
struct DivisionBatch {
    Tensor src, dst, captions, lengths;
    std::vector<std::array<uint32_t, 3>> equations;
};
// One forward and backward call of `size` examples in pinned memory: the first `real` are
// an optimizer batch's examples with weight 1/batch, the rest repeat its first example with
// weight 0. `distinct` holds each distinct source or target tile once and `inverse` the
// distinct row of every tile, in [example, source tiles, target tiles] order.
struct HostMicro {
    Tensor dst, captions, lengths, weights, distinct, inverse;
    int64_t real = 0;
};
// A batch of division examples in pinned host memory.
struct HostDivision {
    Tensor src, dst, captions, lengths;
    std::vector<std::array<uint32_t, 3>> equations;
    std::vector<HostMicro> micros;
    int64_t size() const {
        return int64_t(equations.size());
    }
};
static HostMicro host_micro(const Tensor &src, const Tensor &dst, const Tensor &captions, const Tensor &lengths,
                            int64_t first, int64_t real, int64_t size, int64_t batch,
                            const std::vector<int64_t> &offsets, const Geometry &g) {
    auto pinned = torch::TensorOptions(torch::kLong).pinned_memory(true);
    auto pick = torch::cat({torch::arange(first, first + real), torch::full({size - real}, first, torch::kLong)});
    HostMicro out;
    out.real = real;
    out.dst = torch::empty({size, g.h, g.w, 3}, pinned.dtype(torch::kUInt8));
    torch::index_select_out(out.dst, dst, 0, pick);
    out.captions = torch::empty({size, captions.size(1)}, pinned);
    torch::index_select_out(out.captions, captions, 0, pick);
    out.lengths = torch::empty({size}, pinned);
    torch::index_select_out(out.lengths, lengths, 0, pick);
    out.weights = torch::zeros({size}, pinned.dtype(torch::kFloat32));
    out.weights.narrow(0, 0, real).fill_(1. / batch);
    const int64_t count = g.count, slots = g.slots, bytes = int64_t(g.h) * g.w * 3;
    const uint8_t *images[2] = {src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>()};
    out.inverse = torch::empty({size * 2 * count}, pinned);
    auto *inverse = out.inverse.data_ptr<int64_t>();
    std::vector<int16_t> rows;
    rows.reserve(size_t(size) * 2 * count * slots / 4);
    std::unordered_map<uint64_t, std::vector<int64_t>> seen;
    std::vector<int16_t> tile(slots);
    for (int64_t e = 0; e < size; ++e) {
        const int64_t example = e < real ? first + e : first;
        for (int64_t t = 0; t < 2 * count; ++t) {
            const uint8_t *image = images[t / count] + example * bytes;
            uint64_t hash = 1469598103934665603ULL;
            for (int64_t j = 0; j < slots; ++j) {
                const int64_t at = offsets[(t % count) * slots + j];
                tile[j] = at < 0 ? int16_t(Pad) : int16_t(image[at]);
                hash = (hash ^ uint16_t(tile[j])) * 1099511628211ULL;
            }
            auto &ids = seen[hash];
            int64_t id = -1;
            for (auto candidate : ids)
                if (std::equal(tile.begin(), tile.end(), rows.begin() + candidate * slots)) {
                    id = candidate;
                    break;
                }
            if (id < 0) {
                id = int64_t(rows.size()) / slots;
                rows.insert(rows.end(), tile.begin(), tile.end());
                ids.push_back(id);
            }
            inverse[e * 2 * count + t] = id;
        }
    }
    out.distinct = torch::empty({int64_t(rows.size()) / slots, slots}, pinned);
    std::copy(rows.begin(), rows.end(), out.distinct.data_ptr<int64_t>());
    return out;
}
static HostDivision host_gather(const DivisionCorpus &corpus, size_t first, size_t count, const Alphabet &alphabet,
                                const Geometry &g) {
    auto pinned = torch::TensorOptions(torch::kUInt8).pinned_memory(true);
    HostDivision out;
    out.src = torch::empty({int64_t(count), g.h, g.w, 3}, pinned);
    out.dst = torch::empty_like(out.src);
    out.captions = torch::full({int64_t(count), captionLimit}, EndTxt, pinned.dtype(torch::kLong));
    out.lengths = torch::empty({int64_t(count)}, pinned.dtype(torch::kLong));
    const size_t bytes = size_t(g.h) * g.w * 3;
    auto *src = out.src.data_ptr<uint8_t>(), *dst = out.dst.data_ptr<uint8_t>();
    auto *captions = out.captions.data_ptr<int64_t>(), *lengths = out.lengths.data_ptr<int64_t>();
    for (size_t i = 0; i < count; ++i) {
        auto e = corpus.example(first + i);
        require(e.sample.source.size() == bytes && e.sample.target.size() == bytes, "Division raster size");
        std::memcpy(src + i * bytes, e.sample.source.data(), bytes);
        std::memcpy(dst + i * bytes, e.sample.target.data(), bytes);
        auto text = "result " + std::to_string(e.equation[2]);
        for (size_t c = 0; c < text.size(); ++c)
            captions[i * captionLimit + c] = alphabet.ids.at(char32_t(text[c]));
        lengths[i] = int64_t(text.size());
        out.equations.push_back(e.equation);
    }
    return out;
}
static DivisionBatch upload(const HostDivision &h, int64_t first, int64_t count) {
    auto part = [&](const Tensor &t) { return t.narrow(0, first, count).to(torch::kCUDA, true); };
    return {part(h.src), part(h.dst), part(h.captions), part(h.lengths),
            {h.equations.begin() + first, h.equations.begin() + first + count}};
}
static DivisionBatch gather(const DivisionCorpus &corpus, size_t first, size_t count, const Alphabet &alphabet,
                            const Geometry &g) {
    return upload(host_gather(corpus, first, count, alphabet, g), 0, count);
}
// Training batches rendered ahead by worker threads. Worker k owns its own stream and
// renders batches k, k + T, k + 2T, ... after the `done` batches already trained, so the
// batches arrive exactly as one sequential stream would produce them.
class DivisionPrefetch {
    struct Worker {
        std::unique_ptr<DivisionCorpus> corpus;
        std::deque<HostDivision> ready;
        std::mutex mutex;
        std::condition_variable changed;
        std::exception_ptr error;
        std::thread thread;
    };
    std::vector<std::unique_ptr<Worker>> workers;
    std::atomic<bool> stopping{false};
    size_t next = 0;

    std::vector<int64_t> offsets; // every tile slot's byte offset, -1 outside the image
  public:
    DivisionPrefetch(const Options &o, int64_t done, int threads, const Alphabet &alphabet, const Geometry &g) {
        auto index = g.indices.cpu().contiguous();
        offsets.assign(index.data_ptr<int64_t>(), index.data_ptr<int64_t>() + index.numel());
        for (int k = 0; k < threads; ++k) {
            auto w = std::make_unique<Worker>();
            w->corpus = std::make_unique<DivisionCorpus>(o.data, false, o.panelSide, o.splitSeed, o.renderSeed);
            w->corpus->skip(done + k, o.batch);
            workers.push_back(std::move(w));
        }
        for (auto &w : workers)
            w->thread = std::thread([this, worker = w.get(), threads, batch = size_t(o.batch), micro = int64_t(o.micro),
                                     &alphabet, &g] {
                try {
                    while (!stopping) {
                        std::shared_lock allocating(hostAllocation);
                        const size_t n = worker->corpus->batch(batch);
                        auto host = host_gather(*worker->corpus, 0, n, alphabet, g);
                        for (int64_t start = 0; start < int64_t(n); start += micro)
                            host.micros.push_back(host_micro(host.src, host.dst, host.captions, host.lengths, start,
                                                             std::min<int64_t>(micro, n - start), micro, n, offsets, g));
                        worker->corpus->skip(threads - 1, batch);
                        allocating.unlock();
                        std::unique_lock lock(worker->mutex);
                        worker->changed.wait(lock, [&] { return stopping || worker->ready.size() < 2; });
                        worker->ready.push_back(std::move(host));
                        worker->changed.notify_all();
                    }
                } catch (...) {
                    std::lock_guard lock(worker->mutex);
                    worker->error = std::current_exception();
                    worker->changed.notify_all();
                }
            });
    }
    HostDivision pop() {
        auto &w = *workers[next++ % workers.size()];
        std::unique_lock lock(w.mutex);
        w.changed.wait(lock, [&] { return w.error || !w.ready.empty(); });
        if (w.ready.empty())
            std::rethrow_exception(w.error);
        auto host = std::move(w.ready.front());
        w.ready.pop_front();
        w.changed.notify_all();
        return host;
    }
    ~DivisionPrefetch() {
        stopping = true;
        for (auto &w : workers) {
            {
                std::lock_guard lock(w->mutex);
                w->changed.notify_all();
            }
            w->thread.join();
        }
    }
};
// Forward and backward of one micro-batch at fixed shapes: the inputs are copied into fixed
// device buffers, so the whole call can be captured once as a CUDA graph and replayed. The
// distinct-tile buffer has a fixed capacity; a micro-batch with more distinct tiles
// recaptures at a larger one. Each call adds its gradients to `gradients` and its summed
// example losses to `lossSums`.
class MicroStep {
    ArithmeticTask &task;
    const int64_t size;
    const bool useGraph;
    int64_t capacity = 0;
    Tensor dst, captions, lengths, weights, distinct, inverse, sums;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    std::vector<Tensor> written; // the gradient buffers one call writes

  public:
    std::vector<Tensor> gradients;
    Tensor lossSums;
    int captures = 0;
    MicroStep(ArithmeticTask &t, int64_t micro, bool graphs) : task(t), size(micro), useGraph(graphs) {
        for (auto &p : task.model.parameters())
            gradients.push_back(torch::zeros_like(p));
        lossSums = torch::zeros({2}, torch::TensorOptions(torch::kFloat64).device(torch::kCUDA));
    }
    void reset() {
        for (auto &g : gradients)
            g.zero_();
        lossSums.zero_();
    }
    // Point the parameters' gradients at the accumulated sums for the optimizer.
    void expose() {
        auto params = task.model.parameters();
        for (size_t i = 0; i < params.size(); ++i)
            params[i].mutable_grad() = gradients[i];
    }
    void run(const HostMicro &h) {
        require(h.dst.size(0) == size, "Micro-batch size changed");
        if (h.distinct.size(0) > capacity)
            prepare(h);
        load(h);
        if (useGraph) {
            graph->replay();
        } else {
            clear();
            call();
            written.clear();
            for (auto &p : task.model.parameters())
                written.push_back(p.grad());
        }
        for (size_t i = 0; i < gradients.size(); ++i)
            gradients[i].add_(written[i]);
        lossSums.add_(sums);
    }

  private:
    void clear() {
        for (auto &p : task.model.parameters())
            p.mutable_grad() = Tensor();
    }
    void call() {
        auto losses = task.batch_losses(distinct, inverse, dst, captions, lengths);
        sums.copy_((losses.detach() * weights.gt(0).unsqueeze(1)).sum(0));
        (losses.sum(1) * weights).sum().backward();
    }
    void load(const HostMicro &h) {
        dst.copy_(h.dst, true);
        captions.copy_(h.captions, true);
        lengths.copy_(h.lengths, true);
        weights.copy_(h.weights, true);
        inverse.copy_(h.inverse, true);
        distinct.narrow(0, 0, h.distinct.size(0)).copy_(h.distinct, true);
    }
    void prepare(const HostMicro &h) {
        graph.reset();
        written.clear();
        clear();
        capacity = (h.distinct.size(0) * 5 / 4 + 511) / 512 * 512;
        auto dev = torch::TensorOptions().device(torch::kCUDA);
        dst = torch::empty(h.dst.sizes(), dev.dtype(torch::kUInt8));
        captions = torch::empty(h.captions.sizes(), dev.dtype(torch::kLong));
        lengths = torch::empty(h.lengths.sizes(), dev.dtype(torch::kLong));
        weights = torch::empty(h.weights.sizes(), dev.dtype(torch::kFloat32));
        inverse = torch::empty(h.inverse.sizes(), dev.dtype(torch::kLong));
        distinct = torch::zeros({capacity, h.distinct.size(1)}, dev.dtype(torch::kLong));
        sums = torch::zeros({2}, dev.dtype(torch::kFloat64));
        load(h);
        if (!useGraph)
            return;
        // Warm up on this stream (cuBLAS handles, kernel attributes, allocator), then capture.
        std::unique_lock exclusive(hostAllocation);
        for (int i = 0; i < 2; ++i) {
            call();
            clear();
        }
        torch::cuda::synchronize();
        graph = std::make_unique<at::cuda::CUDAGraph>();
        graph->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
        call();
        graph->capture_end();
        c10::cuda::CUDACachingAllocator::emptyCache(); // the warm-up blocks
        for (auto &p : task.model.parameters())
            written.push_back(p.grad());
        clear();
        ++captures;
    }
};
// The first `count` held-out examples, drawn in batches of `batch` from a fresh stream
// (the renders depend on where batches are cut) and regrouped in groups of `group`.
static std::vector<DivisionBatch> held_out(const Options &o, size_t count, size_t batch, size_t group,
                                           const Alphabet &alphabet, const Geometry &g) {
    DivisionCorpus held(o.data, true, o.panelSide, o.splitSeed, o.renderSeed);
    count = std::min(count, held.size);
    std::vector<DivisionBatch> parts;
    for (size_t done = 0; done < count;) {
        const size_t n = std::min(held.batch(batch), count - done);
        parts.push_back(gather(held, 0, n, alphabet, g));
        done += n;
    }
    auto all = [&](auto field) {
        std::vector<Tensor> v;
        for (auto &p : parts)
            v.push_back(p.*field);
        return torch::cat(v);
    };
    DivisionBatch joined{all(&DivisionBatch::src), all(&DivisionBatch::dst), all(&DivisionBatch::captions),
                         all(&DivisionBatch::lengths), {}};
    for (auto &p : parts)
        joined.equations.insert(joined.equations.end(), p.equations.begin(), p.equations.end());
    std::vector<DivisionBatch> out;
    for (size_t start = 0; start < count; start += group) {
        const int64_t n = std::min(group, count - start);
        out.push_back({joined.src.narrow(0, start, n), joined.dst.narrow(0, start, n),
                       joined.captions.narrow(0, start, n), joined.lengths.narrow(0, start, n),
                       {joined.equations.begin() + start, joined.equations.begin() + start + n}});
    }
    return out;
}
struct HeldOutScore {
    int64_t examples = 0, text = 0, exact = 0, joint = 0;
    double imageLoss = 0, textLoss = 0;
};
// Teacher-forced losses and sampled replies on held-out batches. `log` receives one line
// per example.
static HeldOutScore score_held_out(ArithmeticTask &task, const std::vector<DivisionBatch> &batches,
                                   int64_t sampleSeed, int64_t rowsPerCall, std::ostream *log) {
    torch::NoGradGuard guard;
    HeldOutScore s;
    torch::manual_seed(sampleSeed);
    for (const auto &r : batches) {
        auto losses = task.batch_losses(r.src, r.dst, r.captions, r.lengths).sum(0).cpu();
        s.imageLoss += losses[0].item<double>();
        s.textLoss += losses[1].item<double>();
        auto out = task.model.sample_replies(r.src, task.choices, captionLimit, task.g, sample_token, rowsPerCall);
        auto text = task.captions(out, captionLimit);
        auto closed = out.closed.cpu();
        auto same = out.images.eq(r.dst).flatten(1).all(1).cpu();
        for (size_t i = 0; i < r.equations.size(); ++i) {
            auto [a, b, expected] = r.equations[i];
            const bool caption = closed[i].item<bool>() && text[i] == "result " + std::to_string(expected);
            const bool image = same[i].item<bool>();
            s.text += caption;
            s.exact += image;
            s.joint += caption && image;
            if (log)
                *log << "test=" << s.examples << " a=" << a << " b=" << b << " modulus=" << Modulus
                     << " expected=" << expected << " image_exact=" << image << " text=" << std::quoted(text[i])
                     << " closed=" << closed[i].item<bool>() << " sample_seed=" << sampleSeed << '\n';
            ++s.examples;
        }
    }
    s.imageLoss /= s.examples;
    s.textLoss /= s.examples;
    return s;
}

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

// The batched reply (one causal sequence per example with NEXT branches) against the
// per-example functions: logits, every parameter gradient and greedy generation.
static void check_arithmetic_batch() {
    Config cfg;
    cfg.d = 16;
    cfg.heads = 2;
    cfg.depth = 4;
    cfg.inner = 32;
    cfg.passes = 2;
    cfg.tile = 3;
    cfg.precision = Precision::Fp32;
    Geometry g(7, 4, cfg.tile, torch::kCUDA); // six tiles, two of them padded
    Alphabet alphabet(arithmeticAlphabet);
    torch::manual_seed(5);
    EditModel model(cfg, alphabet.ordered.size());
    ArithmeticTask task(model, g, alphabet);
    const std::vector<int> answers{5, 52, 96};
    const int64_t b = answers.size();
    auto bytes = g.indices.options().dtype(torch::kUInt8);
    // Bilevel images repeat tiles, so the distinct-tile path is exercised.
    auto src = torch::randint(2, {b, g.h, g.w, 3}, bytes) * 255, dst = torch::randint(2, {b, g.h, g.w, 3}, bytes) * 255;
    src[1].fill_(255);
    auto captions = torch::full({b, captionLimit}, EndTxt, g.indices.options());
    auto lengths = torch::empty({b}, g.indices.options());
    for (int64_t i = 0; i < b; ++i) {
        auto ids = alphabet.encode("result " + std::to_string(answers[i])).value();
        captions[i].narrow(0, 0, ids.size(0)).copy_(ids);
        lengths[i] = ids.size(0);
    }
    auto params = model.parameters();
    model.cfg.fused = false;
    model.cfg.recompute = false;
    std::vector<Tensor> refLosses, refPixels, refCaption;
    for (int64_t i = 0; i < b; ++i) {
        RegionContext after;
        auto pixels = model.pixel_logits(src[i], dst[i], {}, g, &after);
        auto gold = alphabet.encode("result " + std::to_string(answers[i])).value();
        refPixels.push_back(pixels);
        refCaption.push_back(model.caption_logits(after, gold, task.choices));
    }
    for (int64_t i = 0; i < b; ++i) {
        auto toVec = [](Tensor t) {
            t = t.cpu().contiguous();
            return std::vector<uint8_t>(t.data_ptr<uint8_t>(), t.data_ptr<uint8_t>() + t.numel());
        };
        refLosses.push_back(task.losses({"", toVec(src[i]), toVec(dst[i])}, answers[i]));
    }
    auto reference = torch::stack(refLosses);
    auto weights = torch::rand({b, 2}, reference.options());
    auto direct = torch::autograd::grad({(reference * weights).sum()}, params);
    for (bool fused : {false, true})
        for (bool recompute : {false, true})
            for (bool distinct : {false, true}) {
                model.cfg.fused = fused;
                model.cfg.recompute = recompute;
                model.cfg.distinct = distinct;
                model.cfg.chunk = distinct ? 5 : int64_t(1) << 40;
                auto out = model.reply_logits(src, dst, captions, task.choices, g);
                // Summation order differs (chunked encoders, fused kernels): compare norms.
                auto close = [](Tensor a, Tensor b, double tolerance) {
                    return (a - b).norm().item<double>() <= tolerance * b.norm().item<double>() + 1e-7;
                };
                for (int64_t i = 0; i < b; ++i) {
                    require(close(out.pixels[i], refPixels[i], 1e-5),
                            "Batched RGB logits differ from the per-example reply");
                    auto n = refCaption[i].size(0);
                    require(close(out.caption[i].narrow(0, 0, n), refCaption[i], 1e-5),
                            "Batched caption logits differ from the per-example reply");
                }
                auto losses = task.batch_losses(src, dst, captions, lengths);
                require(close(losses, reference, 1e-5), "Batched losses differ");
                auto grads = torch::autograd::grad({(losses * weights).sum()}, params);
                for (size_t i = 0; i < params.size(); ++i)
                    require(close(grads[i], direct[i], 1e-4),
                            "Batched gradient differs in parameter " + std::to_string(i));
            }
    // Greedy generation of all examples at once against one at a time.
    torch::NoGradGuard guard;
    model.cfg.fused = true;
    model.cfg.recompute = true;
    model.cfg.distinct = true;
    model.cfg.chunk = int64_t(1) << 40;
    // Larger logits make greedy choices robust to summation order.
    model.table.mul_(3);
    auto batch = model.sample_replies(src, task.choices, captionLimit, g, most_likely_token, 64);
    auto text = task.captions(batch, captionLimit);
    for (int64_t i = 0; i < b; ++i) {
        RegionContext after;
        auto image = model.generate(src[i], {}, g, &after, most_likely_token);
        require(batch.images[i].equal(image), "Batched greedy image differs");
        auto prefix = torch::empty({0}, task.choices.options());
        std::string expected;
        bool closed = false;
        for (int64_t t = 0; t <= captionLimit && !closed; ++t) {
            auto id = model.caption_logits(after, prefix, task.choices)[-1].argmax().item<int64_t>();
            closed = id == int64_t(alphabet.ordered.size());
            if (!closed && t < captionLimit) {
                expected.push_back(static_cast<char>(alphabet.ordered[id]));
                prefix = torch::cat({prefix, task.choices.narrow(0, id, 1)});
            }
        }
        require(text[i] == expected && batch.closed[i].item<bool>() == closed, "Batched greedy caption differs");
    }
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

// Milliseconds of forward and backward per phase on one real batch of `micro` examples.
static void bench_arithmetic(const Options &o, ArithmeticTask &task, const Alphabet &alphabet, int repeat) {
    auto &model = task.model;
    const auto &g = task.g;
    DivisionCorpus corpus(o.data, false, o.panelSide, o.splitSeed, o.renderSeed);
    const int64_t m = corpus.batch(o.micro), d = o.cfg.d, n = g.count;
    auto r = gather(corpus, 0, m, alphabet, g);
    auto time = [&](const char *name, auto call) {
        call();
        torch::cuda::synchronize();
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        auto wall = std::chrono::steady_clock::now();
        cudaEventRecord(start, c10::cuda::getCurrentCUDAStream().stream());
        for (int i = 0; i < repeat; ++i)
            call();
        cudaEventRecord(stop, c10::cuda::getCurrentCUDAStream().stream());
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        const double host = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall).count();
        std::cout << name << " ms=" << ms / repeat << " host_ms=" << host / repeat
                  << " examples_per_s=" << 1000. * m * repeat / ms << std::endl;
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    };
    auto tiles = torch::cat({batch_tiles(r.src, g), batch_tiles(r.dst, g)}, 1).view({-1, g.slots});
    time("encoders", [&] {
        model.zero_grad();
        auto out = model.encode_tiles(tiles, g);
        out.backward(torch::ones_like(out));
    });
    std::cout << "distinct_tiles=" << model.lastDistinct << " of " << tiles.size(0) << std::endl;
    auto opt = model.table.options();
    const int64_t base = n + 3, rows = base + n + 2 + captionLimit;
    auto x = torch::randn({m, rows, d}, opt).requires_grad_(true);
    auto pos = torch::randint(0, 8, {1, rows, 4}, g.indices.options());
    auto y = torch::randn({m, n, d}, opt).requires_grad_(true);
    auto ypos = g.target_points.unsqueeze(0);
    time("regional", [&] {
        model.zero_grad();
        auto [h, l] = model.run_branched(x, pos, y, ypos, base);
        (h.sum() + l.sum()).backward();
    });
    auto latent = torch::randn({m * n, d}, opt).requires_grad_(true);
    auto target = batch_tiles(r.dst, g).view({m * n, g.slots});
    time("decoder", [&] {
        model.zero_grad();
        auto cells = model.cell_rows(latent, target.narrow(1, 0, g.slots - 1), g);
        auto logits = linear(cells, model.embedding(torch::arange(256, g.indices.options())).t(), model.cfg.precision);
        torch::nn::functional::cross_entropy(logits.view({-1, 256}), target.flatten()).backward();
    });
    time("full", [&] {
        model.zero_grad();
        task.batch_losses(r.src, r.dst, r.captions, r.lengths).sum().backward();
    });
}

static int run_arithmetic(const std::string &mode, const Options &o) {
    const bool plan = mode == "arithmetic-plan", train = mode == "arithmetic-train",
               eval = mode == "arithmetic-eval", predict = mode == "arithmetic-predict",
               bench = mode == "arithmetic-bench";
    require(plan || train || eval || predict || bench, "Unknown arithmetic operation");
    require(predict || !o.data.empty(), "Supply --data with the extracted SD19 root");
    require(!o.instruction && predict == !o.source.empty() && predict == !o.output.empty(),
            "arithmetic-predict takes --source and a new --output PNG for division modulo 97");
    require(!predict || !fs::exists(o.output), "Output PNG already exists");
    require(train || (!o.resume && !o.explicitSteps), "--resume and --steps apply to arithmetic-train");
    require(!o.limit || eval || train, "--limit applies to arithmetic-eval and arithmetic-train");
    require(plan || bench || !o.checkpoint.empty(), "Supply --checkpoint");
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
    if (!bench)
        prepare_checkpoint(o, train, model, adam, config, alphabet);
    adam.profile.warmupCap = 1000;
    ArithmeticTask task(model, g, alphabet);
    if (bench) {
        bench_arithmetic(o, task, alphabet, 5);
        return 0;
    }

    if (train) {
        auto count = o.explicitSteps ? int64_t(o.steps) : updates - adam.k;
        require(count >= 0 && count <= updates - adam.k,
                "Requested updates exceed remaining arithmetic examples");
        std::cout << "AdamW peak_lr=" << adam.profile.peak << " wd=" << adam.profile.weightDecay
                  << " beta2=" << adam.profile.beta2 << " warmup=" << adam.profile.warmupPercent
                  << "% (at most " << adam.profile.warmupCap << ") cooldown=" << adam.profile.cooldownPercent
                  << "% micro=" << o.micro << std::endl;
        std::vector<DivisionBatch> monitor;
        if (o.limit)
            monitor = held_out(o, o.limit, heldOutDraw, o.evalBatch, alphabet, g);
        // Every training kernel runs on one side stream, which CUDA graphs require.
        c10::cuda::CUDAStreamGuard onStream(at::cuda::getStreamFromPool());
        MicroStep micro(task, std::min(o.micro, o.batch), o.graphs);
        DivisionPrefetch batches(o, adam.k, o.loaders, alphabet, g);
        auto started = std::chrono::steady_clock::now();
        int64_t done = 0;
        for (int64_t step = 0; step < count; ++step) {
            int64_t first = (adam.k / perEpoch) * int64_t(corpus.size) + (adam.k % perEpoch) * o.batch;
            auto host = batches.pop();
            const int n = host.size();
            micro.reset();
            for (const auto &h : host.micros)
                micro.run(h);
            micro.expose();
            adam.step(model, updates);
            done += n;
            const bool epochEnd = adam.k % perEpoch == 0;
            const bool evaluate = !monitor.empty() && epochEnd && ((adam.k / perEpoch) % o.evalEvery == 0 || adam.k == updates);
            if (adam.k == 1 || adam.k % o.logEvery == 0 || step + 1 == count || evaluate) {
                adam.verify();
                save(o.checkpoint, model, adam, config, alphabet);
                auto means = (micro.lossSums / n).cpu();
                const double image = means[0].item<double>(), text = means[1].item<double>();
                require(std::isfinite(image) && std::isfinite(text), "Nonfinite arithmetic loss");
                const double seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                std::cout << "step=" << adam.k << " epoch=" << double(adam.k) / perEpoch << " seen=" << first + n
                          << " lr=" << adam.profile.rate(updates, adam.k) << " image_loss=" << image
                          << " text_loss=" << text << " joint_loss=" << image + text
                          << " examples_per_s=" << done / seconds << " distinct_capacity_captures=" << micro.captures << std::endl;
            }
            if (evaluate) {
                auto s = score_held_out(task, monitor, o.sampleSeed, o.rowsPerCall, nullptr);
                c10::cuda::CUDACachingAllocator::emptyCache(); // leave the memory to other runs
                std::cout << "heldout step=" << adam.k << " epoch=" << adam.k / perEpoch << " examples=" << s.examples
                          << " image_loss=" << s.imageLoss << " text_loss=" << s.textLoss
                          << " text_correct=" << s.text << " accuracy=" << double(s.text) / s.examples
                          << " exact_images=" << s.exact << std::endl;
            }
        }
        return 0;
    }
    const int64_t count = o.limit ? std::min<size_t>(o.limit, corpus.size) : corpus.size;
    auto batches = held_out(o, count, heldOutDraw, o.evalBatch, alphabet, g);
    auto s = score_held_out(task, batches, o.sampleSeed, o.rowsPerCall, &std::cout);
    std::cout << "split=hsf_4 examples=" << s.examples << " text_correct=" << s.text << " exact_images=" << s.exact
              << " joint_exact=" << s.joint << " image_loss=" << s.imageLoss << " text_loss=" << s.textLoss
              << std::endl;
    return 0;
}
} // namespace
