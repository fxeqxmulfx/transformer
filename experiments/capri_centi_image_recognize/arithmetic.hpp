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
#include <numeric>
#include <thread>

namespace {
static_assert(Modulus == Quotients);
static std::vector<int64_t> quotient_vocabulary() {
    std::vector<int64_t> ids(Quotients);
    std::iota(ids.begin(), ids.end(), 0);
    return ids;
}

struct ArithmeticTask {
    EditModel &model;
    const Geometry &g;
    const ReplyOrder order{model.cfg.textFirst, model.cfg.operands};
    // Allocate fixed device targets before the training step is captured as a CUDA graph.
    Tensor headControls = controls(order.head), tailControls = controls(order.tail);
    Tensor controls(const std::vector<ReplyType> &kinds) const {
        std::vector<int64_t> ids;
        for (auto k : kinds)
            ids.push_back(int64_t(k));
        return torch::tensor(ids, g.indices.options());
    }
    Tensor batch_losses(Tensor src, Tensor dst, Tensor answers) {
        return reply_losses(model.reply_logits(src, dst, answers, g, false), dst, answers);
    }
    Tensor batch_losses(Tensor distinct, Tensor inverse, Tensor dst, Tensor answers) {
        return reply_losses(model.reply_logits(distinct, inverse, dst, answers, g, false), dst, answers);
    }
    // Per-example components [b, 5]: controls, RGB bytes, the quotient and the
    // operands (0 without them), and the supervised source (0 for legacy runs). answers [b, 3] holds a, b and q.
    // Each CE takes logits before softmax. At image weight 0 the drawing (RGB bytes and raster controls) is not
    // computed and counts 0.
    Tensor reply_losses(const ReplyLogits &out, Tensor dst, Tensor answers) {
        namespace F = torch::nn::functional;
        const int64_t b = dst.size(0);
        auto bytes = batch_tiles(dst, g).masked_fill(~g.targets, Pad).view({b, -1});
        auto opts = F::CrossEntropyFuncOptions().ignore_index(Pad).reduction(torch::kNone);
        const int64_t numbers = out.numbers.size(1);
        auto text = F::cross_entropy(out.numbers.select(1, numbers - 1), answers.select(1, 2), opts);
        auto operands =
            numbers == 1 ? torch::zeros_like(text)
                         : F::cross_entropy(out.numbers.narrow(1, 0, numbers - 1).reshape({-1, Quotients}),
                                            answers.narrow(1, 3 - numbers, numbers - 1).reshape({-1}), opts)
                               .view({b, numbers - 1})
                               .sum(1);
        Tensor image, cells;
        if (out.pixels.defined()) {
            image = model.byte_losses(out.pixels, bytes).sum(1);
            auto cellKinds = torch::full_like(bytes, int64_t(ReplyType::Content)).masked_fill(bytes.eq(Pad), Pad);
            cells = !out.cellTypes.defined()
                        ? torch::zeros_like(text)
                        : F::cross_entropy(out.cellTypes.reshape({-1, 5}), cellKinds.flatten(), opts)
                              .view({b, -1})
                              .sum(1);
        } else if (out.cells.defined()) {
            // Both cell cross-entropies of every decoder row, without materializing the logits.
            auto both = cell_losses(out.cells, model.image_rows(), model.type_rows(), bytes.flatten(),
                                    int64_t(ReplyType::Content), model.cfg.precision)
                            .view({b, -1, 2})
                            .sum(1);
            image = both.select(1, 0);
            cells = both.select(1, 1);
        } else { // image weight 0: no decoder rows
            image = torch::zeros_like(text);
            cells = torch::zeros_like(text);
        }
        // The drawing's gradient is scaled by the image weight; its value, which the logs report,
        // is not.
        const double w = model.cfg.imageWeight;
        if (w != 1 && w != 0) {
            image = image * w + image.detach() * (1 - w);
            cells = cells * w + cells.detach() * (1 - w);
        }
        auto regional = [&](const Tensor &scores, const Tensor &kinds) {
            const int64_t k = kinds.size(0);
            return F::cross_entropy(scores.reshape({-1, 5}), kinds.expand({b, k}).reshape({-1}), opts)
                .view({b, k})
                .sum(1);
        };
        auto types = regional(out.headTypes, headControls) + cells;
        if (out.tailTypes.size(1))
            types = types + regional(out.tailTypes, tailControls);
        auto source = out.sourceLoss.defined() ? out.sourceLoss : torch::zeros_like(text);
        return torch::stack({types, image, text, operands, source}, 1);
    }
};
// Held exclusively while a CUDA graph is captured: no other thread may allocate pinned
// host memory then.
std::shared_mutex hostAllocation;
// Held-out examples are always drawn in batches of 512, so their renders do not depend on
// the training batch.
constexpr size_t heldOutDraw = 512;
// A batch of division examples on the device.
struct DivisionBatch {
    Tensor src, dst, answers;
    std::vector<std::array<uint32_t, 3>> equations;
};
// One forward and backward call of `size` examples in pinned memory: the first `real` are
// weighted by the reciprocal of the actual optimizer batch size. The rest repeat its first example with
// weight 0. `distinct` holds each distinct source or target tile once and `inverse` the
// distinct row of every tile, in [example, source tiles, target tiles] order.
struct HostMicro {
    Tensor dst, answers, weights, distinct, inverse;
    int64_t real = 0;
};
// A batch of division examples in pinned host memory.
struct HostDivision {
    Tensor src, dst, answers;
    std::vector<std::array<uint32_t, 3>> equations;
    std::vector<HostMicro> micros;
    int64_t size() const {
        return int64_t(equations.size());
    }
};
static HostMicro host_micro(const Tensor &src, const Tensor &dst, const Tensor &answers, int64_t first,
                            int64_t real, int64_t size, const std::vector<int64_t> &offsets, const Geometry &g) {
    auto pinned = torch::TensorOptions(torch::kLong).pinned_memory(true);
    auto pick = torch::cat({torch::arange(first, first + real), torch::full({size - real}, first, torch::kLong)});
    HostMicro out;
    out.real = real;
    out.dst = torch::empty({size, g.h, g.w, 3}, pinned.dtype(torch::kUInt8));
    torch::index_select_out(out.dst, dst, 0, pick);
    out.answers = torch::empty({size, answers.size(1)}, pinned);
    torch::index_select_out(out.answers, answers, 0, pick);

    out.weights = torch::zeros({size}, pinned.dtype(torch::kFloat32));
    out.weights.narrow(0, 0, real).fill_(1.0 / src.size(0));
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
static HostDivision host_gather(const DivisionCorpus &corpus, size_t first, size_t count, const Geometry &g) {
    auto pinned = torch::TensorOptions(torch::kUInt8).pinned_memory(true);
    HostDivision out;
    out.src = torch::empty({int64_t(count), g.h, g.w, 3}, pinned);
    out.dst = torch::empty_like(out.src);
    out.answers = torch::empty({int64_t(count), 3}, pinned.dtype(torch::kLong));

    const size_t bytes = size_t(g.h) * g.w * 3;
    auto *src = out.src.data_ptr<uint8_t>(), *dst = out.dst.data_ptr<uint8_t>();
    auto *answers = out.answers.data_ptr<int64_t>();
    for (size_t i = 0; i < count; ++i) {
        auto e = corpus.example(first + i);
        require(e.sample.source.size() == bytes && e.sample.target.size() == bytes, "Division raster size");
        std::memcpy(src + i * bytes, e.sample.source.data(), bytes);
        std::memcpy(dst + i * bytes, e.sample.target.data(), bytes);
        for (int j = 0; j < 3; ++j)
            answers[3 * i + j] = e.equation[j];
        out.equations.push_back(e.equation);
    }
    return out;
}
static DivisionBatch upload(const HostDivision &h, int64_t first, int64_t count) {
    auto part = [&](const Tensor &t) { return t.narrow(0, first, count).to(torch::kCUDA, true); };
    return {part(h.src),
            part(h.dst),
            part(h.answers),
            {h.equations.begin() + first, h.equations.begin() + first + count}};
}
static DivisionBatch gather(const DivisionCorpus &corpus, size_t first, size_t count, const Geometry &g) {
    return upload(host_gather(corpus, first, count, g), 0, count);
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
    DivisionPrefetch(const Options &o, int64_t done, int threads, int64_t micro, const Geometry &g) {
        auto index = g.indices.cpu().contiguous();
        offsets.assign(index.data_ptr<int64_t>(), index.data_ptr<int64_t>() + index.numel());
        for (int k = 0; k < threads; ++k) {
            auto w = std::make_unique<Worker>();
            w->corpus = std::make_unique<DivisionCorpus>(o.data, false, o.panelSide, o.splitSeed, o.renderSeed);
            w->corpus->skip(done + k, o.batch);
            workers.push_back(std::move(w));
        }
        for (auto &w : workers)
            w->thread = std::thread([this, worker = w.get(), threads, batch = size_t(o.batch), micro, &g] {
                try {
                    while (!stopping) {
                        std::shared_lock allocating(hostAllocation);
                        const size_t n = worker->corpus->batch(batch);
                        auto host = host_gather(*worker->corpus, 0, n, g);
                        for (int64_t start = 0; start < int64_t(n); start += micro)
                            host.micros.push_back(host_micro(host.src, host.dst, host.answers, start,
                                                             std::min<int64_t>(micro, n - start), micro, offsets,
                                                             g));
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
// recaptures at a larger one. Each call adds its share of the batch-mean gradient and loss.
class MicroStep {
    ArithmeticTask &task;
    const int64_t size;
    const bool useGraph;
    int64_t capacity = 0;
    Tensor dst, answers, weights, distinct, inverse, sums;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    std::vector<Tensor> written; // the gradient buffers one call writes

  public:
    std::vector<Tensor> gradients;
    Tensor lossSums;
    int captures = 0;
    MicroStep(ArithmeticTask &t, int64_t micro, bool graphs) : task(t), size(micro), useGraph(graphs) {
        for (auto &p : task.model.parameters())
            gradients.push_back(torch::zeros_like(p));
        lossSums = torch::zeros({5}, torch::TensorOptions(torch::kFloat64).device(torch::kCUDA));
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
        auto losses = task.batch_losses(distinct, inverse, dst, answers);
        sums.copy_((losses.detach() * weights.unsqueeze(1)).sum(0));
        (losses.sum(1) * weights).sum().backward();
    }
    void load(const HostMicro &h) {
        dst.copy_(h.dst, true);
        answers.copy_(h.answers, true);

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
        answers = torch::empty(h.answers.sizes(), dev.dtype(torch::kLong));

        weights = torch::empty(h.weights.sizes(), dev.dtype(torch::kFloat32));
        inverse = torch::empty(h.inverse.sizes(), dev.dtype(torch::kLong));
        distinct = torch::zeros({capacity, h.distinct.size(1)}, dev.dtype(torch::kLong));
        sums = torch::zeros({5}, dev.dtype(torch::kFloat64));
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
// The first count equations of the held-out split, or of the training split if !heldout, in
// batches of group.
static std::vector<DivisionBatch> held_out(const Options &o, size_t count, size_t batch, size_t group,
                                           const Geometry &g, bool heldout = true) {
    DivisionCorpus held(o.data, heldout, o.panelSide, o.splitSeed, o.renderSeed);
    count = std::min(count, held.size);
    std::vector<DivisionBatch> parts;
    for (size_t done = 0; done < count;) {
        const size_t n = std::min(held.batch(batch), count - done);
        parts.push_back(gather(held, 0, n, g));
        done += n;
    }
    auto all = [&](auto field) {
        std::vector<Tensor> v;
        for (auto &p : parts)
            v.push_back(p.*field);
        return torch::cat(v);
    };
    DivisionBatch joined{all(&DivisionBatch::src), all(&DivisionBatch::dst), all(&DivisionBatch::answers), {}};
    for (auto &p : parts)
        joined.equations.insert(joined.equations.end(), p.equations.begin(), p.equations.end());
    std::vector<DivisionBatch> out;
    for (size_t start = 0; start < count; start += group) {
        const int64_t n = std::min(group, count - start);
        out.push_back({joined.src.narrow(0, start, n),
                       joined.dst.narrow(0, start, n),
                       joined.answers.narrow(0, start, n),
                       {joined.equations.begin() + start, joined.equations.begin() + start + n}});
    }
    return out;
}
struct DecodedReply {
    std::vector<int64_t> bytes, numbers;
    bool imageOpened = false, imageClosed = false, textOpened = false, textClosed = false, closed = false,
         ordered = true;
};
// A reply stream in the ReplyOrder of textFirst: two segments in a fixed order, the second's
// closing delimiter ending the reply. `ordered` holds when every delimiter and payload falls
// where that order puts it.
static DecodedReply decode_reply(const Tensor &cpuStream, bool textFirst) {
    DecodedReply r;
    struct Segment {
        bool *opened, *closed;
    };
    const Segment image{&r.imageOpened, &r.imageClosed}, text{&r.textOpened, &r.textClosed};
    const Segment &first = textFirst ? text : image, &second = textFirst ? image : text;
    auto isFirst = [&](const Segment &s) { return s.opened == first.opened; };
    auto inside = [](const Segment &s) { return *s.opened && !*s.closed; };
    // A delimiter or payload of segment s is in place inside s, before the second segment opens
    // if s is the first.
    auto placed = [&](const Segment &s) { return inside(s) && (!isFirst(s) || !*second.opened); };
    auto open = [&](const Segment &s) {
        r.ordered &= !*s.opened && !*s.closed && (isFirst(s) ? !*second.opened : *first.closed);
        *s.opened = true;
    };
    const auto *ids = cpuStream.data_ptr<int64_t>();
    for (int64_t j = 0; j < cpuStream.numel(); ++j) {
        const auto id = ids[j];
        if (id == Pad) // the sampler stopped: a reply cut short, or one sampled only to its text
            break;
        if (id == BareContent) {
            r.ordered = false; // CONTENT outside a segment has no payload.
        } else if (id == Image) {
            open(image);
        } else if (id == Text) {
            open(text);
        } else if (id == EndImage || id == EndText) {
            const Segment &s = id == EndImage ? image : text;
            r.ordered &= placed(s);
            *s.closed = true;
            if (!isFirst(s)) {
                r.closed = true;
                break;
            }
        } else if (id < 256) {
            r.ordered &= placed(image);
            if (inside(image))
                r.bytes.push_back(id);
        } else {
            require(id >= TextBase && id < TextBase + Modulus, "Invalid typed payload");
            r.ordered &= placed(text);
            r.numbers.push_back(id - TextBase);
        }
    }
    return r;
}
static std::string text_tokens(const DecodedReply &r) {
    std::ostringstream out;
    for (size_t i = 0; i < r.numbers.size(); ++i) {
        if (i)
            out << ' ';
        out << r.numbers[i];
    }
    return out.str();
}
static Tensor reply_image(const DecodedReply &r, const Geometry &g) {
    if (!r.imageClosed || int64_t(r.bytes.size()) != g.w * g.h * 3)
        return {};
    auto tiles = torch::full_like(g.indices, Pad);
    tiles.masked_scatter_(g.targets, torch::tensor(r.bytes, g.indices.options()));
    return g.join(tiles);
}
struct HeldOutScore {
    // read: replies that named both operands right (with --operands).
    int64_t examples = 0, text = 0, exact = 0, joint = 0, read = 0;
    double imageLoss = 0, textLoss = 0, typeLoss = 0, operandLoss = 0, sourceLoss = 0;
};
// The operand loss and the replies that read both operands, logged only with --operands.
static std::string operand_field(const Options &o, double loss) {
    return o.cfg.operands ? " operand_loss=" + std::to_string(loss) : std::string();
}
static std::string operand_fields(const Options &o, const HeldOutScore &s) {
    return o.cfg.operands ? operand_field(o, s.operandLoss) + " operands_read=" + std::to_string(s.read) : std::string();
}
static HeldOutScore score_held_out(ArithmeticTask &task, const std::vector<DivisionBatch> &batches,
                                   int64_t sampleSeed, int64_t rowsPerCall, std::ostream *log) {
    torch::NoGradGuard guard;
    HeldOutScore s;
    torch::manual_seed(sampleSeed);
    for (const auto &r : batches) {
        auto losses = task.batch_losses(r.src, r.dst, r.answers).sum(0).cpu();
        s.typeLoss += losses[0].item<double>();
        s.imageLoss += losses[1].item<double>();
        s.textLoss += losses[2].item<double>();
        s.operandLoss += losses[3].item<double>();
        s.sourceLoss += losses[4].item<double>();
        auto stream = task.model.sample_replies(r.src, task.g, sample_token, rowsPerCall).cpu();
        for (size_t i = 0; i < r.equations.size(); ++i) {
            auto [a, b, expected] = r.equations[i];
            auto reply = decode_reply(stream[i], task.model.cfg.textFirst);
            auto pixels = reply_image(reply, task.g);
            bool image = pixels.defined() && pixels.equal(r.dst[i]);
            // The quotient is the text's last number; with operands, the first two must be a and b.
            const auto &v = reply.numbers;
            const bool shaped = int64_t(v.size()) == reply_numbers(task.model.cfg.operands);
            bool text = shaped && v.back() == expected;
            s.read += task.model.cfg.operands && shaped && v[0] == a && v[1] == b;
            s.text += text;
            s.exact += image;
            s.joint += image && text && reply.ordered && reply.closed;
            if (log)
                *log << "test=" << s.examples << " a=" << a << " b=" << b << " expected=" << expected
                     << " image_closed=" << reply.imageClosed << " rgb_bytes=" << reply.bytes.size()
                     << " image_exact=" << image << " text=" << std::quoted(text_tokens(reply))
                     << " ordered=" << reply.ordered << " closed=" << reply.closed << '\n';
            ++s.examples;
        }
    }
    s.typeLoss /= s.examples;
    s.imageLoss /= s.examples;
    s.textLoss /= s.examples;
    s.operandLoss /= s.examples;
    s.sourceLoss /= s.examples;
    return s;
}

// Exercise padding, single-token numbers, type routing and causal teacher forcing.
static void check_arithmetic_learning(bool textFirst, bool operands) {
    Config cfg;
    cfg.prefixTiles = false;
    cfg.d = 16;
    cfg.heads = 2;
    cfg.depth = 3;
    cfg.inner = 32;
    cfg.tile = 2;
    cfg.precision = Precision::Fp32;
    cfg.textFirst = textFirst;
    cfg.operands = operands;
    Geometry g(3, 1, cfg.tile, torch::kCUDA);
    EditModel model(cfg, 0, Vocabulary::TypedDivision);
    ArithmeticTask task{model, g};
    const ReplyOrder &order = task.order;
    const int64_t H = order.head.size(), T = order.tail.size();
    auto opt = g.indices.options();
    auto src = torch::randint(256, {1, g.h, g.w, 3}, opt.dtype(torch::kUInt8));
    auto dst = torch::randint_like(src, 256);
    // a, b and q of one example; the reply names the last k of them.
    const std::vector<int64_t> values{11, 23, 50};
    const auto at = order.numbers();
    const int64_t k = at.size();
    const std::vector<int64_t> named(values.end() - k, values.end());
    auto answer = torch::tensor(values, opt).view({1, 3});
    {
        torch::NoGradGuard guard;
        auto content = model.typeTable[int64_t(ReplyType::Content)];
        auto saved = content.clone();
        auto before = model.reply_logits(src, dst, answer, g);
        content.zero_();
        auto after = model.reply_logits(src, dst, answer, g);
        require(torch::equal(before.pixels, after.pixels) && torch::equal(before.numbers, after.numbers),
                "Changing the CONTENT control row changed RGB or numeric logits");
        require(!torch::equal(before.headTypes, after.headTypes), "The classifier ignored its CONTENT row");
        content.copy_(saved);
    }
    auto teacher = model.reply_logits(src, dst, answer, g);
    auto localTypes = teacher.cellTypes[0].reshape({-1, 5}).index({g.targets.flatten()});
    auto localValues = teacher.pixels[0].reshape({-1, 256}).index({g.targets.flatten()});
    auto gold = batch_tiles(dst, g).masked_select(g.targets);
    // Decisions in stream order: H regional, n raster, T regional. The text's CONTENT decisions are
    // the regional decisions order.numbers() of head then tail.
    int64_t position = -1, n = gold.numel();
    std::vector<int64_t> numberAt;
    for (auto i : at)
        numberAt.push_back(i < H ? i : n + i);
    auto replay = [&](const Tensor &scores) -> Tensor {
        const auto classes = scores.size(-1);
        Tensor expected;
        int64_t id;
        if (classes == 5) {
            ++position;
            if (position < H) {
                expected = teacher.headTypes[0][position];
                id = int64_t(order.head[position]);
            } else if (position < H + n) {
                expected = localTypes[position - H];
                id = int64_t(ReplyType::Content);
            } else {
                expected = teacher.tailTypes[0][position - H - n];
                id = int64_t(order.tail[position - H - n]);
            }
        } else if (classes == 256) {
            if (position < H || position >= H + n) // a draw the reply discards
                return torch::zeros({1, 1}, opt);
            expected = localValues[position - H];
            id = gold[position - H].item<int64_t>();
        } else {
            require(classes == Quotients, "Wrong payload vocabulary");
            const auto j = std::find(numberAt.begin(), numberAt.end(), position) - numberAt.begin();
            if (j == k) // a draw the reply discards
                return torch::zeros({1, 1}, opt);
            expected = teacher.numbers[0][j];
            id = named[j];
        }
        require(torch::allclose(scores[0], expected, 1e-4, 1e-4), "Teacher and sampled-prefix logits differ");
        return torch::full({1, 1}, id, opt);
    };
    auto stream = model.sample_replies(src, g, replay, 4096).cpu();
    auto reply = decode_reply(stream[0], textFirst);
    require(position == H + n + T - 1 && reply.closed && reply.ordered &&
                reply.numbers == named && reply_image(reply, g).equal(dst[0]),
            "Typed image, number or closing control did not round-trip");
    int steps = 0;
    auto early = [&](const Tensor &scores) {
        // The reply's regional controls with no raster CONTENT: the drawing closes at once.
        const int64_t k = std::min<int64_t>(steps, H + T - 1);
        int64_t id = scores.size(-1) == 5 ? int64_t(k < H ? order.head[k] : order.tail[k - H]) : 50;
        steps += scores.size(-1) == 5;
        return torch::full({scores.size(0), 1}, id, opt);
    };
    auto shortReply = decode_reply(model.sample_replies(src, g, early, 4096).cpu()[0], textFirst);
    require(shortReply.closed && shortReply.imageClosed && shortReply.bytes.empty() &&
                shortReply.numbers == std::vector<int64_t>(k, 50),
            "An early IMAGE_END, TEXT or TEXT_END was overwritten by the raster schedule");
    auto malformed = [](const Tensor &scores) {
        // CONTENT outside any segment carries no value and is never silently converted to IMAGE:
        // the payloads drawn for it are discarded.
        return torch::full({scores.size(0), 1}, int64_t(ReplyType::Content), scores.options().dtype(torch::kLong));
    };
    auto invalid = decode_reply(model.sample_replies(src, g, malformed, 4096).cpu()[0], textFirst);
    require(!invalid.ordered && !invalid.closed && invalid.bytes.empty() && invalid.numbers.empty(),
            "Unexpected CONTENT must be recorded as a format error");
    auto losses = task.reply_losses(teacher, dst, answer);
    losses.sum().backward();
    for (auto &p : {model.table, model.numberTable, model.typeTable})
        require(p.grad().defined() && p.grad().norm().item<double>() > 0, "An embedding table lost its gradient");
    // Compare a 2+1 micro-batch split (one padded slot) with the mean of three full replies.
    auto x = torch::cat({src, dst}), y = torch::cat({dst, src});
    auto a = torch::tensor({11, 23, 50, 96, 5, 40}, opt).view({2, 3});
    auto params = model.parameters();
    model.cfg.fused = false;
    model.cfg.recompute = false;
    model.cfg.distinct = false;
    auto reference = (2 * task.batch_losses(src, dst, a.narrow(0, 0, 1)).sum() +
                      task.batch_losses(dst, src, a.narrow(0, 1, 1)).sum()) / 3;
    auto gradients = torch::autograd::grad({reference}, params);
    model.cfg.fused = true;
    model.cfg.recompute = true;
    model.cfg.distinct = true;
    model.cfg.chunk = 3;
    auto hostSrc = torch::cat({x, src}).to(torch::kCPU, torch::kUInt8);
    auto hostDst = torch::cat({y, dst}).to(torch::kCPU, torch::kUInt8);
    auto hostAnswers = torch::cat({a, a.narrow(0, 0, 1)}).cpu();
    auto index = g.indices.cpu().contiguous();
    std::vector<int64_t> offsets(index.data_ptr<int64_t>(), index.data_ptr<int64_t>() + index.numel());
    MicroStep micro(task, 2, false);
    micro.run(host_micro(hostSrc, hostDst, hostAnswers, 0, 2, 2, offsets, g));
    micro.run(host_micro(hostSrc, hostDst, hostAnswers, 2, 1, 2, offsets, g));
    micro.expose();
    require(torch::allclose(micro.lossSums.sum().to(reference.options()), reference, 1e-5, 1e-5),
            "Micro-batch loss differs from the mean of three replies");
    for (size_t i = 0; i < params.size(); ++i)
        require((params[i].grad() - gradients[i]).norm().item<double>() <=
                    1e-4 * gradients[i].norm().item<double>() + 1e-6,
                "Mean batch gradient differs for parameter " + std::to_string(i));
    // The image weight scales only the drawing's gradient: weight 1/2 gives the mean of the
    // gradients at 0, where no decoder row exists, and at 1, and the logged values of weight 1.
    auto weighted = [&](double w) {
        model.cfg.imageWeight = w;
        auto losses = task.batch_losses(x, y, a);
        auto grads = torch::autograd::grad({losses.sum()}, params, {}, std::nullopt, false, true);
        for (size_t i = 0; i < grads.size(); ++i)
            if (!grads[i].defined())
                grads[i] = torch::zeros_like(params[i]);
        return std::pair{losses.detach(), grads};
    };
    auto [none, without] = weighted(0);
    auto [full, with] = weighted(1);
    auto [half, between] = weighted(0.5);
    require(torch::allclose(half, full, 1e-5, 1e-5) && none.select(1, 1).eq(0).all().item<bool>() &&
                torch::allclose(none.narrow(1, 2, 2), full.narrow(1, 2, 2), 1e-5, 1e-5),
            "The image weight changed a logged loss or a number's loss");
    for (size_t i = 0; i < params.size(); ++i) {
        auto mean = (without[i] + with[i]) / 2;
        require((between[i] - mean).norm().item<double>() <= 1e-4 * mean.norm().item<double>() + 1e-6,
                "Image weight 1/2 does not halve the drawing's gradient for parameter " + std::to_string(i));
    }
    // At weight 0 a text-first reply ends with its head: the text and IMAGE_BEGIN.
    if (textFirst) {
        position = -1;
        model.cfg.imageWeight = 0;
        auto head = decode_reply(model.sample_replies(src, g, replay, 4096).cpu()[0], textFirst);
        require(position == H - 1 && head.numbers == named && head.imageOpened && !head.imageClosed,
                "Image weight 0 sampled past the text");
    }
    model.cfg.imageWeight = 1;
    torch::NoGradGuard guard;
    for (auto &p : model.parameters())
        p.zero_();
    auto doubled =
        task.batch_losses(src.repeat({2, 1, 1, 1}), dst.repeat({2, 1, 1, 1}), answer.repeat({2, 1})).sum(0);
    auto expected = torch::tensor({2 * (n + H + T) * std::log(5.), 2 * n * std::log(256.), 2 * std::log(97.),
                                   2 * (k - 1) * std::log(97.), 0.},
                                  doubled.options());
    require(torch::allclose(doubled, expected), "Wrong summed loss for two padded, uniform replies");
}

static void check_prefix_division(bool textFirst, bool operands) {
    Config c;
    c.d = 16;
    c.heads = 2;
    c.depth = 3;
    c.inner = 32;
    c.tile = 2;
    c.precision = Precision::Fp32;
    c.textFirst = textFirst;
    c.operands = operands;
    Geometry g(3, 1, c, torch::kCUDA);
    EditModel model(c, 0, Vocabulary::TypedDivision);
    ArithmeticTask task{model, g};
    auto opt = g.indices.options();
    auto src = torch::arange(9, opt).reshape({1, 1, 3, 3});
    auto dst = 244 - 27 * src, answers = torch::tensor({23, 11, 55}, opt).view({1, 3});
    auto gold = model.reply_logits(src, dst, answers, g);
    auto bytes = batch_tiles(dst, g).masked_select(g.targets);
    std::vector<Tensor> phaseScores, phaseTargets;
    auto tiles = batch_tiles(dst, g);
    for (int tile = 0; tile < g.count; ++tile) {
        auto scores = gold.pixels[0][tile].index_select(0, g.newSlots[tile]);
        auto values = tiles[0][tile].index_select(0, g.newSlots[tile]);
        phaseScores.push_back(scores.select(1, 0));
        phaseScores.push_back(scores.select(1, 1));
        phaseTargets.push_back(values.bitwise_right_shift(4));
        phaseTargets.push_back(values.bitwise_and(15));
    }
    auto scores = torch::cat(phaseScores), targets = torch::cat(phaseTargets);
    auto controls = torch::cat({gold.headTypes, gold.tailTypes}, 1).squeeze(0);
    auto kinds = torch::cat({task.headControls, task.tailControls}).cpu();
    int64_t control = 0, byte = 0, number = 0;
    auto replay = [&](const Tensor &logits) {
        Tensor expected, id;
        switch (logits.size(1)) {
        case 5:
            expected = controls[control];
            id = kinds[control++].to(logits.device());
            break;
        case 16:
            expected = scores[byte];
            id = targets[byte++];
            break;
        default:
            expected = gold.numbers[0][number];
            id = answers[0][3 - gold.numbers.size(1) + number++];
            break;
        }
        require(torch::allclose(logits[0], expected, 1e-4, 1e-4),
                "Stream training/generation distribution mismatch");
        return id.reshape({1, 1});
    };
    auto sampled = model.sample_replies(src, g, replay, 4096);
    auto decoded = decode_reply(sampled[0].cpu(), textFirst);
    require(decoded.closed && decoded.ordered && decoded.numbers.back() == 55 &&
                reply_image(decoded, g).equal(dst[0]) && control == kinds.numel() && byte == 2 * bytes.numel(),
            "Typed prefix replay failed");
    task.reply_losses(gold, dst, answers).sum().backward();
    for (auto p : model.parameters())
        require(p.grad().defined() && p.grad().isfinite().all().item<bool>(), "Invalid stream gradient");
    torch::NoGradGuard guard;
    for (auto p : model.parameters())
        p.zero_();
    auto losses = task.batch_losses(src, dst, answers);
    auto expected = torch::tensor({kinds.numel() * std::log(5.), bytes.numel() * std::log(256.), std::log(97.),
                                   (operands ? 2 : 0) * std::log(97.), bytes.numel() * std::log(256.) + std::log(5.)},
                                  losses.options())
                        .view_as(losses);
    require(torch::allclose(losses, expected), "Typed stream uniform byte, number or boundary count");
}

static int predict_arithmetic(const Options &o, Tensor layout, const std::vector<int64_t> &vocabulary) {
    torch::NoGradGuard guard;
    InputArchive ar;
    ar.load_from(o.checkpoint.string());
    Tensor config, chars;
    ar.read("config", config);
    ar.read("alphabet", chars);
    require(config.dim() == 1 && config.size(0) >= layout.numel(), "Invalid checkpoint configuration");
    config = config.cpu();
    check_model_config(config.narrow(0, 0, layout.numel()), layout, false);
    require(chars.cpu().equal(torch::tensor(vocabulary, torch::kLong)), "Checkpoint alphabet mismatch");
    EditModel model(o.cfg, 0, Vocabulary::TypedDivision);
    load_model(ar, model, config, o, false);
    Geometry g(3 * o.panelSide, o.panelSide, o.cfg, torch::kCUDA);
    std::ifstream in(o.source, std::ios::binary);
    require(in.good(), "Cannot open arithmetic source PNG");
    std::string bytes(std::istreambuf_iterator<char>{in}, {});
    torch::manual_seed(o.sampleSeed);
    auto src = picture(resized_png(bytes, g.w, g.h), g).unsqueeze(0);
    auto output = decode_reply(model.sample_replies(src, g, sample_token, o.rowsPerCall).cpu()[0], o.cfg.textFirst);
    auto image = reply_image(output, g);
    if (image.defined()) {
        write_png(o.output, image);
        std::cout << "image=" << o.output << ' ';
    }
    std::cout << "image_closed=" << output.imageClosed << " rgb_bytes=" << output.bytes.size()
              << " text=" << std::quoted(text_tokens(output)) << " ordered=" << output.ordered
              << " closed=" << output.closed << " sample_seed=" << o.sampleSeed << '\n';
    return 0;
}

// Milliseconds of forward and backward per phase on one real batch of `micro` examples.
static void bench_arithmetic(const Options &o, ArithmeticTask &task, int repeat) {
    auto &model = task.model;
    const auto &g = task.g;
    DivisionCorpus corpus(o.data, false, o.panelSide, o.splitSeed, o.renderSeed);
    const int64_t m = corpus.batch(o.micro), d = o.cfg.d, n = g.count;
    auto r = gather(corpus, 0, m, g);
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
    if (model.cfg.prefixTiles) {
        time("prefix-full", [&] {
            model.zero_grad();
            task.batch_losses(r.src, r.dst, r.answers).sum().backward();
        });
        return;
    }
    auto tiles = torch::cat({batch_tiles(r.src, g), batch_tiles(r.dst, g)}, 1).view({-1, g.slots});
    time("encoders", [&] {
        model.zero_grad();
        auto out = model.encode_tiles(tiles, g);
        out.backward(torch::ones_like(out));
    });
    std::cout << "distinct_tiles=" << model.lastDistinct << " of " << tiles.size(0) << std::endl;
    auto opt = model.table.options();
    const int64_t H = task.order.head.size(), T = task.order.tail.size();
    const int64_t base = n + 3 + H, rows = base + n + T;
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
        cell_losses(cells.reshape({-1, d}), model.image_rows(), model.type_rows(), target.flatten(),
                    int64_t(ReplyType::Content), model.cfg.precision)
            .sum()
            .backward();
    });
    time("full", [&] {
        model.zero_grad();
        task.batch_losses(r.src, r.dst, r.answers).sum().backward();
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
    require(eval || !o.trainSplit, "--train-split applies to arithmetic-eval");
    require(!o.limit || eval || train, "--limit applies to arithmetic-eval and arithmetic-train");
    require(plan || bench || !o.checkpoint.empty(), "Supply --checkpoint");
    auto vocabulary = quotient_vocabulary();
    auto fields = model_shape(o.cfg, 3 * o.panelSide, o.panelSide, 8);
    fields.push_back(o.cfg.summaryNorm);
    // The reply format adds a field only when it differs from the original image-first,
    // quotient-only reply, so that those checkpoints keep their identity: 1 text first,
    // 2 operands, 3 both.
    if (o.cfg.textFirst || o.cfg.operands)
        fields.push_back(int64_t(o.cfg.textFirst) + 2 * int64_t(o.cfg.operands));
    auto layout = torch::tensor(fields, torch::kLong);
    if (predict)
        return predict_arithmetic(o, layout, vocabulary);
    DivisionCorpus corpus(o.data, false, o.panelSide, o.splitSeed, o.renderSeed);
    const int64_t perEpoch = (corpus.size - 1) / o.batch + 1;
    const int64_t updates = o.epochs * perEpoch;
    auto report = [&](int64_t turns) {
        std::cout << "operation=field_division modulus=" << Modulus << " train_equations=" << corpus.size
              << " epochs=" << o.epochs << " updates=" << updates << " batch=" << o.batch
              << " loss_reduction=example_mean middle_loops=" << turns
              << " split_seed=" << o.splitSeed << " render_seed=" << o.renderSeed
              << " tile_encoder=" << (o.cfg.prefixTiles ? "prefix" : "isolated")
              << " reply=" << (o.cfg.textFirst ? "text_first" : "image_first")
              << (o.cfg.operands ? "_operands" : "") << std::endl;
    };
    if (plan) {
        report(o.cfg.middleLoops);
        return 0;
    }
    std::optional<CheckpointLock> writer;
    if (train)
        writer.emplace(o.checkpoint);
    EditModel model(o.cfg, 0, Vocabulary::TypedDivision);
    Adam adam(model);
    Geometry g(3 * o.panelSide, o.panelSide, o.cfg, torch::kCUDA);
    std::vector<int64_t> dataConfig{o.epochs, o.batch, o.seed, int64_t(corpus.size),
                                    static_cast<int64_t>(corpus.fingerprint), Modulus, o.splitSeed, o.renderSeed};
    auto config = torch::cat({layout, torch::tensor(dataConfig, torch::kLong)});
    if (!bench)
        prepare_checkpoint(o, train, model, adam, config, vocabulary);
    report(model.cfg.middleLoops);
    adam.profile.warmupCap = 1000;
    ArithmeticTask task{model, g};
    if (bench) {
        bench_arithmetic(o, task, 5);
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
        // Sampled accuracy on training equations tells memorization of the table apart from no
        // learning at all, before any held-out answer comes right.
        std::vector<DivisionBatch> monitor, trained;
        if (o.limit) {
            monitor = held_out(o, o.limit, heldOutDraw, o.evalBatch, g);
            trained = held_out(o, o.limit, heldOutDraw, o.evalBatch, g, false);
        }
        // Every training kernel runs on one side stream, which CUDA graphs require.
        c10::cuda::CUDAStreamGuard onStream(at::cuda::getStreamFromPool());
        const int microSize = std::min(o.micro, o.batch);
        MicroStep micro(task, microSize, o.graphs.value_or(!model.cfg.prefixTiles));
        DivisionPrefetch batches(o, adam.k, o.loaders, microSize, g);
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
                save(o.checkpoint, model, adam, config, vocabulary);
                auto sums = micro.lossSums.cpu();
                const double control = sums[0].item<double>(), image = sums[1].item<double>(),
                             text = sums[2].item<double>(), operand = sums[3].item<double>(),
                             source = sums[4].item<double>();
                require(std::isfinite(image) && std::isfinite(text) && std::isfinite(control) &&
                            std::isfinite(operand) && std::isfinite(source),
                        "Nonfinite arithmetic loss");
                const double seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                std::cout << "step=" << adam.k << " epoch=" << double(adam.k) / perEpoch << " seen=" << first + n
                          << " lr=" << adam.profile.rate(updates, adam.k) << " control_loss=" << control
                          << " image_loss=" << image << " text_loss=" << text << operand_field(o, operand)
                          << " source_loss=" << source
                          << " joint_loss=" << control + image + text + operand + source
                          << " examples_per_s=" << done / seconds
                          << " distinct_capacity_captures=" << micro.captures << std::endl;
            }
            if (evaluate) {
                auto s = score_held_out(task, monitor, o.sampleSeed, o.rowsPerCall, nullptr);
                auto t = score_held_out(task, trained, o.sampleSeed, o.rowsPerCall, nullptr);
                c10::cuda::CUDACachingAllocator::emptyCache(); // leave the memory to other runs
                std::cout << "heldout step=" << adam.k << " epoch=" << adam.k / perEpoch
                          << " examples=" << s.examples << " control_loss=" << s.typeLoss
                          << " image_loss=" << s.imageLoss << " text_loss=" << s.textLoss << operand_fields(o, s)
                          << " source_loss=" << s.sourceLoss << " text_correct=" << s.text
                          << " accuracy=" << double(s.text) / s.examples << " exact_images=" << s.exact
                          << std::endl;
                std::cout << "trainsample step=" << adam.k << " epoch=" << adam.k / perEpoch
                          << " examples=" << t.examples << " text_loss=" << t.textLoss << operand_fields(o, t)
                          << " source_loss=" << t.sourceLoss << " text_correct=" << t.text
                          << " accuracy=" << double(t.text) / t.examples << " exact_images=" << t.exact
                          << std::endl;
            }
        }
        return 0;
    }
    const int64_t count = o.limit ? std::min<size_t>(o.limit, corpus.size) : corpus.size;
    // --train-split scores the first training equations instead, to measure memorization.
    auto batches = held_out(o, count, heldOutDraw, o.evalBatch, g, !o.trainSplit);
    auto s = score_held_out(task, batches, o.sampleSeed, o.rowsPerCall, &std::cout);
    std::cout << "split=" << (o.trainSplit ? "train" : "hsf_4") << " examples=" << s.examples
              << " text_correct=" << s.text << " exact_images=" << s.exact << " joint_exact=" << s.joint
              << " control_loss=" << s.typeLoss << " image_loss=" << s.imageLoss << " text_loss=" << s.textLoss
              << operand_fields(o, s) << " source_loss=" << s.sourceLoss << std::endl;
    return 0;
}
} // namespace
