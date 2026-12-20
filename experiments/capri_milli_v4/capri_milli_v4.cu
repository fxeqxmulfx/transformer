// Capri-Milli v4: a recurrent transformer whose blocks read one another through attention over depth,
// trained and scored on N-Hop Lookup with the questions, the curriculum and the optimizer of v3, or on
// (a / b + c) mod 97 with v3's triples.
//
//   E = rms(embedding)      P = Prelude([E])
//   pass i:  A_i = CoreA([E, P];      memory A_(i-1), B_(i-1))
//            B_i = CoreB([E, P, A_i]; memory A_(i-1), B_(i-1))
//   C = Coda([E, P, A_R, B_R])      logits = Classifier(rms(read([E, P, A_R, B_R, C])))
//
// A block sums its own writes, from nothing, and returns the sum as it is. What other blocks made is not in
// that sum: every input of every layer, of Q, K, V and the feed-forward network, reads it. A read normalizes
// each source, scores it by a learned query q of that input, s_i = <rms(source_i), q> / sqrt(D), and
// takes the mean of the normalized sources under softmax(s). The block's own sum is a source from its first
// write on. From the second pass on an input of a core layer also reads the memory, by a second query, and a gate
// of rank K mixes the message m into what it read, x:
//   z = Narrow [rms(x), rms(m)],   x <- (1 - tanh(Forget z)) x + tanh(Gain z) m.
// Every input is normalized last. Forget and Gain start at 0, so an untrained model answers alike at any
// number of passes. No scale depends on the number of passes, and passes share all parameters.
//
// The projections of attention keep v3's way: each head of Q and K is RMS-normalized and turned by LeRoPE, and
// the scores carry SSMax's factor gain ln(t + e) / sqrt(D / H). The feed-forward network is Up, bounded-silu with
// c = 6, Down. No layer has a bias.
//
// Two precisions, as in v2. BF16 (default): the matrices and what they multiply in BF16; the sums of writes,
// every RMS norm, the reads, the gates' mixing, the scores of attention and the logits in FP32. With --fp32
// everything is FP32.
//
// This file includes the v3 program whole, and with it v2: their questions, products, LeRoPE, AdamW.
//
// Build and run from this directory (nvcc 13.5):
//   nvcc -O3 -std=c++20 -arch=native -o build/capri_milli_v4 capri_milli_v4.cu -lcublas
//   build/capri_milli_v4 train [--fp32] [--width D] [--heads H] [--feed-forward F] [--gate-rank K]
//       [--prelude N] [--core-a N] [--core-b N] [--coda N] [--windows B] [--questions Q] [--updates N] [--rate R]
//       [--decay W] [--hops H] [--passes P] [--source-order] [--first-starts] [--seed S] [--save PATH]
//   build/capri_milli_v4 divide [the same shape and training options] [--hide-pairs N]   (a / b + c) mod 97
//   build/capri_milli_v4 evaluate PATH [the same shape options]   scores the weights of --save
//   build/capri_milli_v4 inspect PATH [the same shape options] [--passes P]   states, reads, gates and gradients by pass
//   build/capri_milli_v4 check    against a float64 model written on the host, and the model's own identities

#define CAPRI_MILLI_V3_WITHOUT_MAIN
#include "../capri_milli_v3/capri_milli_v3.cu"

constexpr int MOST_SOURCES = 5;      // E, P, A, B and C, or the block's own sum
constexpr int ATTENTION_INPUTS = 3;  // Q, K and V, read at once from the same sources
constexpr int INPUTS = 4;            // and the feed-forward network's
constexpr const char* INPUT_NAMES[] = {"Q", "K", "V", "FFN"};

struct RecurrentConfig : Config {
  int prelude = 1, core_a = 1, core_b = 1, coda = 1;  // layers of each block; Config::layers is their sum
  int rank = 64;                                      // K, of the gates
  int classes = LETTERS;                              // the answers that the classifier scores
  RecurrentConfig() { row_eps = 1e-6f, vocab = VOCABULARY, layers = 4; }
  int core() const { return core_a + core_b; }
  bool recurrent(int layer) const { return layer >= prelude && layer < prelude + core(); }
};

/** Where each parameter sits. The table and the matrices come first and are decayed; then, as v2 has it, LeRoPE's
    offsets and the gains, and here the queries of the reads. A matrix of a layer has a copy for each input. */
struct RecurrentLayout : Layout {
  std::vector<size_t> narrow, widen;                // of a core layer's gates: K x 2D, and 2D x K, Forget's rows above Gain's
  std::vector<size_t> depth_queries, message_queries;  // a layer's INPUTS queries
  size_t classifier = 0, output_query = 0;
  explicit RecurrentLayout(const RecurrentConfig& c) : Layout(c) {
    size_t width = c.width, rank = c.rank, at = c.vocab * width;
    narrow.resize(c.layers), widen.resize(c.layers), depth_queries.resize(c.layers), message_queries.resize(c.layers);
    for (int layer = 0; layer < c.layers; ++layer) {
      qkv[layer] = at, at += 3 * width * width;
      out[layer] = at, at += width * width;
      up[layer] = at, at += c.ffn * width;
      down[layer] = at, at += width * c.ffn;
      if (!c.recurrent(layer)) continue;
      narrow[layer] = at, at += INPUTS * rank * 2 * width;
      widen[layer] = at, at += INPUTS * 2 * width * rank;
    }
    classifier = at, at += c.classes * width;
    decayed = offset = at, at += width / c.heads / 2;
    for (int layer = 0; layer < c.layers; ++layer) gain[layer] = at, at += c.heads;
    for (int layer = 0; layer < c.layers; ++layer) {
      depth_queries[layer] = at, at += INPUTS * width;
      if (c.recurrent(layer)) message_queries[layer] = at, at += INPUTS * width;
    }
    output_query = at, at += width;
    total = at;
  }
};

/** The table N(0, 1/D), as in v3; Xavier-uniform matrices, U(-b, b) with b = sqrt(6 / (inputs + outputs)); the gains 1; the
    offsets, the queries and the gates' Forget and Gain 0. */
static std::vector<float> initial_parameters(const RecurrentConfig& c, uint64_t seed, bool bf16_values) {
  RecurrentLayout layout(c);
  std::vector<float> parameters(layout.total, 0.f);
  std::mt19937_64 random(seed);
  size_t width = c.width, feed_forward = c.ffn, rank = c.rank;
  std::normal_distribution<double> normal(0, 1 / std::sqrt(double(width)));
  for (size_t i = 0; i < c.vocab * width; ++i) parameters[layout.table + i] = float(normal(random));
  auto xavier = [&](size_t at, size_t outputs, size_t inputs) {
    double bound = std::sqrt(6.0 / double(inputs + outputs));
    std::uniform_real_distribution<double> uniform(-bound, bound);
    for (size_t i = 0; i < outputs * inputs; ++i) parameters[at + i] = float(uniform(random));
  };
  for (int layer = 0; layer < c.layers; ++layer) {
    for (int input = 0; input < ATTENTION_INPUTS; ++input) xavier(layout.qkv[layer] + input * width * width, width, width);
    xavier(layout.out[layer], width, width), xavier(layout.up[layer], feed_forward, width), xavier(layout.down[layer], width, feed_forward);
    for (int input = 0; c.recurrent(layer) && input < INPUTS; ++input) xavier(layout.narrow[layer] + input * rank * 2 * width, rank, 2 * width);
    std::fill_n(parameters.begin() + layout.gain[layer], c.heads, 1.f);
  }
  xavier(layout.classifier, c.classes, width);
  if (bf16_values)
    for (size_t i = 0; i < layout.decayed; ++i) parameters[i] = __bfloat162float(__float2bfloat16(parameters[i]));
  return parameters;
}

/** The multiply-adds of the matrix products for one token of a window, forward, at `passes` passes. */
static double multiply_adds(const RecurrentConfig& c, int passes) {
  double width = c.width, layer = 4 * width * width + 2 * width * c.ffn + 2 * width * c.context, gates = INPUTS * 4 * width * c.rank;
  return (c.prelude + c.coda + passes * c.core()) * layer + (passes - 1) * c.core() * gates + c.classes * width;
}

// ---- Kernels. A warp per row unless said otherwise; blocks of 256 threads.

struct Sources { int count; const float* states[MOST_SOURCES]; };  // normalized, a row per token
struct Gradients { float* states[MOST_SOURCES]; };                 // of the loss by each of them

/** y = rms(x) over rows of `width`, in FP32, keeping 1/rms. */
template <typename Number>
__global__ void normalize_rows(const Number* x, float* y, float* inverse, int rows, int width, float epsilon) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  size_t at = size_t(row) * width;
  float square = 0;
  for (int i = lane; i < width; i += 32) square += f32(x[at + i]) * f32(x[at + i]);
  float scale = 1 / sqrtf(warp_sum(square) / width + epsilon);
  for (int i = lane; i < width; i += 32) y[at + i] = f32(x[at + i]) * scale;
  if (lane == 0) inverse[row] = scale;
}

/** A block's sum after one more write, raw = before + write, or the first write alone, and its normalized rows. */
__global__ void add_write(const float* before, const float* write, float* raw, float* normal, float* inverse, int rows, int width, float epsilon) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  size_t at = size_t(row) * width;
  float square = 0;
  for (int i = lane; i < width; i += 32) {
    float value = write[at + i] + (before ? before[at + i] : 0.f);
    raw[at + i] = value, square += value * value;
  }
  float scale = 1 / sqrtf(warp_sum(square) / width + epsilon);
  for (int i = lane; i < width; i += 32) normal[at + i] = raw[at + i] * scale;
  if (lane == 0) inverse[row] = scale;
}

/** The gradient of a block's sum: what its normalized rows give, n = raw / rms, and what the sums after it have left
    in `running`, unless it is the block's last. It is the gradient of the write too, rounded for the products. */
template <typename Number>
__global__ void add_write_bwd(const float* gradient, const float* normal, const float* inverse, bool last, float* running, Number* dwrite, int rows, int width) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  size_t at = size_t(row) * width;
  float dot = 0, scale = inverse[row];
  for (int i = lane; i < width; i += 32) dot += gradient[at + i] * normal[at + i];
  float mean = warp_sum(dot) / width;
  for (int i = lane; i < width; i += 32) {
    float value = scale * (gradient[at + i] - normal[at + i] * mean) + (last ? 0.f : running[at + i]);
    running[at + i] = value, dwrite[at + i] = to<Number>(value);
  }
}

/** For each of `inputs` inputs and each row: the mean x of the sources under softmax(<source, query> / sqrt(width)), kept
    in `mixed` with the weights, and rms(x), rounded, with rows `stride` apart, keeping 1/rms. */
template <typename Number>
__global__ void read_sources(Sources sources, const float* queries, float* weights, float* mixed, Number* normal, int stride, float* inverse,
                             int inputs, int rows, int width, float epsilon) {
  int item = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (item >= inputs * rows) return;
  const float* query = queries + size_t(item / rows) * width;
  size_t at = size_t(item % rows) * width, to_mixed = size_t(item) * width, to_normal = size_t(item) * stride;
  float weight[MOST_SOURCES], largest = -INFINITY, sum = 0, square = 0;
  for (int source = 0; source < sources.count; ++source) {
    float dot = 0;
    for (int i = lane; i < width; i += 32) dot += sources.states[source][at + i] * query[i];
    weight[source] = warp_sum(dot) / sqrtf(float(width)), largest = fmaxf(largest, weight[source]);
  }
  for (int source = 0; source < sources.count; ++source) weight[source] = expf(weight[source] - largest), sum += weight[source];
  for (int source = 0; source < sources.count; ++source) {
    weight[source] /= sum;
    if (lane == 0) weights[size_t(item) * sources.count + source] = weight[source];
  }
  for (int i = lane; i < width; i += 32) {
    float value = 0;
    for (int source = 0; source < sources.count; ++source) value += weight[source] * sources.states[source][at + i];
    mixed[to_mixed + i] = value, square += value * value;
  }
  float scale = 1 / sqrtf(warp_sum(square) / width + epsilon);
  for (int i = lane; i < width; i += 32) normal[to_normal + i] = to<Number>(mixed[to_mixed + i] * scale);
  if (lane == 0) inverse[item] = scale;
}

/** The backward of read_sources. The gradient of x is what rms(x) gives from `dnormal`, added to what `dmixed` holds
    unless `fresh`. With it as d and e_i = <d, source_i>, the scores' gradients are ds_i = w_i (e_i - <d, x>); source i takes
    w_i d + ds_i query / sqrt(width), and the query the sum over rows and sources of ds_i source_i / sqrt(width).
    A row's warp goes through the inputs one after another, as they add to the same rows of the sources; a block adds
    up the queries' gradients, a copy for each of its warps, in shared memory. */
__global__ void read_sources_bwd(Sources sources, Gradients gradients, const float* queries, const float* weights, const float* mixed, const float* inverse,
                                 const float* dnormal, int stride, float* dmixed, bool fresh, float* dqueries, int inputs, int rows, int width) {
  extern __shared__ float sums[];  // 8 warps x inputs x width
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, size = inputs * width;
  float* own = sums + warp * size;
  for (int i = lane; i < size; i += 32) own[i] = 0;
  for (int row = blockIdx.x * 8 + warp; row < rows; row += gridDim.x * 8) {
    const size_t at = size_t(row) * width;
    for (int input = 0; input < inputs; ++input) {
      const size_t item = size_t(input) * rows + row, here = item * width;
      const float *x = mixed + here, *g = dnormal + item * stride, *query = queries + input * width, scale = inverse[item];
      float* d = dmixed + here;
      float dot = 0;
      for (int i = lane; i < width; i += 32) dot += g[i] * x[i] * scale;
      const float mean = warp_sum(dot) / width;
      dot = 0;
      for (int i = lane; i < width; i += 32) {
        d[i] = scale * (g[i] - x[i] * scale * mean) + (fresh ? 0.f : d[i]);
        dot += d[i] * x[i];
      }
      const float along = warp_sum(dot);
      for (int source = 0; source < sources.count; ++source) {
        const float *state = sources.states[source] + at, weight = weights[item * sources.count + source];
        float* dstate = gradients.states[source] + at;
        dot = 0;
        for (int i = lane; i < width; i += 32) dot += d[i] * state[i];
        const float dscore = weight * (warp_sum(dot) - along) / sqrtf(float(width));
        for (int i = lane; i < width; i += 32) dstate[i] += weight * d[i] + dscore * query[i], own[input * width + i] += dscore * state[i];
      }
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < size; i += blockDim.x) {
    float sum = 0;
    for (int other = 0; other < 8; ++other) sum += sums[other * size + i];
    atomicAdd(&dqueries[i], sum);
  }
}

/** An input of a core layer, rms((1 - tanh f) x + tanh(g) m) from the read x, the message m and the gate's turns, f and then g. */
template <typename Number>
__global__ void mix_message(const float* mixed, const float* message, const float* turns, Number* input, float* inverse, int items, int width, float epsilon) {
  int item = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (item >= items) return;
  const float *x = mixed + size_t(item) * width, *m = message + size_t(item) * width, *turn = turns + size_t(item) * 2 * width;
  auto mix = [&](int i) { return (1 - tanhf(turn[i])) * x[i] + tanhf(turn[width + i]) * m[i]; };
  float square = 0;
  for (int i = lane; i < width; i += 32) square += mix(i) * mix(i);
  float scale = 1 / sqrtf(warp_sum(square) / width + epsilon);
  for (int i = lane; i < width; i += 32) input[size_t(item) * width + i] = to<Number>(mix(i) * scale);
  if (lane == 0) inverse[item] = scale;
}

/** Its backward: with d the gradient of the mixture, x takes (1 - tanh f) d, m takes tanh(g) d, f takes -(1 - tanh(f)^2) x d and
    g takes (1 - tanh(g)^2) m d. */
template <typename Number>
__global__ void mix_message_bwd(const float* dinput, const float* mixed, const float* message, const float* turns, const float* inverse,
                                float* dmixed, float* dmessage, Number* dturns, int items, int width) {
  int item = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (item >= items) return;
  const size_t at = size_t(item) * width;
  const float *x = mixed + at, *m = message + at, *turn = turns + 2 * at, scale = inverse[item];
  float dot = 0;
  for (int i = lane; i < width; i += 32) dot += dinput[at + i] * ((1 - tanhf(turn[i])) * x[i] + tanhf(turn[width + i]) * m[i]) * scale;
  const float mean = warp_sum(dot) / width;
  for (int i = lane; i < width; i += 32) {
    float forget = tanhf(turn[i]), gain = tanhf(turn[width + i]);
    float d = scale * (dinput[at + i] - ((1 - forget) * x[i] + gain * m[i]) * scale * mean);
    dmixed[at + i] = (1 - forget) * d, dmessage[at + i] = gain * d;
    dturns[2 * at + i] = to<Number>(-(1 - forget * forget) * x[i] * d);
    dturns[2 * at + width + i] = to<Number>((1 - gain * gain) * m[i] * d);
  }
}

/** v2's softmax_rows over whole windows, from scores in FP32. */
template <typename Number> __global__ void softmax_scores(const float* scores, Number* weights, int rows, int context) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, last = row % context;
  if (row >= rows) return;
  const float* score = scores + size_t(row) * context;
  float largest = -INFINITY, sum = 0;
  for (int key = lane; key <= last; key += 32) largest = fmaxf(largest, score[key]);
  largest = warp_max(largest);
  for (int key = lane; key <= last; key += 32) sum += expf(score[key] - largest);
  sum = warp_sum(sum);
  for (int key = lane; key < context; key += 32) weights[size_t(row) * context + key] = to<Number>(key <= last ? expf(score[key] - largest) / sum : 0.f);
}

// ---- The model.

template <typename Number> struct Recurrent : Model<Number> {
  using Base = Model<Number>;
  using Base::L, Base::D, Base::TT, Base::stream, Base::blas, Base::tokens, Base::targets, Base::logits, Base::dlogits, Base::state;
  using Base::dtn, Base::ds, Base::da, Base::dqkv, Base::dqs, Base::dkr, Base::cs, Base::smt, Base::train_windows, Base::score_windows;

  /** What a block has summed after a write, or the embedding: the sum, its normalized rows, 1/rms, and in training the gradient
      of the loss by the normalized rows, which are all that reads see. */
  struct Sum { float *raw = nullptr, *normal = nullptr, *inverse = nullptr, *gradient = nullptr; };
  using Sums = std::vector<const Sum*>;

  /** What one or more inputs of a layer read, a copy of each buffer for each input. The message's part is used from the second pass on. */
  struct Read {
    int inputs;
    float *weights, *mixed, *inverse;                                // of the current sources
    float *message_weights, *message, *inverse_message;              // of the memory
    Number *pair, *low;                                              // [rms(x), rms(m)] and z
    float *turns, *inverse_input;                                    // Forget z and Gain z
    Number* input;                                                   // what the layer's products take
  };

  /** One run of one layer: its buffers, and from its last run what it read. */
  struct Visit {
    Activations<Number> kept;
    Read attention, feed_forward;
    Sum after_attention, after_feed_forward;
    int layer;
    Sums completed, memory;   // the other blocks' outputs, and the previous pass'
    const Sum* partial;       // the block's sum before this layer, or null
    bool last;                // whether the layer ends its block
  };

  RecurrentConfig config;
  RecurrentLayout layout;
  Order order;
  int most_passes, classes;
  int *hops, *counts, *bound;             // as in v3's Looped
  double* losses;
  Sum embedding;                          // its normalized rows alone
  float *once, *inverse_once, *twice, *inverse_twice, *donce;  // the table after one RMS norm and after a second, which the reads take
  std::vector<Visit> trained, scored;     // a visit for each run of a layer; in scoring the core's are for two passes in turn
  std::vector<Visit*> tape;               // the visits of the last run, in order
  Read readout;
  Sums read_out;                          // the sources of the readout
  float *scores, *write, *running;
  void** score_pointers;
  float *dinput, *dmixed, *dmessage, *dpair;
  Number *dwrite, *dturns, *dlow;
  std::function<void(int, const Sum&, const Sum&)> after_pass;  // in scoring, given the pass, from 1, and its A and B

  /** v2's Model holds the buffers that one layer at a time uses; it is built with one layer. */
  static Config one_layer(const RecurrentConfig& config) {
    Config one = config;
    one.layers = 1;
    return one;
  }
  Recurrent(const RecurrentConfig& config, Order order, int train_windows, int score_windows, int most_passes = MOST_PASSES)
      : Base(one_layer(config), train_windows, score_windows), config(config), layout(config), order(order), most_passes(most_passes), classes(config.classes) {
    L = layout;
    this->master = alloc<float>(L.total), this->grad = alloc<float>(L.total), this->m1 = alloc<float>(L.total), this->m2 = alloc<float>(L.total);
    this->low = alloc<Number>(L.decayed);
    const size_t width = config.width, rows = size_t(train_windows) * config.context, score_rows = size_t(score_windows) * config.context, most_rows = std::max(rows, score_rows);
    hops = alloc<int>(std::max(train_windows, score_windows)), counts = alloc<int>(2 * (MOST_HOPS + 1)), bound = alloc<int>(1);
    losses = alloc<double>(2 * (MOST_PASSES + 1));
    once = alloc<float>(config.vocab * width), twice = alloc<float>(config.vocab * width), donce = alloc<float>(config.vocab * width);
    inverse_once = alloc<float>(config.vocab), inverse_twice = alloc<float>(config.vocab);
    embedding.normal = alloc<float>(most_rows * width), embedding.gradient = alloc<float>(rows * width);
    for (int at = 0; at < config.prelude + most_passes * config.core() + config.coda; ++at) {
      const bool message = at >= config.prelude + config.core() && at < config.prelude + most_passes * config.core();
      trained.push_back({this->activations(train_windows), read(ATTENTION_INPUTS, rows, message), read(1, rows, message), sum(rows, true), sum(rows, true)});
    }
    Read attention = read(ATTENTION_INPUTS, score_rows, true), feed_forward = read(1, score_rows, true);
    for (int at = 0; at < config.prelude + 2 * config.core() + config.coda; ++at)
      scored.push_back({this->scratch, attention, feed_forward, sum(score_rows, false), sum(score_rows, false)});
    readout = read(1, most_rows, false);
    scores = alloc<float>(most_rows * config.heads * config.context), write = alloc<float>(most_rows * width), running = alloc<float>(rows * width);
    score_pointers = this->pointers(scores, std::max(train_windows, score_windows), size_t(config.heads) * config.context * config.context, size_t(config.context) * config.context);
    dinput = alloc<float>(ATTENTION_INPUTS * rows * width), dmixed = alloc<float>(ATTENTION_INPUTS * rows * width);
    dmessage = alloc<float>(ATTENTION_INPUTS * rows * width), dpair = alloc<float>(ATTENTION_INPUTS * rows * 2 * width);
    dwrite = alloc<Number>(rows * width), dturns = alloc<Number>(ATTENTION_INPUTS * rows * 2 * width), dlow = alloc<Number>(ATTENTION_INPUTS * rows * config.rank);
  }
  static unsigned warps(size_t items) { return cdiv(items, 8); }
  Sum sum(size_t rows, bool training) {
    const size_t size = rows * config.width;
    return {alloc<float>(size), alloc<float>(size), alloc<float>(rows), training ? alloc<float>(size) : nullptr};
  }
  Read read(int inputs, size_t rows, bool message) {
    const size_t items = inputs * rows, size = items * config.width, with_message = message ? 1 : 0;
    return {inputs, alloc<float>(items * MOST_SOURCES), alloc<float>(size), alloc<float>(items),
            alloc<float>(with_message * items * 2), alloc<float>(with_message * size), alloc<float>(with_message * items),
            alloc<Number>(with_message * 2 * size), alloc<Number>(with_message * items * config.rank),
            alloc<float>(with_message * 2 * size), alloc<float>(with_message * items), alloc<Number>(size)};
  }
  static Sources normals(const Sums& sums) {
    Sources sources{int(sums.size()), {}};
    for (size_t i = 0; i < sums.size(); ++i) sources.states[i] = sums[i]->normal;
    return sources;
  }
  static Gradients gradients(const Sums& sums) {
    Gradients result{};
    for (size_t i = 0; i < sums.size(); ++i) result.states[i] = sums[i]->gradient;
    return result;
  }
  static Sums with(Sums sums, const Sum* more) {
    if (more) sums.push_back(more);
    return sums;
  }

  /** The same product for `items` inputs, operand X of input i at X + i * step: C[M, N] = op(A)[M, K] op(B)[K, N] + beta C, summed in FP32. */
  void products(int items, bool ta, bool tb, int M, int N, int K, const Number* A, int lda, long long step_a, const Number* B, int ldb, long long step_b,
                void* C, cudaDataType type, int ldc, long long step_c, float beta) {
    float alpha = 1;
    CUBLAS(cublasGemmStridedBatchedEx(blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, TT, ldb, step_b, A, TT, lda,
                                      step_a, &beta, C, type, ldc, step_c, items, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }

  /** The inputs `first`, ... of a layer, from what the other blocks and its own made, and with a memory the previous pass. */
  void prepare(Read& read, int layer, int first, const Sums& sources, const Sums& memory, int rows) {
    const int width = config.width, rank = config.rank, inputs = read.inputs, items = inputs * rows;
    const float* depth_queries = this->master + layout.depth_queries[layer] + first * width;
    const bool message = !memory.empty();
    read_sources<<<warps(items), 256, 0, stream>>>(normals(sources), depth_queries, read.weights, read.mixed, message ? read.pair : read.input,
                                                   message ? 2 * width : width, read.inverse, inputs, rows, width, config.row_eps);
    if (!message) return;
    read_sources<<<warps(items), 256, 0, stream>>>(normals(memory), this->master + layout.message_queries[layer] + first * width, read.message_weights, read.message,
                                                   read.pair + width, 2 * width, read.inverse_message, inputs, rows, width, config.row_eps);
    const long long matrix = 2LL * width * rank;
    products(inputs, false, true, rows, rank, 2 * width, read.pair, 2 * width, 2LL * rows * width, this->w(layout.narrow[layer] + first * matrix), 2 * width, matrix,
             read.low, TT, rank, (long long)rows * rank, 0);
    products(inputs, false, true, rows, 2 * width, rank, read.low, rank, (long long)rows * rank, this->w(layout.widen[layer] + first * matrix), rank, matrix,
             read.turns, CUDA_R_32F, 2 * width, 2LL * rows * width, 0);
    mix_message<<<warps(items), 256, 0, stream>>>(read.mixed, read.message, read.turns, read.input, read.inverse_input, items, width, config.row_eps);
  }

  /** Its backward, from the inputs' gradient in dinput to the parameters and to the sources' gradients. The sources were read by the queries at `queries`. */
  void prepare_bwd(const Read& read, size_t queries, int layer, int first, const Sums& sources, const Sums& memory, int rows) {
    const int width = config.width, rank = config.rank, inputs = read.inputs, items = inputs * rows;
    const bool message = !memory.empty();
    const size_t shared = 8 * size_t(inputs) * width * sizeof(float);
    const unsigned blocks = std::min(warps(rows), 128u);
    if (message) {
      const long long matrix = 2LL * width * rank;
      mix_message_bwd<<<warps(items), 256, 0, stream>>>(dinput, read.mixed, read.message, read.turns, read.inverse_input, dmixed, dmessage, dturns, items, width);
      products(inputs, true, false, 2 * width, rank, rows, dturns, 2 * width, 2LL * rows * width, read.low, rank, (long long)rows * rank,
               this->g(layout.widen[layer] + first * matrix), CUDA_R_32F, rank, matrix, 1);
      products(inputs, false, false, rows, rank, 2 * width, dturns, 2 * width, 2LL * rows * width, this->w(layout.widen[layer] + first * matrix), rank, matrix,
               dlow, TT, rank, (long long)rows * rank, 0);
      products(inputs, true, false, rank, 2 * width, rows, dlow, rank, (long long)rows * rank, read.pair, 2 * width, 2LL * rows * width,
               this->g(layout.narrow[layer] + first * matrix), CUDA_R_32F, 2 * width, matrix, 1);
      products(inputs, false, false, rows, 2 * width, rank, dlow, rank, (long long)rows * rank, this->w(layout.narrow[layer] + first * matrix), 2 * width, matrix,
               dpair, CUDA_R_32F, 2 * width, 2LL * rows * width, 0);
      const size_t message_queries = layout.message_queries[layer] + first * width;
      read_sources_bwd<<<blocks, 256, shared, stream>>>(normals(memory), gradients(memory), this->master + message_queries, read.message_weights, read.message,
                                                        read.inverse_message, dpair + width, 2 * width, dmessage, false, this->g(message_queries), inputs, rows, width);
    }
    read_sources_bwd<<<blocks, 256, shared, stream>>>(normals(sources), gradients(sources), this->master + queries, read.weights, read.mixed, read.inverse, message ? dpair : dinput,
                                                      message ? 2 * width : width, dmixed, !message, this->g(queries), inputs, rows, width);
  }

  void run_layer(Visit& visit, int rows) {
    const int width = config.width, context = config.context, items = rows / context * config.heads, layer = visit.layer;
    const size_t hidden = size_t(rows) * config.ffn;
    Activations<Number>& kept = visit.kept;
    prepare(visit.attention, layer, 0, with(visit.completed, visit.partial), visit.memory, rows);
    products(ATTENTION_INPUTS, false, true, rows, width, width, visit.attention.input, width, (long long)rows * width, this->w(L.qkv[layer]), width, (long long)width * width,
             kept.qkv, TT, 3 * width, width, 0);
    this->prepare_qk(kept, layer, rows, context, 0);
    this->batched(false, true, context, context, D.dh, kept.Qp, TT, width, kept.Kp, TT, width, score_pointers, CUDA_R_32F, context, items);
    softmax_scores<<<warps(size_t(items) * context), 256, 0, stream>>>(scores, kept.P, items * context, context);
    this->batched(false, false, context, D.dh, context, kept.Pp, TT, context, kept.Vp, TT, 3 * width, kept.Op, TT, width, items);
    this->gemm(false, true, rows, width, width, kept.a, TT, width, this->w(L.out[layer]), TT, width, write, CUDA_R_32F, width, 0);
    Sum& middle = visit.after_attention;
    add_write<<<warps(rows), 256, 0, stream>>>(visit.partial ? visit.partial->raw : nullptr, write, middle.raw, middle.normal, middle.inverse, rows, width, config.row_eps);
    prepare(visit.feed_forward, layer, ATTENTION_INPUTS, with(visit.completed, &middle), visit.memory, rows);
    this->linear(visit.feed_forward.input, this->w(L.up[layer]), kept.u, rows, width, config.ffn);
    bounded_silu<<<cdiv(hidden, 256), 256, 0, stream>>>(kept.u, kept.s, hidden);
    this->gemm(false, true, rows, width, config.ffn, kept.s, TT, config.ffn, this->w(L.down[layer]), TT, config.ffn, write, CUDA_R_32F, width, 0);
    Sum& end = visit.after_feed_forward;
    add_write<<<warps(rows), 256, 0, stream>>>(middle.raw, write, end.raw, end.normal, end.inverse, rows, width, config.row_eps);
  }

  void run_layer_bwd(Visit& visit, int rows) {
    const int width = config.width, feed_forward = config.ffn, layer = visit.layer;
    const size_t hidden = size_t(rows) * feed_forward, queries = layout.depth_queries[layer];
    Activations<Number>& kept = visit.kept;
    const Sum &middle = visit.after_attention, &end = visit.after_feed_forward;
    add_write_bwd<<<warps(rows), 256, 0, stream>>>(end.gradient, end.normal, end.inverse, visit.last, running, dwrite, rows, width);
    this->linear_dw(dwrite, kept.s, this->g(L.down[layer]), rows, feed_forward, width);
    this->linear_dx(dwrite, this->w(L.down[layer]), ds, rows, feed_forward, width, 0);
    bounded_silu_bwd<<<cdiv(hidden, 256), 256, 0, stream>>>(ds, kept.u, hidden);
    this->linear_dw(ds, visit.feed_forward.input, this->g(L.up[layer]), rows, width, feed_forward);
    this->gemm(false, false, rows, width, feed_forward, ds, TT, feed_forward, this->w(L.up[layer]), TT, width, dinput, CUDA_R_32F, width, 0);
    prepare_bwd(visit.feed_forward, queries + ATTENTION_INPUTS * width, layer, ATTENTION_INPUTS, with(visit.completed, &middle), visit.memory, rows);
    add_write_bwd<<<warps(rows), 256, 0, stream>>>(middle.gradient, middle.normal, middle.inverse, false, running, dwrite, rows, width);
    this->linear_dw(dwrite, kept.a, this->g(L.out[layer]), rows, width, width);
    this->linear_dx(dwrite, this->w(L.out[layer]), da, rows, width, width, 0);
    this->attend_bwd(kept, rows);
    auto kernel = this->one_band() ? qk_bwd<Number, true> : qk_bwd<Number, false>;
    kernel<<<std::min(cdiv(size_t(rows) * config.heads * D.group, 256), 128u), 256, (D.dh / 2 + config.heads) * sizeof(float), stream>>>(
        kept.qkv, kept.rq, kept.rk, dqs, dkr, dqkv, cs, smt, this->master + L.gain[layer], this->g(L.offset), this->g(L.gain[layer]), rows, D);
    const long long square = (long long)width * width, all = (long long)rows * width;
    products(ATTENTION_INPUTS, true, false, width, width, rows, dqkv, 3 * width, width, visit.attention.input, width, all, this->g(L.qkv[layer]), CUDA_R_32F, width, square, 1);
    products(ATTENTION_INPUTS, false, false, rows, width, width, dqkv, 3 * width, width, this->w(L.qkv[layer]), width, square, dinput, CUDA_R_32F, width, all, 0);
    prepare_bwd(visit.attention, queries, layer, 0, with(visit.completed, visit.partial), visit.memory, rows);
  }

  /** The layers `first`, ... as one block: its sum starts empty and is returned as it stands. */
  const Sum* run_block(std::vector<Visit>& visits, int at, int first, int count, const Sums& completed, const Sums& memory, int rows) {
    const Sum* partial = nullptr;
    for (int i = 0; i < count; ++i) {
      Visit& visit = visits[at + i];
      visit.layer = first + i, visit.completed = completed, visit.memory = memory, visit.partial = partial, visit.last = i == count - 1;
      run_layer(visit, rows);
      tape.push_back(&visit);
      partial = &visit.after_feed_forward;
    }
    return partial;
  }

  /** The logits of every row and the loss of the windows in tokens and targets after `passes` passes. In training every
      visit keeps its buffers. `counted` divides the logits' gradient. */
  void run_passes(int rows, int passes, int counted, float* loss, bool training) {
    const int width = config.width, core = config.core();
    std::vector<Visit>& visits = training ? trained : scored;
    tape.clear();
    normalize_rows<<<warps(config.vocab), 256, 0, stream>>>(this->w(L.table), once, inverse_once, config.vocab, width, config.row_eps);
    normalize_rows<<<warps(config.vocab), 256, 0, stream>>>(once, twice, inverse_twice, config.vocab, width, config.row_eps);
    embed<<<cdiv(size_t(rows) * width, 256), 256, 0, stream>>>(twice, tokens, embedding.normal, rows, width);
    const Sum* prelude = run_block(visits, 0, 0, config.prelude, {&embedding}, {}, rows);
    const Sum *a = nullptr, *b = nullptr;
    Sums memory;
    for (int pass = 0; pass < passes; ++pass) {
      const int at = config.prelude + (training ? pass : pass % 2) * core;
      a = run_block(visits, at, config.prelude, config.core_a, {&embedding, prelude}, memory, rows);
      b = run_block(visits, at + config.core_a, config.prelude + config.core_a, config.core_b, {&embedding, prelude, a}, memory, rows);
      memory = {a, b};
      if (!training && after_pass) after_pass(pass + 1, *a, *b);
    }
    const Sum* coda = run_block(visits, int(visits.size()) - config.coda, config.prelude + core, config.coda, {&embedding, prelude, a, b}, {}, rows);
    read_out = {&embedding, prelude, a, b, coda};
    read_sources<<<warps(rows), 256, 0, stream>>>(normals(read_out), this->master + layout.output_query, readout.weights, readout.mixed, readout.input, width,
                                                  readout.inverse, 1, rows, width, config.row_eps);
    this->gemm(false, true, rows, classes, width, readout.input, TT, width, this->w(layout.classifier), TT, width, logits, CUDA_R_32F, classes, 0);
    cross_entropy<<<warps(rows), 256, 0, stream>>>(logits, targets, training ? dlogits : (Number*)nullptr, loss, rows, classes, counted);
  }

  /** The gradient of every parameter, through every pass: the tape of the last run_passes, read from its end. */
  void backward_passes(int rows) {
    const int width = config.width;
    const size_t size = size_t(rows) * width * sizeof(float);
    CUDA(cudaMemsetAsync(embedding.gradient, 0, size, stream));
    for (Visit* visit : tape)
      for (const Sum* sum : {&visit->after_attention, &visit->after_feed_forward}) CUDA(cudaMemsetAsync(sum->gradient, 0, size, stream));
    this->gemm(true, false, classes, width, rows, dlogits, TT, classes, readout.input, TT, width, this->g(layout.classifier), CUDA_R_32F, width, 1);
    this->gemm(false, false, rows, width, classes, dlogits, TT, classes, this->w(layout.classifier), TT, width, dinput, CUDA_R_32F, width, 0);
    prepare_bwd(readout, layout.output_query, 0, 0, read_out, {}, rows);
    for (auto visit = tape.rbegin(); visit != tape.rend(); ++visit) run_layer_bwd(**visit, rows);
    CUDA(cudaMemsetAsync(dtn, 0, size_t(config.vocab) * width * sizeof(float), stream));
    embed_bwd<<<cdiv(size_t(rows) * width, 256), 256, 0, stream>>>(embedding.gradient, tokens, dtn, rows, width);
    rms_bwd<<<warps(config.vocab), 256, 0, stream>>>(dtn, once, inverse_twice, donce, config.vocab, width, 1.f);
    rms_bwd<<<warps(config.vocab), 256, 0, stream>>>(donce, this->w(L.table), inverse_once, this->g(L.table), config.vocab, width, 1.f);
  }

  /** One AdamW update at `passes` passes on the windows that `draw` writes: capturable, all on the device. */
  template <typename Draw> void update_passes(Draw draw, int passes, int counted) {
    const int rows = train_windows * config.context;
    CUDA(cudaMemsetAsync(this->grad, 0, L.total * sizeof(float), stream));
    CUDA(cudaMemsetAsync(&state->loss, 0, sizeof(float), stream));
    draw();
    run_passes(rows, passes, counted, &state->loss, true);
    backward_passes(rows);
    this->optimize(counted);
    note_loss<<<1, 1, 0, stream>>>(state, counted, losses + 2 * passes);
  }
};

// ---- Scores and what the model does inside.

/** v3's score_passes: `windows` windows of one question each, from `seed`, answered after `passes` passes. */
template <typename Number> static Score score_passes(Recurrent<Number>& model, int windows, uint64_t seed, int passes, int only = -1) {
  CUDA(cudaMemsetAsync(&model.state->score, 0, sizeof(float), model.stream));
  CUDA(cudaMemsetAsync(model.counts, 0, 2 * (MOST_HOPS + 1) * sizeof(int), model.stream));
  for (int first = 0; first < windows; first += model.score_windows) {
    int count = std::min(model.score_windows, windows - first), rows = count * model.config.context;
    draw_questions<<<cdiv(count, 32), 32, 0, model.stream>>>(model.config.context, count, 1, model.order, false, seed, nullptr, nullptr, only, first,
                                                             model.hops, model.tokens, model.targets);
    model.run_passes(rows, passes, count, &model.state->score, false);
    count_answers<<<cdiv(rows, 256), 256, 0, model.stream>>>(model.logits, model.targets, model.hops, model.config.context, rows, model.counts);
  }
  double loss = model.read_state().score / double(windows);
  return {passes, loss, download(model.counts, 2 * (MOST_HOPS + 1)), {}};
}

/** How a state spreads over its channels, over the rows that hold a token: the means over rows of each row's mean,
    |mean|, variance, mean square and RMS; the RMS that 1%, 50% and 99% of the rows stay below; the largest entry. */
struct Spread {
  double mean = 0, mean_abs = 0, variance = 0, mean_square = 0, rms = 0, low = 0, median = 0, high = 0, largest = 0;
  Spread(const std::vector<float>& values, const std::vector<int>& tokens, int width) {
    std::vector<double> every;
    for (size_t row = 0; row < tokens.size(); ++row) {
      if (tokens[row] == PADDING) continue;
      double sum = 0, square = 0;
      for (int i = 0; i < width; ++i) {
        double value = values[row * width + i];
        sum += value, square += value * value, largest = std::max(largest, std::abs(value));
      }
      double center = sum / width, power = square / width;
      mean += center, mean_abs += std::abs(center), variance += power - center * center, mean_square += power, rms += std::sqrt(power);
      every.push_back(std::sqrt(power));
    }
    for (double* value : {&mean, &mean_abs, &variance, &mean_square, &rms}) *value /= double(every.size());
    std::sort(every.begin(), every.end());
    auto at = [&](double share) { return every[size_t(share * double(every.size() - 1) + 0.5)]; };
    low = at(0.01), median = at(0.5), high = at(0.99);
  }
};

/** The median RMS of A and of B after each pass, on one batch of validation windows. */
template <typename Number> static void print_states(Recurrent<Number>& model, int passes) {
  std::string lines[2];
  model.after_pass = [&](int, const auto& a, const auto& b) {
    CUDA(cudaStreamSynchronize(model.stream));
    const size_t rows = size_t(model.score_windows) * model.config.context;
    std::vector<int> tokens = download(model.tokens, rows);
    for (int block = 0; block < 2; ++block)
      lines[block] += " " + fixed(Spread(download(block ? b.raw : a.raw, rows * model.config.width), tokens, model.config.width).median);
  };
  score_passes(model, model.score_windows, VALID_SEED, passes);
  model.after_pass = nullptr;
  printf("             rms by pass, A%s  B%s\n", lines[0].c_str(), lines[1].c_str());
}

template <typename Number> static void test(Recurrent<Number>& model, const std::vector<int>& scored) {
  printf("test: %d questions of each hop count, each with tables of its own; a guess is right 0.2000 of the time\n", TEST_WINDOWS / MOST_HOPS);
  for (int passes : scored) {
    Score score = score_passes(model, TEST_WINDOWS, TEST_SEED, passes);
    print_score(score, false);
    printf("             right answers         ");
    for (int n = 1; n <= MOST_HOPS; ++n) printf(" %d/%d", score.counts[2 * n], score.counts[2 * n + 1]);
    printf("\n");
    print_states(model, passes);
  }
}

/** The RMS of each kind of matrix over the one it starts from; of Forget and Gain, which start at 0, and of the queries as it is. */
template <typename Number> static std::string sizes(const Recurrent<Number>& model) {
  const RecurrentConfig& c = model.config;
  const RecurrentLayout& layout = model.layout;
  std::vector<float> parameters = download(model.master, layout.total);
  auto rms = [&](const std::vector<size_t>& starts, size_t count, double initial) {
    double square = 0;
    size_t all = 0;
    for (size_t start : starts)
      for (size_t i = start; start && i < start + count; ++i) square += double(parameters[i]) * parameters[i], ++all;  // no gates or message queries at 0
    return fixed(std::sqrt(square / double(all)) / initial);
  };
  auto xavier = [](double outputs, double inputs) { return std::sqrt(2 / (outputs + inputs)); };
  size_t width = c.width, feed_forward = c.ffn, rank = c.rank;
  double square = 0;
  for (size_t i = 0; i < c.vocab * width; ++i) square += double(parameters[i]) * parameters[i];
  return "rms/init table " + fixed(std::sqrt(square / double(c.vocab))) + " qkv " + rms(layout.qkv, 3 * width * width, xavier(width, width)) + " out " +
         rms(layout.out, width * width, xavier(width, width)) + " up " + rms(layout.up, feed_forward * width, xavier(feed_forward, width)) + " down " +
         rms(layout.down, width * feed_forward, xavier(width, feed_forward)) + " narrow " + rms(layout.narrow, INPUTS * rank * 2 * width, xavier(rank, 2 * width)) +
         "  rms forget, gain " + rms(layout.widen, INPUTS * 2 * width * rank, 1) + " queries " + rms(layout.depth_queries, INPUTS * width, 1) + ", of messages " +
         rms(layout.message_queries, INPUTS * width, 1);
}

template <typename Number> static void describe(const Recurrent<Number>& model) {
  const RecurrentConfig& c = model.config;
  printf("layers %d + (%d + %d) a pass + %d, width %d, %d heads, feed-forward %d, gate rank %d: %zu parameters, bounded-silu with c = %g\n", c.prelude, c.core_a,
         c.core_b, c.coda, c.width, c.heads, c.ffn, c.rank, model.layout.total, SILU_BOUND);
  printf("thousands of multiply-adds a token, by passes");
  for (int passes : SCORED_PASSES) printf("  %d: %.0f", passes, multiply_adds(c, passes) / 1000);
  printf("\n");
}

/** v3's train_looped: the same windows, the same draws of R, the same bound on the hops, schedule and reports. */
template <typename Number> static void train_recurrent(const RecurrentConfig& config, Run run) {
  const int least = run.passes ? run.passes : 1, most = run.passes ? run.passes : MOST_PASSES;
  const std::vector<int> scored = run.passes ? std::vector<int>{run.passes} : SCORED_PASSES;
  Recurrent<Number> model(config, run.order, run.windows, SCORE_WINDOWS, most);
  model.load(initial_parameters(config, run.seed, std::is_same_v<Number, bf16>));
  describe(model);
  printf("%d windows of %d tokens, %d questions each, up to %d hops, %s, starts %s; %d to %d passes, rate %g, decay %g, %d updates, seed %llu\n", run.windows,
         config.context, run.questions, run.hops, run.order == ANSWER_FIRST ? "options and last table first" : "first table first",
         run.anywhere ? "anywhere" : "at the first table", least, most, config.rate, config.decay, config.updates, (unsigned long long)run.seed);
  int counted = run.windows * run.questions;
  auto draw = [&] {
    draw_questions<<<cdiv(run.windows, 32), 32, 0, model.stream>>>(config.context, run.windows, run.questions, run.order, run.anywhere, run.seed, model.state,
                                                                   model.bound, -1, 0, model.hops, model.tokens, model.targets);
  };
  int asked = 0;  // *model.bound, on the host
  auto start = std::chrono::steady_clock::now();
  model.update_passes(draw, passes_of(run, 1), counted);  // eager, so that cuBLAS picks its kernels before the captures
  std::array<cudaGraph_t, MOST_PASSES + 1> graphs{};
  std::array<cudaGraphExec_t, MOST_PASSES + 1> replays{};
  for (int passes = least; passes <= most; ++passes) {
    CUDA(cudaStreamBeginCapture(model.stream, cudaStreamCaptureModeGlobal));
    model.update_passes(draw, passes, counted);
    CUDA(cudaStreamEndCapture(model.stream, &graphs[passes]));
    CUDA(cudaGraphInstantiate(&replays[passes], graphs[passes], 0));
  }
  for (int step = 2; step <= config.updates; ++step) {
    CUDA(cudaGraphLaunch(replays[passes_of(run, step)], model.stream));
    if (step % EVERY == 0 && asked < run.hops) {
      Score score = score_passes(model, GATE_WINDOWS, VALID_SEED, most, asked);
      if (score.accuracy(asked, asked) >= LEARNED) {
        printf("%6d  %d hops: %.4f right after %d passes, next %d\n", step, asked, score.accuracy(asked, asked), most, asked + 1);
        ++asked;
        CUDA(cudaMemcpyAsync(model.bound, &asked, sizeof(int), cudaMemcpyHostToDevice, model.stream));
        CUDA(cudaStreamSynchronize(model.stream));
      }
    }
    if (step % REPORT_EVERY && step != config.updates) continue;
    CUDA(cudaStreamSynchronize(model.stream));
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::vector<double> losses = download(model.losses, 2 * (MOST_PASSES + 1));
    CUDA(cudaMemsetAsync(model.losses, 0, 2 * (MOST_PASSES + 1) * sizeof(double), model.stream));
    printf("%6d  train, by passes", step);
    for (int passes = least; passes <= most; ++passes) printf(" %.4f", losses[2 * passes] / losses[2 * passes + 1]);
    printf("  %s  %.1f s\n", sizes(model).c_str(), seconds);
    for (int passes : scored) print_score(score_passes(model, VALID_WINDOWS, VALID_SEED, passes), false);
    print_states(model, scored.back());
    fflush(stdout);
  }
  for (int passes = least; passes <= most; ++passes) {
    CUDA(cudaGraphExecDestroy(replays[passes]));
    CUDA(cudaGraphDestroy(graphs[passes]));
  }
  if (!run.save.empty()) write_vector(run.save, download(model.master, model.layout.total).data(), model.layout.total);
  test(model, scored);
}

// ---- (a / b + c) mod 97, as v3's `divide`: the same triples, halves, hidden pairs and draws for the same seed.

template <typename Number> static void train_recurrent_division(RecurrentConfig config, const Run& run) {
  config.vocab = config.classes = MODULUS, config.context = 3;
  const int least = run.passes ? run.passes : 1, most = run.passes ? run.passes : MOST_PASSES;
  const std::vector<int> scored = run.passes ? std::vector<int>{run.passes} : SCORED_PASSES;
  std::vector<std::array<int, 4>> triples = shuffled_triples(run.seed);
  const size_t half = triples.size() / 2, hidden = hide_pairs(triples, run.seed, run.hide_pairs), others = half - hidden;
  int *seen = alloc<int>(4 * triples.size()), *held = seen + 4 * half, *away = held + 4 * others, *hits = alloc<int>(1);
  CUDA(cudaMemcpy(seen, triples.data(), triples.size() * sizeof(triples[0]), cudaMemcpyHostToDevice));
  Recurrent<Number> model(config, run.order, run.windows, DIVIDE_SCORE_WINDOWS, most);
  model.load(initial_parameters(config, run.seed, std::is_same_v<Number, bf16>));
  describe(model);
  printf("(a / b + c) mod %d: %zu triples, %zu in each half, %d pairs (a / b, c) hidden whole: %zu triples, not among the held-out ones\n", MODULUS, triples.size(), half,
         run.hide_pairs, hidden);
  printf("%d windows an update, %d to %d passes, rate %g, decay %g, %d updates, seed %llu\n", run.windows, least, most, config.rate, config.decay, config.updates,
         (unsigned long long)run.seed);
  auto draw = [&] {
    triple_windows<<<cdiv(run.windows, 256), 256, 0, model.stream>>>(seen, half, run.windows, run.seed, model.state, 0, 0, model.tokens, model.targets);
  };
  auto start = std::chrono::steady_clock::now();
  model.update_passes(draw, passes_of(run, 1), run.windows);  // eager, so that cuBLAS picks its kernels before the captures
  std::array<cudaGraph_t, MOST_PASSES + 1> graphs{};
  std::array<cudaGraphExec_t, MOST_PASSES + 1> replays{};
  for (int passes = least; passes <= most; ++passes) {
    CUDA(cudaStreamBeginCapture(model.stream, cudaStreamCaptureModeGlobal));
    model.update_passes(draw, passes, run.windows);
    CUDA(cudaStreamEndCapture(model.stream, &graphs[passes]));
    CUDA(cudaGraphInstantiate(&replays[passes], graphs[passes], 0));
  }
  struct Part { const char* name; const int* data; size_t count; };
  std::vector<Part> parts = {{"seen", seen, half}, {"held-out", held, others}};
  if (hidden) parts.push_back({"hidden pairs", away, hidden});
  auto report = [&](size_t most_triples) {  // returns the share of held-out triples answered at the most passes of training
    double answered = 0;
    for (int passes : scored) {
      printf("  passes %2d", passes);
      for (const Part& part : parts) {
        auto [loss, share] = score_triples(model, part.data, std::min(most_triples, part.count), passes, hits);
        printf("  %s %.4f right %.6f", part.name, loss, share);
        if (part.data == held && passes == most) answered = share;
      }
      printf("\n");
    }
    return answered;
  };
  std::array<std::pair<double, int>, 3> marks = {{{0.5, 0}, {0.9, 0}, {0.99, 0}}};  // the first report to answer such a share of held-out triples
  for (int step = 2; step <= config.updates; ++step) {
    CUDA(cudaGraphLaunch(replays[passes_of(run, step)], model.stream));
    if (step % DIVISION_REPORT_EVERY && step != config.updates) continue;
    CUDA(cudaStreamSynchronize(model.stream));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const std::vector<double> losses = download(model.losses, 2 * (MOST_PASSES + 1));
    CUDA(cudaMemsetAsync(model.losses, 0, 2 * (MOST_PASSES + 1) * sizeof(double), model.stream));
    printf("%6d  train, by passes", step);
    for (int passes = least; passes <= most; ++passes) printf(" %.4f", losses[2 * passes] / losses[2 * passes + 1]);
    printf("  %s  %.1f s\n", sizes(model).c_str(), seconds);
    const double answered = report(DIVIDE_SAMPLE);
    for (auto& [share, update] : marks)
      if (!update && answered >= share) update = step;
    fflush(stdout);
  }
  for (int passes = least; passes <= most; ++passes) {
    CUDA(cudaGraphExecDestroy(replays[passes]));
    CUDA(cudaGraphDestroy(graphs[passes]));
  }
  if (!run.save.empty()) write_vector(run.save, download(model.master, model.layout.total).data(), model.layout.total);
  printf("test: every triple of each part\n");
  report(triples.size());
  for (auto [share, update] : marks)
    if (update) printf("held-out %.2f first at update %d, after %d passes\n", share, update, most);
    else printf("held-out %.2f never\n", share);
}

template <typename Number> static void load_from(Recurrent<Number>& model, const std::string& path) {
  std::vector<float> parameters = read_vector<float>(path);
  if (parameters.size() != model.layout.total) {
    fprintf(stderr, "%s holds %zu values, not the %zu of this shape\n", path.c_str(), parameters.size(), model.layout.total);
    exit(1);
  }
  model.load(parameters);
}

template <typename Number> static void evaluate(const RecurrentConfig& config, Order order, const std::string& path) {
  Recurrent<Number> model(config, order, 1, SCORE_WINDOWS, 1);
  load_from(model, path);
  describe(model);
  test(model, SCORED_PASSES);
}

/** One training batch at `passes` passes, forward and backward without an update, seen from inside: for every pass the spread
    of A and B and the gradient of the loss by their normalized rows; for every read the mean weight of each source; for every
    gate its keep = 1 - tanh f, its gain = tanh g and how much of the mixture is the message. */
template <typename Number> static void inspect(const RecurrentConfig& config, const std::string& path, int passes) {
  constexpr int WINDOWS = 64;
  Recurrent<Number> model(config, ANSWER_FIRST, WINDOWS, 1, passes);
  load_from(model, path);
  describe(model);
  const int rows = WINDOWS * config.context, width = config.width;
  draw_questions<<<cdiv(WINDOWS, 32), 32, 0, model.stream>>>(config.context, WINDOWS, 1, ANSWER_FIRST, false, VALID_SEED, nullptr, nullptr, -1, 0, model.hops,
                                                             model.tokens, model.targets);
  CUDA(cudaMemsetAsync(model.grad, 0, model.layout.total * sizeof(float), model.stream));
  CUDA(cudaMemsetAsync(&model.state->loss, 0, sizeof(float), model.stream));
  model.run_passes(rows, passes, WINDOWS, &model.state->loss, true);
  model.backward_passes(rows);
  printf("%d questions of 1 to %d hops after %d passes: loss %.4f\n", WINDOWS, MOST_HOPS, passes, model.read_state().loss / WINDOWS);
  std::vector<int> tokens = download(model.tokens, rows);
  auto pass_of = [&](size_t at) { return int(at - config.prelude) / config.core() + 1; };
  auto name_of = [&](size_t at) {
    const int layer = model.tape[at]->layer;
    if (!config.recurrent(layer)) return std::string(layer < config.prelude ? "prelude" : "coda");
    return std::string(layer < config.prelude + config.core_a ? "A" : "B") + std::to_string(pass_of(at));
  };
  printf("\nstate     mean |mean|  variance  mean square  rms  its 1%%, 50%%, 99%%  largest  norm of the gradient by its normalized rows\n");
  for (size_t at = 0; at < model.tape.size(); ++at) {
    if (!model.tape[at]->last) continue;
    const auto& sum = model.tape[at]->after_feed_forward;
    Spread spread(download(sum.raw, size_t(rows) * width), tokens, width);
    double square = 0;
    for (float value : download(sum.gradient, size_t(rows) * width)) square += double(value) * value;
    printf("%-8s %7.4f %.4f  %8.4f  %8.4f  %7.4f  %.4f %.4f %.4f  %8.3f  %.3e\n", name_of(at).c_str(), spread.mean, spread.mean_abs, spread.variance, spread.mean_square,
           spread.rms, spread.low, spread.median, spread.high, spread.largest, std::sqrt(square));
  }
  auto mean_weights = [&](const float* weights, int item_offset, int sources) {
    std::vector<float> all = download(weights + size_t(item_offset) * rows * sources, size_t(rows) * sources);
    std::vector<double> sums(sources);
    size_t counted = 0;
    for (int row = 0; row < rows; ++row) {
      if (tokens[row] == PADDING) continue;
      ++counted;
      for (int source = 0; source < sources; ++source) sums[source] += all[size_t(row) * sources + source];
    }
    std::string text;
    for (double sum : sums) text += " " + fixed(sum / double(counted));
    return text;
  };
  printf("\nmean weights of the sources, E, prelude, then the blocks of the pass and the block's own sum; of the memory, A and B\n");
  for (size_t at = 0; at < model.tape.size(); ++at)
    for (int input = 0; input < INPUTS; ++input) {
      const auto& visit = *model.tape[at];
      const auto& read = input < ATTENTION_INPUTS ? visit.attention : visit.feed_forward;
      const int sources = int(visit.completed.size()) + (input < ATTENTION_INPUTS ? visit.partial != nullptr : 1), offset = input % ATTENTION_INPUTS;
      printf("%-8s layer %d %-3s %s", name_of(at).c_str(), visit.layer, INPUT_NAMES[input], mean_weights(read.weights, offset, sources).c_str());
      if (!visit.memory.empty()) printf("   memory%s", mean_weights(read.message_weights, offset, 2).c_str());
      printf("\n");
    }
  printf("output            %s\n", mean_weights(model.readout.weights, 0, int(model.read_out.size())).c_str());
  printf("\ngate               keep mean, std   gain mean, |mean|, std   rms of keep x, gain m, their sum   the message's share   cosine of x and m\n");
  for (size_t at = 0; at < model.tape.size(); ++at)
    for (int input = 0; input < INPUTS; ++input) {
      const auto& visit = *model.tape[at];
      if (visit.memory.empty()) continue;
      const auto& read = input < ATTENTION_INPUTS ? visit.attention : visit.feed_forward;
      const size_t offset = size_t(input % ATTENTION_INPUTS) * rows * width, size = size_t(rows) * width;
      std::vector<float> x = download(read.mixed + offset, size), m = download(read.message + offset, size), turns = download(read.turns + 2 * offset, 2 * size);
      double sums[8] = {}, cosine = 0;  // keep, keep^2, gain, |gain|, gain^2, and the squares of the two parts and of the mixture
      size_t counted = 0;
      for (int row = 0; row < rows; ++row) {
        if (tokens[row] == PADDING) continue;
        ++counted;
        double product = 0, size_x = 0, size_m = 0;
        for (int i = 0; i < width; ++i) {
          const size_t here = size_t(row) * width + i;
          const double keep = 1 - std::tanh(double(turns[2 * size_t(row) * width + i])), gain = std::tanh(double(turns[2 * size_t(row) * width + width + i]));
          const double current = keep * x[here], past = gain * m[here];
          sums[0] += keep, sums[1] += keep * keep, sums[2] += gain, sums[3] += std::abs(gain), sums[4] += gain * gain;
          sums[5] += current * current, sums[6] += past * past, sums[7] += (current + past) * (current + past);
          product += double(x[here]) * m[here], size_x += double(x[here]) * x[here], size_m += double(m[here]) * m[here];
        }
        cosine += product / std::sqrt(size_x * size_m);
      }
      for (double& sum : sums) sum /= double(counted) * width;
      const double current = std::sqrt(sums[5]), past = std::sqrt(sums[6]);
      printf("%-8s layer %d %-3s  %.4f %.4f   %7.4f %.4f %.4f   %.4f %.4f %.4f   %.4f   %7.4f\n", name_of(at).c_str(), visit.layer, INPUT_NAMES[input], sums[0],
             std::sqrt(std::max(0.0, sums[1] - sums[0] * sums[0])), sums[2], sums[3], std::sqrt(std::max(0.0, sums[4] - sums[2] * sums[2])), current, past, std::sqrt(sums[7]),
             past / (current + past + 1e-6), cosine / double(counted));
    }
}

// ---- The checks.

/** The model in float64 on the host, written from its definition and index by index: one vector a token. */
struct ExactRecurrent {
  using Rows = std::vector<std::vector<double>>;
  RecurrentConfig config;
  RecurrentLayout layout;
  std::vector<double> parameters;

  std::vector<double> normalized(std::vector<double> x) const {
    Reference::normalize(x.data(), int(x.size()), config.row_eps);
    return x;
  }
  /** W x, W of `outputs` rows at `at`. */
  std::vector<double> apply(size_t at, const std::vector<double>& x, int outputs) const {
    std::vector<double> y(outputs, 0.0);
    for (int i = 0; i < outputs; ++i)
      for (size_t j = 0; j < x.size(); ++j) y[i] += parameters[at + i * x.size() + j] * x[j];
    return y;
  }
  /** The read of token t's sources by the query at `query`. */
  std::vector<double> read(const std::vector<const Rows*>& sources, int t, size_t query) const {
    const int width = config.width;
    std::vector<std::vector<double>> states;
    std::vector<double> scores, result(width, 0.0);
    double sum = 0;
    for (const Rows* source : sources) {
      states.push_back(normalized((*source)[t]));
      double score = 0;
      for (int i = 0; i < width; ++i) score += states.back()[i] * parameters[query + i];
      scores.push_back(std::exp(score / std::sqrt(double(width)))), sum += scores.back();
    }
    for (size_t source = 0; source < states.size(); ++source)
      for (int i = 0; i < width; ++i) result[i] += scores[source] / sum * states[source][i];
    return result;
  }
  std::vector<double> prepare(int layer, int input, const std::vector<const Rows*>& sources, const std::vector<const Rows*>& memory, int t) const {
    const int width = config.width, rank = config.rank;
    std::vector<double> x = read(sources, t, layout.depth_queries[layer] + input * width);
    if (!memory.empty()) {
      std::vector<double> m = read(memory, t, layout.message_queries[layer] + input * width), pair = normalized(x), tail = normalized(m);
      pair.insert(pair.end(), tail.begin(), tail.end());
      std::vector<double> z = apply(layout.narrow[layer] + size_t(input) * rank * 2 * width, pair, rank);
      std::vector<double> turns = apply(layout.widen[layer] + size_t(input) * rank * 2 * width, z, 2 * width);
      for (int i = 0; i < width; ++i) x[i] = (1 - std::tanh(turns[i])) * x[i] + std::tanh(turns[width + i]) * m[i];
    }
    return normalized(x);
  }
  Rows attention(int layer, const std::vector<const Rows*>& sources, const std::vector<const Rows*>& memory) const {
    const int width = config.width, heads = config.heads, head_width = width / heads, bands = head_width / 2, context = config.context;
    Rows projected[ATTENTION_INPUTS], result(context);
    for (int input = 0; input < ATTENTION_INPUTS; ++input)
      for (int t = 0; t < context; ++t) {
        projected[input].push_back(apply(layout.qkv[layer] + size_t(input) * width * width, prepare(layer, input, sources, memory, t), width));
        for (int head = 0; input < 2 && head < heads; ++head) {
          double* part = projected[input][t].data() + head * head_width;
          Reference::normalize(part, head_width, config.qk_eps);
          for (int band = 0; band < bands; ++band) {
            double angle = t * std::pow(double(config.rotary_base), -2.0 * band / head_width) * std::exp(parameters[layout.offset + band]);
            double first = part[band], second = part[band + bands];
            part[band] = first * std::cos(angle) - second * std::sin(angle), part[band + bands] = second * std::cos(angle) + first * std::sin(angle);
          }
        }
      }
    for (int t = 0; t < context; ++t) {
      std::vector<double> mixed(width, 0.0);
      for (int head = 0; head < heads; ++head) {
        double factor = parameters[layout.gain[layer] + head] * std::log(t + std::exp(1.0)) / std::sqrt(double(head_width)), sum = 0, largest = -INFINITY;
        std::vector<double> weights(t + 1, 0.0);
        for (int key = 0; key <= t; ++key) {
          for (int i = head * head_width; i < (head + 1) * head_width; ++i) weights[key] += factor * projected[0][t][i] * projected[1][key][i];
          largest = std::max(largest, weights[key]);
        }
        for (double& weight : weights) weight = std::exp(weight - largest), sum += weight;
        for (int key = 0; key <= t; ++key)
          for (int i = head * head_width; i < (head + 1) * head_width; ++i) mixed[i] += weights[key] / sum * projected[2][key][i];
      }
      result[t] = apply(layout.out[layer], mixed, width);
    }
    return result;
  }
  Rows feed_forward(int layer, const std::vector<const Rows*>& sources, const std::vector<const Rows*>& memory) const {
    Rows result(config.context);
    for (int t = 0; t < config.context; ++t) {
      std::vector<double> hidden = apply(layout.up[layer], prepare(layer, ATTENTION_INPUTS, sources, memory, t), config.ffn);
      for (double& x : hidden) x = SILU_BOUND * std::tanh(x / SILU_BOUND) / (1 + std::exp(-x));
      result[t] = apply(layout.down[layer], hidden, config.width);
    }
    return result;
  }
  Rows block(int first, int count, const std::vector<const Rows*>& completed, const std::vector<const Rows*>& memory) const {
    Rows partial;
    auto add = [&](const Rows& write) {
      if (partial.empty()) { partial = write; return; }
      for (size_t t = 0; t < write.size(); ++t)
        for (size_t i = 0; i < write[t].size(); ++i) partial[t][i] += write[t][i];
    };
    for (int layer = first; layer < first + count; ++layer) {
      std::vector<const Rows*> sources = completed;
      if (!partial.empty()) sources.push_back(&partial);
      add(attention(layer, sources, memory));
      sources = completed, sources.push_back(&partial);
      add(feed_forward(layer, sources, memory));
    }
    return partial;
  }
  /** The mean loss over the targets; on request every row's logits. */
  double loss(const std::vector<int>& tokens, const std::vector<int>& targets, int passes, std::vector<double>* logits = nullptr) const {
    const int width = config.width, context = config.context, core_b = config.prelude + config.core_a;
    double total = 0;
    int answers = 0;
    if (logits) logits->clear();
    for (size_t window = 0; window < tokens.size() / context; ++window) {
      Rows embedding;
      for (int t = 0; t < context; ++t) {
        auto row = parameters.begin() + size_t(tokens[window * context + t]) * width;
        embedding.push_back(normalized(std::vector<double>(row, row + width)));
      }
      const Rows prelude = block(0, config.prelude, {&embedding}, {});
      Rows a, b;
      for (int pass = 0; pass < passes; ++pass) {
        const Rows before_a = a, before_b = b;
        const std::vector<const Rows*> memory = pass ? std::vector<const Rows*>{&before_a, &before_b} : std::vector<const Rows*>{};
        Rows next_a = block(config.prelude, config.core_a, {&embedding, &prelude}, memory);
        b = block(core_b, config.core_b, {&embedding, &prelude, &next_a}, memory);
        a = next_a;
      }
      const Rows coda = block(config.prelude + config.core(), config.coda, {&embedding, &prelude, &a, &b}, {});
      for (int t = 0; t < context; ++t) {
        std::vector<double> scores = apply(layout.classifier, normalized(read({&embedding, &prelude, &a, &b, &coda}, t, layout.output_query)), config.classes);
        double sum = 0;
        for (double score : scores) sum += std::exp(score);
        if (logits) logits->insert(logits->end(), scores.begin(), scores.end());
        const int target = targets[window * context + t];
        if (target >= 0) total += std::log(sum) - scores[target], ++answers;
      }
    }
    return total / answers;
  }
  /** Every parameter's gradient of the loss, by central differences in float64, over the host's threads. */
  std::vector<double> gradient(const std::vector<int>& tokens, const std::vector<int>& targets, int passes) const {
    constexpr double STEP = 1e-5;
    std::vector<double> result(parameters.size());
    size_t workers = std::max(1u, std::thread::hardware_concurrency() / 2);
    std::vector<std::thread> threads;
    for (size_t worker = 0; worker < workers; ++worker)
      threads.emplace_back([&, worker] {
        ExactRecurrent moved = *this;
        for (size_t i = worker; i < parameters.size(); i += workers) {
          moved.parameters[i] = parameters[i] + STEP;
          double above = moved.loss(tokens, targets, passes);
          moved.parameters[i] = parameters[i] - STEP;
          result[i] = (above - moved.loss(tokens, targets, passes)) / (2 * STEP);
          moved.parameters[i] = parameters[i];
        }
      });
    for (std::thread& thread : threads) thread.join();
    return result;
  }
};

static int failures = 0;
static void expect(bool holds, const char* what) {
  if (!holds) ++failures;
  printf("%s  %s\n", holds ? "ok    " : "FAILED", what);
}

/** Parameters with every part off its initial value, so that gates, queries, offsets and gains all act: Forget and Gain are N(0, gates^2). */
static std::vector<float> stirred_parameters(const RecurrentConfig& config, bool bf16_values, double gates) {
  RecurrentLayout layout(config);
  std::vector<float> parameters = initial_parameters(config, 0, bf16_values);
  std::mt19937_64 random(1);
  std::normal_distribution<double> normal(0, 1);
  const size_t width = config.width;
  for (int layer = 0; layer < config.layers; ++layer) {
    for (size_t i = 0; config.recurrent(layer) && i < INPUTS * 2 * width * config.rank; ++i) {
      float value = float(gates * normal(random));
      parameters[layout.widen[layer] + i] = bf16_values ? __bfloat162float(__float2bfloat16(value)) : value;
    }
    for (int head = 0; head < config.heads; ++head) parameters[layout.gain[layer] + head] = float(std::uniform_real_distribution<double>(0.5, 2)(random));
  }
  for (size_t i = layout.offset; i < layout.gain[0]; ++i) parameters[i] = float(0.3 * normal(random));
  for (size_t i = layout.depth_queries[0]; i < layout.total; ++i) parameters[i] = float(normal(random));
  return parameters;
}

/** The logits, the loss and every gradient against the float64 model. The gates are N(0, 0.1^2): at N(0, 0.5^2) and 3 passes the
    loss bends so sharply that its differences at steps 1e-5 and 1e-6 are 6% apart, and no reference is left. `division`: on triples
    of (a / b + c) mod 97 and its 97 answers, not on questions. */
template <typename Number> static void check_gradients(RecurrentConfig config, const std::vector<int>& every_passes, bool division = false) {
  config.width = 16, config.heads = 2, config.ffn = 24, config.rank = 6, config.layers = config.prelude + config.core() + config.coda;
  const int WINDOWS = division ? 6 : 2, QUESTIONS = division ? 1 : 2, HOPS_HERE = 1;
  config.context = division ? 3 : TOKENS_OF_OPTIONS + HOPS_HERE * TOKENS_OF_TABLE + QUESTIONS * TOKENS_OF_QUESTION;
  if (division) config.vocab = config.classes = MODULUS;
  const int rows = WINDOWS * config.context, counted = WINDOWS * QUESTIONS;
  constexpr bool rounded = std::is_same_v<Number, bf16>;
  std::vector<int> tokens(rows), targets(rows);
  const std::vector<std::array<int, 4>> triples = division ? shuffled_triples(0) : std::vector<std::array<int, 4>>();
  for (int window = 0; window < WINDOWS; ++window)
    if (division) std::copy_n(triples[window].begin(), 3, &tokens[3 * window]), targets[3 * window] = targets[3 * window + 1] = -1, targets[3 * window + 2] = triples[window][3];
    else write_window(mix64(window), HOPS_HERE, QUESTIONS, config.context, ANSWER_FIRST, true, &tokens[window * config.context], &targets[window * config.context]);
  Recurrent<Number> model(config, ANSWER_FIRST, WINDOWS, WINDOWS);
  const RecurrentLayout& layout = model.layout;
  std::vector<float> parameters = stirred_parameters(config, rounded, 0.1);
  model.load(parameters);
  ExactRecurrent exact{config, layout, std::vector<double>(parameters.begin(), parameters.end())};
  CUDA(cudaMemcpy(model.tokens, tokens.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(model.targets, targets.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
  const size_t width = config.width;
  std::vector<std::pair<std::string, std::pair<size_t, size_t>>> parts = {
      {"table", {layout.table, config.vocab * width}}, {"classifier", {layout.classifier, config.classes * width}}, {"offsets", {layout.offset, width / config.heads / 2}}, {"output query", {layout.output_query, width}}};
  for (int layer = 0; layer < config.layers; ++layer) {
    std::string suffix = " of layer " + std::to_string(layer);
    parts.push_back({"qkv" + suffix, {layout.qkv[layer], 3 * width * width}}), parts.push_back({"out" + suffix, {layout.out[layer], width * width}});
    parts.push_back({"up" + suffix, {layout.up[layer], config.ffn * width}}), parts.push_back({"down" + suffix, {layout.down[layer], width * config.ffn}});
    parts.push_back({"gains" + suffix, {layout.gain[layer], size_t(config.heads)}}), parts.push_back({"depth queries" + suffix, {layout.depth_queries[layer], INPUTS * width}});
    if (!config.recurrent(layer)) continue;
    parts.push_back({"narrow" + suffix, {layout.narrow[layer], INPUTS * 2 * width * config.rank}}), parts.push_back({"widen" + suffix, {layout.widen[layer], INPUTS * 2 * width * config.rank}});
    parts.push_back({"message queries" + suffix, {layout.message_queries[layer], INPUTS * width}});
  }
  size_t covered = 0;
  for (const auto& part : parts) covered += part.second.second;
  expect(covered == layout.total, "the parts below are all parameters");
  for (int passes : every_passes) {
    std::vector<double> exact_logits;
    const double exact_loss = exact.loss(tokens, targets, passes, &exact_logits);
    const std::vector<double> exact_gradient = exact.gradient(tokens, targets, passes);
    CUDA(cudaMemsetAsync(model.grad, 0, layout.total * sizeof(float), model.stream));
    CUDA(cudaMemsetAsync(&model.state->loss, 0, sizeof(float), model.stream));
    model.run_passes(rows, passes, counted, &model.state->loss, true);
    model.backward_passes(rows);
    const double loss = model.read_state().loss / counted;
    const std::vector<float> logits = download(model.logits, size_t(rows) * config.classes), gradient = download(model.grad, layout.total);
    model.run_passes(rows, passes, counted, &model.state->score, false);
    CUDA(cudaStreamSynchronize(model.stream));
    const bool same = logits == download(model.logits, size_t(rows) * config.classes);
    std::vector<std::pair<double, std::string>> errors;
    size_t zero = 0;
    for (const auto& [label, range] : parts) {
      double size = 0, size_here = 0;
      for (size_t i = range.first; i < range.first + range.second; ++i) size += std::abs(exact_gradient[i]), size_here += std::abs(gradient[i]);
      if (size < 1e-9 * double(range.second)) {  // such as the gates' at one pass: zero up to the rounding of the differences
        zero += size_here == 0;
        continue;
      }
      errors.push_back({relative_error(gradient, exact_gradient, range.first, range.second), label});
    }
    std::sort(errors.begin(), errors.end());
    printf("%s%s, layers %d + (%d + %d) + %d, %d passes: logits %.1e, loss %.1e, gradients %.1e at the median and %.1e at worst (%s) of %zu parts, %zu more are zero in both\n",
           rounded ? "BF16" : "FP32", division ? ", (a / b + c) mod 97" : "", config.prelude, config.core_a, config.core_b, config.coda, passes, relative_error(logits, exact_logits, 0, exact_logits.size()),
           std::abs(loss / exact_loss - 1), errors[errors.size() / 2].first, errors.back().first, errors.back().second.c_str(), errors.size(), zero);
    expect(errors.size() + zero == parts.size(), "every part is compared");
    expect(same, "scoring's logits are training's, bit for bit");
    if (!rounded) expect(errors.back().first < 1e-3 && relative_error(logits, exact_logits, 0, exact_logits.size()) < 1e-5, "FP32 agrees with float64");
  }
}

/** bounded-silu with c = 6 and its derivative, as the device computes them in FP32, on 65,537 points of [-32, 32]. */
static void check_activation() {
  constexpr int POINTS = 65537;
  std::vector<float> x(POINTS), ones(POINTS, 1.f);
  for (int i = 0; i < POINTS; ++i) x[i] = float(-32 + 64.0 * i / (POINTS - 1));
  float *input = alloc<float>(POINTS), *output = alloc<float>(POINTS), *slope = alloc<float>(POINTS);
  auto run = [&](const std::vector<float>& points) {
    CUDA(cudaMemcpy(input, points.data(), points.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(slope, ones.data(), points.size() * sizeof(float), cudaMemcpyHostToDevice));
    bounded_silu<<<cdiv(points.size(), 256), 256>>>(input, output, points.size());
    bounded_silu_bwd<<<cdiv(points.size(), 256), 256>>>(slope, input, points.size());
    CUDA(cudaDeviceSynchronize());
    return std::make_pair(download(output, points.size()), download(slope, points.size()));
  };
  auto [y, dy] = run(x);
  double largest = 0, steepest = 0;
  bool finite = true;
  for (int i = 0; i < POINTS; ++i) largest = std::max(largest, std::abs(double(y[i]))), steepest = std::max(steepest, std::abs(double(dy[i]))), finite &= std::isfinite(y[i]) && std::isfinite(dy[i]);
  expect(SILU_BOUND == 6 && finite && largest <= 6, "|f| stays within c = 6 and is finite");
  expect(std::abs(y[POINTS / 2]) < 1e-7 && std::abs(dy[POINTS / 2] - 0.5) < 1e-7, "f(0) = 0 and f'(0) = 1/2");
  expect(std::abs(steepest - 0.998160692) < 2e-6, "the steepest slope is 0.998160692");
  const std::vector<float> points = {-6.f, -2.f, 0.f, 1.776513f, 3.f, 6.f};
  std::vector<float> above = points, below = points;
  for (size_t i = 0; i < points.size(); ++i) above[i] += 0.01f, below[i] -= 0.01f;
  std::vector<float> up = run(above).first, down = run(below).first, slopes = run(points).second;
  double worst = 0;
  for (size_t i = 0; i < points.size(); ++i) worst = std::max(worst, std::abs((double(up[i]) - down[i]) / (double(above[i]) - below[i]) - slopes[i]));
  expect(worst < 1e-4, "f' is f's centered difference to 1e-4");
}

/** What holds by the model's construction, at the shape of training, on windows of 10 tables. */
template <typename Number> static void check_identities() {
  RecurrentConfig config;
  config.context = context_for(MOST_HOPS, 1);
  constexpr int WINDOWS = 16;
  const int rows = WINDOWS * config.context;
  const size_t size = size_t(rows) * config.width;
  Recurrent<Number> model(config, ANSWER_FIRST, 1, WINDOWS, 1);
  printf("%s, the shape of training\n", std::is_same_v<Number, bf16> ? "BF16" : "FP32");
  draw_questions<<<1, 32, 0, model.stream>>>(config.context, WINDOWS, 1, ANSWER_FIRST, false, VALID_SEED, nullptr, nullptr, MOST_HOPS, 0, model.hops, model.tokens, model.targets);
  auto answer = [&](int passes, std::vector<std::vector<float>>* states = nullptr) {
    if (states)
      model.after_pass = [&, states](int, const auto& a, const auto& b) {
        CUDA(cudaStreamSynchronize(model.stream));
        states->push_back(download(a.raw, size)), states->push_back(download(b.raw, size));
      };
    model.run_passes(rows, passes, WINDOWS, &model.state->score, false);
    model.after_pass = nullptr;
    CUDA(cudaStreamSynchronize(model.stream));
    return download(model.logits, size_t(rows) * LETTERS);
  };
  auto finite = [](const std::vector<float>& values) { return std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }); };
  model.load(initial_parameters(config, 0, std::is_same_v<Number, bf16>));
  const std::vector<float> first = answer(1);
  expect(first == answer(2) && first == answer(5), "before training 1, 2 and 5 passes give the same logits, bit for bit");
  model.load(stirred_parameters(config, std::is_same_v<Number, bf16>, 0.5));
  std::vector<std::vector<float>> two, ten;
  const std::vector<float> after_two = answer(2, &two);
  answer(10, &ten);
  expect(two.size() == 4 && ten.size() == 20 && std::equal(two.begin(), two.end(), ten.begin()), "with gates open, the first 2 passes of 10 are those of 2, bit for bit");
  expect(after_two != answer(1), "with gates open, the second pass changes the logits");
  for (int passes : {1, 2, 3, 5, 10, 20}) {
    std::vector<std::vector<float>> states;
    bool good = finite(answer(passes, &states)) && int(states.size()) == 2 * passes;
    for (const std::vector<float>& state : states) good &= finite(state);
    expect(good, ("logits and states are finite at " + std::to_string(passes) + " passes").c_str());
  }
  const std::vector<float> original = answer(5);
  const std::vector<int> tokens = download(model.tokens, rows);
  bool causal = true, later = true;
  for (int split : {1, config.context / 2, config.context - 1}) {
    std::vector<int> changed = tokens;
    for (int row = 0; row < rows; ++row)
      if (row % config.context >= split) changed[row] = (changed[row] + 1) % VOCABULARY;
    CUDA(cudaMemcpy(model.tokens, changed.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    const std::vector<float> moved = answer(5);
    bool any = false;
    for (size_t i = 0; i < moved.size(); ++i) {
      const bool equal = moved[i] == original[i];
      if (int(i / LETTERS) % config.context < split) causal &= equal;
      else any |= !equal;
    }
    later &= any;
  }
  expect(causal, "changing later tokens leaves the logits before them, bit for bit");
  expect(later, "and changes those after them");
}

int main(int count, char** values) {
  std::vector<std::string> arguments(values + 1, values + count);
  std::string mode = arguments.empty() ? "" : arguments[0];
  bool exact = false;
  RecurrentConfig config;
  Run run;
  std::pair<std::string, int*> numbers[] = {
      {"--width", &config.width},     {"--heads", &config.heads},       {"--feed-forward", &config.ffn}, {"--gate-rank", &config.rank}, {"--prelude", &config.prelude},
      {"--core-a", &config.core_a},   {"--core-b", &config.core_b},     {"--coda", &config.coda},        {"--windows", &run.windows},   {"--questions", &run.questions},
      {"--updates", &config.updates}, {"--hops", &run.hops},            {"--passes", &run.passes},        {"--hide-pairs", &run.hide_pairs}};
  const bool reads = mode == "evaluate" || mode == "inspect";
  bool understood = mode == "train" || mode == "divide" || mode == "check" || (reads && arguments.size() > 1);
  for (size_t i = reads ? 2 : 1; understood && i < arguments.size(); ++i) {
    auto number = std::find_if(std::begin(numbers), std::end(numbers), [&](const auto& option) { return option.first == arguments[i]; });
    bool more = i + 1 < arguments.size();
    if (number != std::end(numbers) && more) *number->second = std::stoi(arguments[++i]);
    else if (arguments[i] == "--fp32") exact = true;
    else if (arguments[i] == "--source-order") run.order = START_FIRST;
    else if (arguments[i] == "--first-starts") run.anywhere = false;
    else if (arguments[i] == "--rate" && more) config.rate = std::stod(arguments[++i]);
    else if (arguments[i] == "--decay" && more) config.decay = std::stod(arguments[++i]);
    else if (arguments[i] == "--seed" && more) run.seed = std::stoull(arguments[++i]);
    else if (arguments[i] == "--save" && more) run.save = arguments[++i];
    else understood = false;
  }
  if (!understood || run.questions < 1 || run.windows < 1 || run.hops < 1 || run.hops > MOST_HOPS || run.passes < 0 || run.passes > MOST_PASSES || config.updates < 1 ||
      config.rank < 1 || config.prelude < 1 || config.core_a < 1 || config.core_b < 1 || config.coda < 1 ||
      run.hide_pairs < 0 || run.hide_pairs > MOST_HIDDEN_PAIRS || (run.hide_pairs && mode != "divide")) {
    fprintf(stderr, "usage: see the head of capri_milli_v4.cu\n");
    return 2;
  }
  config.layers = config.prelude + config.core() + config.coda;
  config.context = context_for(run.hops, run.questions);
  if (mode == "check") {
    check_activation();
    check_identities<float>(), check_identities<bf16>();
    RecurrentConfig deeper;
    deeper.prelude = 2, deeper.core_a = 2;
    check_gradients<float>(RecurrentConfig(), {1, 2, 3, 5}), check_gradients<float>(deeper, {1, 3});
    check_gradients<bf16>(RecurrentConfig(), {1, 3, 5});
    check_gradients<float>(RecurrentConfig(), {1, 3}, true);
    printf("%d checks failed\n", failures);
  }
  else if (mode == "evaluate") exact ? evaluate<float>(config, run.order, arguments[1]) : evaluate<bf16>(config, run.order, arguments[1]);
  else if (mode == "inspect") exact ? inspect<float>(config, arguments[1], run.passes ? run.passes : MOST_PASSES) : inspect<bf16>(config, arguments[1], run.passes ? run.passes : MOST_PASSES);
  else if (mode == "divide") exact ? train_recurrent_division<float>(config, run) : train_recurrent_division<bf16>(config, run);
  else exact ? train_recurrent<float>(config, run) : train_recurrent<bf16>(config, run);
  CUDA(cudaDeviceSynchronize());
  free_all();
  return failures ? 1 : 0;
}
