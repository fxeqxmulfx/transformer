// Capri-Milli v3: Capri-Milli v2 as a looped transformer, trained and scored on N-Hop Lookup.
//
// The L blocks of capri_milli_v2 run R times over with the same weights, so the model has the
// parameters of v2 and L R visits of a block. Every write into the stream, of attention and of the
// feed-forward network, keeps its RMSNorm and is scaled by
//     gamma(R) = 1 / sqrt(2 L R).
// A normalized write has mean square 1 and a visit makes two, so if the 2 L R writes point in
// independent directions, together they add 2 L R gamma(R)^2 = 1 to the stream's mean square at any
// R: the normalized embedding's 1 grows to 1 + p / R after pass p and to 2 at the end.
//
// Every update draws R uniformly from 1, ..., 5 and takes the loss after the last pass only. Scoring
// runs 1, 2, 3, 5 and 10 passes. With --passes P every update and every score runs P passes.
//
// The activation between Up and Down is bounded-silu, f(x) = c tanh(x / c) sigmoid(x) with
// c = 6, unless --activation names another. The recorded runs were trained with c = 6.07676355567, by the
// program of commit d7cb80923. With --activation silu and --passes 1 this is v2.
//
// This file includes the v2 program whole and reuses its kernels, its products, its parameter layout,
// its precisions and its AdamW. What is new is the loop, forward and backward, the five-letter
// classifier, the questions, and the stream's RMS after each pass.
//
// Build and run from this directory (nvcc 13.5):
//   nvcc -O3 -std=c++20 -arch=native -o build/capri_milli_v3 capri_milli_v3.cu -lcublas
//   build/capri_milli_v3 train [--fp32] [--width D] [--heads H] [--feed-forward F] [--layers L]
//       [--activation bounded-silu|silu|gated|gated-6|squared|
//                      tied-swiglu|capped-tied-swiglu]
//       [--windows B] [--questions Q] [--updates N] [--rate R] [--decay W] [--hops H] [--passes P]
//       [--source-order] [--first-starts] [--seed S] [--save PATH]
//   build/capri_milli_v3 evaluate PATH [the same shape options]   scores the weights of --save
//   build/capri_milli_v3 trace PATH [the same shape options] [--passes P]   which rows know their letter after each visit
//   build/capri_milli_v3 check              the loop against a float64 model written on the host
//   build/capri_milli_v3 check-questions    the generator, decoded and answered on the host
//   build/capri_milli_v3 divide [the same shape and training options] [--save-every N] [--hide-pairs K]   (a / b + c) mod 97
//       at one pass, half of the triples held out, and among them every triple of K pairs (a / b, c); with
//       --save RUN.f32, N keeps the weights of every N-th update in RUN-UPDATE.f32
//   build/capri_milli_v3 check-division     its triples, logits and gradient against those of v2

#define main capri_milli_v2_main
#include "../capri_milli_v2/capri_milli_v2.cu"
#undef main

#include <cstring>
#include <filesystem>
#include <functional>
#include <numeric>
#include <thread>

constexpr int MOST_PASSES = 5;                              // training draws 1, ..., MOST_PASSES passes
static const std::vector<int> SCORED_PASSES = {1, 2, 3, 5, 10};  // scoring runs each of these
constexpr int REPORT_EVERY = 1000;                          // updates between two reports
constexpr int VALID_WINDOWS = 1280, TEST_WINDOWS = 40960;   // a tenth of them for each hop count
constexpr int TRACE_WINDOWS = 1024;                         // windows that trace reads
constexpr int GATE_WINDOWS = 512;                           // questions that decide whether the hop bound rises,
constexpr double LEARNED = 0.9;                             // and the share of them to answer
constexpr uint64_t PASS_SEED = 0x706173736573;              // separates the draw of R from the windows'

/** The scale of every write when the blocks run `passes` times. */
static float write_scale(int layers, int passes) { return float(1 / std::sqrt(2.0 * layers * passes)); }

// ---- N-Hop Lookup, after Think Fast, section D.25 (arXiv 2606.07157): N tables, a starting name, five
// lettered options and one letter for an answer. Table t maps pool t of five names onto pool t + 1,
// printed as a mark and its rows, key then value, in random order. The options are printed alike: the
// five names of pool N, each followed by a letter A to E, letters and rows in random order. Were the
// letters always printed A to E, a name could read its own from the letter before it, and training
// finds that shortcut, which no table row offers. A question is a mark and a name of pool 0, where the
// letter is asked. The letters are the first tokens, and the only classes of the classifier.
//
// Attention is causal, so the order of the parts decides what a name can look up. ANSWER_FIRST prints the
// options, then the tables from the last to the first: whatever a name leads to stands before it.
// START_FIRST is the source's order, the tables from the first to the last and then the options.
enum Order { ANSWER_FIRST, START_FIRST };
constexpr int LETTERS = 5, MOST_HOPS = TABLES;
constexpr int FIRST_NAME = LETTERS, TABLE_MARK = FIRST_NAME + NAMES, QUESTION_MARK = TABLE_MARK + 1;
constexpr int PADDING = QUESTION_MARK + 1, VOCABULARY = PADDING + 1;
constexpr int TOKENS_OF_TABLE = 1 + 2 * POOL, TOKENS_OF_OPTIONS = 2 * LETTERS, TOKENS_OF_QUESTION = 2;
static_assert(POOL == LETTERS, "the options are the whole last pool");

/** Room for training's windows, `hops` tables and `questions` questions, and for scoring's, 10 tables and one. */
static int context_for(int hops, int questions) {
  return TOKENS_OF_OPTIONS + std::max(hops * TOKENS_OF_TABLE + questions * TOKENS_OF_QUESTION, MOST_HOPS * TOKENS_OF_TABLE + TOKENS_OF_QUESTION);
}

__host__ __device__ int uniform_below(uint64_t& random, int bound) { return int(mix64(++random) % bound); }

/** One window: the options and `hops` fresh tables in the given order, then `questions` starting names, then
    padding. Only the starting names have a target, the letter of the name at the end of their chain. A start
    is of pool 0, `hops` lookups from the end, or with `anywhere`, of any pool, 0 to `hops` lookups from it.
    Attention is causal, so the first question of a window is a question with tables of its own,
    whatever follows it. */
__host__ __device__ void write_window(uint64_t random, int hops, int questions, int context, Order layout, bool anywhere, int* tokens,
                                      int* targets) {
  uint8_t name[NAMES], order[POOL], letter_of[POOL];
  for (int i = 0; i < NAMES; ++i) name[i] = uint8_t(i);
  for (int i = 0; i < (hops + 1) * POOL; ++i) {  // a partial Fisher-Yates shuffle: pool p is name[p * POOL, ...]
    int other = i + uniform_below(random, NAMES - i);
    uint8_t moved = name[i];
    name[i] = name[other], name[other] = moved;
  }
  auto shuffle = [&] {
    for (int i = 0; i < POOL; ++i) {
      int other = uniform_below(random, i + 1);
      order[i] = order[other], order[other] = uint8_t(i);
    }
  };
  for (int i = 0; i < POOL; ++i) order[i] = uint8_t(i);
  for (int i = 0; i < context; ++i) tokens[i] = PADDING, targets[i] = -1;
  int at = 0;
  auto print_options = [&] {
    shuffle();
    for (int letter = 0; letter < LETTERS; ++letter) letter_of[order[letter]] = uint8_t(letter);
    shuffle();
    for (int row = 0; row < POOL; ++row)
      tokens[at++] = FIRST_NAME + name[hops * POOL + order[row]], tokens[at++] = letter_of[order[row]];
  };
  if (layout == ANSWER_FIRST) print_options();
  for (int printed = 0; printed < hops; ++printed) {
    int table = layout == ANSWER_FIRST ? hops - 1 - printed : printed;
    shuffle();
    tokens[at++] = TABLE_MARK;
    for (int row = 0; row < POOL; ++row) {
      tokens[at++] = FIRST_NAME + name[table * POOL + order[row]];
      tokens[at++] = FIRST_NAME + name[(table + 1) * POOL + order[row]];
    }
  }
  if (layout == START_FIRST) print_options();
  for (int question = 0; question < questions; ++question) {
    int start = uniform_below(random, POOL), pool = anywhere ? uniform_below(random, hops + 1) : 0;
    tokens[at++] = QUESTION_MARK, targets[at] = letter_of[start], tokens[at++] = FIRST_NAME + name[pool * POOL + start];
  }
}

/** Windows, a thread each, from `seed` and a counter. In training (state given) the counter is the
    update's, a window has 0 to *bound tables, each as likely, and with `anywhere` its questions start
    anywhere along the chain. At 0 hops the start itself is among the options. In scoring every question
    starts at the first table, and a window has `only` tables, or with `only` negative, window
    first + w has 1 + (first + w) % 10. */
__global__ void draw_questions(int context, int windows, int questions, Order order, bool anywhere, uint64_t seed,
                               const State* state, const int* bound, int only, size_t first, int* hops, int* tokens, int* targets) {
  int window = blockIdx.x * blockDim.x + threadIdx.x;
  if (window >= windows) return;
  uint64_t random = mix64(seed ^ mix64((state ? uint64_t(state->step) : 0) * windows + first + window));
  int count = state ? uniform_below(random, *bound + 1) : only >= 0 ? only : 1 + int((first + window) % MOST_HOPS);
  hops[window] = count;
  write_window(random, count, questions, context, order, state && anywhere, tokens + size_t(window) * context, targets + size_t(window) * context);
}

/** For each hop count n, the answers whose largest of five logits (the first, on ties) is the target, into
    counts[2n], and all answers, into counts[2n + 1]; a thread per row. */
__global__ void count_answers(const float* logits, const int* targets, const int* hops, int context, int rows, int* counts) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || targets[row] < 0) return;
  int best = 0, hop_count = hops[row / context];
  for (int letter = 1; letter < LETTERS; ++letter)
    if (logits[size_t(row) * LETTERS + letter] > logits[size_t(row) * LETTERS + best]) best = letter;
  atomicAdd(&counts[2 * hop_count], best == targets[row]);
  atomicAdd(&counts[2 * hop_count + 1], 1);
}

/** Adds to sums[0] the mean square of every stream row that holds a token, not padding, and to sums[1]
    their number; to sums[2] and sums[3] the same of the rows where an answer is asked. A warp per row. */
template <typename Number>
__global__ void add_mean_squares(const Number* stream, const int* tokens, const int* targets, int rows, int width, double* sums) {
  int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows || tokens[row] == PADDING) return;
  float square = 0;
  for (int i = lane; i < width; i += 32) square += f32(stream[size_t(row) * width + i]) * f32(stream[size_t(row) * width + i]);
  square = warp_sum(square) / width;
  if (lane != 0) return;
  atomicAdd(&sums[0], double(square)), atomicAdd(&sums[1], 1.0);
  if (targets[row] >= 0) atomicAdd(&sums[2], double(square)), atomicAdd(&sums[3], 1.0);
}

/** One thread: adds this update's mean loss to sums[0] and 1 to sums[1]. */
__global__ void note_loss(const State* state, int counted, double* sums) {
  sums[0] += state->loss / counted, sums[1] += 1;
}

// ---- The activations between Up and Down: v3's bounded-silu, v2's SiLU and five others.
//    c tanh(x / c) is x near 0 and never leaves (-c, c), which bounds all but silu and tied-swiglu:
//    --activation gated    f(g, u) = 256 tanh(g / 16) tanh(u / 16) sigmoid(g), near 0 SwiGLU's SiLU(g) u,
//                          with both g and u from Up x: Up has two rows a unit, g's first and then u's;
//    --activation gated-6  f(g, u) = 96 tanh(g / 6) tanh(u / 16) sigmoid(g), the same with g's bound 6;
//    --activation squared  f(x) = 256 max(0, tanh(x / 16))^2, near 0 the squared ReLU max(0, x)^2;
//    --activation bounded-silu  f(x) = c tanh(x / c) sigmoid(x) with c = SILU_BOUND, near 0 SiLU;
//    --activation tied-swiglu   f(x) = x^2 sigmoid(x), SwiGLU's SiLU(g) u with g = u = x;
//    --activation capped-tied-swiglu   f(x) = (16 tanh(x / 16))^2 sigmoid(x), gated's f(g, u) with g = u = x.
enum Activation { SILU, GATED, GATED_6, SQUARED, BOUNDED_SILU, TIED_SWIGLU, CAPPED_TIED_SWIGLU };
constexpr const char* ACTIVATIONS[] = {"silu", "gated", "gated-6", "squared", "bounded-silu", "tied-swiglu", "capped-tied-swiglu"};
constexpr double SILU_BOUND = 6;

/** v2's Config, whose ffn counts the rows of Up, with the units that Down reads. */
struct LoopedConfig : Config {
  Activation activation = BOUNDED_SILU;  // v3's own; v2's is SILU
  bool gated() const { return activation == GATED || activation == GATED_6; }
  double gate_bound() const { return activation == GATED_6 ? 6 : 16; }
  int units() const { return gated() ? ffn / 2 : ffn; }
};

/** v2's Layout, with Down as wide as the units. */
static Layout layout_of(const LoopedConfig& c) {
  Layout layout(c);
  if (!c.gated()) return layout;
  size_t width = c.width, at = c.vocab * width;
  for (int block = 0; block < c.layers; ++block) {
    layout.qkv[block] = at, at += 3 * width * width;
    layout.out[block] = at, at += width * width;
    layout.up[block] = at, at += c.ffn * width;
    layout.down[block] = at, at += width * c.units();
  }
  layout.decayed = layout.offset = at, at += width / c.heads / 2;
  for (int block = 0; block < c.layers; ++block) layout.gain[block] = at, at += c.heads;
  layout.total = at;
  return layout;
}

/** v2's initial parameters, N(0, 1/fan-in) for the table and the matrices: the same numbers without gates. */
static std::vector<float> initial_parameters(const LoopedConfig& c, uint64_t seed, bool bf16_values) {
  Layout layout = layout_of(c);
  if (!c.gated()) return initial(layout, c, seed, bf16_values);
  std::vector<float> parameters(layout.total, 0.f);
  std::mt19937_64 random(seed);
  std::normal_distribution<double> normal(0, 1);
  auto draw = [&](size_t at, size_t count, double fan_in) {
    for (size_t i = 0; i < count; ++i) parameters[at + i] = float(normal(random) / std::sqrt(fan_in));
  };
  size_t width = c.width, units = c.units();
  draw(layout.table, c.vocab * width, width);
  for (int block = 0; block < c.layers; ++block) {
    draw(layout.qkv[block], 3 * width * width, width), draw(layout.out[block], width * width, width);
    draw(layout.up[block], c.ffn * width, width), draw(layout.down[block], width * units, units);
  }
  for (int block = 0; block < c.layers; ++block) std::fill_n(parameters.begin() + layout.gain[block], c.heads, 1.f);
  if (bf16_values)
    for (size_t i = 0; i < layout.decayed; ++i) parameters[i] = __bfloat162float(__float2bfloat16(parameters[i]));
  return parameters;
}

/** f(g, u) = 16 c tanh(g / c) tanh(u / 16) sigmoid(g), c = `bound`, of every row's `units` pairs: g in the first `units` columns of `raised`, u in the next. */
template <typename Number> __global__ void gate(const Number* raised, Number* gated, size_t rows, int units, float bound) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * units) return;
  size_t row = i / units, unit = i % units;
  float g = f32(raised[row * 2 * units + unit]), u = f32(raised[row * 2 * units + units + unit]);
  gated[i] = to<Number>(16 * bound * tanhf(g / bound) * tanhf(u / 16) / (1 + expf(-g)));
}

/** The gradients of g and of u from that of f(g, u):
    df/dg = 16 c tanh(u/16) s ((1 - tanh(g/c)^2) / c + tanh(g/c) (1 - s)) and
    df/du = c tanh(g/c) s (1 - tanh(u/16)^2), with s = sigmoid(g) and c = `bound`. */
template <typename Number> __global__ void gate_bwd(const Number* dgated, const Number* raised, Number* draised, size_t rows, int units, float bound) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * units) return;
  size_t row = i / units, unit = i % units, at = row * 2 * units + unit;
  float g = f32(raised[at]), u = f32(raised[at + units]), d = f32(dgated[i]);
  float s = 1 / (1 + expf(-g)), bound_g = tanhf(g / bound), bound_u = tanhf(u / 16);
  draised[at] = to<Number>(d * (16 * bound) * bound_u * s * ((1 - bound_g * bound_g) / bound + bound_g * (1 - s)));
  draised[at + units] = to<Number>(d * bound * bound_g * s * (1 - bound_u * bound_u));
}

/** f(x) = 256 max(0, tanh(x / 16))^2 of every entry. */
template <typename Number> __global__ void square(const Number* raised, Number* squared, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float bound = fmaxf(0, tanhf(f32(raised[i]) / 16));
  squared[i] = to<Number>(256 * bound * bound);
}

/** The gradient of x from that of f(x), in place: f'(x) = 32 max(0, t) (1 - t^2) with t = tanh(x / 16). */
template <typename Number> __global__ void square_bwd(Number* gradient, const Number* raised, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float bound = fmaxf(0, tanhf(f32(raised[i]) / 16));
  gradient[i] = to<Number>(f32(gradient[i]) * 32 * bound * (1 - bound * bound));
}

/** f(x) = c tanh(x / c) sigmoid(x) of every entry, c = SILU_BOUND. */
template <typename Number> __global__ void bounded_silu(const Number* raised, Number* bounded, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  constexpr float c = float(SILU_BOUND);
  float x = f32(raised[i]);
  bounded[i] = to<Number>(c * tanhf(x / c) / (1 + expf(-x)));
}

/** The gradient of x from that of f(x), in place: f'(x) = s ((1 - t^2) + c t (1 - s)) with t = tanh(x / c)
    and s = sigmoid(x). */
template <typename Number> __global__ void bounded_silu_bwd(Number* gradient, const Number* raised, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  constexpr float c = float(SILU_BOUND);
  float x = f32(raised[i]), s = 1 / (1 + expf(-x)), t = tanhf(x / c);
  gradient[i] = to<Number>(f32(gradient[i]) * s * ((1 - t * t) + c * t * (1 - s)));
}

/** f(x) = x^2 sigmoid(x) of every entry. */
template <typename Number> __global__ void tied_swiglu(const Number* raised, Number* tied, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float x = f32(raised[i]);
  tied[i] = to<Number>(x * x / (1 + expf(-x)));
}

/** The gradient of x from that of f(x), in place: f'(x) = x s (2 + x (1 - s)) with s = sigmoid(x). */
template <typename Number> __global__ void tied_swiglu_bwd(Number* gradient, const Number* raised, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float x = f32(raised[i]), s = 1 / (1 + expf(-x));
  gradient[i] = to<Number>(f32(gradient[i]) * x * s * (2 + x * (1 - s)));
}

/** f(x) = b^2 sigmoid(x) of every entry, b = 16 tanh(x / 16). */
template <typename Number> __global__ void capped_tied_swiglu(const Number* raised, Number* tied, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float x = f32(raised[i]), b = 16 * tanhf(x / 16);
  tied[i] = to<Number>(b * b / (1 + expf(-x)));
}

/** The gradient of x from that of f(x), in place: f'(x) = b s (2 (1 - t^2) + b (1 - s)) with t = tanh(x / 16),
    b = 16 t and s = sigmoid(x). */
template <typename Number> __global__ void capped_tied_swiglu_bwd(Number* gradient, const Number* raised, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float x = f32(raised[i]), s = 1 / (1 + expf(-x)), t = tanhf(x / 16), b = 16 * t;
  gradient[i] = to<Number>(f32(gradient[i]) * b * s * (2 * (1 - t * t) + b * (1 - s)));
}

// ---- The looped model.

template <typename Number> struct Looped : Model<Number> {
  using Base = Model<Number>;
  using Base::c, Base::L, Base::D, Base::TT, Base::stream, Base::tn, Base::xs, Base::ys, Base::saved, Base::scratch;
  using Base::tokens, Base::targets, Base::logits, Base::dlogits, Base::dtn, Base::dx, Base::df, Base::ds, Base::da;
  using Base::dout, Base::dqkv, Base::dqs, Base::dkr, Base::cs, Base::smt, Base::rt, Base::state, Base::gamma;
  Activation activation;  // between Up and Down
  bool gated;             // whether it takes the two halves of Up's output
  float gate_bound;       // and then the bound of g
  int units;              // the columns of Down
  int classes = LETTERS;  // the answers: the first rows of the table
  Number* draised;        // with gates, the gradient of Up's output
  Order order;            // of the windows that train and score the model
  int* hops;              // the hop count of each window
  int* counts;            // count_answers' pairs, by hop count
  int* bound;             // the most hops that training asks at present
  double *squares;        // add_mean_squares' four sums, for the embedding and after each pass
  double *losses;         // note_loss' two sums, by the number of passes
  std::function<void(const Number*, int)> after_visit;  // in scoring, given the stream at the start and after each visit

  /** v2 itself, with room to keep the visits of `most_passes` passes for the backward pass. */
  Looped(const LoopedConfig& config, Order order, int train_windows, int score_windows, int most_passes = MOST_PASSES)
      : Base(config, train_windows, score_windows), activation(config.activation), gated(config.gated()), gate_bound(float(config.gate_bound())), units(config.units()), order(order) {
    L = layout_of(config);  // no longer than v2's, whose buffers it uses
    draised = config.gated() ? alloc<Number>(size_t(train_windows) * c.context * c.ffn) : nullptr;
    for (int visit = c.layers; visit < c.layers * most_passes; ++visit) {
      xs.push_back(alloc<Number>(size_t(train_windows) * c.context * c.width));
      saved.push_back(this->activations(train_windows));
    }
    hops = alloc<int>(std::max(train_windows, score_windows)), counts = alloc<int>(2 * (MOST_HOPS + 1));
    bound = alloc<int>(1);
    squares = alloc<double>(4 * (SCORED_PASSES.back() + 1));
    losses = alloc<double>(2 * (MOST_PASSES + 1));
  }

  void measure(const Number* x, int rows, int pass) {
    add_mean_squares<<<cdiv(rows, 8), 256, 0, stream>>>(x, tokens, targets, rows, c.width, squares + 4 * pass);
  }

  /** v2's finish_block, or the same with another activation. */
  void finish(Activations<Number>& kept, int block, const Number* x, Number* next, int rows) {
    if (activation == SILU) return this->finish_block(kept, block, x, next, rows);
    int width = c.width;
    this->linear(kept.a, this->w(L.out[block]), kept.o, rows, width, width);
    add_rms<<<cdiv(rows, 8), 256, 0, stream>>>(x, kept.o, kept.x1, kept.ro, rows, width, c.row_eps, gamma);
    size_t hidden = size_t(rows) * units;
    this->linear(kept.x1, this->w(L.up[block]), kept.u, rows, width, c.ffn);
    if (gated) gate<<<cdiv(hidden, 256), 256, 0, stream>>>(kept.u, kept.s, rows, units, gate_bound);
    else if (activation == SQUARED) square<<<cdiv(hidden, 256), 256, 0, stream>>>(kept.u, kept.s, hidden);
    else if (activation == BOUNDED_SILU) bounded_silu<<<cdiv(hidden, 256), 256, 0, stream>>>(kept.u, kept.s, hidden);
    else if (activation == TIED_SWIGLU) tied_swiglu<<<cdiv(hidden, 256), 256, 0, stream>>>(kept.u, kept.s, hidden);
    else capped_tied_swiglu<<<cdiv(hidden, 256), 256, 0, stream>>>(kept.u, kept.s, hidden);
    this->linear(kept.s, this->w(L.down[block]), kept.f, rows, units, width);
    add_rms<<<cdiv(rows, 8), 256, 0, stream>>>(kept.x1, kept.f, next, kept.rf, rows, width, c.row_eps, gamma);
  }

  /** The answers' logits of every row of the stream `x`. */
  void classify(const Number* x, int rows) {
    this->gemm(false, true, rows, classes, c.width, x, TT, c.width, tn, TT, c.width, logits, CUDA_R_32F, classes, 0);
  }

  /** The answers' logits and the loss of the windows in tokens and targets after `passes` passes over
      the blocks. In training every visit keeps its activations; in scoring the stream's mean square
      is added up after each pass. `counted` divides the logits' gradient. */
  void run_passes(int rows, int passes, int counted, float* loss, bool training) {
    int width = c.width;
    gamma = write_scale(c.layers, passes);  // read by finish_block, and by the backward pass
    this->normalize_table();
    Number* x = training ? xs[0] : ys[0];
    embed<<<cdiv(size_t(rows) * width, 256), 256, 0, stream>>>(tn, tokens, x, rows, width);
    if (!training) measure(x, rows, 0);
    if (!training && after_visit) after_visit(x, 0);
    for (int visit = 0; visit < c.layers * passes; ++visit) {
      int block = visit % c.layers;
      Activations<Number>& kept = training ? saved[visit] : scratch;
      Number* next = training ? xs[visit + 1] : ys[(visit + 1) % 2];
      this->linear(x, this->w(L.qkv[block]), kept.qkv, rows, width, 3 * width);
      this->prepare_qk(kept, block, rows, c.context, 0);
      this->attend(kept, rows);
      finish(kept, block, x, next, rows);
      x = next;
      if (!training && block == c.layers - 1) measure(x, rows, visit / c.layers + 1);
      if (!training && after_visit) after_visit(x, visit + 1);
    }
    classify(x, rows);
    cross_entropy<<<cdiv(rows, 8), 256, 0, stream>>>(logits, targets, training ? dlogits : (Number*)nullptr, loss, rows,
                                                      classes, counted);
  }

  /** The gradient of every parameter: run_passes read from the bottom up. A block's matrices, its gains and
      the offsets sum what each of their visits gives. */
  void backward_passes(int rows, int passes) {
    int width = c.width, feed_forward = c.ffn;
    size_t shared = (D.dh / 2 + c.heads) * sizeof(float);  // qk_bwd's shared memory
    size_t hidden = size_t(rows) * units;
    this->gemm(false, false, rows, width, classes, dlogits, TT, classes, tn, TT, width, dx, TT, width, 0);
    CUDA(cudaMemsetAsync(dtn, 0, size_t(c.vocab) * width * sizeof(float), stream));  // the classifier reads only the answers' rows
    this->gemm(true, false, classes, width, rows, dlogits, TT, classes, xs[c.layers * passes], TT, width, dtn, CUDA_R_32F, width, 0);
    for (int visit = c.layers * passes - 1; visit >= 0; --visit) {  // dx holds the gradient of xs[visit + 1]
      int block = visit % c.layers;
      Activations<Number>& kept = saved[visit];
      rms_bwd<<<cdiv(rows, 8), 256, 0, stream>>>(dx, kept.f, kept.rf, df, rows, width, gamma);
      this->linear_dx(df, this->w(L.down[block]), ds, rows, units, width, 0);
      this->linear_dw(df, kept.s, this->g(L.down[block]), rows, units, width);
      if (gated) gate_bwd<<<cdiv(hidden, 256), 256, 0, stream>>>(ds, kept.u, draised, rows, units, gate_bound);
      else if (activation == SQUARED) square_bwd<<<cdiv(hidden, 256), 256, 0, stream>>>(ds, kept.u, hidden);
      else if (activation == BOUNDED_SILU) bounded_silu_bwd<<<cdiv(hidden, 256), 256, 0, stream>>>(ds, kept.u, hidden);
      else if (activation == TIED_SWIGLU) tied_swiglu_bwd<<<cdiv(hidden, 256), 256, 0, stream>>>(ds, kept.u, hidden);
      else if (activation == CAPPED_TIED_SWIGLU) capped_tied_swiglu_bwd<<<cdiv(hidden, 256), 256, 0, stream>>>(ds, kept.u, hidden);
      else silu_bwd<<<cdiv(hidden, 256), 256, 0, stream>>>(ds, kept.u, hidden);
      Number* du = gated ? draised : ds;
      this->linear_dw(du, kept.x1, this->g(L.up[block]), rows, width, feed_forward);
      this->linear_dx(du, this->w(L.up[block]), dx, rows, width, feed_forward, 1);
      rms_bwd<<<cdiv(rows, 8), 256, 0, stream>>>(dx, kept.o, kept.ro, dout, rows, width, gamma);
      this->linear_dx(dout, this->w(L.out[block]), da, rows, width, width, 0);
      this->linear_dw(dout, kept.a, this->g(L.out[block]), rows, width, width);
      this->attend_bwd(kept, rows);
      auto kernel = this->one_band() ? qk_bwd<Number, true> : qk_bwd<Number, false>;
      kernel<<<std::min(cdiv(size_t(rows) * c.heads * D.group, 256), 128u), 256, shared, stream>>>(
          kept.qkv, kept.rq, kept.rk, dqs, dkr, dqkv, cs, smt, this->master + L.gain[block], this->g(L.offset),
          this->g(L.gain[block]), rows, D);
      this->linear_dw(dqkv, xs[visit], this->g(L.qkv[block]), rows, width, 3 * width);
      this->linear_dx(dqkv, this->w(L.qkv[block]), dx, rows, width, 3 * width, 1);
    }
    embed_bwd<<<cdiv(size_t(rows) * width, 256), 256, 0, stream>>>(dx, tokens, dtn, rows, width);
    rms_bwd<<<cdiv(c.vocab, 8), 256, 0, stream>>>(dtn, this->w(L.table), rt, this->g(L.table), c.vocab, width, 1.f);
  }

  /** One AdamW update at `passes` passes on the windows that `draw` writes: capturable, all on the device. */
  template <typename Draw> void update_passes(Draw draw, int passes, int counted) {
    int rows = this->train_windows * c.context;
    CUDA(cudaMemsetAsync(this->grad, 0, L.total * sizeof(float), stream));
    CUDA(cudaMemsetAsync(&state->loss, 0, sizeof(float), stream));
    draw();
    run_passes(rows, passes, counted, &state->loss, true);
    backward_passes(rows, passes);
    this->optimize(counted);
    note_loss<<<1, 1, 0, stream>>>(state, counted, losses + 2 * passes);
  }
};

/** Accuracy by hop count, the loss per question and the stream's RMS after each pass. */
struct Score {
  int passes;
  double loss;
  std::vector<int> counts;      // count_answers'
  std::vector<double> squares;  // add_mean_squares', for the embedding and after each pass
  double accuracy(int from, int to) const {
    long long right = 0, all = 0;
    for (int n = from; n <= to; ++n) right += counts[2 * n], all += counts[2 * n + 1];
    return double(right) / double(all);
  }
};

/** `windows` windows of one question each, from `seed`, answered after `passes` passes: of `only` hops, or with
    `only` negative, as many of each hop count from 1 to 10. */
template <typename Number> static Score score_passes(Looped<Number>& model, int windows, uint64_t seed, int passes, int only = -1) {
  CUDA(cudaMemsetAsync(&model.state->score, 0, sizeof(float), model.stream));
  CUDA(cudaMemsetAsync(model.counts, 0, 2 * (MOST_HOPS + 1) * sizeof(int), model.stream));
  CUDA(cudaMemsetAsync(model.squares, 0, 4 * (passes + 1) * sizeof(double), model.stream));
  double loss = 0;
  for (int first = 0; first < windows; first += model.score_windows) {
    int count = std::min(model.score_windows, windows - first), rows = count * model.c.context;
    draw_questions<<<cdiv(count, 32), 32, 0, model.stream>>>(model.c.context, count, 1, model.order, false, seed, nullptr, nullptr, only,
                                                             first, model.hops, model.tokens, model.targets);
    model.run_passes(rows, passes, count, &model.state->score, false);
    count_answers<<<cdiv(rows, 256), 256, 0, model.stream>>>(model.logits, model.targets, model.hops, model.c.context, rows,
                                                            model.counts);
  }
  loss = model.read_state().score / double(windows);
  return {passes, loss, download(model.counts, 2 * (MOST_HOPS + 1)), download(model.squares, 4 * (passes + 1))};
}

/** The accuracies by hop count on one line, and with `stream_rms` the RMS of the stream after the embedding and
    after each pass, over all tokens and where the answer is asked, beside sqrt(1 + p / R) of independent writes. */
static void print_score(const Score& score, bool stream_rms) {
  printf("  passes %2d  loss %.4f  accuracy %.4f  by hops", score.passes, score.loss, score.accuracy(1, MOST_HOPS));
  for (int n = 1; n <= MOST_HOPS; ++n) printf(" %.4f", score.accuracy(n, n));
  printf("\n");
  if (!stream_rms) return;
  auto line = [&](const char* label, auto value) {
    printf("             %-22s", label);
    for (int pass = 0; pass <= score.passes; ++pass) printf(" %.4f", value(pass));
    printf("\n");
  };
  line("rms, all tokens", [&](int pass) { return std::sqrt(score.squares[4 * pass] / score.squares[4 * pass + 1]); });
  line("rms, at the answer", [&](int pass) { return std::sqrt(score.squares[4 * pass + 2] / score.squares[4 * pass + 3]); });
  line("rms, if independent", [&](int pass) { return std::sqrt(1 + double(pass) / score.passes); });
}

template <typename Number> static void test(Looped<Number>& model, const std::vector<int>& scored) {
  printf("test: %d questions of each hop count, each with tables of its own; a guess is right 0.2000 of the time\n",
         TEST_WINDOWS / MOST_HOPS);
  for (int passes : scored) {
    Score score = score_passes(model, TEST_WINDOWS, TEST_SEED, passes);
    print_score(score, true);
    printf("             right answers         ");
    for (int n = 1; n <= MOST_HOPS; ++n) printf(" %d/%d", score.counts[2 * n], score.counts[2 * n + 1]);
    printf("\n");
  }
}

/** The RMS of the table and of each kind of matrix, over the 1/sqrt(fan-in) they start from, as v2's norms. */
template <typename Number> static std::string sizes(const Looped<Number>& model) {
  const Config& c = model.c;
  const Layout& layout = model.L;
  std::vector<float> parameters = download(model.master, layout.total);
  auto rms = [&](const std::vector<size_t>& starts, size_t count, double fan_in) {
    double square = 0;
    for (size_t start : starts)
      for (size_t i = start; i < start + count; ++i) square += double(parameters[i]) * parameters[i];
    return fixed(std::sqrt(square / double(count * starts.size()) * fan_in));
  };
  size_t width = c.width, units = model.units;
  return "rms/init table " + rms({layout.table}, c.vocab * width, width) + " qkv " + rms(layout.qkv, 3 * width * width, width) +
         " out " + rms(layout.out, width * width, width) + " up " + rms(layout.up, c.ffn * width, width) +
         " down " + rms(layout.down, width * units, units);
}

constexpr int DIVISION_REPORT_EVERY = 1000;  // updates between two reports on (a / b + c) mod 97

/** What a run is besides the model's Config. */
struct Run {
  int windows = 32, questions = 10;  // windows an update, and questions a window in training
  int hops = MOST_HOPS;              // the most hops that training ever asks
  int passes = 0;                    // the passes of every update and score; 0 draws 1, ..., MOST_PASSES and scores SCORED_PASSES
  Order order = ANSWER_FIRST;
  bool anywhere = true;              // training questions start at any table, not only at the first
  uint64_t seed = 0;
  std::string save;
  int save_every = 0;  // of `divide`: updates between two kept weights, 0 for the last alone
  int hide_pairs = 0;  // of `divide`: pairs (a / b, c) with no triple in training
};

static int passes_of(const Run& run, int step) {
  return run.passes ? run.passes : 1 + int(mix64(run.seed ^ mix64(PASS_SEED + step)) % MOST_PASSES);
}

/** Trains on fresh windows for every update, one captured CUDA graph per number of passes, replayed in the
    order that the seed draws. Questions start at 0 hops, and the bound rises by one whenever the model, at
    the most passes of training, answers the share LEARNED of GATE_WINDOWS questions of that many hops, asked every
    EVERY updates. Validation every REPORT_EVERY updates, and the test at the end. */
template <typename Number> static void train_looped(const LoopedConfig& config, Run run) {
  const int least = run.passes ? run.passes : 1, most = run.passes ? run.passes : MOST_PASSES;
  const std::vector<int> scored = run.passes ? std::vector<int>{run.passes} : SCORED_PASSES;
  Looped<Number> model(config, run.order, run.windows, SCORE_WINDOWS, most);
  model.load(initial_parameters(config, run.seed, std::is_same_v<Number, bf16>));
  printf("%d blocks, width %d, %d heads, feed-forward %d: %zu parameters, trained at %d to %d passes, %s\n", config.layers,
         config.width, config.heads, config.units(), model.L.total, least, most, ACTIVATIONS[config.activation]);
  printf("%d windows of %d tokens, %d questions each, up to %d hops, %s, starts %s; rate %g, decay %g, %d updates, seed %llu\n", run.windows,
         config.context, run.questions, run.hops, run.order == ANSWER_FIRST ? "options and last table first" : "first table first",
         run.anywhere ? "anywhere" : "at the first table", config.rate, config.decay, config.updates, (unsigned long long)run.seed);
  int counted = run.windows * run.questions;
  auto draw = [&] {
    draw_questions<<<cdiv(run.windows, 32), 32, 0, model.stream>>>(config.context, run.windows, run.questions, run.order, run.anywhere, run.seed,
                                                                   model.state, model.bound, -1, 0, model.hops, model.tokens, model.targets);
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
    fflush(stdout);
  }
  for (int passes = least; passes <= most; ++passes) {
    CUDA(cudaGraphExecDestroy(replays[passes]));
    CUDA(cudaGraphDestroy(graphs[passes]));
  }
  if (!run.save.empty()) write_vector(run.save, download(model.master, model.L.total).data(), model.L.total);
  test(model, scored);
}

template <typename Number> static void evaluate(const LoopedConfig& config, Order order, const std::string& path) {
  Looped<Number> model(config, order, 1, SCORE_WINDOWS);
  std::vector<float> parameters = read_vector<float>(path);
  if (parameters.size() != model.L.total) {
    fprintf(stderr, "%s holds %zu values, not the %zu of this shape\n", path.c_str(), parameters.size(), model.L.total);
    exit(1);
  }
  model.load(parameters);
  test(model, SCORED_PASSES);
}

static float host_float(float value) { return value; }
static float host_float(bf16 value) {  // the upper half of an FP32 number
  uint16_t half;
  std::memcpy(&half, &value, sizeof half);
  uint32_t whole = uint32_t(half) << 16;
  float result;
  std::memcpy(&result, &whole, sizeof result);
  return result;
}

/** Asks the classifier, after every visit of a block, for the letter at every name that stands as a value
    in a table, in windows of MOST_HOPS tables printed last table first. Such a name leads to a letter by 0 lookups in
    the last table, by MOST_HOPS - 1 in the first. The last column is the question. The classifier is trained
    at the questions alone, so a low share at a value says that the letter is not written as an
    answer there, not that it is absent.
    Then, for each visit, how far ahead on its own chain such a name looks: the share of its attention that one
    head pays to the row that 1, 2, ... lookups lead to, the options being the last, averaged over the
    names that have so many lookups before them, for the head that pays it the most. */
template <typename Number> static void trace(const LoopedConfig& config, const std::string& path, int passes) {
  Looped<Number> model(config, ANSWER_FIRST, 1, SCORE_WINDOWS);
  std::vector<float> parameters = read_vector<float>(path);
  if (parameters.size() != model.L.total) {
    fprintf(stderr, "%s holds %zu values, not the %zu of this shape\n", path.c_str(), parameters.size(), model.L.total);
    exit(1);
  }
  model.load(parameters);
  const int context = config.context, rows = SCORE_WINDOWS * context, batches = TRACE_WINDOWS / SCORE_WINDOWS, visits = passes * config.layers;
  std::vector<int> letter(rows), column(rows);  // of each row the letter it leads to, and the lookups that takes, or -1
  std::vector<int> leads_to_row(rows);          // of each name that is a value, the key or option it equals, the value or letter being next to it
  std::vector<std::vector<double>> paid((visits + 1) * config.heads, std::vector<double>(MOST_HOPS + 1)), payers(visits + 1, paid[0]);
  std::vector<std::vector<long long>> right(visits + 1, std::vector<long long>(MOST_HOPS + 1)), asked = right;
  model.after_visit = [&](const Number* x, int visit) {
    model.classify(x, rows);
    std::vector<float> logits = download(model.logits, size_t(rows) * LETTERS);
    for (int row = 0; row < rows; ++row) {
      if (column[row] < 0) continue;
      const float* here = &logits[size_t(row) * LETTERS];
      right[visit][column[row]] += std::max_element(here, here + LETTERS) - here == letter[row];
      asked[visit][column[row]] += 1;
    }
    if (visit == 0) return;
    std::vector<Number> weights = download(model.scratch.P, size_t(rows) * config.heads * context);
    for (int row = 0; row < rows; ++row) {
      if (column[row] < 0 || column[row] == MOST_HOPS) continue;
      const int window = row / context, begin = window * context;
      int ahead = row;
      for (int lookups = 1; lookups <= column[row] + 1; ++lookups) {
        ahead = leads_to_row[ahead] + 1;  // the value of the next table, or the letter of the option
        for (int head = 0; head < config.heads; ++head) {
          const Number* line = &weights[((size_t(window) * config.heads + head) * context + (row - begin)) * context];
          paid[visit * config.heads + head][lookups] += host_float(line[ahead - begin]) + host_float(line[ahead - 1 - begin]);
        }
        payers[visit][lookups] += 1;
      }
    }
  };
  for (int batch = 0; batch < batches; ++batch) {
    draw_questions<<<cdiv(SCORE_WINDOWS, 32), 32, 0, model.stream>>>(context, SCORE_WINDOWS, 1, ANSWER_FIRST, false, TEST_SEED, nullptr, nullptr,
                                                                     MOST_HOPS, size_t(batch) * SCORE_WINDOWS, model.hops, model.tokens, model.targets);
    CUDA(cudaStreamSynchronize(model.stream));
    std::vector<int> tokens = download(model.tokens, rows), targets = download(model.targets, rows);
    std::fill(column.begin(), column.end(), -1);
    for (int window = 0; window < SCORE_WINDOWS; ++window) {
      const int begin = window * context;
      int leads_to[VOCABULARY] = {}, stands_at[VOCABULARY] = {}, at = begin + TOKENS_OF_OPTIONS;
      for (int option = 0; option < LETTERS; ++option) {
        leads_to[tokens[begin + 2 * option]] = tokens[begin + 2 * option + 1];
        stands_at[tokens[begin + 2 * option]] = begin + 2 * option;
      }
      for (int lookups = 0; lookups < MOST_HOPS; ++lookups) {
        ++at;  // the table's mark
        for (int row = 0; row < POOL; ++row, at += 2) {
          letter[at + 1] = leads_to[tokens[at]] = leads_to[tokens[at + 1]];
          column[at + 1] = lookups, leads_to_row[at + 1] = stands_at[tokens[at + 1]];
        }
        for (int key = at - 2 * POOL; key < at; key += 2) stands_at[tokens[key]] = key;
      }
      ++at;  // the question's mark
      letter[at] = leads_to[tokens[at]], column[at] = MOST_HOPS;
      if (letter[at] != targets[at]) fprintf(stderr, "window %d leads to another letter than its target\n", window), exit(1);
    }
    model.run_passes(rows, passes, SCORE_WINDOWS, &model.state->score, false);
  }
  printf("%d windows of %d tables, %d passes of %d blocks: the share of names whose letter the classifier reads\n"
         "visit  by the lookups that lead from the name to the options, 0 to %d, then the question\n",
         TRACE_WINDOWS, MOST_HOPS, passes, config.layers, MOST_HOPS - 1);
  for (int visit = 0; visit <= visits; ++visit) {
    printf("%5d ", visit);
    for (int lookups = 0; lookups <= MOST_HOPS; ++lookups) printf(" %.4f", double(right[visit][lookups]) / double(asked[visit][lookups]));
    printf("\n");
  }
  printf("attention to the row 1 to %d lookups ahead on the name's own chain, by the head that pays it the most\n", MOST_HOPS);
  for (int visit = 1; visit <= visits; ++visit) {
    printf("%5d ", visit);
    for (int lookups = 1; lookups <= MOST_HOPS; ++lookups) {
      double most = 0;
      for (int head = 0; head < config.heads; ++head) most = std::max(most, paid[visit * config.heads + head][lookups]);
      printf(" %.4f", most / payers[visit][lookups]);
    }
    printf("\n");
  }
}

// ---- The checks.

/** The looped model in float64 on the host, written from its definition and index by index. */
struct Reference {
  LoopedConfig config;
  Layout layout;
  std::vector<double> parameters;

  static void normalize(double* values, int count, double epsilon) {
    double square = 0;
    for (int i = 0; i < count; ++i) square += values[i] * values[i];
    double scale = 1 / std::sqrt(square / count + epsilon);
    for (int i = 0; i < count; ++i) values[i] *= scale;
  }
  /** output = W input, W of `outputs` rows at `at`. */
  std::vector<double> apply(size_t at, const std::vector<double>& input, int outputs) const {
    std::vector<double> output(outputs, 0.0);
    for (int i = 0; i < outputs; ++i)
      for (size_t j = 0; j < input.size(); ++j) output[i] += parameters[at + i * input.size() + j] * input[j];
    return output;
  }
  /** x += gamma rms(write) */
  void add_write(std::vector<double>& x, std::vector<double> write, double gamma) const {
    normalize(write.data(), config.width, config.row_eps);
    for (int i = 0; i < config.width; ++i) x[i] += gamma * write[i];
  }

  /** The mean loss over the targets of `windows` windows after `passes` passes; on request the letters'
      logits of every row, and the sum over all rows of the stream's mean square after each pass. */
  double loss(const std::vector<int>& tokens, const std::vector<int>& targets, int passes, std::vector<double>* logits = nullptr,
              std::vector<double>* squares = nullptr) const {
    int width = config.width, heads = config.heads, head_width = width / heads, bands = head_width / 2, context = config.context;
    double gamma = 1 / std::sqrt(2.0 * config.layers * passes), total = 0;
    int answers = 0;
    std::vector<double> table(parameters.begin(), parameters.begin() + size_t(config.vocab) * width);
    for (int token = 0; token < config.vocab; ++token) normalize(&table[size_t(token) * width], width, config.row_eps);
    if (logits) logits->clear();
    if (squares) squares->assign(passes + 1, 0.0);
    for (size_t window = 0; window < tokens.size() / context; ++window) {
      std::vector<std::vector<double>> x(context);
      auto measure = [&](int pass) {
        for (int t = 0; squares && t < context; ++t)
          for (double value : x[t]) (*squares)[pass] += value * value / width;
      };
      for (int t = 0; t < context; ++t) {
        auto row = table.begin() + size_t(tokens[window * context + t]) * width;
        x[t].assign(row, row + width);
      }
      measure(0);
      for (int pass = 1; pass <= passes; ++pass) {
        for (int block = 0; block < config.layers; ++block) {
          std::vector<std::vector<double>> queries(context), keys(context), values(context);
          for (int t = 0; t < context; ++t) {
            std::vector<double> projected = apply(layout.qkv[block], x[t], 3 * width);
            queries[t].assign(projected.begin(), projected.begin() + width);
            keys[t].assign(projected.begin() + width, projected.begin() + 2 * width);
            values[t].assign(projected.begin() + 2 * width, projected.end());
            for (std::vector<double>* turned : {&queries[t], &keys[t]})
              for (int head = 0; head < heads; ++head) {
                double* part = turned->data() + head * head_width;
                normalize(part, head_width, config.qk_eps);
                for (int band = 0; band < bands; ++band) {
                  double angle = t * std::pow(double(config.rotary_base), -2.0 * band / head_width) * std::exp(parameters[layout.offset + band]);
                  double first = part[band], second = part[band + bands];
                  part[band] = first * std::cos(angle) - second * std::sin(angle);
                  part[band + bands] = second * std::cos(angle) + first * std::sin(angle);
                }
              }
          }
          for (int t = context - 1; t >= 0; --t) {
            std::vector<double> mixed(width, 0.0);
            for (int head = 0; head < heads; ++head) {
              double scale = parameters[layout.gain[block] + head] * std::log(t + std::exp(1.0)) / std::sqrt(double(head_width));
              std::vector<double> weights(t + 1);
              double sum = 0, largest = -INFINITY;
              for (int key = 0; key <= t; ++key) {
                double product = 0;
                for (int i = head * head_width; i < (head + 1) * head_width; ++i) product += queries[t][i] * keys[key][i];
                weights[key] = scale * product, largest = std::max(largest, weights[key]);
              }
              for (double& weight : weights) weight = std::exp(weight - largest), sum += weight;
              for (int key = 0; key <= t; ++key)
                for (int i = head * head_width; i < (head + 1) * head_width; ++i) mixed[i] += weights[key] / sum * values[key][i];
            }
            add_write(x[t], apply(layout.out[block], mixed, width), gamma);
          }
          for (int t = 0; t < context; ++t) {
            std::vector<double> hidden = apply(layout.up[block], x[t], config.ffn);
            for (int unit = 0; unit < config.units(); ++unit) {
              double x = hidden[unit], sigmoid = 1 / (1 + std::exp(-x)), bound = 16 * std::tanh(x / 16), positive = std::max(0.0, bound);
              hidden[unit] = config.activation == GATED     ? bound * 16 * std::tanh(hidden[config.units() + unit] / 16) * sigmoid
                             : config.activation == GATED_6 ? 96 * std::tanh(x / 6) * std::tanh(hidden[config.units() + unit] / 16) * sigmoid
                             : config.activation == SQUARED ? positive * positive
                             : config.activation == BOUNDED_SILU ? SILU_BOUND * std::tanh(x / SILU_BOUND) * sigmoid
                             : config.activation == TIED_SWIGLU ? x * x * sigmoid
                             : config.activation == CAPPED_TIED_SWIGLU ? bound * bound * sigmoid
                                                            : x * sigmoid;
            }
            hidden.resize(config.units());
            add_write(x[t], apply(layout.down[block], hidden, width), gamma);
          }
        }
        measure(pass);
      }
      for (int t = 0; t < context; ++t) {
        double scores[LETTERS], sum = 0;
        for (int letter = 0; letter < LETTERS; ++letter) {
          scores[letter] = 0;
          for (int i = 0; i < width; ++i) scores[letter] += x[t][i] * table[size_t(letter) * width + i];
          sum += std::exp(scores[letter]);
          if (logits) logits->push_back(scores[letter]);
        }
        int target = targets[window * context + t];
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
        Reference moved = *this;
        for (size_t i = worker; i < parameters.size(); i += workers) {
          moved.parameters[i] = parameters[i] + STEP;
          double above = moved.loss(tokens, targets, passes);
          moved.parameters[i] = parameters[i] - STEP;
          double below = moved.loss(tokens, targets, passes);
          moved.parameters[i] = parameters[i];
          result[i] = (above - below) / (2 * STEP);
        }
      });
    for (std::thread& thread : threads) thread.join();
    return result;
  }
};

/** The relative error in norm of `count` values from `at`. */
template <typename Value> static double relative_error(const std::vector<Value>& values, const std::vector<double>& reference, size_t at, size_t count) {
  double difference = 0, size = 0;
  for (size_t i = at; i < at + count; ++i) {
    difference += (double(values[i]) - reference[i]) * (double(values[i]) - reference[i]);
    size += reference[i] * reference[i];
  }
  return std::sqrt(difference / size);
}

/** At each number of passes: the logits, the loss, the gradients and the stream's mean squares of the program
    against the reference, on a small shape with offsets and gains off their initial values; and at one pass,
    the letters' logits against those of v2's own forward pass, which must be the same numbers. */
template <typename Number> static void check_loop(const std::vector<int>& every_passes, Activation activation) {
  LoopedConfig config;
  config.vocab = VOCABULARY, config.width = 16, config.heads = 2, config.layers = 2, config.activation = activation;
  config.ffn = config.gated() ? 48 : 24;
  constexpr int WINDOWS = 3, QUESTIONS = 2, HOPS_HERE = 2;
  config.context = TOKENS_OF_OPTIONS + HOPS_HERE * TOKENS_OF_TABLE + QUESTIONS * TOKENS_OF_QUESTION;
  int rows = WINDOWS * config.context, counted = WINDOWS * QUESTIONS;
  std::vector<int> tokens(rows), targets(rows);
  for (int window = 0; window < WINDOWS; ++window)
    write_window(mix64(window), HOPS_HERE, QUESTIONS, config.context, ANSWER_FIRST, true, &tokens[window * config.context], &targets[window * config.context]);
  Looped<Number> model(config, ANSWER_FIRST, WINDOWS, WINDOWS);
  std::vector<float> parameters = initial_parameters(config, 0, std::is_same_v<Number, bf16>);
  std::mt19937_64 random(1);
  for (size_t i = model.L.offset; i < model.L.total; ++i)
    parameters[i] = i < model.L.gain[0] ? float(std::normal_distribution<double>(0, 0.3)(random))
                                        : float(std::uniform_real_distribution<double>(0.5, 2)(random));
  model.load(parameters);
  Reference reference{config, layout_of(config), std::vector<double>(parameters.begin(), parameters.end())};
  CUDA(cudaMemcpy(model.tokens, tokens.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(model.targets, targets.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
  const Layout& layout = model.L;
  size_t width = config.width;
  std::vector<std::pair<std::string, std::pair<size_t, size_t>>> parts = {{"table", {layout.table, config.vocab * width}}};
  for (int block = 0; block < config.layers; ++block) {
    std::string suffix = " of block " + std::to_string(block);
    parts.push_back({"qkv" + suffix, {layout.qkv[block], 3 * width * width}});
    parts.push_back({"out" + suffix, {layout.out[block], width * width}});
    parts.push_back({"up" + suffix, {layout.up[block], config.ffn * width}});
    parts.push_back({"down" + suffix, {layout.down[block], width * config.units()}});
    parts.push_back({"gains" + suffix, {layout.gain[block], size_t(config.heads)}});
  }
  parts.push_back({"offsets", {layout.offset, width / config.heads / 2}});
  for (int passes : every_passes) {
    std::vector<double> exact_logits, exact_squares;
    double exact_loss = reference.loss(tokens, targets, passes, &exact_logits, &exact_squares);
    std::vector<double> exact_gradient = reference.gradient(tokens, targets, passes);
    CUDA(cudaMemsetAsync(model.grad, 0, layout.total * sizeof(float), model.stream));
    CUDA(cudaMemsetAsync(&model.state->loss, 0, sizeof(float), model.stream));
    model.run_passes(rows, passes, counted, &model.state->loss, true);
    model.backward_passes(rows, passes);
    double loss = model.read_state().loss / counted;
    std::vector<float> logits = download(model.logits, size_t(rows) * LETTERS), gradient = download(model.grad, layout.total);
    CUDA(cudaMemsetAsync(model.squares, 0, 4 * (passes + 1) * sizeof(double), model.stream));
    model.run_passes(rows, passes, counted, &model.state->score, false);
    CUDA(cudaStreamSynchronize(model.stream));
    std::vector<double> squares = download(model.squares, 4 * (passes + 1));
    bool same = logits == download(model.logits, size_t(rows) * LETTERS);  // scoring computes what training does
    double worst_square = 0;
    for (int pass = 0; pass <= passes; ++pass)
      worst_square = std::max(worst_square, std::abs(squares[4 * pass] / exact_squares[pass] - 1));
    std::vector<std::pair<double, std::string>> errors;
    for (const auto& [label, range] : parts) errors.push_back({relative_error(gradient, exact_gradient, range.first, range.second), label});
    std::sort(errors.begin(), errors.end());
    printf("%s, %s, %d passes: logits %.1e, loss %.1e, mean squares %.1e, gradients %.1e at the median and %.1e at worst (%s); scoring's logits %s\n",
           std::is_same_v<Number, bf16> ? "BF16" : "FP32", ACTIVATIONS[activation], passes, relative_error(logits, exact_logits, 0, exact_logits.size()),
           std::abs(loss / exact_loss - 1), worst_square, errors[errors.size() / 2].first, errors.back().first,
           errors.back().second.c_str(), same ? "are training's" : "DIFFER from training's");
    if (passes == 1 && activation == SILU) {  // v2 as it stands, with all its classes
      model.forward(rows, counted, &model.state->score, false);
      CUDA(cudaStreamSynchronize(model.stream));
      std::vector<float> whole = download(model.logits, size_t(rows) * config.vocab);
      double largest = 0;
      for (int row = 0; row < rows; ++row)
        for (int letter = 0; letter < LETTERS; ++letter)
          largest = std::max(largest, std::abs(double(whole[size_t(row) * config.vocab + letter]) - logits[size_t(row) * LETTERS + letter]));
      printf("      at one pass the letters' logits are v2's to %.1e\n", largest);
    }
  }
}

/** Reads windows back token by token, follows the printed tables from the start to the options and compares
    with the target. The windows are scoring's, drawn on the device, or with `anywhere` training's, written
    on the host by the same write_window. */
static void check_questions(Order order, bool anywhere) {
  constexpr int WINDOWS = 20000, QUESTIONS = 10;
  int context = context_for(MOST_HOPS, QUESTIONS), lookups_asked[MOST_HOPS + 1] = {}, letters[LETTERS] = {}, same_row = 0, wrong = 0;
  auto require = [&](bool holds) { wrong += !holds; };
  int* device_tokens = alloc<int>(size_t(WINDOWS) * context);
  int* device_targets = alloc<int>(size_t(WINDOWS) * context);
  int* device_hops = alloc<int>(WINDOWS);
  draw_questions<<<cdiv(WINDOWS, 32), 32>>>(context, WINDOWS, QUESTIONS, order, false, TEST_SEED, nullptr, nullptr, -1, 0, device_hops, device_tokens, device_targets);
  CUDA(cudaDeviceSynchronize());
  std::vector<int> all_tokens = download(device_tokens, size_t(WINDOWS) * context), all_targets = download(device_targets, size_t(WINDOWS) * context);
  std::vector<int> hops = download(device_hops, WINDOWS);
  for (int window = 0; anywhere && window < WINDOWS; ++window)
    write_window(mix64(window), hops[window], QUESTIONS, context, order, true, &all_tokens[size_t(window) * context], &all_targets[size_t(window) * context]);
  for (int window = 0; window < WINDOWS; ++window) {
    const int *tokens = &all_tokens[size_t(window) * context], *targets = &all_targets[size_t(window) * context];
    std::vector<std::vector<std::pair<int, int>>> tables;
    int at = order == ANSWER_FIRST ? TOKENS_OF_OPTIONS : 0;
    while (tokens[at] == TABLE_MARK) {
      tables.emplace_back(), ++at;
      for (int row = 0; row < POOL; ++row, at += 2) tables.back().push_back({tokens[at], tokens[at + 1]});
    }
    require(int(tables.size()) == hops[window]);
    int options = order == ANSWER_FIRST ? 0 : at;
    if (order == ANSWER_FIRST) std::reverse(tables.begin(), tables.end());
    else at += TOKENS_OF_OPTIONS;
    std::vector<int> names;
    for (const auto& [key, value] : tables[0]) names.push_back(key);
    for (size_t table = 0; table < tables.size(); ++table) {
      std::vector<int> keys, values, next;
      for (const auto& [key, value] : tables[table]) keys.push_back(key), values.push_back(value), names.push_back(value);
      if (table + 1 < tables.size()) {
        for (const auto& [key, value] : tables[table + 1]) next.push_back(key);
        std::sort(values.begin(), values.end()), std::sort(next.begin(), next.end());
        require(values == next);
      }
    }
    for (int name : names) require(name >= FIRST_NAME && name < TABLE_MARK);
    std::sort(names.begin(), names.end());
    require(std::unique(names.begin(), names.end()) == names.end());
    require(int(names.size()) == (hops[window] + 1) * POOL);
    int targets_seen = 0;
    for (int question = 0; question < QUESTIONS; ++question) {
      require(tokens[at++] == QUESTION_MARK);
      int name = tokens[at], first_row = -1, lookups = 0;
      for (const auto& table : tables) {  // a name is the key of one table at most, so the chain starts at that one
        auto row = std::find_if(table.begin(), table.end(), [&](const auto& pair) { return pair.first == name; });
        if (row == table.end()) {
          require(anywhere && lookups == 0);
          continue;
        }
        if (first_row < 0) first_row = int(row - table.begin());
        name = row->second, ++lookups;
      }
      int answer = -1;
      int seen = 0;
      for (int row = 0; row < LETTERS; ++row) {
        require(tokens[options + 2 * row + 1] >= 0 && tokens[options + 2 * row + 1] < LETTERS);
        seen |= 1 << tokens[options + 2 * row + 1];
        if (tokens[options + 2 * row] == name) answer = tokens[options + 2 * row + 1];
      }
      require(seen == (1 << LETTERS) - 1);
      require(targets[at] == answer && answer >= 0);
      ++at, ++letters[answer], ++targets_seen, ++lookups_asked[lookups], same_row += first_row == answer;
    }
    for (; at < context; ++at) require(tokens[at] == PADDING);
    for (int i = 0; i < context; ++i) targets_seen -= targets[i] >= 0;
    require(targets_seen == 0);
  }
  printf("%s, starts %s: %d windows, %d questions: %d violations\nquestions by lookups, from 0",
         order == ANSWER_FIRST ? "options and last table first" : "first table first", anywhere ? "anywhere" : "at the first table", WINDOWS,
         WINDOWS * QUESTIONS, wrong);
  for (int n = 0; n <= MOST_HOPS; ++n) printf(" %d", lookups_asked[n]);
  printf("\nanswers by letter");
  for (int count : letters) printf(" %d", count);
  printf("\nthe start's row in its table is the answer's letter in %d, %.4f of all\n", same_row, double(same_row) / (WINDOWS * QUESTIONS));
  if (wrong) exit(1);
}

// ---- (a / b + c) mod 97, as v2's --divide: the same windows a, b, c answered by q at c, the same halves
//    of the table for the same seed and the same draws, for a model of any activation and number of passes.

/** Every triple with b != 0 as a, b, c, q, shuffled by the seed as v2 does; the first half is trained on. */
static std::vector<std::array<int, 4>> shuffled_triples(uint64_t seed) {
  std::vector<std::array<int, 4>> triples;
  for (int a = 0; a < MODULUS; ++a)
    for (int b = 1; b < MODULUS; ++b) {
      int quotient = 0;
      while (quotient * b % MODULUS != a) ++quotient;
      for (int c = 0; c < MODULUS; ++c) triples.push_back({a, b, c, (quotient + c) % MODULUS});
    }
  uint64_t state = seed ^ 0x6469766964650001ull;
  for (size_t i = triples.size() - 1; i > 0; --i) std::swap(triples[i], triples[mix64(++state) % (i + 1)]);
  return triples;
}

constexpr int MOST_HIDDEN_PAIRS = 4000;  // their triples and as many to take their place fit in one half

/** Holds out every triple of `pairs` pairs (a / b, c), as `hiding` of capri_milli_mixed/src/data.rs: the first of all
    pairs in an order the seed draws. As many held-out triples of other pairs, from the end, take the places of the
    ones that leave the trained half. Returns how many triples are hidden; they end the held-out half. */
static size_t hide_pairs(std::vector<std::array<int, 4>>& triples, uint64_t seed, int pairs) {
  if (!pairs) return 0;
  auto shuffle = [](auto& items, uint64_t state) {
    for (size_t last = items.size() - 1; last > 0; --last) {
      const uint64_t bound = last + 1, threshold = (0 - bound) % bound;
      uint64_t value;
      do value = mix64(state), state += 0x9e3779b97f4a7c15ull; while (value < threshold);
      std::swap(items[last], items[value % bound]);
    }
  };
  std::vector<int> order(MODULUS * MODULUS);
  std::iota(order.begin(), order.end(), 0);
  shuffle(order, seed ^ 0x6869646570616972ull);
  std::vector<char> chosen(order.size());
  for (int pair = 0; pair < pairs; ++pair) chosen[order[pair]] = 1;
  auto stays = [&](const std::array<int, 4>& triple) { return !chosen[(triple[3] + MODULUS - triple[2]) % MODULUS * MODULUS + triple[2]]; };
  auto middle = triples.begin() + triples.size() / 2;
  std::vector<std::array<int, 4>> seen(triples.begin(), middle), held(middle, triples.end());
  auto moved = std::stable_partition(seen.begin(), seen.end(), stays), away = std::stable_partition(held.begin(), held.end(), stays);
  std::vector<std::array<int, 4>> hidden(away, held.end());
  hidden.insert(hidden.end(), moved, seen.end());
  auto back = away - (seen.end() - moved);
  shuffle(hidden, seed ^ 0x6869646570616973ull);
  auto end = std::copy(seen.begin(), moved, triples.begin());
  end = std::copy(back, away, end);
  end = std::copy(held.begin(), back, end);
  std::copy(hidden.begin(), hidden.end(), end);
  return hidden.size();
}

/** The loss per triple and the share answered, of the first `count` triples of `data`. */
template <typename Number>
static std::pair<double, double> score_triples(Looped<Number>& model, const int* data, size_t count, int passes, int* hits) {
  double loss = 0;
  CUDA(cudaMemsetAsync(hits, 0, sizeof(int), model.stream));
  for (size_t first = 0; first < count; first += model.score_windows) {
    int windows = int(std::min<size_t>(model.score_windows, count - first)), rows = 3 * windows;
    CUDA(cudaMemsetAsync(&model.state->score, 0, sizeof(float), model.stream));
    triple_windows<<<cdiv(windows, 256), 256, 0, model.stream>>>(data, count, windows, 0, nullptr, first, 0, model.tokens, model.targets);
    model.run_passes(rows, passes, windows, &model.state->score, false);
    answer_hits<<<cdiv(size_t(rows) * 32, 256), 256, 0, model.stream>>>(model.logits, model.targets, rows, model.classes, hits);
    loss += model.read_state().score;
  }
  return {loss / double(count), double(download(hits, 1)[0]) / double(count)};
}

template <typename Number> static void train_division(LoopedConfig config, const Run& run) {
  config.vocab = MODULUS, config.context = 3;
  const int passes = run.passes ? run.passes : 1;
  std::vector<std::array<int, 4>> triples = shuffled_triples(run.seed);
  size_t half = triples.size() / 2, hidden = hide_pairs(triples, run.seed, run.hide_pairs), others = half - hidden;
  int *seen = alloc<int>(4 * triples.size()), *held = seen + 4 * half, *away = held + 4 * others, *hits = alloc<int>(1);
  CUDA(cudaMemcpy(seen, triples.data(), triples.size() * sizeof(triples[0]), cudaMemcpyHostToDevice));
  Looped<Number> model(config, run.order, run.windows, DIVIDE_SCORE_WINDOWS, passes);
  model.classes = MODULUS;
  model.load(initial_parameters(config, run.seed, std::is_same_v<Number, bf16>));
  printf("(a / b + c) mod %d: %zu triples, %zu in each half; %d blocks, width %d, %d heads, feed-forward %d: %zu parameters, %d passes, %s\n",
         MODULUS, triples.size(), half, config.layers, config.width, config.heads, config.units(), model.L.total, passes, ACTIVATIONS[config.activation]);
  printf("%d windows an update, rate %g, decay %g, %d updates, seed %llu\n", run.windows, config.rate, config.decay, config.updates,
         (unsigned long long)run.seed);
  if (hidden) printf("%d pairs (a / b, c) hidden whole: %zu triples, not among the held-out ones below\n", run.hide_pairs, hidden);
  auto draw = [&] {
    triple_windows<<<cdiv(run.windows, 256), 256, 0, model.stream>>>(seen, half, run.windows, run.seed, model.state, 0, 0, model.tokens, model.targets);
  };
  auto start = std::chrono::steady_clock::now();
  model.update_passes(draw, passes, run.windows);  // eager, so that cuBLAS picks its kernels before the capture
  cudaGraph_t graph;
  cudaGraphExec_t replay;
  CUDA(cudaStreamBeginCapture(model.stream, cudaStreamCaptureModeGlobal));
  model.update_passes(draw, passes, run.windows);
  CUDA(cudaStreamEndCapture(model.stream, &graph));
  CUDA(cudaGraphInstantiate(&replay, graph, 0));
  std::array<std::pair<double, int>, 3> marks = {{{0.5, 0}, {0.9, 0}, {0.99, 0}}};  // the first report to answer such a share of held-out triples
  for (int step = 2; step <= config.updates; ++step) {
    CUDA(cudaGraphLaunch(replay, model.stream));
    if (run.save_every && step % run.save_every == 0) {
      CUDA(cudaStreamSynchronize(model.stream));
      write_vector(std::filesystem::path(run.save).replace_extension().string() + "-" + std::to_string(step) + ".f32", download(model.master, model.L.total).data(), model.L.total);
    }
    if (step % DIVISION_REPORT_EVERY && step != config.updates) continue;
    CUDA(cudaStreamSynchronize(model.stream));
    std::vector<double> losses = download(model.losses, 2 * (MOST_PASSES + 1));
    CUDA(cudaMemsetAsync(model.losses, 0, 2 * (MOST_PASSES + 1) * sizeof(double), model.stream));
    auto [seen_loss, seen_share] = score_triples(model, seen, DIVIDE_SAMPLE, passes, hits);
    auto [held_loss, held_share] = score_triples(model, held, DIVIDE_SAMPLE, passes, hits);
    for (auto& [share, update] : marks)
      if (!update && held_share >= share) update = step;
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    char pairs[64] = "";
    if (hidden) {
      auto [loss, share] = score_triples(model, away, std::min(DIVIDE_SAMPLE, hidden), passes, hits);
      snprintf(pairs, sizeof pairs, "  hidden pairs %.4f right %.4f", loss, share);
    }
    printf("%6d  train %.4f  seen %.4f right %.4f  held-out %.4f right %.4f%s  %s  %.1f s\n", step, losses[2 * passes] / losses[2 * passes + 1],
           seen_loss, seen_share, held_loss, held_share, pairs, sizes(model).c_str(), seconds);
    fflush(stdout);
  }
  CUDA(cudaGraphExecDestroy(replay));
  CUDA(cudaGraphDestroy(graph));
  if (!run.save.empty()) write_vector(run.save, download(model.master, model.L.total).data(), model.L.total);
  auto [seen_loss, seen_share] = score_triples(model, seen, half, passes, hits);
  auto [held_loss, held_share] = score_triples(model, held, others, passes, hits);
  printf("whole halves: seen %.6f right %.6f  held-out %.6f right %.6f\n", seen_loss, seen_share, held_loss, held_share);
  if (hidden) {
    auto [loss, share] = score_triples(model, away, hidden, passes, hits);
    printf("hidden pairs, all %zu triples: %.6f right %.6f\n", hidden, loss, share);
  }
  for (auto [share, update] : marks)
    if (update) printf("held-out %.2f first at update %d\n", share, update);
    else printf("held-out %.2f never\n", share);
}

/** That `hide_pairs` keeps every triple once and the halves' sizes, and trains on no triple of a hidden pair. */
static void check_hidden_pairs() {
  for (uint64_t seed : {0, 1, 2}) {
    std::vector<std::array<int, 4>> plain = shuffled_triples(seed), triples = plain;
    const size_t hidden = hide_pairs(triples, seed, 500), half = triples.size() / 2;
    auto pair = [](const std::array<int, 4>& triple) { return (triple[3] + MODULUS - triple[2]) % MODULUS * MODULUS + triple[2]; };
    std::vector<int> trained(MODULUS * MODULUS), away(MODULUS * MODULUS), others(MODULUS * MODULUS);
    for (size_t at = 0; at < triples.size(); ++at) ++(at < half ? trained : at < triples.size() - hidden ? others : away)[pair(triples[at])];
    size_t pairs = 0, leaks = 0, least = triples.size();
    for (int at = 0; at < MODULUS * MODULUS; ++at) {
      pairs += away[at] > 0;
      leaks += away[at] && (trained[at] || others[at] || away[at] != MODULUS - 1);
      if (!away[at]) least = std::min<size_t>(least, trained[at]);
    }
    std::sort(plain.begin(), plain.end()), std::sort(triples.begin(), triples.end());
    if (plain != triples || hidden != 500 * 96 || pairs != 500 || leaks) { fprintf(stderr, "seed %llu: the hidden pairs are not hidden\n", (unsigned long long)seed); exit(1); }
    printf("seed %llu: 500 pairs hidden whole, %zu triples, none trained on; every other pair has at least %zu in training\n", (unsigned long long)seed, hidden, least);
  }
}

/** One update's logits and gradients at one pass with SiLU on the division task, against those of v2's own program. */
template <typename Number> static void check_division() {
  LoopedConfig config;
  config.activation = SILU;
  config.vocab = MODULUS, config.context = 3, config.width = 128, config.heads = 4, config.ffn = 128, config.layers = 4;
  constexpr int WINDOWS = 512;
  std::vector<std::array<int, 4>> triples = shuffled_triples(0);
  for (const auto& [a, b, c, q] : triples)
    if (b == 0 || (q + MODULUS - c) % MODULUS * b % MODULUS != a) { fprintf(stderr, "%d / %d + %d is not %d\n", a, b, c, q); exit(1); }
  int* data = alloc<int>(4 * triples.size());
  CUDA(cudaMemcpy(data, triples.data(), triples.size() * sizeof(triples[0]), cudaMemcpyHostToDevice));
  Looped<Number> model(config, ANSWER_FIRST, WINDOWS, WINDOWS, 1);
  Model<Number> plain(config, WINDOWS, WINDOWS);
  model.classes = MODULUS;
  std::vector<float> parameters = initial_parameters(config, 0, std::is_same_v<Number, bf16>);
  int rows = 3 * WINDOWS;
  auto prepare = [&](Model<Number>& one) {
    one.load(parameters);
    CUDA(cudaMemsetAsync(one.grad, 0, one.L.total * sizeof(float), one.stream));
    triple_windows<<<cdiv(WINDOWS, 256), 256, 0, one.stream>>>(data, triples.size(), WINDOWS, 0, nullptr, 0, 0, one.tokens, one.targets);
  };
  prepare(model), prepare(plain);
  model.run_passes(rows, 1, WINDOWS, &model.state->loss, true), model.backward_passes(rows, 1);
  plain.forward(rows, WINDOWS, &plain.state->loss, true), plain.backward(rows);
  CUDA(cudaStreamSynchronize(model.stream));
  CUDA(cudaStreamSynchronize(plain.stream));
  std::vector<float> logits = download(model.logits, size_t(rows) * MODULUS), reference = download(plain.logits, size_t(rows) * MODULUS);
  std::vector<float> gradient = download(model.grad, model.L.total), expected = download(plain.grad, plain.L.total);
  size_t unequal = 0;
  for (size_t i = 0; i < logits.size(); ++i) unequal += logits[i] != reference[i];
  std::vector<double> wide(expected.begin(), expected.end());
  printf("%s, (a / b + c) mod %d: %zu triples right; %zu of %zu logits differ from v2's, the gradient by %.1e\n",
         std::is_same_v<Number, bf16> ? "BF16" : "FP32", MODULUS, triples.size(), unequal, logits.size(),
         relative_error(gradient, wide, 0, gradient.size()));
}

#ifndef CAPRI_MILLI_V3_WITHOUT_MAIN  // set by programs that include this one
int main(int count, char** values) {
  std::vector<std::string> arguments(values + 1, values + count);
  std::string mode = arguments.empty() ? "" : arguments[0], path;
  bool exact = false;
  LoopedConfig config;
  Run run;
  config.vocab = VOCABULARY, config.layers = 4;
  std::pair<std::string, int*> numbers[] = {
      {"--width", &config.width},   {"--heads", &config.heads},     {"--feed-forward", &config.ffn}, {"--layers", &config.layers},
      {"--windows", &run.windows},  {"--questions", &run.questions}, {"--updates", &config.updates},  {"--hops", &run.hops},
      {"--passes", &run.passes},    {"--save-every", &run.save_every}, {"--hide-pairs", &run.hide_pairs}};
  bool understood = mode == "train" || mode == "divide" || mode == "check-division" || mode == "check" || mode == "check-questions" || ((mode == "evaluate" || mode == "trace") && arguments.size() > 1);
  for (size_t i = mode == "evaluate" || mode == "trace" ? 2 : 1; understood && i < arguments.size(); ++i) {
    auto number = std::find_if(std::begin(numbers), std::end(numbers), [&](const auto& option) { return option.first == arguments[i]; });
    bool more = i + 1 < arguments.size();
    if (number != std::end(numbers) && more) *number->second = std::stoi(arguments[++i]);
    else if (arguments[i] == "--fp32") exact = true;
    else if (arguments[i] == "--activation" && more) {
      auto name = std::find(std::begin(ACTIVATIONS), std::end(ACTIVATIONS), arguments[++i]);
      understood = name != std::end(ACTIVATIONS);
      if (understood) config.activation = Activation(name - std::begin(ACTIVATIONS));
    }
    else if (arguments[i] == "--source-order") run.order = START_FIRST;
    else if (arguments[i] == "--first-starts") run.anywhere = false;
    else if (arguments[i] == "--rate" && more) config.rate = std::stod(arguments[++i]);
    else if (arguments[i] == "--decay" && more) config.decay = std::stod(arguments[++i]);
    else if (arguments[i] == "--seed" && more) run.seed = std::stoull(arguments[++i]);
    else if (arguments[i] == "--save" && more) run.save = arguments[++i];
    else understood = false;
  }
  const int most_passes = mode == "trace" ? SCORED_PASSES.back() : MOST_PASSES;  // what the activations and the sums have room for
  if (!understood || run.questions < 1 || run.windows < 1 || run.hops < 1 || run.hops > MOST_HOPS || run.passes < 0 ||
      run.passes > most_passes || config.updates < 1 || run.save_every < 0 || (run.save_every && (mode != "divide" || run.save.empty())) ||
      run.hide_pairs < 0 || run.hide_pairs > MOST_HIDDEN_PAIRS || (run.hide_pairs && mode != "divide")) {
    fprintf(stderr, "usage: see the head of capri_milli_v3.cu\n");
    return 2;
  }
  config.context = context_for(run.hops, run.questions);
  if (config.gated()) config.ffn *= 2;  // --feed-forward counts the units, ffn the rows of Up
  if (mode == "check-questions") {
    for (Order order : {ANSWER_FIRST, START_FIRST})
      for (bool anywhere : {false, true}) check_questions(order, anywhere);
  }
  else if (mode == "check-division") check_hidden_pairs(), check_division<float>(), check_division<bf16>();
  else if (mode == "divide") exact ? train_division<float>(config, run) : train_division<bf16>(config, run);
  else if (mode == "check") {
    for (Activation activation : {SILU, GATED, GATED_6, SQUARED, BOUNDED_SILU, TIED_SWIGLU, CAPPED_TIED_SWIGLU}) check_loop<float>({1, 2, 3, 5}, activation), check_loop<bf16>({1, 5}, activation);
  }
  else if (mode == "evaluate") exact ? evaluate<float>(config, run.order, arguments[1]) : evaluate<bf16>(config, run.order, arguments[1]);
  else if (mode == "trace") {
    int passes = run.passes ? run.passes : MOST_PASSES;
    exact ? trace<float>(config, arguments[1], passes) : trace<bf16>(config, arguments[1], passes);
  }
  else exact ? train_looped<float>(config, run) : train_looped<bf16>(config, run);
  CUDA(cudaDeviceSynchronize());
  free_all();
  return 0;
}
#endif
