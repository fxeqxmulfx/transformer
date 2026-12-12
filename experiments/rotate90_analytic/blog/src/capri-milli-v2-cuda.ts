import type { Article } from "./articles.ts";
import source from "../../../capri_milli_v2/capri_milli_v2.cu?raw";
import program from "../../../capri_milli_v2/capri_milli_v2.cu?url&no-inline";
import comparison from "../../../capri_milli_v2/compare.py?url&no-inline";

/** The lines that begin the pieces of the CUDA program after the first, in the order of the file. */
const starts = [
  "#define CUDA(call)",
  "// ---- Kernels.",
  "/** Sum over aligned groups",
  "/** Attention runs as batched",
  "template <typename T> __global__ void silu(",
  "__device__ uint64_t mix64(",
  "// ---- The model and its training.",
  "  /** The same product for `items` items",
  "  /** The table normalized",
  "  void optimize(",
  "/** Capri-Initialization v1",
  "// N-Hop Lookup (stress",
  "/** One update on the weights",
];

/** The program cut before each of `starts`, so that the pieces show every line once, in order. */
function cut(text: string) {
  const lines = text.split("\n");
  const first = [0];
  for (const start of starts) {
    const from = first[first.length - 1];
    const at = lines.findIndex((line, i) => i > from && line.startsWith(start));
    if (at < 0) throw new Error(`capri_milli_v2.cu has no line starting with ${JSON.stringify(start)} after line ${from + 1}`);
    first.push(at);
  }
  return first.map((from, i) => {
    const text = lines.slice(from, first[i + 1]).join("\n").trimEnd();
    return { label: `capri_milli_v2.cu, lines ${from + 1}–${from + text.split("\n").length}`, text };
  });
}

const [header, tools, norms, rotation, attention, elementwise, graph, memory, products, passes, training, setup, lookup, entry] =
  cut(source);

const code = { label: "capri_milli_v2.cu, the whole program", href: program };
const check = { label: "compare.py, the comparison of both programs with the float64 model", href: comparison };

/** The sections that show the CUDA program, every line of it, in the order of the file. */
export const cudaSections: Article["sections"] = [
  {
    title: "What is left without PyTorch?",
    paragraphs: [
      "Everything so far leans on PyTorch. Autograd differentiates the model, Inductor writes the elementwise kernels, cuBLAS runs the products. How much of that would we have to write ourselves to train the same model?",
      "All of it but the products. capri_milli_v2.cu is the same program in one CUDA file: cuBLAS for the matrix products, and every other kernel written out by hand, forward and backward. The next sections show it whole, in the order of the file.",
      "It computes the same model. In FP32 its logits agree with the float64 model to 4.5 · 10⁻⁷ and its gradients to 1.5 · 10⁻⁶ at the median, the rounding of FP32 sums; in BF16 its errors are the size of the Python program's. And it is faster: 11.6 to 11.8 s for updates 1,000 to 10,000, against 12.6 to 12.7 s, five seeds each.",
      "It also takes any shape the command line asks for: any width that splits into heads of even width, any feed-forward width, context and depth. The float64 check agrees to FP32 rounding at heads of 2, 24, 48, 96 and 128 channels, at 40 heads, and at 1, 3 and 5 blocks.",
      "The file opens as the Python one does: how to build and run it, the same Config, the same training constants. Config has four fields more. updates is the length of training, a constant in the Python file; N-Hop Lookup, near the end of the file, trains for longer. rate and decay are AdamW's peak rate and weight decay, constants in the Python file. norms adds the size of the matrices to every report.",
    ],
    listing: header,
    closingParagraphs: [
      "One template parameter, T, builds both precisions: bf16 for training, and float for the check against float64, where every product is summed in exact FP32.",
    ],
    sources: [code, check],
  },
  {
    title: "What does the GPU need before the first kernel?",
    paragraphs: [
      "A few tools come first. CUDA and CUBLAS stop the program at a failing call and name its line. alloc zeroes every buffer it allocates and remembers it, so that free_all can release them all at exit; compute-sanitizer's leak check caught a first version that left them to the driver.",
      "wsd is the Python function of the same name. It is marked __host__ __device__ because the update computes its own learning rate on the GPU, inside the CUDA graph, and it takes the number of updates as an argument, since here the length of training is an option.",
      "Layout lays every parameter out in one flat FP32 array: the table and the matrices first, then the 16 offsets and the gains. AdamW then is one kernel over one array. The first decayed entries are those that get weight decay, and those that the model also keeps as BF16; the offsets and the gains get neither.",
      "Dims carries the shape to the kernels, together with the size of a lane group, which the Q/K kernels need. State holds what the graph reads and writes on the GPU between updates: the update count and the number of updates, the rate, AdamW's bias corrections and the loss sums.",
    ],
    listing: tools,
  },
  {
    title: "How does a kernel normalize a row?",
    paragraphs: [
      "Most kernels here give one warp of 32 threads to a row. For RMSNorm over 128 channels each thread squares four numbers, warp_sum adds the 32 partial sums in five shuffles, and every thread then scales its four numbers by 1/rms. The reciprocal is kept for the backward pass.",
      "add_rms is a whole write into the residual stream, x + γ · rms(o), in one pass. rms_bwd is its derivative. With y = o/rms(o) and g the incoming gradient, the gradient of γ y with respect to o is γ/rms(o) · (g − y · mean(g · y)): the part of g along y is removed, because scaling o does not change y.",
      "Every value is read through f32 and written through to, so a kernel computes in FP32 whatever T is. That is the guide's rule for norms: inputs and outputs in low precision, high precision inside.",
    ],
    listing: norms,
  },
  {
    title: "How do queries and keys get their angles?",
    paragraphs: [
      "angles fills a small table for each block: for each position t and pair b, cos θ, sin θ and θ itself, with θ = t · 10000^(−b/16) · exp(α_b), and the SSMax factor ln(min(t, 63) + e)/√32 of each row.",
      "qk_prep gives each (row, head) a group of lanes: a power of two up to 32, as wide as the head's pairs of channels when it can be. At the default shape a head has 16 pairs, its group 16 lanes, one pair each, and two heads share a warp. A head of 128 channels has 64 pairs, and each of its 32 lanes takes two. The lanes of a group add their squares with group_sum, a shuffle sum over the group, so both RMSNorms, the rotation and the SSMax scale happen in registers, between one BF16 read and one BF16 write.",
      "The template flag One marks the common case, a group that spans all the pairs. Then each lane's loop runs at most once, and the compiler, knowing it, keeps the pair in registers. Without the flag the general loops made qk_prep 7% slower and qk_bwd 28% slower at the default shape.",
      "qk_bwd runs the chain backwards, through the scale, the rotation and both norms, and collects two small gradients on the way. The angle of pair b is θ = t · 10000^(−b/16) · exp(α_b), so ∂θ/∂α_b = θ, and the offset's gradient is the sum of dθ · θ over every row and head. The scaled query is the turned query times s and the SSMax factor, so a gain's gradient is the sum of the scaled query's gradient times the turned query, times the SSMax factor. A first pass over a lane's pairs sums what the norms' backward needs; after the group sums, a second pass writes the gradients. Each block of threads sums the two small gradients in shared memory, dh/2 + heads floats, and adds them to the global sums once.",
    ],
    listing: rotation,
  },
  {
    title: "What is left of attention?",
    paragraphs: [
      "Attention's products are cuBLAS calls, made by the model further down. What remains are the softmax and its backward. softmax_rows reads row i of a window's 64 × 64 scores, takes the maximum over the keys j ≤ i, and writes exp(s − max)/sum, with zeros above the diagonal. The row is BF16 in memory and FP32 in registers. Given filled > 0, it serves the sampler instead: each row keeps its first filled keys, the filled slots of a KV cache.",
      "softmax_bwd needs one number per row besides the row itself: δ = Σ_j P_j dP_j. Since O = Σ_j P_j V_j and dP_j = dO · V_j, that sum equals dO · O, a dot product over the head's 32 channels instead of the 64 entries of the row. Then dS_j = P_j (dP_j − δ).",
    ],
    listing: attention,
  },
  {
    title: "What else runs elementwise?",
    paragraphs: [
      "silu and silu_bwd take one thread per number. The derivative of x · σ(x) is σ(x) · (1 + x · (1 − σ(x))), and silu_bwd overwrites the incoming gradient with the outgoing one.",
      "embed copies the normalized table row of each character into the residual stream. Its backward adds the gradient of every position into the row of its character with FP32 atomicAdd, the counterpart of compiled F.embedding's FP32 sum. The order of such atomic additions changes from run to run, one reason why two runs of one seed are not identical.",
      "cross_entropy gives a warp to the 65 FP32 logits of a row: it subtracts their maximum, takes the log of the summed exponentials, and adds lse − z_target to the loss. In training it also writes the gradient of the mean loss, (softmax − one-hot)/counted, rounded to BF16 for the products that follow. counted is the number of rows that have a target. On text that is every row. N-Hop Lookup, at the end of the file, asks for an answer only at some positions and gives the others the target −1: they add no loss and get a zero gradient.",
    ],
    listing: elementwise,
  },
  {
    title: "How does an update run without the CPU?",
    paragraphs: [
      "To replay an update as a CUDA graph, everything that changes from one update to the next has to be computed on the GPU. draw_windows draws the 32 window starts from a hash of the seed, the update count and the window index. mix64 is the mixing step of splitmix64, so a seed always gives the same windows, and every update new ones.",
      "finish_backward is one warp. It caps the offsets' gradient at norm 1, counts the update, computes the update's learning rate from the peak rate and wsd, and AdamW's bias corrections, and adds the update's mean loss to the running total.",
      "adamw is PyTorch's AdamW on the FP32 masters, with Config's weight decay on the first decayed entries. In the same pass it rounds each updated master into the model's BF16 copy, the job MasterAdamW does in the Python program.",
    ],
    listing: graph,
  },
  {
    title: "Where does the model keep its tensors?",
    paragraphs: [
      "Model allocates everything once. Activations holds everything a block writes except the stream it hands to the next block, and that is what the backward pass will need: the stream between attention and the feed-forward network, q, k and v, the attention output, the projections, the reciprocal RMS of every norm, and P. The gradients flow through a few buffers that the blocks share.",
      "How many sets of Activations? Training needs one per block, since the backward pass reads them all, but only for the 32 windows of an update. Scoring and sampling read nothing back, so all their blocks share a single set, sized for the 128 windows of a scoring pass, and pass the stream back and forth between the two buffers ys. Memory therefore grows with depth by the training batch alone.",
      "Attention's products run over 32 windows × 4 heads = 128 small matrices at once. cublasGemmBatchedEx takes them as arrays of pointers on the GPU, one per (window, head), and pointers builds those arrays once. Since no buffer ever moves, the CUDA graph can replay the same calls for every update.",
      "The constructor checks the one thing the kernels assume, a width that splits into heads of even width, since LeRoPE turns channels in pairs. Then it picks the size of a lane group.",
    ],
    listing: memory,
  },
  {
    title: "How are the products called?",
    paragraphs: [
      "strided is batched's sibling for operands that sit at a fixed stride, with no pointer arrays. attend is attention in three calls: S = QKᵀ for all 128 matrices, the softmax, and O = PV. attend_bwd runs the four products of its backward around softmax_bwd.",
      "attend_cache is the sampler's attention at one position. Two strided copies put every head's new key and value into slot t mod 64 of the block's cache. Two strided products, one item per head, then score the query against the filled slots and mix their values, around the same softmax_rows. The scores and probabilities are BF16 where the forward pass rounds them, so at the default shape the sampler's logits agree with the forward pass to 9.4 · 10⁻⁵.",
      "prepare_qk fills the angle table and calls qk_prep, with One when one_band says the lane groups span the heads' pairs.",
      "cuBLAS reads matrices column by column, as the transposes of our row-major ones. A row-major product C = AB is therefore the column-major product Cᵀ = BᵀAᵀ, so gemm passes B before A. linear, linear_dx and linear_dw are the three products of a linear layer: forward, the gradient of its input, and the gradient of its weight. The weight's gradient goes straight into the FP32 gradient buffer, which every update clears first.",
      "Every call asks cuBLAS for FP32 sums, CUBLAS_COMPUTE_32F. With BF16 operands that runs on tensor cores. With float operands it is exact FP32, without TF32, the precision the float64 check needs.",
    ],
    listing: products,
  },
  {
    title: "What do forward and backward look like without autograd?",
    paragraphs: [
      "forward is the Python forward written out: normalize the table and look up the characters; for each block qkv, the queries and keys, attention, and the rest of the block in finish_block; at the end the classifier's product into FP32 logits, and the loss. In training each block writes into its own Activations and the next stream buffer of xs; when scoring, into the shared set and the other of the two ys.",
      "backward is the same list read from the bottom up, each line answered by its mirror: rms_bwd for add_rms, linear_dx and linear_dw for linear, silu_bwd for silu, attend_bwd for attend, qk_bwd for qk_prep. dx carries the gradient of the residual stream from block to block. The two writes of a block add their gradients into it with beta = 1, because the stream reached both.",
      "The table gets gradients from both ends, from the classifier and from the lookup. Both go into one FP32 buffer, and one rms_bwd carries them back through the table's normalization.",
    ],
    listing: passes,
  },
  {
    title: "How does it train, score and sample?",
    paragraphs: [
      "update is what the CUDA graph records: clear the gradients, draw the windows, forward, backward, finish_backward and adamw. Nothing in it reads back to the CPU, so all of it can be captured. The draw comes in as a function, so that text and N-Hop Lookup share the rest.",
      "score reads a split in consecutive windows, 128 at a time, and sums the loss on the GPU. step is one position of the KV-cache path: embed one character, then for each block the projections and attend_cache against that block's ring of keys and values. sample draws a character from step's logits on the CPU, 500 times.",
    ],
    listing: training,
  },
  {
    title: "Where do the weights come from?",
    paragraphs: [
      "initial draws Capri-Initialization v1 on the CPU with mt19937_64: the table, Q, K, V, the output and Up from N(0, 1/128), Down from N(0, 1/512), offsets 0 and gains 1. In BF16 the masters start as BF16 values, as the Python program's do. The laws are the same as PyTorch's, but the draws are not, so seed 0 here is not seed 0 there.",
      "run is the training loop that text and N-Hop Lookup share. It runs the first update eagerly so that cuBLAS picks its kernels, captures the second update in a CUDA graph without running it, and replays the graph to the last update, printing a line every 250 updates with whatever report returns. With --norms the line ends with what norms returns: it copies the masters back to the CPU and gives the RMS of the table and of each kind of matrix, over all blocks, as a multiple of its initial 1/√(fan-in). train is the Python main: it loads and splits the text, and gives run its window draw and the validation score.",
    ],
    listing: setup,
  },
  {
    title: "How does it ask N-Hop Lookup questions?",
    paragraphs: [
      "Tiny Shakespeare rewards local statistics: most of what predicts a character sits in the few characters before it. A task that needs steps in series asks something else. N-Hop Lookup, from the stress tests this project collects, is one: follow a chain of lookups through tables printed in the context.",
      "Here is the idea on a small scale. The names are tokens 0 to 59. A window first prints ten tables, each a bar token and then five rows, key before value. Table 1 maps five names onto five others, say 17 → 42 among its rows; table 2 maps those five onto five more, say 42 → 5. Then come the questions: a token that means \"2 hops\", then the name 17. The answer is where two lookups lead, 17 → 42 → 5, and the model has to give 5 at the position of 17.",
      "Ten tables take 110 tokens. At a context of 256 the other 146 hold 73 questions, each of 1 to 10 hops. Only the names that start a question have a target; every other position gets −1, which is what counted in cross_entropy is for. The answer to an n-hop question is always one of the five names of table n's values, so guessing among those five scores 20%. A model that has learned which names can answer, but not how to look them up, stops there.",
      "draw_lookups writes one window per thread, on the GPU and inside the CUDA graph, so every update sees new tables. A partial shuffle picks 55 of the 60 names as 11 groups of five, and table t maps group t onto group t + 1. Each table is printed in a fresh order of its rows, so a row's place says nothing about where its value leads. Validation and test windows come from fixed seeds, the same for every run.",
      "lookup_hits counts, for each hop count, the questions whose largest logit is the answer. lookup_score runs the forward pass over 1,024 or 8,192 windows and returns the mean loss per question together with those counts.",
      "train_lookup is train for this task, with one addition. Drawn evenly from 1 to 10 hops from the first update, the questions taught the model the groups of five and never the lookup, not even the one-hop lookup, which it learned in 1,000 updates when asked nothing else. So the most hops asked rise from 1 to 10 over the first half of training, one more every 1,500 of 30,000 updates. --min-hops starts the questions at more than one hop; validation then asks from there, while the test still asks every count.",
      "Before reading on, guess what the ramp teaches a model of 3 blocks in 30,000 updates. One hop, and no more. In two runs it answered every one-hop test question, 100%, and 19.6% to 20.4% of every longer count, the guessing rate among five. The second lookup is keyed by the answer of the first, and that is what the model has not found.",
    ],
    listing: lookup,
  },
  {
    title: "How is it checked?",
    paragraphs: [
      "check is the entry point of compare.py. It reads the weights and windows that compare.py wrote, runs one forward and one backward pass, steps the KV cache through two windows, takes one AdamW step, and writes everything back for comparison with the float64 model.",
      "main reads the options, the shape among them, and picks the precision and the task. Building the program takes one command: nvcc -O3 -std=c++20 -arch=native -o build/capri_milli_v2 capri_milli_v2.cu -lcublas.",
    ],
    listing: entry,
    closingParagraphs: [
      "The four tools of compute-sanitizer, memcheck, racecheck, initcheck and synccheck, found no error, race or leak in either precision. They ran check at four shapes: the default, 3 blocks at width 64, width 192 with 2 heads of 96, where the lane loops take two bands, and 40 heads of 2. They also ran training with 3 blocks, shortened to 3 updates with its scoring, on text with a sample and on N-Hop Lookup. On training, racecheck watched only the file's own kernels: with cuBLAS's kernels included, it ran out of memory.",
    ],
    sources: [code, check],
  },
];
