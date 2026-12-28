# Capri-Milli v2 on a mixed basis: (a / b + c) mod 97

## Question

The stress tests of `stress_tests_for_capri_micro.md` suggest that a network learns a table when
the answer is a function of one product of characters taken input by input: additive characters
for `a + b`, Dirichlet characters for `a / b`. No historical run learned a table that needs both,
such as `a² + ab = a (a + b)`, but no run had depth and attention together: capri-micro had 16
blocks and no attention, the GPT sweep had attention and one layer.

`q = (a / b + c) mod 97` needs both in turn. The quotient `x = a / b` is a function of
`χ(a) χ̄(b)`, a product of Dirichlet characters; the sum `x + c` is a function of `ψ(x) ψ(c)`, a
product of additive characters. Passing from the first to the second is a change of basis by
Gauss sums. Can a deep Capri-Milli v2, whose Q and K might carry that change, learn the table
from a random half of it?

## The model

Capri-Milli v2 of [`capri_milli_v2`](../capri_milli_v2), rewritten in Kernite twice:
`train` with every number in FP32, and `recipe` in the BF16 recipe of `capri_milli_v2.cu` (below).
They were written for Kernite 0.10.1 and are built with 0.11.0, whose kernels give the same bits:
a `recipe` run of 1,000 updates of seed 3 ends in the same weights under both.
`src/lib.rs` gives the engine of `recipe` to other crates; [`capri_milli_v5`](../capri_milli_v5) is built on it.
The window is `a, b, c`, the answer is read at `c`, and the RMS-normalized table serves both
lookup and readout. Each block is

```text
x ← x + γ · RMSNorm(Out · attention(x))
x ← x + γ · RMSNorm(Down · SiLU(Up · x)),      γ = 1/√(2 · layers)
```

Q, K and V come from the raw state. Each head of Q and K gets its own RMSNorm (`ε = 2⁻²³`), then
split-half LeRoPE with one learned log-frequency offset per band, shared by every block and head.
SSMax scales query `t` by `s · ln(t + e)/√head`, one learned `s` per block and head. The weights
start as Capri Initialization v1: the table, Q, K, V, Out and Up from `N(0, 1/width)`, Down from
`N(0, 1/ffn)`, `s = 1`, offsets 0.

## Training

The 97 · 96 · 97 = 903,264 triples with a nonzero `b` are shuffled by the seed and cut in two
halves of 451,632. With a random half, almost every pair `(a, b)` and every pair `(a / b, c)`
appears in training many times; what is held out is the combination. Each update draws 512
triples of the training half, uniformly and with replacement. AdamW of `capri_milli_v2`:
`β = (0.9, 0.98)`, `ε = 10⁻⁸`, decay `10⁻⁴` of the table and the matrices, none of the gains and
offsets, the offsets' gradient capped at norm 1, peak rate `3 · 10⁻³` on the WSD schedule (1%
linear warmup, 10% cosine cooldown to 0). Every 250 updates the program scores the first 16,384
triples of each half; at the end, both halves whole.

```sh
cd experiments/capri_milli_mixed
cargo build --release
target/release/capri-milli-mixed train WIDTH HEADS FFN LAYERS UPDATES SEED [RATE [DECAY [OUT.bin]]] \
    | tee runs/LABEL.log
target/release/capri-milli-mixed bench WIDTH HEADS FFN LAYERS UPDATES   # ms per update
```

## Checks of `train`

`cargo test --release -- --include-ignored` (the GPU tests are ignored by default):

- each of the 28 kernels against a plain Rust function in binary64, on shapes that leave partial
  blocks of threads;
- at width 16, 2 heads, FFN 16 and 2 blocks, with gains and offsets away from 1 and 0, the GPU
  logits match the binary64 model of `src/model.rs` to `10⁻⁴` relative, and the gradient matches
  central differences of the binary64 loss to `10⁻³` in the table, in each matrix of each block,
  in the gains and in the offsets (to 6 digits in the runs so far);
- the first AdamW update is a step of the rate against each gradient's sign, after the decay;
- the halves split the table, each triple once with its right answer.

compute-sanitizer 2026.4 (memcheck with leak checking, synccheck, initcheck and racecheck) reports
no error, leak or hazard over the tests. Every kernel is one that Kernite proves safe; the crate
has no `unsafe`.

At width 128, 4 heads, FFN 128 and 32 blocks an update takes 165 ms on the RTX 3050 Laptop GPU,
almost all of it in the naive matrix products.

## The BF16 recipe in Kernite

`recipe` runs `capri_milli_v2.cu --divide` in Kernite at width 128, 4 heads of 32 and windows
of 3, with no `unsafe`; `--quotient-and-sum`, below, runs the same model over windows of 6
positions and a table of 101 tokens. `--width` and `--heads` take other shapes: widths of 16s up
to 512, in heads of 16, 32 or 64 channels, with an FFN of 16s and any depth; `--batch` any count
of windows, which the recipe pads with windows of no targets to whole tiles of 64 rows, where
they add 0 to each gradient and cost less than the last tile's blocks loading row by row
would. Every kernel is one that Kernite proves safe, and the host launches them one after another
on the null stream:

- `tensor.rs`: one BF16 tensor-core GEMM (`mma.m16n8k16`, FP32 sums) in eight instances, NT for
  the projections, NN for the input gradients, TN for the weight gradients, which split the
  inner dimension into parts, each stored apart in FP32 and summed in the splits' order by
  `sum_parts`; one split stores its product where the gradient goes. The up-projection writes
  SiLU too, and the down-projection's input gradient takes SiLU's slope, so neither needs a
  kernel of its own. The backward pass keeps each block's gradients of its four products' outputs
  and makes the weights' gradients of all the blocks at its end, one launch for each of the four
  matrices: a launch of one block's 128 × 128 weights over 1,536 rows has 16 thread blocks for
  the 70 SMs of the RTX 5070 Ti, the batched one of 32 blocks 64 to 256. The weights' gradients
  of 128 rows or more take blocks of 8 warps, tiles of 128 × 64, which read B once for twice the
  rows: the L2, which every copy passes as one request a 32-byte sector, served it 91% of the
  time at width 512, and a quarter fewer bytes cut their time a fifth. Their splits of the
  batch's rows are those of the least time of the waves of the blocks the SMs hold at once, 2 of
  8 warps or 3 of 4 an SM, times the rounds of 32 rows of a split and 2 more, a wave's round at
  70 TFLOP/s, and of more than one split the sum of their parts at 800 GB/s, each split 6 rounds
  at least: of widths 64 to 512, 4 or 32 blocks and 512 or 2,048 windows, the update took at most
  4% longer than of the best warps and splits measured, mostly 1%. Its tiles come through a ring
  of three stages in shared memory, each step of 32 values of the inner dimension copied by
  `cp.async` two steps before the warps multiply it. B keeps a run of `k` of its four pieces of
  16 columns side by side, so that one `ldmatrix.x4` takes two pieces.
- `rows.rs`: RMSNorm of the table, the two writes into the stream and their backward, the
  lookup, the tokens as rows of ones for its backward, which is then a weights' gradient of
  `gemm`, cross-entropy with its gradient and each row's loss, the sums of parts and of blocks'
  runs in a fixed order, the cap of the offsets' gradient, AdamW, and LeRoPE's angles. A warp
  takes a row, each of its first `width / (4 RUN)` lanes a run of `RUN` pairs of words, an
  instance of `RUN` 1, 2 and 4 for widths up to 128, 256 and 512.
- `attend.rs`: causal attention of the heads of a window, with the per-head RMSNorm of Q and K,
  LeRoPE and SSMax inside, a thread for each word of a row, the `D / 2` threads of a head of `D`
  channels lanes of one warp, a block the fewest windows that divide the launch's and make 64
  threads or more, rounded up to whole warps whose threads past the windows idle: of 96
  registers a thread an SM holds 20 warps in blocks of 2 or 4, 16 in blocks of 8. Its backward
  recomputes S and P, a thread a word of Q, K and V together, writes them through shared memory,
  three words a thread, and sums the offsets' and gains' gradients of a block in the order of its
  heads and windows, each thread's from shared memory, which `sum_blocks` then sums in the
  blocks' order. Both are generic over the window's positions `T`, 3 or 6, and the head's width
  `D`, 16, 32 or 64.

The numbers follow the CUDA program: BF16 weights, activations and their gradients, FP32
masters, moments, weight gradients, logits and loss; S, P, dP and dS rounded to BF16; the norms,
softmax, SiLU and LeRoPE in FP32. The halves of the table and each update's windows are those
of `capri_milli_v2.cu` from the same `--seed`: the same shuffle by `mix64` and the same draw from
the update's counter. What differs:

- the initial weights are Capri Initialization v1 drawn by SplitMix64 (`data::initial`), not by
  `std::mt19937_64`: the same distributions, other draws;
- the angles' cosine and sine are `cos.approx` and `sin.approx` after reducing the angle by
  whole turns, the softmax's exponential `ex2.approx`;
- the weight gradients sum in parts, as many as the GPU's SMs and the shape make fastest, in
  the parts' order, and the training loss of 250 updates sums on the GPU in FP32.

`recipe` repeats a run bit for bit: no kernel adds a float by an atomic, and every sum is in an
order of its own, the same in each run (`capri_milli_v2.cu` sums by atomics in an order that
varies). And a window's logits are the same, bit for bit, in a batch of any size, as each row's
products run over the same `k` in the same order.

```sh
target/release/capri-milli-mixed recipe [--width D --heads H] --layers 32 --ffn 128 [--updates N | --epochs E] \
    [--batch B] [--quotient-first [--learned A] | --quotient-only | --quotient-and-sum |
    --quotient-then-sum] \
    [--rate R] [--decay W] [--seed S] [--activation silu|bounded-silu] [--trainer recipe|fused] \
    | tee runs/LABEL.log
```

`--activation bounded-silu` puts the function of Capri-Milli v3
([`capri_milli_v3`](../capri_milli_v3)) between Up and Down in place of SiLU: `f(u) = c tanh(u / c) σ(u)`
of `c = 6`, near 0 SiLU and never past `c`, as `capri_milli_v3.cu` has it since 6c5a72d26 (its
recorded runs took 6.07676355567). Up's product writes `f(u)` and Down's input gradient takes
`f'(u) = σ(u) ((1 − t)(1 + t) + c t (1 − σ(u)))`, `t = tanh(u / c)`, in their epilogues, as of SiLU;
`tanh` is `tanh.approx.f32`, within `2^-10.987` of it relative by the PTX ISA, a quarter of the BF16
that `f` is rounded to. It costs nothing measured: 0.524 ms an update of width 128, 4 blocks and
2,048 windows on the RTX 5070 Ti, against 0.525 of SiLU. SiLU stays the default and gives the bits
it gave before; `shape.txt` names the activation, and one that names none is of SiLU. The FP32
engine of `train` has SiLU alone.

`--trainer fused` trains by the fused trainer, built for the runs of width 128, 4 blocks and
2,048 windows, and measured of the bounded SiLU; `recipe` is the default and gives the bits it
gave before. Its gradients are not the recipe's bits, so its runs are a set of their own; the
log's first line names the trainer. So far it differs in two things (see "Speed"):

- attention's backward stores a run of 32 sums of the gains' and the offsets' gradients a block,
  2,048 blocks a layer at 2,048 windows, which `sum_blocks` summed on one block of 1,024 threads a
  layer; the fused trainer sums them in a tree of two levels, `fan` chunks of a layer's blocks,
  each in their order, `fan` the greatest power of two up to 32 that divides the blocks, then the
  chunks in theirs, by the same kernel;
- the weights' gradients, which the recipe makes at the end of the backward pass, a launch of all
  blocks for each matrix, it makes block by block on a stream apart, each as soon as the null
  stream has written the gradient of its product's output: Down's after the first `norm_back`,
  Up's after Down's input gradient, Out's after the second `norm_back`, Q, K and V's after
  attention's backward. They run beside the input gradients of the blocks below, whose small
  launches leave SMs idle, of the splits that `weight_launch` prices for one block alone; AdamW
  and the host's reads wait for them by an event. The sums are in an order of their own still,
  the same in any run.

At 32 blocks the launches of one block are not worth their splits: 3.856 ms an update against the
recipe's 3.679 of width 128 and 2,048 windows, so the recipe is the trainer there.

The peak rate is `10⁻²` unless given, not the `3 · 10⁻³` of `capri_milli_v2.cu`: of the rates
`10⁻³`, `10⁻²` and `10⁻¹`, `--quotient-only` below learns `a / b` of half of the pairs at the
latter two. The decay is 0 unless given, not `10⁻⁴`. The report lines are those of
`capri_milli_v2.cu --divide`; a report that answers all 16,384 of its held-out triples stops the
run, or with `--hold A E` the first report that ends `E` epochs of reports each answering more
than `A` of them, and the final line scores both whole halves. `--save DIR` writes the FP32 weights of a
run of the table to `DIR/weights-{update}.f32` at its start and end, and every `N` updates with
`--save-every N`, and its shape and seed to `DIR/shape.txt`. `--quotient-only` is not of that
program: it asks `a / b` at `b` alone, of windows `(a, b, 0)` drawn from a half of the 9,312 pairs
cut by the seed, scores both halves of the pairs every 250 updates, and stops at the first report
that answers every held-out pair. An epoch is then the 4,656 trained pairs.

`--quotient-and-sum` asks both `a / b` and `a + b` mod 97 of the same half of the pairs, each
pair in two windows of 6 tokens, `BOS a / b q EOS` and `BOS a + b q EOS`: the table has the 97
numbers and then `BOS`, `EOS`, `/` and `+`, 101 rows. Each window is asked `q` at `b`, where it is
the next token, among the 97 numbers; the loss is that of `q` alone, so that, the attention being
causal, `q` and `EOS` in the window change nothing that is trained. An epoch is the 9,312
windows of the 4,656 trained pairs, and the run stops at the first report that answers every
held-out window of both. `--quotient-then-sum` asks the same windows in turn: those of `a / b`
alone until a report answers every held-out one, then those of `a + b` alone until a report
answers every held-out one of it, every report scoring both; an epoch is then the 4,656 windows
of one task. `--epochs E` sets the updates to `E` passes over the windows trained on at a time,
rounded up.

### Checks of the recipe

- `gemm` against plain products on shapes that leave partial tiles, the weights' gradients of 4
  and of 8 warps over 21 to 1,536 rows of the batch, of 8s or not, its splits' parts summed, and
  no write past `C`; of three layers in one launch, each layer's and split's part its own and
  nothing written between them;
- two runs of three updates, at widths 64, 128 and 512, 1 to 4 blocks and 256 to 2,048 windows,
  end in the same weights and losses, bit for bit; and at widths 32 to 512 the logits of 20
  windows of a training batch of 512 are the same, bit for bit, in a scoring batch of their own
  in another order, padded to 64; and after 50 updates of 2,048 windows every logit at `c` of the
  next batch is the same in a model made anew of the saved weights that scores it in another order
  and other batches, a KL divergence of 0;
- each kernel of `rows.rs` and `attend.rs` against a binary64 function that rounds to BF16
  where the CUDA program does, the row kernels at widths 64 to 512 and each run, attention at
  widths 32 to 512 in heads of 16, 32 and 64, 2 to 32 of them, of 64 windows and of 39, whose
  blocks at widths 32 and 96 have idle lanes; attention is allowed one value in
  50 more than a BF16 step off, where FP32 and binary64 round apart (at width 128 in 4 heads, 0
  of 24,576 forward, 8 of 73,728 backward in the test; at 6 positions, 0 of 49,152 and 20 of
  147,456; the most, 72 of 55,296 backward at width 96 in 3 heads);
- at 6 positions and 101 tokens, a forward and backward pass of a 2-block model on 8 windows
  `BOS a op b q EOS` against the binary64 model of `model.rs`: logits at `b` within 0.4%, the
  loss within 0.03%, and the gradient along a direction in the table, in each matrix of each
  block, in the gains and in the offsets within 0.008–4.3% of central differences of the
  binary64 loss;
- one update of a 2-block model on 64 windows against the FP32 engine of `engine.rs`, which is
  checked against binary64: logits within 0.4%, each weight's gradient within 0.6–0.9%, the
  gains' 2.4%, the offsets' 0.6%, then AdamW moves each weight by at most `10⁻³` and rounds the
  table and matrices into their BF16 copies; the same of widths 32, 96, 256 and 512 in 2 to 8
  heads, FFNs of 48 to 512 and 1 to 3 blocks, each weight's gradient within 0.5–1.4%, the
  gains' 2.0%, the offsets' 4.1%; and on 39 windows, padded to 64, at widths 128 and 32, each
  weight's gradient within 0.6–1.3%, the gains' 2.5%, the offsets' 4.7%;
- the CUDA-compatible halves split the table and the pairs answer `a / b`;
- of the bounded SiLU: `gemm`'s two instances of it against binary64 on the shapes above, of a
  slack of `tanh`'s `2^-10.987` more; at 6 positions and 101 tokens, the 2-block model's logits
  and loss as of SiLU, its gradient within 0.25–6.7% of central differences of the binary64 loss,
  Up's and Down's within 0.48–0.89%, where SiLU's is within 0.008–4.3%, the most of both in Q, K
  and V; and both checks of the same logits in any batch, of a scoring batch and of saved weights,
  with it;
- of the fused trainer: of the bounded SiLU at the runs' shape, 2,048 windows, a tree of 32 chunks
  of 64 blocks, the table's gradient the recipe's bit for bit, each matrix's of each block
  `1.9–9.3 · 10⁻⁷` apart from it, Q, K and V's the most, and the gains' and the offsets'
  `2.3 · 10⁻⁷`; the one step against the FP32 engine, of SiLU, as the recipe's; the 6 positions
  against binary64 of the bounded SiLU; and two runs of the same weights. memcheck and initcheck
  report 0 errors over the first.

A mutation of each kernel test (the sign of the angles' gradient, the mean of the norm, the
position of SSMax's factor) and of the engine's wiring (the wrong activation for Down's
gradient) makes its test fail, and so does a bound of 5 in the bounded SiLU's slope, of both its
`gemm` test and its binary64 one. compute-sanitizer's memcheck, initcheck, synccheck and racecheck
report 0 errors and 0 hazards over every test, those of the bounded SiLU included, but for
racecheck over the two tests of scoring saved weights, of SiLU and of the bounded SiLU: of 2,048
windows and 50 updates, each holds more than 32 GB of host memory under racecheck within 15 s to
2 minutes, even of the bounded SiLU's two `gemm` instances alone, and the host's 121 GB ran out
under it on 2026-12-24.

### Speed

On the RTX 3050 Laptop GPU, 500 updates with two reports at width 128, 4 heads, FFN 128 and 32
blocks, the two programs alternating, two runs each: `recipe` took 4.2 s and 4.2 s,
`capri_milli_v2 --divide` 8.6 s and 8.7 s, 8.4 against 17.3 ms an update. At 2 blocks, 0.4 s
against 0.8 s. The GPU's clock is not pinned, so these are a few runs, not a distribution.

On the RTX 5070 Ti, `recipe-bench` times updates of width 128, 4 heads, FFN 128, 32 blocks, after
two that it does not time, then one report, the scores of 16,384 windows of each half, which
`recipe` makes every 250 updates. An epoch, the 451,632 windows of the training half, is 882
updates of 512 windows or 221 of 2,048:

```sh
target/release/capri-milli-mixed recipe-bench [--width D --heads H] [--layers L] [--ffn F] [--updates N] \
    [--batch B]
```

| Kernels | ms an update of 512 windows | of 2,048 | ms a report | h for 10,000 epochs of 2,048, with reports |
| --- | ---: | ---: | ---: | ---: |
| as on the RTX 3050 | 2.86 | | 17.6 | |
| the weights' gradients of all blocks at once | 2.22 | | 17.7 | |
| attention's backward a thread a lane, not three | 2.09 | 4.29 | 17.3 | 2.67 |
| the GEMM's tiles through a ring of 3 stages, `cp.async` | 1.85 | 4.20 | 17.3 | 2.62 |
| B's fragments four 8 × 8 pieces a load, not two | 1.84 | 4.14 | 17.3 | 2.58 |
| any width and heads: a thread a word of a row in attention, runs of words in the rows' | 1.88 | 4.23 | 17.9 | 2.64 |
| weights' gradients of 8 warps, splits by waves; attention's blocks by SMs; any batch | 1.85 | 4.13 | 17.6 | 2.58 |
| attention's blocks of 64 threads, 20 warps an SM, not 16 | 1.84 | 4.00 | 17.2 | 2.50 |
| tiles down `k` copied a row of 128 bytes by lanes side by side, not a row a lane | 1.71 | 3.67 | 17.3 | 2.29 |
| no float atomics: each split's part stored, every sum in an order of its own | 1.69 | 3.69 | 17.5 | 2.31 |

On 2026-12-17 the kernels of rows 5 and 6 measured 1.86 and 4.16 ms, then 1.88 and 4.23 ms; the
1.5% at 2,048 windows was attention's backward, 21.2 µs a launch against 19.7, of 4 windows a
block. Of row 7, the weights' gradients took 900 µs an update of 2,048 windows, against 985, and
attention's backward 6.07 µs a launch of 512, against 6.49, of 2 windows a block, 256 blocks,
not 4. Of row 8, attention's backward took 16.9 µs a launch of 2,048 windows, of 1 a block. Of
row 9, of 2,048 windows, the weights' gradients took 728 µs an update against 890 and the input
gradients 895 against 1,052; at width 512, 8.77 ms against 10.64 and 9.52 against 10.85.

Of the last row, two runs of three updates differed in 24,701 of 405,664 weights before:
- 16 after each split stored its part for `sum_parts`;
- 14 after the lookup's backward was a `gemm` of rows of ones;
- 0 after attention's backward summed the offsets' and gains' gradients of its blocks in a fixed
  order, not by atomics, its losses too after `xent` stored a loss a row.

An update costs about 10 more launches of 1.5 µs, 4% at 4 blocks of widths 64 and 128 and 512
windows. The weights' gradients cost less: one split stores its sums with no gradient zeroed
first, and the splits are priced with their sum, so width 512 took 4% less at 512 windows.
The first form added each split's part to a zeroed buffer by atomics, and then `sum_parts`
summed the parts; it took up to 20% longer at width 64, and 7% at width 128 with 32 blocks and 2,048
windows. One split for every product took 31.53 ms an update against 31.77 at width 512 with
32 blocks and 2,048 windows, but at the small widths the splits are what fill the SMs.

#### The fused trainer

Of the runs' shape, width 128, 4 heads, FFN 128, 4 blocks and 2,048 windows, of the bounded
SiLU, on 2026-12-24 an update's kernels took 505 µs of the 525 µs of an update, by the medians of
300 updates under `nsys`, so that the GPU is idle for 4% of it, between kernels:

| Kernels | µs an update |
| --- | ---: |
| the weights' gradients, `gemm<1, 0, 5, 8>` and `sum_parts`, six matrices of all blocks | 140 |
| the products of the input gradients | 113 |
| the products of the forward pass | 87 |
| attention, the backward 64 of it | 85 |
| the row kernels: norms 41, `sum_blocks` 22, the loss, AdamW, the lookup | 81 |

Of a product's shape at width 128, `6,144 × 128 × 128`, 4.7 µs a launch, sums of FP16 in place of
FP32 made the update 5% faster at most: the products wait on memory and on their own start, not
on the tensor cores. Attention's backward reads all it reads from the L2 cache (`ncu`, 100%) and
issues 2.35 instructions a cycle of 4, of 29% of an SM's warps, which its 11.3 KB of shared
memory and 95 registers a thread allow.

| `--trainer fused` | ms an update | `sum_blocks` of the gains and the offsets, µs |
| --- | ---: | ---: |
| `recipe` | 0.526, 0.526, 0.527 | 7.30 + 7.33 |
| their sums in a tree of two levels | 0.520, 0.520, 0.519 | 2.69 + 1.12 + 2.69 + 0.93 |
| and the weights' gradients block by block on a stream apart, each when its input is written | 0.501, 0.502, 0.501 | |

The runs of `recipe-bench --layers 4 --batch 2048 --updates 1000 --activation bounded-silu`
alternated the two trainers; of the last row, the recipe's took 0.525, 0.526 and 0.525 ms, and of
SiLU 0.502 against 0.526. Of the stream apart, what did not pay, in ms an update:

- the splits priced for all 4 blocks at once, which gave the recipe's bits: 0.564. A block's
  launch had a quarter of the blocks of all four's, each as long, and its Q, K and V took 24.9 µs
  where all four took 43; the input gradients waited behind them, and the null stream was idle
  270 µs an update under `nsys`. Priced for 2 blocks, 0.506;
- the four of a block launched at once after its attention's backward: 0.503, where block 0's
  four were a tail of 50 µs that AdamW waited for;
- the backward pass on an urgent stream apart, so that the GPU starts its blocks first, and the
  null stream waiting for it by events: 0.507 to 0.509.

Under `nsys` the products of the input gradients took 138 µs an update beside the stream apart,
against 112 alone, and the weights' gradients 215 µs against 131.

### Widths, depths and batches

`recipe-bench --width W --heads W/32 --ffn W` on the RTX 5070 Ti, ms an update, before the
weights' gradients took 8 warps, their splits by waves and attention's blocks of 64 threads,
after, after the tiles down `k` were copied a row by lanes side by side, and with no float
atomics, the median of three runs:

| Width | 4 blocks, 512 windows | 4, 2,048 | 32, 512 | 32, 2,048 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.207, 0.192, 0.199, 0.208 | 0.424, 0.307, 0.289, 0.290 | 1.229, 1.156, 1.127, 1.173 | 2.269, 2.214, 2.082, 2.078 |
| 128 | 0.243, 0.229, 0.218, 0.228 | 0.653, 0.576, 0.525, 0.525 | 1.877, 1.840, 1.708, 1.686 | 4.226, 4.000, 3.665, 3.693 |
| 256 | 0.543, 0.540, 0.507, 0.505 | 1.550, 1.477, 1.322, 1.312 | 4.347, 4.158, 3.879, 3.745 | 11.651, 10.940, 9.796, 9.793 |
| 512 | 1.602, 1.529, 1.409, 1.348 | 4.785, 4.555, 4.159, 4.103 | 12.453, 11.742, 10.722, 10.316 | 37.104, 34.706, 31.838, 31.325 |

At 32 blocks and 2,048 windows that is about 58 TFLOP/s at width 512, 47 at 256, 32 at 128 and
14 at 64, against 53, 42, 29 and 13 before the copies by rows; at width 512, before them, the
forward products ran at 83% of the GPU's 88 TFLOP/s of BF16, the input gradients at 73% and the
weights' gradients at 72%, of 4 warps 58%, bound by the L2's requests.
The narrow widths are bound by the time of a launch and by the waves of few blocks. At small
batches an update of 4 blocks of width 128 varied 5% between runs, of 32 blocks of width 64 at
512 windows 1.14 to 1.25 ms.

Of a batch of rows of no whole tiles, a product's blocks of the last tile load it row by row and
take 13–42% longer, and of one wave the launch is as long as they are: unpadded, 500 windows of
width 128 and 32 blocks took 2.117 ms an update against 1.845 of 512. Padded, ms an update, and
µs a window:

| Windows | width 128, 4 blocks | width 128, 32 blocks | width 512, 32 blocks |
| ---: | ---: | ---: | ---: |
| 64 | 0.190, 2.97 | 1.220, 19.1 | 5.82, 90.9 |
| 100 | 0.185, 1.85 | 1.316, 13.2 | 6.31, 63.1 |
| 250 | 0.196, 0.78 | 1.509, 6.04 | 8.17, 32.7 |
| 500 | 0.229, 0.46 | 1.838, 3.68 | 11.70, 23.4 |
| 1,000 | 0.353, 0.35 | 2.702, 2.70 | 19.71, 19.7 |
| 1,500 | 0.481, 0.32 | 3.493, 2.33 | 27.49, 18.3 |
| 2,048 | 0.576, 0.28 | 3.997, 1.95 | 34.69, 16.9 |
| 3,000 | 0.807, 0.27 | 5.572, 1.86 | 49.64, 16.5 |
| 4,096 | 1.030, 0.25 | 7.171, 1.75 | 65.93, 16.1 |
| 8,192 | 1.856, 0.23 | 13.187, 1.61 | 135.03, 16.5 |

A window costs less up to about 4,096 windows, past which width 512 is bound by its products.

What bounds an update, by ncu and nsys at 32 blocks and 2,048 windows: at width 512, the products
are 82% of it, the forward's keeping the tensor pipe busy 79% of the time, and the input and the
weights' gradients 80%, against 67–72% when each lane copied a row of its own. A warp's
`cp.async` writes shared memory once for each line of 128 bytes that each 8 lanes `4 g + c` read,
so those copies took 34 writes, not the 4 of 512 bytes, and kept shared memory 73–78% busy; now
16, as the 8 lanes of 8 warps hold 4 lines. Fewer would need lanes of a line apart by `g / 2`,
which kernite does not follow. AdamW, 6%, streams 30 bytes a weight at 755 GB/s, 84% of the
DRAM's. At width 128 the weights' gradients are 19%, the forward products 21%, the input gradients
23% and attention's backward 14%, which issues an instruction in 45% of the cycles. At width 64 an
update is 465 launches of about 2 µs each, mostly each kernel's fixed latency: kernite already
launches each kernel before the one before it ends, to wait at its first instruction.

Tried and not kept, each against the kernels above, alternating runs:

- each `gemm` letting the next kernel's blocks start at once, `griddepcontrol.launch_dependents`
  first: 4.07 ms an update at width 128 against 4.00, 34.8 against 34.7 at 512, and slower at
  every shape measured; the waiting blocks hold room the running ones need;
- the weights' gradients of 4 warps, each two pieces of 16 rows, tiles of 128 × 64 as of 8 warps,
  40% fewer `ldmatrix` wavefronts a product: shared memory was busy 53–60%, but two blocks of 41
  KB an SM are 8 warps, too few to keep the tensor pipe fed, busy 55–63%; 36.2 ms against 34.5
  at width 512, 4.04 against 4.00 at 128;
- B down `k` of 4 warps copied as the tiles along it, of a row of `k` 4 runs a lane `c` and 2 rows
  a copy's 8 lanes: half the writes of B, 15% fewer of shared memory, but an input gradient took
  151.8 µs against 147.8 and an update 32.07 ms against 31.79 at width 512, 3.70 against 3.68 at
  128;
- the copies `cp.async.cg`, past L1: 71.5 ms an update against 31.7 at width 512, 6.59 against 3.68
  at 128;
- A's fragments by one `ldmatrix.x4` a step, not two `.x2`: lanes 16 to 31 address the next run
  of `k` at `l + 2`, which is `g / 4` of the lane and not a sum kernite follows. A build that only
  times it, lanes 16 to 31 at `l`, took 4.15 ms against 4.00 at width 128 and 34.6 against 34.5
  at 512, so kernite's prover is not extended for it.

## Reading a trained model

`analyze DIR STEP [OUT.json]` loads the weights `recipe --save DIR` wrote at update `STEP` and
runs the binary64 reference of `model.rs` on all 903,264 triples, on every core, in about 30 s on
this PC's 56 threads. Write `x = a / b` for the quotient and `s = x + c` for the answer. It reads
the 97 table rows, the residual stream at positions `b` and `c` after the table and after every
write, and the SiLU units at `c`, in two bases of the functions of a number: the additive waves
`exp(2πi · k · v / 97)`, and the Dirichlet characters `exp(2πi · k · log v / 96)` of `v ≠ 0`, `log`
to the base 5. Of each state it gives the share of the variance that is a function of each of
`a`, `b`, `c`, `x` and `s`, and the spectra of those functions in both bases. The scores at `c`,
less each triple's mean, it reads through two clocks: the additive clock `F(q − s)`, the mean over
the triples of the candidate's score at each distance from the answer, and the Dirichlet clock
`M(log(q − c) − log x)`, the mean at each notch of `(q − c) / x`; of each, its margin, weights,
phases and share of the scores' mean square, with and without the answer's own value. It splits
the scores into the clock, a Dirichlet part of what the clock leaves, a bias `h(q)`, parts of `a`,
`b`, `c`, `x` and `s`, each with the candidate, means less the bias (`s`'s less the clock too), and
the rest; it gives each part's share of the scores' mean square and its mean lift of the answer on
each half, and the hidden triple of the smallest margin with its margin split into the parts. It
gives the shares of the scores that are a function of `(x, c, q)`, of `(x, q − c)`, of
`(c, q − x)`, and unchanged when `x`, `c` and `q` are multiplied by one `λ`; and the share of the
scores carried by each character and by each additive wave of `x`, with, for each character, the
share of its table of `(c, q)` that is a function of `q − c`. The test
`a_wave_in_both_bases` checks the spectra on a pure additive wave, whose cosine is spread evenly
over the 47 even nontrivial characters (the Gauss sums all have size √97), and on a character.

```sh
target/release/capri-milli-mixed analyze runs/seeds/l4-w128-f128-b2048-lr1e-2-wd0-hold99x100/s0 152250 \
  runs/seeds/l4-w128-f128-b2048-lr1e-2-wd0-hold99x100/s0/analysis-152250.json
```


`spectral DIR OUT.jsonl UPDATE...` (`src/spectral.rs`, about 5 s a model on an RTX 3050 Laptop and
12 threads) follows every percent of the scores through training. `analyze`'s parts are not
orthogonal, so their shares need not add up to 1; these terms are, and do. It is a spectral
analysis in the sense of Diaconis (Ann. Statist., 1989): the scores are written as a sum of
functions from subspaces that a group leaves alone.

- The mean over the 96 pairs `(a, b)` of each quotient, `G(x, c, q)`, splits off what depends on
  `a` and `b` beyond `x`.
- `G` has a functional ANOVA (the Hoeffding–Sobol' decomposition), as `x`, `c` and `q` are
  independent and uniform over the table: `q`, `xq`, `cq` and `xcq`.
- The ANOVA does not tell a clock from a table of the pairs `(x, c)`: both are in `xcq`. The
  Fourier transform on `(Z/97)³` does. The clock is its frequencies `j = k = −l`, the functions of
  `q − s`; the Dirichlet clock is a projection by the Reynolds operator, the mean over the group
  `(Z/97)ˣ` that multiplies `x` and `q − c` by one number; the table `pairs` is what is a
  function of no two of `x`, `c`, `q` and their sums and differences.

The clock splits again into the answer's own value, `spike`, which any model that answers right
has, and its shape over the wrong candidates, which answering right does not need. Each term's lift
is its mean value at the answer, over the triples trained on, the other held-out ones and the
hidden pairs apart; the lifts add up to the answer's lead over the candidates' mean. `writers`,
the direct logit attribution of the clock to the nine writes into the stream, is of the FP32
engine on 49,152 triples; everything else is of the BF16 recipe, bit for bit the logits that a
training batch gives.

```sh
target/release/capri-milli-mixed spectral runs/transition/s4 runs/transition/s4-spectral.jsonl 100000 120000 140000
```

`drift path|steps|force DIR OUT.jsonl RATE DECAY …` (`src/drift.rs`) asks what moves the clock and the
table. A part `A` of the scores is a projection of them, so when the weights move by `δ`, half its sum
of squares changes by `⟨Jᵀ A, δ⟩` to first order, `J` the Jacobian of the scores. One backward pass over
the whole table, a vector–Jacobian product with `A` as the cotangent, gives `Jᵀ A`; every `δ` then costs
a dot product. `path` takes for `δ` the weights' own way between two saved updates, split in the decay's
part and the loss's. `steps` takes single updates, and says what they do to first order and by
the curvature. `force` takes AdamW's step by the mean gradient over all triples trained on, and splits it
by the part of the loss's residual `onehot − softmax` that it comes from, an entry of the preconditioned
neural tangent kernel.

```sh
target/release/capri-milli-mixed drift path runs/transition/s4 runs/transition/drift-path-s4.jsonl \
  1e-2 1e-2 250 100000 127500
target/release/capri-milli-mixed drift steps runs/transition/s4 runs/transition/drift-steps-s4.jsonl \
  1e-2 1e-2 24 100000 115000 123000
target/release/capri-milli-mixed drift force runs/transition/s4 runs/transition/drift-force-s4.jsonl \
  1e-2 1e-2 70000 100000 110000 115000 120000 122000 123000 124000 125000 130000
```

`figures DIR OUT.json` gathers a cohort for the Field Notes note
`../rotate90_analytic/blog/src/two-bases.ts`: of each `DIR/s0` to `DIR/s9` it reads the log (the
held-out curve every 1,000 updates, the streak that stopped the run, both whole halves at the end)
and every `analysis-STEP.json` beside it, the last as the final reading and all of them as
snapshots when there are several, and writes them with every number rounded to four significant
digits.

```sh
target/release/capri-milli-mixed figures runs/seeds/l4-w128-f128-b2048-lr1e-2-wd0-hold99x100 \
  ../rotate90_analytic/blog/src/two-bases-runs.json
```

## The switch to the clock

With 500 of the 9,409 pairs `(x, c)` hidden whole and decay 0.01, the hidden pairs stay wrong for a
hundred thousand updates and more after the seen ones are right, and then all come right within a
few thousand. What happens there, and what are the scores made of? The runs are on an RTX 3050
Laptop, each `recipe --layers 4 --batch 2048 --epochs 2000 --rate 1e-2 --decay 1e-2 --hide-pairs 500`
with `--save` and `--seed`, read by `spectral`. The three without decay are bit for bit `s4` until
the update that `--decay-until` names.

| Run, under `runs/transition/` | Seed | Decay | Hidden pairs right: 10%, 50%, 99% at | At the end |
| --- | ---: | --- | --- | --- |
| `s4` | 4 | 0.01 | 122,500, 124,000, 127,250 | 100% at 441,047 |
| `s3` | 3 | 0.01 | 300,250, 303,750, 306,750 | 100% at 441,047 |
| `s4-decay-until-120000` | 4 | 0 after 120,000 | 123,000, 125,750, 132,000 | 100% at 218,750, stopped |
| `s4-decay-until-110000` | 4 | 0 after 110,000 | 175,250, 207,750, 245,250 | 99.8% at 306,250, stopped |
| `s4-decay-until-100000` | 4 | 0 after 100,000 | never | 1.6% at 441,047 |

### What the scores are made of

Shares of the scores' mean square over all triples, in percent, of seed 4. They add up to 100, up to
the rounding.

| Term | 50,000 | 100,000 | 115,000 | 120,000 | 123,000 | 124,000 | 125,000 | 130,000 | 441,047 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| table of the pairs `(x, c)` | 57.4 | 50.2 | 45.0 | 38.6 | 25.3 | 17.1 | 10.3 | 4.1 | 0.4 |
| clock, shape over the wrong candidates | 0.5 | 4.0 | 9.1 | 15.3 | 31.2 | 42.2 | 51.0 | 59.5 | 77.2 |
| clock, spike at the answer | 7.3 | 9.9 | 10.1 | 10.2 | 11.0 | 11.6 | 12.2 | 14.0 | 19.6 |
| Dirichlet clock | 9.1 | 3.8 | 3.2 | 2.8 | 1.7 | 1.1 | 0.6 | 0.2 | 0.0 |
| `(s, q)`, of the answer | 6.8 | 11.2 | 9.2 | 7.1 | 4.0 | 2.6 | 2.0 | 1.9 | 0.2 |
| `(x, q − c)` and `(c, q − x)` | 3.1 | 4.4 | 6.1 | 7.8 | 9.2 | 9.5 | 8.1 | 5.0 | 0.5 |
| ANOVA's `q`, `xq` and `cq` | 10.2 | 9.0 | 9.4 | 10.0 | 9.6 | 8.9 | 8.8 | 9.5 | 1.2 |
| of `a` and `b` beyond `x` | 5.5 | 7.5 | 7.9 | 8.3 | 8.1 | 6.9 | 7.0 | 5.9 | 0.8 |
| hidden pairs right | 0.6 | 0.7 | 0.9 | 2.8 | 20.8 | 58.7 | 91.1 | 99.7 | 100 |

Before the switch the largest part is a table, which knows each seen pair by itself, and it is what
keeps the hidden pairs wrong. Every term that is no clock lifts the answers by 0 on the mean over all
pairs, so what it gives the seen pairs it takes from the hidden ones (`sum_lift_nonClock` in
`src/Transformer/TwoBases/Roads.lean`). At update 100,000 the table lifts the answer by 0.81 on the
seen pairs and by −14.19 on the hidden. Take its term out of the scores and that model answers 95.6%
of the hidden pairs right. The clock is there long before the switch, and the table outvotes it.

### The switch

No new circuit appears: the two change places. The clock's shape grows from the start, its root mean
square doubling in about 30,000 updates before the switch and in about 4,300 at 123,500. The
frequencies 42, 13 and 48 lead, and 38 joins at the switch. The root mean square of the weights hardly
moves meanwhile, from 0.627 at 100,000 to 0.622 at 125,000; it falls to 0.395 by the end.

Seed 3 switches 180,000 updates later by the same road. Its table and shape are 50.1% and 4.8% of the
scores at 270,000, as seed 4's are 50.2% and 4.0% at 100,000; 47.1% and 9.2% at 290,000, as 45.0% and
9.1% at 115,000; and 24.2% and 34.5% at 303,000, with half the hidden pairs right. In an earlier build,
whose rounding differed from run to run, seed 3 switched at 153,000 to 160,000. So the time of the
switch hangs on rounding, and the shares that it passes through are alike in the two runs.

### What the decay does

Root mean squares of the table and of the clock's shape, in units of the scores:

| Update | `s4` | off at 120,000 | off at 110,000 | off at 100,000 |
| ---: | ---: | ---: | ---: | ---: |
| 100,000 | 3.50, 0.99 | the same | the same | the same |
| 120,000 | 3.14, 1.97 | the same | 3.53, 1.62 | 3.78, 1.37 |
| 130,000 | 0.94, 3.57 | 1.53, 3.98 | 3.63, 1.91 | 3.87, 1.47 |
| 150,000 | 0.89, 3.41 | | 3.73, 2.45 | 4.01, 1.61 |
| 200,000 | 0.90, 3.60 | | 3.25, 4.12 | 4.27, 1.90 |
| 250,000 | 0.89, 3.48 | | 2.18, 5.86 | 4.47, 2.17 |
| 400,000 | | | | 4.69, 2.56 |

Without the decay the table grows on, and the clock's shape grows faster. The table turns down when the
shape reaches about 0.65 of it: 0.63 when the decay goes at 120,000, where the table falls at once, and
0.66 at 150,000 in the run without decay after 110,000, where it stops growing. Taken away at 100,000,
the decay leaves the two at 0.28, and the schedule ends at about 0.55 with the table still there. Its
network is right on every seen pair and on 1.6% of the hidden, though at 400,000 its scores without the
table's term are right on 99.4% of them.

So in seed 4 the decay does not make the switch; it brings the shape to about two thirds of the table,
and from there on the training loss alone does the rest, only more slowly, as the weights grow and each
step gets smaller against them (next section). The 0.65 is read off two runs of one seed after the fact.

### How the decay does it: by the size of the steps

The decay could pull on the table itself, or act through the size of the weights. An RMSNorm follows
the table, Q, K, V, Out and Down, so the scores do not see the scale of any of these matrices
(`only_the_scale_of_up_is_seen`), and for such a matrix the decay does one thing only: it keeps the
weights small, and so AdamW's steps, whose size hangs on the rate and not on the weights, large against
them. Four more runs of seed 4, the same bits up to update 100,000, take the two apart:

| Run, `s4-decay-until-100000-then-…` | After 100,000 | Hidden pairs right: 10%, 50%, 99% at |
| --- | --- | --- |
| `s4`, for comparison | decay on all matrices | 122,500, 124,000, 127,250 |
| no suffix | none | never |
| `rate` | none; the matrices' rate grows by `1 / (1 − rate · decay)` an update instead | 123,500, 125,000, 130,250 |
| `unseen` | on the matrices whose scale the scores do not see | 136,500, 139,500, 145,500 |
| `up` | on Up alone | 174,000, 183,750, 194,500 |

In the run `rate` no weight is shrunk after the cut, and the switch comes 1,000 updates after `s4`'s. What the
switch needs from the decay is the size of the steps against the weights.

How does its speed hang on that size? Count the time after the decay went in updates weighted by
`(w₀ / w)ᵏ`, `w` the root mean square of the weights and `w₀` the one at the cut. Under a gradient flow
the speed is that of the steps, `k = 1`. Thousands of weighted updates from the cut to the hidden
accuracy named:

| Cut | Hidden pairs right | Updates | `k = 1` | `k = 1.5` | `k = 2` | `k = 2.5` | `s4` from there |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120,000 | 10% | 2.8 | 2.5 | 2.3 | 2.2 | 2.1 | 2.3 |
| 120,000 | 50% | 5.7 | 4.7 | 4.2 | 3.8 | 3.5 | 3.8 |
| 120,000 | 90% | 8.3 | 6.3 | 5.5 | 4.9 | 4.4 | 5.0 |
| 110,000 | 10% | 65.2 | 27.2 | 18.5 | 13.0 | 9.5 | 12.3 |
| 110,000 | 50% | 97.7 | 35.1 | 22.4 | 14.9 | 10.5 | 13.8 |
| 110,000 | 90% | 123.0 | 40.4 | 24.8 | 16.1 | 11.0 | 15.0 |
| 100,000 | never | 295 | 66.8 | 35.2 | 20.1 | 12.6 | 22.3 to 10%, 23.8 to 50% |

`k = 2` fits all three, the run that never switches too: it ends before its time comes. `k = 1` is off
by a factor of 2.5 at 110,000, and says that the last run should have switched long before its end. The
square is what a drift made by the noise of the batches would show, and a gradient flow would not. The
exponent was chosen after these runs were seen.

**Prediction, committed before the runs.** `--then-decay relative:F` takes the decay away at 100,000
and holds the steps at `F` times their size against the weights at the cut. At `F = 2` the hidden pairs
pass 10% at about 105,600 and 50% at 106,000 if the speed goes by the square, and at 111,100 and 111,900
if by the first power. At `F = 0.5` they do at 189,000 and 195,000 by the square, and at 144,500 and
147,700 by the first power. At `F = 1` they do as in `s4`.

**What came** (commit `84aa05b6c` has the prediction). First reports above the accuracy:

| `F` | 10%: by the square, first power, came | 50%: by the square, first power, came | 99% came |
| ---: | --- | --- | ---: |
| 2 | 105,600, 111,100, **106,000** | 106,000, 111,900, **106,500** | 109,000 |
| 1 | 122,300, **124,250** | 123,800, **125,750** | 130,250 |
| 0.5 | 189,000, 144,500, **195,250** | 195,000, 147,700, **202,500** | 213,750 |

From `F = 0.5` to `F = 2` the time to 10% falls 16.4 times and to 50% 16.1 times, with the crossings
interpolated between reports: the speed goes by the step's size to the power 2.02 and 2.00.

### How long the switch takes without the decay

If the speed goes by the square of the steps against the weights, the size of the weights is the whole
story of the decay, and that size follows a short law. If an update's step `s` is at a right angle to the
weights `w`, as the gradient of scores that do not see the scale of `w` is, then with the shrink
`1 − rate · decay` of the decay

`mean w²(t + 1) = (1 − rate · decay)² · mean w²(t) + c`, `c` the mean square of a step.

Without the decay the mean square grows by `c` an update, on a line. With it, it comes to rest near
`c / (2 · rate · decay)`. One number `c` should give both, and does. After the cut at 100,000
the mean square grows from 0.393 to 23.0 at 395,000, and its slope from the cut is 8.0 · 10⁻⁵ after
5,000 updates, 8.2 · 10⁻⁵ after 50,000 and 7.7 · 10⁻⁵ after 295,000. At rest that is
`8.0 · 10⁻⁵ / (2 · 10⁻⁴) = 0.40`, and `s4` has 0.393 at 100,000. (AdamW's steps are not at a right angle to
the weights one by one, and neighbours are alike, so `c` is read off the line, not off one step.)

So with the decay the weighted time of the table above, `k = 2`, runs as fast as the updates. Without
it, it is the sum of `w₀² / (w₀² + c t)`, which is `(w₀² / c) · ln (1 + c t / w₀²)`: a logarithm. It
grows without bound, but ever slower.

**Prediction, committed before the run.** So without the decay after 100,000 the switch is late, not
absent. `--longer 700000` waits that much longer at the peak rate, in the middle of the schedule. The
weighted time to 10% was 22,300 updates in `s4`, 23,500 in `rate` and 24,250 in `relative:1`; to 50% it was
23,800, 25,000 and 25,750. The run without the decay has 20,000 at update 395,000, and its
mean square grows there by 7.1 · 10⁻⁵ an update. If it goes on so, the hidden pairs pass 10% between 555,000
and 770,000, and 50% between 715,000 and 985,000. The model in which the decay pulls the table down
says that they never do. (The formula of the next model, below, came while this run was at update 140,000:
10% at 524,000 and 50% at 683,000.)

**What came: no switch, and the prediction failed.** The run was stopped by its time limit at update 862,750, with
1.1 to 2.7% of the hidden pairs right in its last 100,000 updates. Its premise had failed before it. The mean
square went on growing until about 450,000, and then nearly stopped: 26.8 there, 27.1 at 500,000, 34.8 at 860,000.
In the same updates the training loss came down to 0.0000 in most reports, from 0.001 before. So the steps
themselves all but ended, and steps are what the switch is paid in. That AdamW's `ε` ends them, once the
gradients fall below it, is the likely reason and was not checked.

Count the time by what the steps did, `(w₀² / c) · ln (mean w² / w₀²)`, and the run is at 22,000 at its end, where
`s4` has not passed 10% yet. The clock's share of itself and the table (its definition is in *Why the switch is so
sharp*) can be set against `s4`'s at the same time:

| Update | Time by the growth, thousands | Clock's share | `s4`'s at that time |
| ---: | ---: | ---: | ---: |
| 120,000 | 8.1 | 11.7% | 11.0% |
| 150,000 | 12.0 | 13.9% | 13.7% |
| 200,000 | 15.1 | 16.5% | 16.9% |
| 300,000 | 18.3 | 19.4% | 22.6% |
| 395,000 | 20.0 | 23.1% | 28.3% |
| 600,000 | 21.2 | 26.3% | 35.9% |
| 860,000 | 22.0 | 28.5% | 42.6% |

Up to 200,000 the two go as one, over steps 5 times smaller against the weights at the end than at the start. Later the
run falls behind, by 2,000 of 22,000. So the decay is not only a matter of time: without it the loss can
run out first, and the steps with it, and then the switch may never come.

### What the loss pushes

The loss moves the table; the decay's own pull on it is small and points up. Along `s4`'s path, in
hundredths of the log of the root mean square (−50 is a fall by `1 − e^(−0.5)` = 39%):

| Updates | Table: loss, decay, measured | Clock's shape: loss, decay, measured |
| --- | --- | --- |
| 100,000 to 110,000 | −4.1, +2.8, −2.4 | +40.0, −8.3, +24.9 |
| 110,000 to 120,000 | −9.2, +2.9, −8.4 | +60.1, −7.5, +44.0 |
| 120,000 to 122,500 | −11.4, +0.9, −12.0 | +36.1, −1.9, +31.0 |
| 122,500 to 125,000 | −48.6, +1.3, −52.7 | +40.5, −1.6, +30.9 |
| 125,000 to 127,500 | −37.7, +2.2, −38.1 | +6.1, −2.0, −0.8 |

The split of the move of the weights is exact; what it does to the scores is by the trapezoid rule from
its ends, 250 updates apart. Over the 27,500 updates the two parts add up to −101 for the table, measured
−113, and to +161 for the shape, measured +130, so this reading of the shape is a quarter too high.

Which part of the loss's residual is it? The force on the table at single models of `s4`, in 10⁻⁴ of the
log of its size an update:

| Update | All | Spike at the answer | `a`, `b` beyond `x` | Clock's shape | The table itself | Other `(x, c, q)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70,000 | 622 | 496 | 417 | −3 | −188 | −101 |
| 100,000 | 134 | 261 | 147 | −4 | −201 | −70 |
| 115,000 | 161 | 279 | 184 | −9 | −207 | −89 |
| 120,000 | 209 | 375 | 72 | −20 | −165 | −55 |
| 123,000 | 188 | 359 | 38 | −46 | −125 | −40 |
| 124,000 | 91 | 302 | −12 | −53 | −107 | −42 |
| 125,000 | −79 | 212 | −62 | −37 | −94 | −100 |
| 130,000 | −81 | 70 | −11 | −16 | −45 | −80 |

The table's own residual pushes it down at every update read: the loss on the seen triples would fall if
the table alone shrank. What holds it up is the call for the right answer, the spike, which reaches the
table through weights that both use. As the clock takes over the answer, that call fades, and between
124,000 and 125,000 the force on the table changes sign. The clock's shape pushes the table down too, but
by less. The force on the shape itself stays positive at all ten models, from 1,556 at 70,000 to 272 at
130,000.

These forces are thousands of times the drift along the path at 100,000. Single updates say why. On the
mean of 24 near 100,000, the first order grows the shape by 59 ± 5 an update, in the same 10⁻⁴, and the
curvature takes 58 ± 3 back; of the table it is 15 ± 3 and 13.5 ± 0.9. The steps blur both structures and
the gradient rebuilds them, and the drift is a difference too small to see in 24 updates. With momentum 0.9, steps that
were independent noise would blur `1 + 2 · 0.9 / 0.1 = 19` times what one does alone: 1,096 for the shape
against a force of 927, 257 for the table against 134. So the two are of one order; for the models
without decay at 200,000 this estimate is 2 to 5 times the force.

A drift that is left over where the first order and the curvature cancel goes by the square of the steps,
as in the analysis of SGD near a manifold of minimizers, whose time scale is `rate⁻²` (Li, Wang and Arora,
arXiv 2110.06914). That is the square of the runs above. It is a reading, not a proof: their theorem is
not about AdamW with a fixed `β₁` and a loss that is not yet at 0, and nothing here tells the noise of the
batches from an oscillation across steep directions.

### Where the square comes from

Why should the speed go by the square of the step, when one step goes by its first power? Take the simplest
road with walls. Let `x` be the place along it and `y` the error, how far up the wall the weights are, and let
the loss be `h(x) y² / 2`, `h` the steepness of the walls. The optimizer sees the gradient with the noise
`σ ξ` of its batch, and like Adam it divides the gradient by its root mean square `N`, so that
`N² = h² M + σ²`, `M` the mean square of `y`. With a step `η`:

- The noise pushes `y` about and the gradient brings it back: one update makes of `M`

  `(1 − η h / N)² M + η² σ² / N² = M − 2 η h M / N + η² (h² M + σ²) / N² = M − 2 η h M / N + η²`.

  The error is at rest when the last two terms cancel, at `h M = η N / 2`.
- Along the road the mean gradient is `h'(x) M / 2`, so `x` moves by `−(η / N) · h' M / 2` an update. Put in
  `M` at rest, and `N` cancels: `−(η² / 4) · h' / h`.

So the first power pushes against the error, which is itself as large as a step leaves it, and the square
is what is left along the road. Whatever the noise is, the drift is the same; it goes to where the walls
are less steep, as Li, Wang and Arora (arXiv 2110.06914) have it for SGD. For weights whose scale the scores
do not see, `x` and `y` are directions, and `η` is the step against the weights.

How large is the loss on the way? On a table that the network can learn whole, the noise goes to 0 with the error.
With `σ = κ h √M`, `κ` a number, the rest is `√M = η √(1 + κ²) / 2` and the loss `h (1 + κ²) η² / 8`: it goes by
the square of the step too. With a noise that stays, as of labels that are wrong, it would go by the first
power. In the runs, on the mean of the training loss before the switch:

| Steps against the weights | 2 | 1 | 0.5 |
| --- | ---: | ---: | ---: |
| training loss | 0.263 | 0.074 | 0.020 |

That is the power 1.87. Without the decay after 100,000 the loss falls from 0.070 to 0.0012 at update 395,000, and
over the square of the steps it stays between 0.070 and 0.093 all the way.

This is a model of one wall, at rest, without momentum, and the road of the network is not known. It does
say something that could be false. **Prediction, committed before the run:** `--then-batch 100000:512`
asks a quarter of each batch after update 100,000, with the decay on. If `N` cancels, the hidden pairs pass 10%
and 50% where `s4`'s do, at 122,500 and 124,000, give or take the 2,000 that `rate` and `relative:1` are off,
while the loss before that is higher. If the drift went by the noise's power, as it does without `N`, they would
pass at 105,600 and 106,000.

**What came:** 10% at 117,000, 50% at 118,500 and 99% at 126,750. That is 5,500 early, outside the 2,000 allowed, so as
written the prediction failed. The loss before it, the mean from 104,000 to 118,000, is 0.28 against 0.070, four
times as high for noise of twice the size. The speed to 10% is 1.3 times `s4`'s, where the noise's own
power would make it 4 times. So most of the noise cancels and not all of it.

With `100000:128`, for which I had no prediction, the hidden pairs pass 10% at 108,750 and 50% at 110,750, 2.6 times as fast
to 10%. That run is not at rest: the seen triples fall from 98% right to 58% in the 2,500 updates after the cut.

**How large is the noise?** "Twice" and "four times" above are `√(2048 / windows)`, the rule for one model. The noise
also goes by the loss, as a triple answered with confidence has no gradient left, and a smaller batch raises the loss. So it
is to be read off the runs. The noise here has one source, the draw of the 2,048 triples of a batch out of the 451,632 trained
on. `cause noise DIR OUT.jsonl WINDOWS UPDATE...` holds a model still and reads the gradient of 500 batches: its variance
over the batches, the square of its mean, and what part of the mean square that AdamW divides by is variance.

At `s4`'s update 100,000, read while writing it, the noise is 0.348 with 2,048 windows and 0.690 with 512, 1.99 times as
much, and the mean gradient is 0.30 in both. Of a weight's mean square 89% is variance with 2,048 windows and 97% with 512. So
each step is mostly a draw already, which is why a smaller batch changes its direction so little.

The same command can check the reason guessed for the end of the long run's steps. **Prediction, committed before it
is read:** at 500,000 of the run without the decay the middle weight's root mean square gradient is below AdamW's
`ε = 10⁻⁸`, and at 395,000 it is above it.

It holds: 8.8 · 10⁻⁸ at 395,000 and 6.7 · 10⁻¹¹ at 500,000, where every weight is below `ε`. There the gradient no longer
sets the size of the step, and AdamW hardly moves. It does not stay so. At 600,000 and 860,000 the middle weight is at 3 and
8 · 10⁻⁶ with a loss of 0.001 and 0.004, at 700,000 back at 1.3 · 10⁻¹⁰. So the run stands still between bursts of loss.

At one model the rule of the root is right: 0.348, 0.493, 0.690, 0.964 and 1.346 with 2,048, 1,024, 512, 256 and 128 windows. Along
the runs it is not, as the loss goes up with the cut:

| Windows after 100,000 | Noise by the rule | Noise read | Loss | Speed to 10% |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 0.33 to 0.41 | 0.06 to 0.10 | 1 |
| 512 | 2 | 0.80 to 1.04, 2.7 times | 0.19 to 0.34 | 1.3 |
| 128 | 4 | 2.02 to 2.69, 6 times | 0.82 to 1.63 | 2.6 |

(Read from 102,000 to 115,000, and for 128 to 109,000, where its switch is.) So the switch gains less from noise than
the last table had it: noise 2.7 times as large, speed 1.3 times.

### Why the switch is so sharp

The hidden pairs stay wrong for 120,000 updates and come right in 5,000. Does something happen at
122,000 that did not happen before? Follow one number, the clock's share of the two, `s = A² / (A² + T²)`,
`A` the root mean square of the clock's shape and `T` the table's. In `s4` it takes 16,500 updates from 5%
to 10%, 16,200 from 10% to 50%, and 3,900 from 50% to 90%. The hidden pairs are 10% right at a share of
48%, half right at 71% and 99% right at 91%.

What would an even growth look like? If `A² / T²` grew by one factor a thousand updates, its logarithm, the
balance, would go up at one rate. It does not: the rate is 0.045 a thousand at first and 0.68 at the end,
15 times as much. Now try a rate in proportion to the share, `balance' = g · s`. The larger the clock, the
faster it grows. Then `balance − e^(−balance)` goes up at one rate, `g`, and that can be read between any two
shares. `law PACE DIR IN.jsonl...` (`src/law.rs`) does it on what `spectral` wrote, in thousands of updates
of `s4`'s pace: an update counts the square of its steps against the weights.

| Run | Even, `balance'` | | | | Fed, `g` | | | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| share from, to | 5, 10% | 10, 50% | 50, 80% | 80, 90% | 5, 10% | 10, 50% | 50, 80% | 80, 90% |
| `s4` | 0.05 | 0.14 | 0.68 | 0.42 | 0.65 | 0.63 | 1.04 | 0.50 |
| `relative:1` | | 0.13 | 0.56 | 0.39 | | 0.59 | 0.87 | 0.46 |
| `relative:2` | | 0.15 | 0.41 | 0.23 | | 0.70 | 0.63 | 0.27 |
| `relative:0.5` | | 0.11 | 0.61 | 0.47 | | 0.52 | 0.94 | 0.55 |
| decay off at 120,000 | | | 0.72 | 0.43 | | | 1.11 | 0.51 |
| decay off at 110,000 | | | 0.63 | | | | 0.96 | |
| decay on the unseen weights alone | | 0.12 | 0.70 | 0.45 | | 0.54 | 1.09 | 0.53 |
| decay on Up alone | | | 1.80 | 1.35 | | | 2.77 | 1.58 |
| `s3` | 0.03 | 0.07 | 0.41 | 0.24 | 0.40 | 0.32 | 0.63 | 0.28 |

Within a run the even rate changes 3 to 15 times, and `g` at most 2.6 times. Between the runs the updates that
one leg takes differ up to 50 times, and but for one run `g` stays within a factor of 2 of 0.55. So to that
factor there is one law, with no event in it. The run with the decay on Up alone goes 2 to 3 times as fast by this clock: the scores see
Up, so its decay does something of its own there.

The law makes the switch sharp by itself. From a share of 10% to a half it takes `(8 + ln 9) / g = 10.2 / g`, from a
half to 90% only `(8/9 + ln 9) / g = 3.1 / g`, and from a small share `s` to a half `1/s − 2` over `g` at least
(`SelfFed.lean`). At an even rate the first two would be alike, `ln 9` both. So the wait is as long as the clock
starts small, the end of it always as short, and the hidden pairs show the end alone, since they turn right
where the clock has 50% to 90% of the two.

Where would such a law come from? By the last section the weights drift to where the wall is less steep. If the
wall's steepness goes by a power of the table's share, the drift is exactly this law (`drift_shareWall`). By
the same model the training loss goes with the steepness, so it can be seen: over the square of the steps,
`s4`'s is 0.078 at a share of 7%, 0.061 at 28%, 0.046 at 71% and 0.029 at 88%. It falls, so the clock's wall is the
less steep. But it is no one power of the table's share: 0.95, 0.31 and 0.50 from one to the next. So the sign
fits and the form is not shown, and the law stays what was read off the runs.

### What makes the clock grow by its share

Three things could make a larger clock grow faster. The weights could move it more easily; the loss could
pull it harder; or the blur of the steps could take less of it. `drift force` reads the first two at single
models of `s4`:

| Update | Clock's share | Mobility of `ln (A / T)`, 10⁶ | Force of the loss on `ln A` an update |
| ---: | ---: | ---: | ---: |
| 50,000 | 1% | 25 | 0.21 |
| 80,000 | 3% | 22 | 0.14 |
| 100,000 | 7% | 28 | 0.09 |
| 113,000 | 15% | 29 | 0.09 |
| 119,000 | 25% | 26 | 0.08 |
| 122,000 | 42% | 20 | 0.07 |
| 124,000 | 71% | 25 | 0.05 |
| 125,000 | 83% | 26 | 0.05 |

The mobility is `kernel` of the two parts, each over its size: how far `ln (A / T)` goes for one push along it. It
stays between 18 and 30 while the share goes from 1% to 83%, and the balance's rate 20 times up. The force falls
four times meanwhile. So neither makes the clock faster. What is left is the difference between the force and
the blur: the blur must fall faster than the force does.

In all runs so far the share, the time, the loss and the table's fall go together, so watching them cannot
tell a cause from what comes with it. Three interventions can.

**1. Is it the share?** `cause refit DIR UPDATE OUT [PART FACTOR]...` trains the model of update 100,000 for 10,000
updates to give its own scores with one part larger or smaller, by the mean square of what it lacks, on
the whole table. It does not get all that it is asked for (a clock twice as large comes out 1.44 times), so the
share after it is measured. The control is asked for the scores it has. Then `recipe --from` trains each as
`s4`, with two orders of the batches. By the law with `s4`'s `g = 0.63` the share is at a half after
`(1/s − 2 + ln ((1 − s) / s)) / g` thousand updates, and the hidden pairs then pass 10%.

| Start, `refit-…` | `A` | `T` | Share | Hidden pairs pass 10%, predicted |
| --- | ---: | ---: | ---: | ---: |
| `clock-half`, asked 0.5 of the clock | 0.81 | 3.46 | 5.2% | 132,000 |
| `same` | 0.99 | 3.50 | 7.4% | 122,300 |
| `table-half`, asked 0.5 of the table | 0.89 | 2.29 | 13.0% | 112,100 |
| `clock-2`, asked 2 of the clock | 1.42 | 3.57 | 13.8% | 111,300 |
| `clock-4`, asked 4 of the clock | 2.71 | 3.67 | 35.3% | 102,300 |

**The prediction, committed before the runs:** this order and, within a quarter of each wait, these times. If the share only
goes along with something that ripens in the weights, all five pass near 122,300. If the size of the
clock alone counts and not the table's, `table-half` goes with `same` or later, and not with `clock-2`.

**The prediction failed: the share is not the cause.** Hidden pairs pass 10% at, for the batches of order 4 and 1001:

| Start | Predicted | Order 4 | Order 1001 | Share at 100,000, 101,000, 104,000, 110,000 |
| --- | ---: | ---: | ---: | --- |
| `clock-half` | 132,000 | 124,000 | 123,500 | 5.2%, 7.0%, 8.2%, 10.7% |
| `same` | 122,300 | 123,750 | 123,250 | 7.4%, 7.8%, 8.5%, 11.1% |
| `table-half` | 112,100 | 123,750 | 123,000 | 13.0%, 9.6%, 9.5%, 11.4% |
| `clock-2` | 111,300 | 122,250 | 121,750 | 13.8%, 10.1%, 10.2%, 12.7% |
| `clock-4` | 102,300 | 119,250 | 119,000 | 35.2%, 17.2%, 13.9%, 16.9% |

The last column says why. A share changed by hand goes most of the way back within 4,000 updates, up or down, and then the
five go on together. So the share is quick, and follows something slow. The law of the share still describes the
runs left to themselves, where it follows along. Only `clock-4` keeps a lead, 4,400 updates out of the 21,200 that the law gives it.

**2. Where is the drift?** `cause spread` runs 16 orders of the batches for 1,000 updates from one model. Their mean is
the drift of the balance with an error bar, their spread the noise. By the law it is `0.63 · s` a thousand at 90,000,
100,000, 110,000, 115,000, 118,000, 120,000, 122,000 and 123,000. Then `recipe --freeze GROUP` holds one layer's attention or
FFN, or the table's rows, from 118,000 on. If one of them carries the drift, the switch does not come without
it. I have no prediction for which.

The drift, over 16 orders (the share is that of the models read, after the moments have settled):

| Update | Share | Balance, a thousand updates | `0.63 · s` | Rate over share |
| ---: | ---: | ---: | ---: | ---: |
| 90,000 | 5.2% | 0.032 ± 0.006 | 0.033 | 0.62 |
| 100,000 | 7.7% | 0.041 ± 0.006 | 0.049 | 0.53 |
| 110,000 | 12.7% | 0.064 ± 0.007 | 0.080 | 0.50 |
| 115,000 | 17.7% | 0.089 ± 0.008 | 0.112 | 0.50 |
| 118,000 | 24.0% | 0.184 ± 0.008 | 0.151 | 0.77 |
| 120,000 | 32.9% | 0.290 ± 0.007 | 0.207 | 0.88 |
| 122,000 | 52.1% | 0.523 ± 0.006 | 0.328 | 1.00 |
| 123,000 | 67.0% | 0.753 ± 0.007 | 0.422 | 1.12 |

So the prediction holds at the first two models and fails from 115,000 on: the rate over the share is not constant. It is 0.50 at 110,000 and
115,000 and then doubles. The drift is the same for all orders, 6 to 110 times its error, so the switch is not started by a lucky
batch.

With a group held from 118,000 on, one run each, the hidden pairs pass 10% at 122,250 with nothing held or the FFN of layer 0,
122,500 with the attention of layer 0, 122,750 with that of layer 1, 124,000 with that of layer 2, 124,750 with the FFN of layer 1,
126,250 with the table's rows, 126,500 with the attention of layer 3 and 127,750 with the FFN of layer 2. With the FFN of layer 3 held they
are at 5% at 130,000, where the run ends, with their loss on its way down from 10.9 to 7.8. So no group carries the drift alone. Each
one held puts the switch off, the late ones by more.

**3. Is it the flatness?** Steps with noise drift to where the loss is less sharp. For AdamW near a manifold of minimizers with
label noise Li, Wen and Lyu (arXiv 2511.02773) find the measure of sharpness that falls, the sum of the roots of the
Hessian's diagonal. With the mobility constant the law asks for a quantity that falls like the logarithm of the table's
share (`drift_shareWall`). The plan was to give the drift from the sharpness with nothing fitted.

**That plan failed at the first model.** `cause sharpness` of commit `c30e72c0c` takes the Hessian as diagonal and each weight at rest, as in
`Valley.lean`, and gives `ln A` of `s4` at 118,000 a rate of +263 ± 4 a thousand updates and `ln T` one of −14 ± 1. The
signs are right and the size is not: the balance goes by 0.14 there. What the sum gives is the mean push of the loss
on the parts, which `drift force` reads as about 80 a thousand, and not what is left when the same noise has blurred
them. The rest is a thousandth of either, and no sum that is off by a factor of 3 can show it.

So the question has to be put otherwise: does the sharpness itself fall with the table's share, at models that differ in the
share alone? The five of the first experiment are such models, of one age. `cause sharpness DIR OUT.jsonl UPDATE...` now
reads `Σ √h` itself, each matrix's times its root mean square, as most of them can be scaled at will. In `s4` it is
3,244 ± 9 at 100,000 and 1,811 ± 18 at 124,000, where the table's share is 92.6% and 28.8%: it falls by the
power 0.50 of that share. But `s4` is also older there. **The prediction, committed before the first experiment's
runs:** 2,000 updates after the refits the five stand by the same power, so `clock-4` some 15% below `same` if its share holds, and
`clock-2` and `table-half` alike. If the sharpness goes by age and not by the share, the five are alike.

**Neither.** At 102,000, orders 4 and 1001: `clock-half` 2,985 and 2,692, `same` 2,683 and 2,847, `table-half` 2,981 and 3,239, `clock-2` 2,975 and 3,417,
`clock-4` 3,212 and 2,898. By then the shares are back between 7.4% and 15.1%, for which the power asks for 4% between the
ends, and two orders of one model differ by up to 14%. So these models cannot tell. Other runs can: with the decay off after 110,000
the sharpness at a share of 22% is 1,752, and 2,929 in `s4` at the same share. So it is not a function of the share, and
the flatness is out as the cause in this form.

### What ripens slowly

Something in the weights moves over tens of thousands of updates and the share follows it. Two ways to look for it.

**How fragile is the clock?** `cause blur DIR OUT.jsonl SIZE DRAWS all|groups UPDATE...` moves every weight by a normal draw of `SIZE` times
the root mean square of its matrix and reads what is lost of each part: minus the mean change of the log of its size, over
`SIZE²`. With `SIZE` 0.03 the clock's shape in `s4` loses 29.8 ± 1.1 at 60,000, 26.4 at 80,000, 23.6 at 100,000, 20.4 at 118,000,
17.9 at 122,000 and 7.2 at 130,000; the table 4.2, 3.4, 3.1, 2.5, 1.1 and −8.6. So the clock is eight times as
fragile as the table, and grows sturdier long before the switch. With the step halved after 100,000 the same
fall takes longer, as the switch does: 25.5 at 130,000, 22.5 at 150,000, 19.2 at 180,000.

Seed 3 speaks against it. There the clock loses 41 ± 2 at 150,000, 45 ± 3 at 250,000 and 43 ± 3 at 300,000, and the switch
comes at 304,000 all the same. The fall before the switch is not in every run, so it may go along with the cause in
`s4` and not be it.

**The test.** `refit … shake 0.05` trains the model of 100,000 to give its own scores while each pass sees its weights shaken. The sizes
of its parts stay (clock 0.97, table 3.44) and its clock loses 20.2 ± 0.9, where the control `same` loses 24.0 ± 0.8 and `s4` gets to 20.4 at
118,000.

**Is it in the weights or in the scores?** `refit … to DIR:UPDATE` gives one model the scores of another. With `s4`'s models of 100,000
and 118,000 that makes four: the weights that came from either, with the scores of either.

Both refits make the weights larger, and a step then goes less far against them, which alone would put the switch off. So `cause rescale`
first brings each matrix whose scale the scores do not see back to its size in `s4` at 100,000. The scores move by 0.14 in root mean square,
the rounding to BF16.

**The predictions, committed before the runs**, as the wait until the hidden pairs pass 10%, two orders of the batches each:

| Weights from | Scores of | If the weights ripen | If the scores do |
| ---: | ---: | ---: | ---: |
| 100,000 | 100,000 | 23,500 | 23,500 |
| 100,000 | 118,000 | 23,500 | 4,500 |
| 118,000 | 100,000 | 4,500 | 23,500 |
| 118,000 | 118,000 | 4,500 | 4,500 |

I expect the weights, as the share of the first experiment is a thing of the scores and did not last. The shaken model waits 4,500 if
the clock's fragility is what ripens and 23,500 if it is not, and after seed 3 I expect that it is not. If its
fragility goes back within a few thousand updates, as the share did, it is another follower, whatever the wait.

**The swap does not separate what it was meant to**, found before any of its runs was in. The cosine of the weights of 118,000 with those of 100,000 is
0.79 to 0.91 in layers 1 to 3. After the refit to the scores of 100,000 it is 0.95 to 0.99. So the weights of 118,000 went back to
those of 100,000: the scores on the whole table fix the weights there nearly, up to their size. "The weights ripen" and "the scores
ripen" are then one statement, and the late weights with the early scores should wait 23,500, against what I wrote above. The four
runs check only that a refit carries the ripeness over.

It does. The wait until the hidden pairs pass 10%, orders 4 and 1001:

| Weights from | Scores of | Order 4 | Order 1001 |
| ---: | ---: | ---: | ---: |
| 100,000 | 100,000 | 21,750 | 22,250 |
| 118,000 | 100,000 | 20,250 | 20,250 |
| 100,000 | 118,000 | 4,250 | 4,500 |
| 118,000 | 118,000 | 4,250 | 4,250 |
| 100,000, shaken | 100,000 | 23,750 | 23,500 |

`s4` itself waits 22,500 from 100,000 and 4,500 from 118,000. So 10,000 updates on the scores of 118,000 do for the model of 100,000 what
18,000 updates of training do. The scores have the ripeness, all but some 1,750 updates of it that the late weights keep.

**The clock's fragility is not the cause.** The shaken model starts as sturdy as `s4` at 118,000 and waits as long as any of 100,000, or longer. It loses 20.4 ± 0.6 at
100,000, 22.6 ± 1.3 at 101,000 and 23.0 ± 1.2 at 104,000, so the sturdiness goes back as the share did. So the fragility is a second follower.

It also makes the question smaller. What ripens can be read off the scores, and it is not the sizes of the clock and the table. So
which part of the scores has it?

**Which part ripens?** The five parts of the scores are the table, the clock's shape, its spike, the
simpler sums and the rest of the operands. `refit … PART DIR:UPDATE` gives a model one part of another's, as it stands there
and not as a multiple of its own. So: the model of 100,000 with one part of 118,000, for each of the five, and the model of 118,000 with
one part of 100,000. **The rule, committed before the runs:** a part has the ripeness if the first waits less than 14,000,
half way between 4,500 and 23,500, and the second more. If no part does, it is in several at once. I expect the table, on weak
grounds: with one group of weights held from 118,000 on, the switch is put off most by the last FFN and then
by the one before it.

The wait until the hidden pairs pass 10%, order 4, where the models as they are wait 21,750 and 4,250:

| Part | Part of 118,000 in the model of 100,000 | Part of 100,000 in the model of 118,000 |
| --- | ---: | ---: |
| table | **5,250** | 9,500 |
| clock's shape | 21,000 | 4,750 |
| clock's spike | 22,250 | 4,250 |
| simpler sums | 19,500 | 4,500 |
| rest of the operands | 18,000 | 4,000 |

The clock's shape has none of it: a late shape in the early model is worth 750 updates, an early one in the late model costs 500. The
table has nearly all of it one way and a third the other way. By the rule that is not enough, as 9,500 is less than 14,000. But no other
part comes near.

The two tables have one size, 3.50 and 3.31, and little else in common: their correlation is 0.48. `cause table DIR OUT UPDATE...` writes the
table out. It is rewritten all the time: 5,000 updates later it correlates with itself by 0.75 (100,000 and 105,000), 10,000 later by
0.67, 20,000 later by 0.41. The refit does take it over, 0.97 with the table asked for. And in the early model with the late table the clock's shape,
left at 1.16 by the refit, goes to 1.60 in the first 1,000 updates, where `s4` has it at some 116,000. So the clock
is the quick one, and its size is what the table of the time allows it.

**What of the table?** Along `s4` three things of it drift. Its power along the candidates gathers in the clock's five frequencies: 42, 48,
13, 36 and 38 have 16% of it at 60,000, 23% at 100,000, 31% at 118,000 and 45% at 124,000. On a hidden pair it pushes the answer down, by 14.2 at
100,000 and 12.2 at 118,000. And it shrinks a little. Four more tables for the model of 100,000:

- `table-spectrum`: its own table with each frequency along the candidates scaled to the power that it has at 118,000;
- `table-hidden` and `table-seen`: the table of 118,000 on the 500 hidden pairs alone, and on the others alone;
- the whole table of 82,000, to see that not every foreign table hastens the switch.

**The rule, committed before the runs:** a model that waits less than 13,500, half way between 5,250 and 21,750, has what ripens. The table of 82,000
has to wait longer than 21,750. If it waits less, the late table's effect says nothing about its age, and the last section
falls. I expect `table-seen` to act, as it is nearly the whole table, and have no expectation for the other two.

| Table in the model of 100,000 | Wait |
| --- | ---: |
| its own | 21,750 |
| its own with the powers of 118,000 | 22,000 |
| of 118,000 on the hidden pairs | 21,750 |
| of 118,000 on the pairs trained on | **5,250** |
| of 82,000 | 30,000 |

The check holds: an old table puts the switch off by 8,250 updates and a late one brings it 16,500 nearer, so it is the table's age that
counts and not that it is foreign. The gathering in the clock's frequencies does nothing by itself, nor do the hidden pairs.
What ripens is in how the table is written on the 8,909 pairs that it has to know.

**Where in the weights?** The refits answer that too. The model of 100,000 with the late table has weights of layers 1 to 3 that stand by the cosine
at 0.94 to 0.97 to those of 118,000 in the FFNs (but for Down of layer 3, 0.90) and at 0.85 to 0.91 to the ones it came from; with the late simpler
sums instead, it is the other way round. So the FFNs of layers 1 to 3 hold the table, and asking for the table is asking for them. That is also the limit of this
experiment: it says that the state of these FFNs is what is slow, with the table as its print, and not what about it lets the
clock grow.

**Does it hold again?** The four tables that decide, whole both ways, old and seen, go once more with the batches of order 1001. And seed 3, which switches
at 300,250 and whose clock did not get sturdier before: its model of 275,000 with the table or the shape of 295,000, and the model of 295,000 with the
table of 275,000. **The rule, committed before the runs:** in `s4` each falls on the same side of 13,500 as before. In `s3` the waits are
25,250 and 5,250, so the late table has to bring the early model below 15,250 and the late shape must not.

It holds, in every run:

| Model | Part taken | `s4`, order 4 | `s4`, order 1001 | `s3` |
| --- | --- | ---: | ---: | ---: |
| early | none | 21,750 | 22,250 | 24,750 |
| early | the late table | **5,250** | **5,000** | **6,000** |
| early | the late table, pairs trained on | 5,250 | 5,250 | |
| early | the late clock's shape | 21,000 | | 22,750 |
| early | an older table | 30,000 | 30,250 | |
| late | none | 4,250 | 4,250 | 5,250 |
| late | the early table | 9,500 | 9,750 | 13,000 |

(Early and late are 100,000 and 118,000 in `s4`, 275,000 and 295,000 in `s3`.) The other way round is as lopsided in `s3`: the early table
takes back 40% of the late model's lead there, and 30% in `s4`. After the refit the table correlates with the early one by 0.97 in `s4` and
0.96 in `s3`, so the refit did put it there. Something besides the table holds a part of the ripeness, or the late model writes its table anew faster than the early one does.

**Is it a thing of each pair, or of the whole?** If each pair's entry ripens by itself, the late table on half of the pairs trained on
does part of the work. If the table ripens as one, half of it does nothing or everything. `table-half-0` and `table-half-1` take the two halves of
one draw. **The prediction, committed before the runs:** each by itself, so both halves wait between 10,000 and 17,000. The thought behind it is a loop: the steps
write each pair anew against the clock of the time, a larger clock leaves less for the table to do there, and a table that does less
leaves the clock more room. The two halves cannot prove the loop. Both outside of those bounds would speak against it.

The waits are 14,500 and 14,750 with one half, orders 4 and 1001, and 15,000 and 14,750 with the other. So all four are inside, and ripeness is
a matter of degree: there is no one thing in the table that is there or not.

That each pair ripens by itself does not follow. The model did not take the patchwork as asked. With half of the pairs from each
table it would correlate with both by some 0.74. It correlates with the early one by 0.88 and with the late one by 0.69, and pair by pair there is no group that
follows the one and a group that follows the other, only a spread between. So the refit made a table in between as a whole, and
the wait came out in between.

**Where this leaves the cause.** The time of the switch is set by the state of the table on the pairs trained on, which the FFNs of layers 1
to 3 hold. It moves slowly, by degrees, and in one direction: each table is worth its age in all 14 runs with a table exchanged, whole or in part on
the pairs trained on, over two orders and two seeds. The clock's share, its fragility and the sharpness are not what sets it. What about the table
changes with its age is open. Its size, its frequencies along the candidates and its entries on the hidden pairs are not it. The loop is a guess that
nothing here has refuted or tested directly.

### A model in Lean, and where it fails

The first model had the decay wrong. It lets a clock `u` and a table `v`, each a product of two layers,
share the margin `α u² + β v²` of a seen pair, `β < α`, under gradient flow with a decay that pulls on
both (`TakeoverLaw.lean`, `Takeover.lean` and `TakeoverLogistic.lean` of `src/Transformer/TwoBases`). In
it the table dies with the decay and never falls without it. Before the run I wrote down from it that with
the decay off at 120,000 the table would not fall and no switch would come, and both did happen.

The second puts the decay where the runs show it, in steps, each a file there:

- `HiddenScale.lean` and `HiddenDecay.lean`: let the scores see the scale of some weights, Up, the gains and
  the offsets, and not that of the others. AdamW with the decay on the others and AdamW without it there, at
  a rate that grows on them by `1 / (1 − rate · decay)` an update, give the same scores at every update
  (`score_coordinateRun`), whatever decay the seen weights have, the same in both. This is exact, once the
  moments and `ε` follow the scale. The run `rate` above also takes the decay off Up, which this does not
  cover.
- `WeightSize.lean`: steps at a right angle to the weights make their mean square grow on a line without
  the decay, and come to rest with it.
- `Valley.lean`: on a road with one wall the drift goes by the square of the step, as worked out above, whatever
  the noise (`atRest_iff`, `drift_atRest`).
- `Pace.lean`: let training move a point, whatever it is made of, along a field that the decay is no part
  of, at the speed `(step / weights)²`. Then steps `F` times as large do at `t` what the others do at
  `F² t` (`IsPaced.faster_step`), and with the weights at rest at the cut, what the run with the decay does
  `t` updates after it, the run without it does after

  `(e^(2 · rate · decay · t) − 1) / (2 · rate · decay)` (`IsPaced.without_decay`).
- `TakeoverPace.lean`: the clock and the table again, with the old model's `decay` read as the blur of the
  steps. The table now dies without weight decay too, as a power of the time and not exponentially.
- `SelfFed.lean` and `SelfFedRun.lean`: the waits of the clock that grows by its own share, at any pace.
- `SelfFedEven.lean` and `SelfFedEvenRun.lean`: many seen pairs under right labels, the clock and each entry of the
  table a product of two factors, noisy steps of a fixed size, one denominator for all weights. The loss cancels, and of two legs of one
  length the logs of the entries fall less, in sum, in the one in which the clock grows more (`IsBlurred.no_speed_up`).
- `SelfFedEvenRoot.lean`, `SelfFedEvenLegs.lean`, `SelfFedEvenApart.lean`: the runs were read by the log of the table's root mean square,
  which is another number. If each pair is pulled by the loss of its own margin, that log does not fall faster at a moment
  at which the clock grows and speeds up (`IsBlurred.rootRate_turn`); under pulls that go any way with the time it can
  (`exists_both_speed_up`).
- `SelfFedWall.lean`, `SelfFedWallDrift.lean`: a loss that holds the margin of one pair from both sides, one denominator for the whole
  gradient, and a clock and a table whose logs a step moves by fixed amounts. Then the balance goes by the clock's share of the
  margin, at a gain in which neither the loss nor the noise is left, and faster than that as the share grows (`wallDrift_fixedMobility`).
- `SelfFedOwn.lean`: the same road with a denominator for each weight, as AdamW has it. The law of the share is lost: a small clock grows at
  one rate, and from a share of 5.2% to one of 67% the rate goes up 2.9 times at most (`ownRate_growth`), where 23 times was read.
- `SelfFedWallPower.lean`, `SelfFedWallMany.lean`, `SelfFedWallAlong.lean`: what else the law stands on. For parts that are products of
  factors the rate goes by another power of the clock; with 8,909 entries under one clock it falls again from a share of 3% on; and
  noise along the road, at one size of the steps, changes nothing.

The formula has nothing to fit: `2 · rate · decay = 2 · 10⁻⁴`, and `t` is `s4`'s own time from the cut.

| Cut | Hidden pairs right | `t` in `s4` | Formula | Came |
| ---: | ---: | ---: | ---: | ---: |
| 120,000 | 10% | 2,264 | 2,860 | 2,760 |
| 120,000 | 50% | 3,835 | 5,770 | 5,710 |
| 120,000 | 90% | 4,969 | 8,510 | 8,250 |
| 110,000 | 10% | 12,264 | 53,100 | 65,200 |
| 110,000 | 50% | 13,835 | 74,600 | 97,700 |
| 110,000 | 90% | 14,969 | 94,800 | 123,000 |
| 100,000 | 10% | 22,264 | 424,000 | not by 762,750 |
| 100,000 | 50% | 23,835 | 583,000 | not by 762,750 |

Where the second model fails or only assumes:

- The square is derived for one wall, at rest, without momentum. That a network with 405,664 weights is such
  a road is put in. The measured powers are 2.02 and 2.00.
- The formula is 19 to 24% early at the cut 110,000. An exponential makes much of a little: 8% on `t` would
  mend it, and `s4`'s own `t` is off by as much in `relative:1`.
- What Up's own decay does is left open. The theorem keeps it the same on both sides, and the decay on Up
  alone switches too, if late (the run `up` above).
- Of the clock and the table themselves it says little. The blur is one for both, and in the network it
  takes four to six times as much of the clock as of the table; and the clock gains on the table at one
  rate, where the measured one goes by its share. `Pace.lean` holds for any field, so for that one too.
- That the clock grows by its share is read off the runs, to a factor of 2, and from a share of 5% on. Under that `s4` is
  faster: from 0.9% at 50,000 to 7.4% at 100,000 the law with `g = 0.63` asks for 167,000 updates.
- The law of the wall is no account of it. AdamW's denominators end it, and so do the many pairs, as said above. With two numbers
  chosen after the fact it is within 26% of the eight drifts read between 5% and 67%, but then its clock stops at a share of 85%, and
  `s4`'s is at 94% or more from 130,000 on. A law that lets it get there is off by 38% or more (`seed4_missed`). A share changed by hand goes back,
  which no law of the share alone allows (`IsPaced.rises_where_other_rises`). So why the clock grows as it does stays open.
- In the model of two factors under right labels the table's root mean square cannot fall faster at a moment at which the clock grows and speeds up. From
  100,000 to 120,000 both do on the whole, over two legs of 10,000. That speaks against the model and does not refute it, as the clock may
  have slowed in between.
- In a model of two sizes under right labels, a switch as slow as the measured one means that the loss and the blur nearly
  cancel in both parts at every share read (`SelfFedTie.lean`). The model does not say why they should.

[`hidden_pair_margin`](../hidden_pair_margin) looks at another side of it, whether a large margin prefers the
clock, in a smaller network.

The limits: one setting, two seeds with decay, and every run with the decay changed is of seed 4. The
forces are read at single models and scatter from one to the next.

## One seed in PyTorch

At the user's request of 2026-12-14, `python/two_bases.py` is one file of PyTorch, a uv project of
its own, that trains one seed of the hardest setting of the note, 500 pairs `(x, c)` held out
whole with decay `0.01` at the peak rate `10⁻²`, and reads where its bases form. Its model is
that of `model.rs` and its recipe that of `recipe`: BF16 products and activations with FP32
masters (autocast), AdamW with the decay of the table and the matrices alone, the offsets'
gradient capped at norm 1, the WSD schedule, 2,048 triples an update with replacement. Its split
is drawn by its own generator, not by that of `data.rs`. Every 1,000 updates it scores 16,384
triples of each set; every 5,000 it reads, in FP32 on the whole table and as `analyze` does, the
share of the stream that is a function of `x` at `b` and of `x` and of `s = x + c` at `c` after
the table and each write, the spectra of those functions in waves and characters, and how the
scores depend on `x`, the additive clock's share included.

```sh
cd experiments/capri_milli_mixed/python
uv run two_bases.py [--seed SEED] [--epochs EPOCHS] [--rate RATE] [--decay DECAY] [--hidden_pairs PAIRS]
uv run pytest -q                 # every test, the whole run of seed 0 included
uv run pytest -q -m "not slow"   # all but that run
./report.sh                      # the reports on that run, executed, and their PDFs
./article.sh                     # the PDF of the Russian draft below
```

The run writes `../runs/python/seed{SEED}-rate{RATE}-decay{DECAY}-hidden{PAIRS}-epochs{EPOCHS}/`: `history.json`, `accuracy.png`
(the three sets; the clock's, four waves' and six characters' shares of the scores),
`frequencies.png` (each wave and character of `x` in the scores, over training) and `where.png`
(the spectra at the end and, over training, the share of the stream in a few characters of `x`
at `b`, waves of `x` at `c` and waves of `s` at `c`, by state), each sized for the text of an
A4 page.

`report.en.ipynb` is the write-up of a run: the question, the setting, the three figures with the
text that reads them, and tables computed from the run's history (the end on every whole set, the
updates of the jumps, the scores' shares at six updates, the stream by state at the end, and the
readings behind each claim). `report.ru.ipynb` and `report.fr.ipynb` are its Russian and French
translations: the same code cells but the first, which holds the words of the figures and tables
in the notebook's language, numbers written as that language writes them. Their text describes
seed 0; their tables follow the run they load. The copies here have no outputs. `report.sh` runs
the three on `TWO_BASES_RUN` (seed 0's directory by default, trained first if it has no history,
about 9 minutes), and writes beside the history each executed notebook and `report.{en,ru,fr}.pdf`:
the notebook through pandoc and XeLaTeX on A4 with 2 cm margins (`print.tex.j2`), in CMU Serif,
with polyglossia's hyphenation, date and punctuation for the language, under the name, nickname and
email of `REPORT_AUTHOR`, `REPORT_NICK` and `REPORT_EMAIL` (by default those of `git config` and
`fxeqxmulfx`), for black-and-white print: grey curves told apart by their dashes, heatmaps from
white to black, figures as vector PDF. The code cells are left out of the text; an appendix gives
`two_bases.py` and `pyproject.toml` in full, their lines numbered and wrapped. On seed 0's history
the three take 60 s and give 12 pages each, 6 of text.

`article.ru.md` is the draft, in Russian and in progress since 2026-12-14, of a note on this file,
written as formulas with little text, and `article.en.md` its English translation, kept in step
with it. Under the title and the author, an introduction: the task generalizes division modulo 97
of the OpenAI grokking paper (Power et al., 2022, arXiv:2201.02177), the size of the transformer,
the end of the default run on every task of each set, and the two orthogonal bases the task
needs, waves for the sum and characters for the quotient, with the shares the network learns.
Then the problem and the brute-force check that every operand triple has one answer, the 9,409
pairs `(x, c)` of 96 tasks each, the split, the one table whose normalized rows embed every
number, the transformer as a function of the three embeddings, whose output at a position sees
that position and the earlier ones, and the loss: the last output times the embeddings of all
numbers, a softmax, and minus the log of the right answer's probability. Then why everything is
read through a/b, the waves, the characters and the clock, the three figures of the default run,
and `two_bases.py` in full. `article.sh` builds both through pandoc and XeLaTeX into
`../runs/python/article.ru.pdf` and `article.en.pdf`, A4 in CMU Serif, after `article_figures.py`
has drawn the figures of the default run in each article's words and notation into
`../runs/python/article/ru/` and `en/`, with a row more in where, the characters of a/b at c.
`article.header.tex` sets their code small and wrapped, lets the figures float to the nearest
place that fits before the listing, and sets the title and the author's line without the room for
a date, and `article.include.lua` reads `two_bases.py` into the listing at build time, so the PDF
never lists a stale copy, cut at the file's double blank lines into pieces that each stay on one
page.

An update is one CUDA graph: the draw of the batch, the loss compiled by `torch.compile`, its
gradient, the cap, AdamW (fused, capturable, its rate a tensor that the schedule sets on the
GPU). The profile of 20 updates on the RTX 5070 Ti:

| Version | GPU time an update |
| --- | ---: |
| attention by `einsum` (batched GEMV for a window of 3), FP32 with TF32 | 2.54 ms |
| attention by products and sums, which the compiler fuses | 1.25 ms |
| the same, `max-autotune` (over 10 min of compiling; not used) | 1.19 ms |
| the same, BF16 autocast | 0.98 ms |

The weight gradients, `128 × 128` summed over 6,144 rows, are the rest of the gap to Kernite's
0.76 ms: cuBLAS gives them a handful of thread blocks, where Kernite splits the sum.

The tests check the split, the 405,664 weights, the model against a loop of `trace` in float64,
the schedule, that decay shrinks the table and the matrices alone, the Gauss sums, the readings of
a pure wave, a pure character and a pure additive clock, a short run through the whole
pipeline, `report.sh` on that run's history (no error in an executed notebook, its three figures
in vector form, the code in the appendix, an A4 PDF in its language with its author), and that the
three notebooks share their code and the keys of their words. `test_the_readings_match_the_rust_analysis_of_the_same_weights` loads the last
weights of `hidden-pairs/…-lr1e-2-wd1e-2-hide500/s0` with `load` and asks that its readings
match `analyze` of them to `2 · 10⁻⁴` at both positions and every state, and that the whole table
is answered as `analyze` counts. `test_the_hardest_setting_converges_on_an_additive_clock` trains
seed 0 and asks for more than 99% of the other held-out triples and of the hidden pairs, a clock
of more than half of the scores, and twelve waves above three quarters.

## Runs

| Label | Program | Width / heads / FFN / blocks | Updates | Seed | Training |
| --- | --- | --- | ---: | ---: | --- |
| `divide/l32-w128-f128-s0-u30k` | `capri_milli_v2.cu`, BF16 | 128 / 4 / 128 / 32 | 30,000 | 0 | `q` at `c` |
| `divide/l2-f128-s0-u20k-quotient-first` | `capri_milli_v2.cu`, BF16 | 128 / 4 / 128 / 2 | 20,000 | 0 | `a / b` at `b` until all 9,312 pairs are answered, then `q` at `c` |
| `quotient-only/l4-w128-f128-b2048-lr1e-3-wd0-s0` | `recipe --quotient-only`, BF16 | 128 / 4 / 128 / 4 | 22,735 | 0 | `a / b` at `b` of 4,656 pairs, 2,048 windows an update, rate `10⁻³`, decay 0: 10,000 epochs, or until every held-out pair is answered |
| `quotient-only/l4-w128-f128-b2048-lr1e-2-wd0-s0` | `recipe --quotient-only`, BF16 | 128 / 4 / 128 / 4 | 20,750 of 22,735 | 0 | as the one above it, rate `10⁻²` |
| `quotient-only/l4-w128-f128-b2048-lr1e-1-wd0-s0` | `recipe --quotient-only`, BF16 | 128 / 4 / 128 / 4 | 12,000 of 22,735 | 0 | as the two above it, rate `10⁻¹` |
| `quotient-and-sum/l4-w128-f128-b2048-lr1e-2-wd0-s0-e100k` | `recipe --quotient-and-sum`, BF16 | 128 / 4 / 128 / 4 | 368,250 of 454,688, stopped | 0 | `BOS a / b q EOS` and `BOS a + b q EOS` of 4,656 pairs together, 2,048 windows an update, rate `10⁻²`, decay 0: 100,000 epochs of 9,312 windows |
| `quotient-then-sum/l4-w128-f128-b2048-lr1e-2-wd0-s0-e100k` | `recipe --quotient-then-sum`, BF16 | 128 / 4 / 128 / 4 | 94,500 of 227,344, stopped | 0 | the same windows in turn, `a / b` until every held-out one is answered, then `a + b`: 100,000 epochs of 4,656 windows |
| `table/l4-w128-f128-b2048-lr1e-2-wd0-s0-e10k` | `recipe`, BF16 | 128 / 4 / 128 / 4 | 401,750, stopped | 0 | `(a / b + c) mod 97` on half of the 903,264 triples, 2,048 windows an update, rate `10⁻²`, decay 0: 10,000 epochs of 451,632 |
| the same, rerun | `recipe`, BF16 | 128 / 4 / 128 / 4 | 59,750, stopped | 0 | as above, same commit |
| `table/l4-w128-f128-b2048-lr1e-1-wd0-s0-e10k` | `recipe`, BF16 | 128 / 4 / 128 / 4 | 201,500, stopped | 0 | as above, rate `10⁻¹` |
| `table/l4-w128-f128-b2048-lr1e-3-wd0-s0-e10k` | `recipe`, BF16 | 128 / 4 / 128 / 4 | 161,000, stopped | 0 | as above, rate `10⁻³` |
| `table/l2-w128-f128-b2048-lr1e-2-wd0-s0-e10k` | `recipe`, BF16 | 128 / 4 / 128 / 2 | 377,500, stopped | 0 | as the first, 2 blocks |
| `table/l3-w128-f128-b2048-lr1e-2-wd0-s0-e10k` | `recipe`, BF16 | 128 / 4 / 128 / 3 | 195,000, stopped | 0 | as the first, 3 blocks |
| `table/l4-w128-f128-b2048-lr1e-2-wd0-s0-e2k` | `recipe`, BF16 | 128 / 4 / 128 / 4 | 24,750, stopped | 0 | as the first, 2,000 epochs |
| `table/l4-w128-f128-b2048-lr1e-2-wd0-s0-e5k` | `recipe`, BF16 | 128 / 4 / 128 / 4 | 1,102,500 | 0 | as the first, 5,000 epochs |
| `seeds/l4-w128-f128-b2048-lr1e-2-wd0-hold99x100/s0` … `s9` | `recipe --hold 0.99 100`, BF16 | 128 / 4 / 128 / 4 | 79,750 to 441,000 | 0 to 9 | as the first, 2,000 epochs, stopped after 100 epochs of reports above 99% held-out; weights saved every 10,000 updates |
| `hidden-pairs/l4-w128-f128-b2048-lr1e-2-wd0-hide500/s0` … `s9` | `recipe --hide-pairs 500`, BF16 | 128 / 4 / 128 / 4 | 441,047 | 0 to 9 | as the seeds above, without `--hold`: every triple of 500 pairs `(x, c)` held out, the whole schedule; weights every 50,000 updates. `s3-cut` is seed 3 stopped at update 186,750 and run again as `s3` |
| `hidden-pairs/l4-w128-f128-b2048-lrR-wdW-hide500/sN` | `recipe --hide-pairs 500 --rate R --decay W`, BF16 | 128 / 4 / 128 / 4 | 441,047 | 0 to 9 | as the row above at other peak rates `R` and decays `W`: `3e-3`, 0 for seeds 0–4; `1e-2`, 1 for seed 0; `1e-2`, `1e-1` for seeds 0–4; `1e-2`, `1e-2` and `3e-3`, `1e-1` for seeds 0–9 |
| `python/seed0-rate0.01-decay0.01-hidden500-epochs2000` | `python/two_bases.py`, BF16 autocast | 128 / 4 / 128 / 4 | 441,047 | 0 | rate `1e-2`, decay `1e-2`, 500 pairs `(x, c)` held out by its own split; readings of the whole table every 5,000 updates. Run twice; the second's history is kept |

The logs of the first two are in `../capri_milli_v2/runs/`, the second filtered to its report
lines; both have 512 windows an update, rate `3 · 10⁻³`, decay `10⁻⁴`. The others' logs and GPU
power are in `runs/`, their commands in `command.txt` beside them and, from `quotient-and-sum` on,
their commit in `commit.txt`; the ones marked stopped were stopped by hand, and the first table
run's files carry the suffix `-stopped-401750`, its rerun's `-rerun-stopped-59750`. The seeds
also keep their weights and `analysis-STEP.json`. AdamW has `β = (0.9, 0.98)` and `ε = 10⁻⁸` in
all of them, on the warmup-stable-decay schedule of `capri_milli_v2`.

## Findings

Trained on `q` at `c` from the start, the BF16 model of 32 blocks does not learn the table in
30,000 updates. Its training loss, 19.9 over the first 250 updates and 4.72 over the next 250,
ends at 4.52, near `ln 97 = 4.57`; at the end it answers 2.3% of the seen half and 1.9% of the
held-out half, against 1.0% by chance.

Asked `a / b` at `b` first, the model of 2 blocks answers 99.4% of the pairs after 2,250 updates
and all of them at the report of update 4,000; it then trains on `q` at `c` for 16,000 updates and
answers 20.6% of the seen half and 18.1% of the held-out half. With the quotient in place, the
sum is learned in part, and what is learned carries to the held-out half.

Asked `a / b` alone, of half of the pairs and without weight decay, 4 blocks learn the trained
half and nothing else. At update 500, epoch 220, they answer all 4,656 trained pairs, and from
then on, but for 8 of the 88 reports after it, where a spike of the loss costs at most 6.5% of
them for a report. The held-out half stays at chance through the 10,000 epochs: at most 1.22% of
it answered, 1.07% at the end, against 1.03%. Its loss rises from 12.6 at update 250 to 27.4 at
update 15,250 and falls in the cooldown to 14.3: the model grows surer of wrong answers. So the
run never stopped early. 22,735 updates took about 17 s with the reports, at about 188 W.

At ten times the rate, `10⁻²`, still without weight decay, the same model generalizes, slowly and
at the peak rate. It answers every trained pair at update 1,000, epoch 440, and after it but for 4
of the reports, at worst 94.2% of them; the held-out half climbs from chance: past 2% at update
4,500 (epoch 1,979), 10% at 10,000, 50% at 14,500 (epoch 6,378), 90% at 16,750 and 99% at 19,250
(epoch 8,467), while its loss falls from 21.8 at update 500 to 0.03 at 20,000. At update 20,750,
epoch 9,127, it answers all 4,656 held-out pairs, and the run stops, 289 updates into the cooldown
that begins after update 20,461, at 96% of the peak rate. Without weight decay, this model learns
`a / b` of half of the pairs at `10⁻²` and not at `10⁻³` in 10,000 epochs, of one seed each.

At `10⁻¹` it generalizes almost at once. At update 500, epoch 220, it answers every trained pair
and 64.9% of the held-out ones; at update 750, 96.5%; at update 1,500, epoch 660, 99.6%. Then the
held-out half wavers between 92.6% (update 1,750) and 99.94% (update 4,250) for ten thousand
updates, while the trained pairs stay answered but for 2 of the 46 reports after update 500, at
worst 99.7% of them. At update 12,000, epoch 5,278, at the peak rate, it answers all 4,656
held-out pairs, and the run stops. Without weight decay, ten times the rate brought the first 99%
of the held-out half from epoch 8,467 to epoch 660, of one seed each.

In windows of 6 tokens over a table of 101, `BOS a / b q EOS` and `BOS a + b q EOS` together,
the same 4 blocks at `10⁻²` and decay 0 first answer every trained window of both tasks at
update 9,500 (epoch 2,089), and after it but for 216 of the 1,435 reports, at worst 94.5% of a
task's; they answer none of the held-out ones. Through 80,990 epochs the held-out halves stay at
chance, at most 1.72% of `a / b` and 1.35% of `a + b` answered, against 1.03%, while their loss
falls from about 21 to at least 7.1 and 7.3. The run was stopped at update 368,250 of 454,688.

Asked in turn, `a / b` alone first, the 6-token window generalizes too, but later than the
window `(a, b, 0)`: past 2% of the held-out half at epoch 9,127 (1,979 in the 3-token window),
50% at 13,966 (6,378), then 90% 330 epochs later and all of it at update 35,750, epoch 15,725
(9,127). There the run turns to `a + b` alone, and within the next report, 250 updates on, the
model answers 99.2% of the trained `a + b` windows and has lost `a / b`: 4.6% of its trained
windows and 3.5% of its held-out ones answered, against 100%. `a + b` then stays at chance on its
held-out half through 25,842 epochs, at most 1.70%, its loss falling from about 23 to 7.9; the
run was stopped at update 94,500, epoch 41,567. One seed each: taught together, neither task
carries to its held-out half here, and taught first, `a / b` neither survives `a + b` nor makes
it generalize in the time `a / b` alone took. Both runs drew about 200 W.

### The table `(a / b + c) mod 97`

Trained on half of the 903,264 triples, the 4 blocks at `10⁻²` and decay 0 learn the table. The
first run of seed 0 answers 99% of the sampled held-out triples at update 49,500 (epoch 224) and
99.96% at its best report, update 281,000 (epoch 1,274); it was stopped by hand at update 401,750.
A rerun of the same seed at the same commit answers 40.5% at update 59,750, where the first run
answered 99.1%: the FP32 atomics of the split GEMMs add in a varying order, and the runs part.
One seed each, and so only indicative: at `10⁻¹` the best report is 98.2% (epoch 899), at `10⁻³`
2.1% in 730 epochs; 2 blocks reach 76.2% in 1,712 epochs, 3 blocks 99.26% (first 99% at epoch
811). The run of 5,000 epochs first passes 99% at epoch 1,184 and reaches 99.30% at epoch 1,570.
The table runs drew about 200 W.

Ten seeds with `--hold 0.99 100` (commit `3fd393573`) took 2,024 s in all at about 200 W. Nine
stop after 100 epochs above 99%, their streaks starting between epochs 261 and 1,877, and answer
99.32% to 99.85% of the whole held-out half at the stop (held-out loss 0.012 to 0.060); seed 7
ends its 2,000 epochs at 92.86%. `analyze` and `figures` read them for the note
`capri-milli-two-bases`; its text gives the readings and `two-bases-runs.json` all of them. In
short, at the position of `b` the quotient is held in Dirichlet characters on nine seeds; seed 1
turns it into the additive wave 43 in block 3 and answers with an additive clock, 89% of its
scores; the other seeds answer through a few characters of `x` (on five, one character and its
first multiples), with neither clock explaining their scores. Every seed's weakest held-out triple
is answered wrong, and no held-out loss comes near the certificate `ln 2 / 451,632`.

### What the rest of the character seeds is

`bases DIR STEP [OUT.json]` (`src/bases.rs`, about 2 min a seed) reads the scores' function
`G(x, c, q)` and its rest `R`, the ledger's rest of `analyze` averaged over the pairs of each
quotient; `figures` adds its `bases-STEP.json` to the note's data. Run on the last model of every
seed of the cohort: the character seeds 0, 3–9, seed 1 (waves) and seed 2 (both).

- No basis of the three coordinates makes the rest simple. Written in the 135 products of the
  waves, the characters and the values, in `(x, c, q)` and in `(x, c, q − c)`,
  `(x, c, q − x − c)`, `(x, c, (q − c)/x)` and `(x/c, c, q/c)`, the largest 1,000 of its
  912,673 terms hold at most 7.2–14.7% of a character seed's rest and the largest 10,000 at most
  23.7–32.2% (Gaussian noise: 1.4% and 9.1%). Seed 1's rest, 2.5% of its scores, keeps 74% in
  1,000 terms of `(x, c, q − x − c)`. Nor does a learned basis: the best 32 functions of `c` hold
  44–49% of a character seed's rest, of `x` 72–77%, of `q` 79–85% (Gaussian noise: 37%, by the
  Marchenko–Pastur law; the test `noise_has_the_baselines_of_the_note` checks all three
  baselines on a sample). Seed 0's best learned functions of `x` and `q` are `cos χ₄₅` and
  `sin χ₄₅`.
- Taking the rest away splits the character seeds. On the hidden half, seeds 0, 3, 4 and 9 lose
  0.10–0.54 points, seeds 5, 6 and 8 gain 0.05–0.22, and seed 7, which never held, climbs from
  93.11% to 99.78% (without only `R`, the average over the pairs of each quotient, it falls to
  89.88%). Taking away the parts of `a, b, c, x, s` costs every character seed 1.1–3.3 points,
  and taking away the Dirichlet part gains every one 0.04–1.57. The parts lean on one another;
  none of these tests isolates a mechanism. Seed 1 moves by at most 0.05 points under the three.
  (An earlier reading of seeds 0 and 3 alone took the rest for necessary; the cohort says no.)
- The last feed-forward layer writes it. Split by write at `c` (the table row, then the eight
  writes), FFN 4 makes 72–83% of a character seed's scores and 73–85% of their rest, and its own
  output is 63–69% rest; seed 1's FFN 4 makes 81% of its scores and its output is 3.7% rest.
- Its units read `x` in characters and `c` in no basis. 98–99.6% of the input variance of FFN 4's
  units is a function of `(x, c)` on the character seeds that held (seed 7: 78%), but only 38–63%
  a function of `x` plus a function of `c`. The median unit holds 33–46% of its function of `x`
  in one character, and 9–11% of its function of `c` in its best wave or character, which is what
  a random function gets in its best wave, H₄₈/48 = 9.3% on average. The 16 units that carry the
  most rest carry 16–18% of it. Seed 1's units are the wave addition of Nanda et al.: 92% of their
  input is `f(x) + g(c)`, and the median unit holds 95% of `f` and 98% of `g` in one wave.

So the character seeds divide in characters and seem to add without a basis: a function of
`(x, c)` spread over the last layer's units. In every seed's training half each pair `(x, c)` has
28 to 69 of its 96 triples, so such a function can be learned pair by pair and still answer the
hidden triples. That is a hypothesis; holding out every triple of some pairs `(x, c)` would test
it.

### Pairs `(x, c)` held out whole

H1 of the note says the character seeds add `c` pair by pair `(x, c)`. If so, they should fail on
pairs whose triples are all held out. `recipe --hide-pairs 500` holds out every triple of 500 of
the 9,409 pairs, 48,000 triples, and moves as many other held-out triples into training (commit
`cdda1b24a`). Ten seeds ran the whole 2,000 epochs, about 5.6 min each at about 200 W.

| Seed | Training half | Other held-out triples | Hidden pairs (loss) | Road |
| --- | --- | --- | --- | --- |
| 0, 1, 2, 6, 8 | 24.5–25.5% | 1.8–1.9% | 0.4–1.4% (9.4–9.6) | none: a quarter of the training half by rote |
| 7 | 52.9% | 11.1% | 1.2% (15.7) | characters |
| 3 | 80.8% | 51.0% | 1.0% (18.3) | characters |
| 9 | 93.3% | 85.3% | 0.4% (16.9) | characters |
| 4 | 98.1% | 91.3% | 0.6% (17.2) | characters |
| 5 | 99.9% | 95.6% | 1.2% (20.1) | characters |
| `s3-cut`, update 186,750 | 99.7% | 97.8% | 1.0% (16.8) | characters (update 150,000) |

(Roads are by `analyze` of the last weights, as in the note: the four largest waves of `x` carry
8–14% of the scores, the six largest characters 35–62%, the additive clock 5–13%.)

- Every seed that learned answers the hidden pairs at chance (1/97 is 1.03%), at every report:
  the best report of any seed is 1.8%. The loss of 16–20 means they answer them with confidence,
  wrongly. On those seeds this is what H1 predicts.
- No seed took the road of waves, so the run lacks its control: whether a wave seed would
  answer hidden pairs is untested here. In the first cohort one seed in ten did. Weight decay
  supplies the control, below.
- Hiding 5% of the pairs also changes training: five seeds never generalized in 2,000 epochs,
  learning a quarter of their training half by rote (loss 3.2 there) while their held-out loss
  rose to 6.1, above the `ln 97 ≈ 4.57` of a uniform guess, and none of the others reached 99% of
  the other held-out triples. In the first cohort every seed generalized by about update 60,000,
  and nine held 99%. A control of seed 0 without hidden pairs, at the same commit, reached 96%
  held-out by update 90,000. Why whole missing pairs slow everything is open.

### Weight decay and the hidden pairs

The same split, seeds and 2,000 epochs at other peak rates and weight decays, to find runs on
the road of waves: weight decay drives networks trained on `a + b` to a few waves (Nanda et al.,
arXiv 2301.05217). Here it shrinks the table and the matrices by `1 − rate · decay` an update, not
the SSMax gains or the LeRoPE offsets. A queue ran one run after another, 337 s each at 198 W on
average while busy; a setting was dropped once its first seeds kept failing to generalize.

```sh
target/release/capri-milli-mixed recipe --layers 4 --batch 2048 --epochs 2000 --rate R --decay W \
  --seed S --hide-pairs 500 --save runs/hidden-pairs/l4-w128-f128-b2048-lrR-wdW-hide500/sS \
  --save-every 50000
target/release/capri-milli-mixed analyze DIR 441047 DIR/analysis-441047.json
target/release/capri-milli-mixed pairs-figures runs/hidden-pairs \
  ../rotate90_analytic/blog/src/two-bases-pairs.json
```

`analyze` read the last weights of every run, and also seed 0 at `1e-2`, `1e-2` at updates 50,000
and 100,000, seed 3 there at 100,000, 150,000 and 200,000, and seed 0 at `3e-3`, `1e-1` at
100,000. A run ends on the clock when the additive clock is more than half of its scores, on
characters when its six largest characters of `x` carry more than a quarter of them, and on
neither otherwise.

| Rate, decay | Seeds | Clock | Characters | Neither | Hidden pairs at the end |
| --- | --- | --- | --- | --- | --- |
| `1e-2`, 0 (above) | 0–9 | 0 | 5 | 5 | 0.4–1.4% |
| `3e-3`, 0 | 0–4 | 0 | 1 (seed 0: 89.5% of the other held-out triples) | 4 | 0.4–1.4% |
| `1e-2`, 1 | 0 | 0 | 0 | 1 | 1.0% |
| `1e-2`, `1e-1` | 0–4 | 0 | 4 (2.2–27.6% of the other held-out triples) | 1 | 0.6–1.4% |
| `1e-2`, `1e-2` | 0–9 | 10 | 0 | 0 | 99.92–100% |
| `3e-3`, `1e-1` | 0–9 | 8 | 2 (seeds 5 and 8) | 0 | 100% on the clock; 1.2% and 1.4% on characters |

- The control of H1 holds. Each of the 18 runs that end with a clock (79–98% of the scores)
  answers at least 99.92% of its hidden pairs; counted over the whole hidden half, 451,632 triples
  with the hidden pairs among them, the worst, seed 7 at `1e-2`, `1e-2`, gets 80 wrong and the
  others at most 7. Every run on characters is at chance on the hidden pairs at every report
  (best 1.8%).
- Decay alone does not answer the hidden pairs. Seeds 5 and 8 at `3e-3`, `1e-1` learned only in
  the cooldown (90% of the other held-out triples at updates 431,750 and 417,750), on characters,
  and end with 97.9% and 100% of the other held-out triples but 1.2% and 1.4% of the hidden pairs.
  In the cooldown, though, the shrink per update is a small part of what it is at the peak.
- Seven clock runs first answered 90% of the other held-out triples with the hidden pairs below
  5%, then switched. Seed 3 at `1e-2`, `1e-2` reached 90% at update 64,250; at 100,000 it had
  98.6% held-out and 1.1% of the pairs, six characters 32% of the scores and the clock 14%; at
  150,000 the clock 26% and the pairs 4.8%; at 200,000 the clock 73% and the pairs 99.6%. The
  pairs rose from 10% to 99% between updates 153,000 and 160,500. Weights every 50,000 updates
  cannot say whether the clock or the pairs came first.
- The clock runs' waves are spread wider than seed 1's: the four largest carry 46–88% of the
  scores, the twelve largest 85–98%, so the note's four-wave rule (more than 75%) would call some
  of them both. The clock separates the roads: 79–98% of the scores against 1–11% on characters.
- Decay 1 or `1e-1` at the rate `1e-2` kept runs from generalizing past 28% held-out; the lower
  rate without decay rescued one seed of five.
- The note's sections "What if a pair is never seen?" and "What does weight decay change?", and
  its Figure 4, read these runs.

### One seed in PyTorch: where the bases form

`python/two_bases.py` trained seed 0 of rate `1e-2` and decay `1e-2` twice, with its own split
of 500 hidden pairs; the GPU's varying order of sums makes the runs differ. Both end with every
triple of the three whole sets right, losses below `10⁻⁶`.

| Run | Seconds | Other held-out ≥ 90% | Hidden pairs ≥ 10% | ≥ 99% | Clock at the end |
| --- | ---: | ---: | ---: | ---: | ---: |
| first, readings at `b` only; its log overwritten, ranges from its reports every 10,000 updates | 503 | 50,000–60,000 | 170,000–180,000 | 180,000–190,000 | 96.7% |
| second, the history kept | 532 | 54,000 | 130,000 | 151,000 | 90.1% |

Both take the two roads of the note's decay runs one after the other: first characters (the six
largest of `x` carry up to 80% of the scores at update 20,000), the hidden pairs at chance with a
loss of 12–17, then the clock, and the pairs from 10% to 99% in about 20,000 updates. At the end of the second the
four largest waves of `x` carry 52% of the scores and the twelve largest 92%, six characters 14%.

Where the change of basis happens (the second run, `where.png`):

- At `b` the quotient stays a character after every write: from update 60,000 on, after the
  first FFN and every later write, the six largest characters hold 83–100% of the function of `x`
  there. At no reading and no state does a single wave hold more than 10% of it; its waves are
  spread as a character's must be. This is not the road of seed 1 of the random half, which turned the
  quotient into the wave `ψ₄₃` at `b` in block 3.
- At `c` the function of `s = x + c` is almost nothing until the last FFN. From the switch on,
  that layer leaves 33–66% of the stream at `c` a function of `s`, 75–83% of it in eight waves;
  at the end those waves are 34, 41, 18, 39, 31, 14, 30 and 33, the eight largest waves of `x` in
  the scores, in another order only at the last two.
- Block 4's attention brings `x` to `c` already partly in waves: after it, the function of `x`
  at `c` holds 44% in eight waves, seven of them the clock's (34, 31, 41, 39, 18, 14, 33, and 29).
  The last FFN then makes the waves of `s`: the products `ψ(x) · ψ(c)` of an addition in waves.
- Limits: one seed, two runs of it; and these are decompositions of the activations, which show
  where each basis is, not that the network needs it there. A linear map cannot turn a character
  of `x` into a few waves, so the change of basis needs a nonlinearity; which one is not measured.
  `test_the_hardest_setting_converges_on_an_additive_clock` trained seed 0 a third time and passed.

