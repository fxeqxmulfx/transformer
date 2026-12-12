# Capri-Milli v2 on Tiny Shakespeare

The model of the Field Notes article "Capri-Milli v2", in the smallest
compiled PyTorch program that trains it. How low does its test cross
entropy go on the characters of Tiny Shakespeare, and how fast does it
train on one RTX 3050 Laptop GPU?

[Capri-Milli v1](../../src/Transformer/CapriMilli/V1.lean) uses
attention mask 12290 and stack mask 675. Version 2 changes three sites:
- Projected Q and K get separate RMSNorms (24) instead of one shared
  divisor (4096).
- There is no RMSNorm on the score row before SSMax (8192 is off).
- There is no RMSNorm between SiLU and Down (675 − 32 = 643).

Version 2 also loops its blocks the way Capri-Centi does, not the way v1
replays its middle stack. The blocks run in the order 0, then the middle
blocks 1, …, L − 2 `loops` times, then L − 1. Each visit reads the output of
the one before, and nothing from an earlier pass is added back. With
`loops = 1` (the default) or with L ≤ 2, every block runs once.

The program is Python, by the user's request of 2026-12-12, an exception
to the Rust/Kernite rule of `AGENTS.md`. It is one file,
[`capri_milli_v2.py`](capri_milli_v2.py), run with uv and checked with ty.
By the user's later request of the same day, [`capri_milli_v2.cu`](capri_milli_v2.cu)
writes the same program in one CUDA file, and [`compare.py`](compare.py) compares the two
(see CUDA program).

## Model

| Part | Capri-Milli v2 |
| --- | --- |
| Tokens | The 65 distinct characters of the text |
| Embedding | One table, its rows RMS-normalized (ε = 10⁻⁵), for both lookup and classifier (stack mask 643) |
| Block | `x += γ · rms(Out(attention))`, then `x += γ · rms(Down(SiLU(Up x)))` |
| Stack | L stored blocks visited in Capri-Centi's loop: 0, the middle ones `loops` times, L − 1; E = 2 + (L − 2) · `loops` visits for L ≥ 2, and `γ = 1/√(2E)` |
| Attention input | The raw residual stream; no norm on V or on the mix of values |
| Q and K | RMSNorm on each projected head, separately (bit 24, ε = 2⁻²³), then 1D LeRoPE |
| LeRoPE | Split-half pairs, band `j` at frequency `10000^(−2j/head) · exp(α_j)`; one learned `α` per band, shared by all layers and heads |
| SSMax | Query row `n`, counted from zero, scales its scores `q·k/√head` by `s · ln(n + e)`; one learned `s` per layer and head |
| Attention write | RMSNorm after the output projection, before `γ` (bit 2) |
| Initialization | Capri-Initialization v1, written out at each parameter: table, Q, K, V, output and Up from `N(0, 1/d)`, Down from `N(0, 1/H)`, `s = 1`, `α = 0` |

Without bit 32 of Capri-Norm (675 − 32 = 643), the feed-forward branch has
no RMSNorm between SiLU and Down. The Field Notes article on that norm
shows that it changes the write only through ε. The attention mask is
26 = 24 + 2, with no score norm, so `s` and `ln(n + e)` scale raw dot
products of unit-RMS heads.

The same code runs in float64 after `model.double()`. In float64 it was
checked against an independent loop-by-loop reference with 4 heads,
7 positions, and random LeRoPE offsets and SSMax gains. The logits agreed to
within 1.1 · 10⁻¹⁴. The BF16 checks are under Precision.

## Training

The text, [`tinyshakespeare.txt`](tinyshakespeare.txt) (1,115,393
characters, Karpathy's char-rnn corpus), splits at 90% and 95% into train,
validation and test, as in [`shakespeare_amsgradw`](../shakespeare_amsgradw).
An update reads 32 windows of 64 characters at random starts and predicts
every next character. AdamW uses rate 3 · 10⁻³, betas (0.9, 0.98),
ε = 10⁻⁸ and weight decay 10⁻⁴ on everything except the LeRoPE offsets
and the SSMax gains. The offsets' gradient is capped at norm 1. The rate
follows a WSD schedule, the shape of Capri's own. It warms up linearly over
the first 1% of the updates (100), stays at its peak, and cools down along
a cosine to 0 over the last 10% (1,000). The run makes 10,000 updates and
scores the whole validation split, in windows of 64, every 250 updates. At
the end it scores the final weights once on test and draws 500 characters.

The first 3 updates run eagerly, which compiles the loss and allocates the
optimizer state. Every later update is the replay of one CUDA graph. The
graph draws the window starts, then runs the compiled forward and backward,
the offset cap, and fused AdamW on the FP32 masters (see Precision). It ends
with the copy back into BF16 and the running loss total. AdamW is
`capturable` and holds its learning rate as a GPU tensor, which the WSD
schedule sets between replays: a plain number would be fixed in the graph.
Validation scores are their own CUDA graph. The text stays on the GPU at a
static address.

Sampling uses a KV cache. Each visit keeps the rotated keys and the values
of the last 64 positions in a ring buffer. A looped block has one cache per
visit, because it sees a different input each time. Each new position is computed
once and attends to them. LeRoPE turns by the absolute position, which
leaves every score unchanged, and SSMax takes the query's row in its window.
For the first 64 positions this is the model itself. Past 64, it is the
model with a sliding window: a later block's key still carries what its
position saw before the window, unlike rerunning the model on the last 64
characters. In float64, `step` agrees with `forward` on the first positions
to 5 · 10⁻¹⁵. Over 13 positions with a window of 5, it agrees with an
independently written forward under a band mask to 1.1 · 10⁻¹⁴. With 4 blocks
and `loops = 3`, i.e. 8 visits in the order 0, 1, 2, 1, 2, 1, 2, 3, the same
reference walks the visits itself and computes γ = 1/√16 on its own.
`forward` agrees with it to 5 · 10⁻¹⁵ within the window and `step` to
1.8 · 10⁻¹⁴ over 13 positions. In BF16, `step` agrees with `forward` to
7 · 10⁻⁸ relative over the 64 positions of a window.

## Precision

The code keeps FP32 only where NVIDIA Transformer Engine's guide to
low-precision training asks for it, by the user's request of 2026-12-12 for
the most speed the guide allows. Its section on BF16 training says that
matrix multiplications "remain numerically stable at lower precision", that
layer normalization and softmax "can work with low precision inputs and
outputs, but may use high precision internally", and that "loss computation
and exponentiation need high precision throughout". Its example asserts that
a layer's output has the autocast dtype, so the state between layers is BF16
too. The guide does not mention TF32.

So the matrices, the table, the activations and the residual stream are
BF16. Every matrix product, forward and backward, takes BF16 operands,
accumulates in FP32 and, except for the logits, stores BF16. Attention is
written out, as in Transformer Engine's unfused attention: the scores and, in
the backward pass, the gradient of the probabilities are BF16 tensors between
their products and the softmax, which computes in FP32 inside. The guide allows
softmax "low precision inputs and outputs". Before this change attention ran in
PyTorch's flash kernels, which keep both in FP32 registers (see Findings,
"Attention's scores in BF16"). RMSNorm, SiLU and the LeRoPE
rotation compute in FP32 inside the compiled kernels and store BF16. FP32
remains in four places:

- The logits. The tied classifier multiplies BF16 operands but returns the
  FP32 sums, because they feed the loss: at initialization a logit is near
  129, where BF16 values are 1 apart. `torch.mm` with `out_dtype` computes
  this but has no derivative, so `Logits` supplies the backward. It rounds
  the incoming gradient to BF16 and runs both products in BF16.
- The loss.
- The LeRoPE offsets α and the angles, cosines and sines built from exp(α).
- The SSMax gains.

The model holds BF16 weights and gets BF16 gradients. `MasterAdamW` keeps FP32
masters of the BF16 parameters beside the AdamW moments. Each step it turns
the BF16 gradients into the masters' FP32 gradients, runs fused AdamW, and
rounds the masters back into the parameters. The guide calls this keeping
master weights "in the optimizer", the user's choice of 2026-12-12, and
describes keeping them in the model as the alternative. The LeRoPE offsets
and the SSMax gains are updated in place.

The previous version, commit 369636202 and the "mixed" arm below, kept
attention, the norms, SiLU and the residual stream in FP32. It summed the
forward products in FP32 and ran the backward products in TF32, with FP32
weight gradients routed to the masters.

Checks of the BF16 model on the GPU, with the default shapes, 8 windows of
64 and random offsets and gains:

- Against the float64 model on the same weights, the logits differ by
  0.6% relative with 2 blocks and 0.9% with 4 blocks and `loops = 2`, by
  at most 1.3 and 1.8 at logits of 160–170. The losses agree to 0.007 and
  0.0004 nats. The parameter gradients differ by 2.3% and 4.1% at the
  median. The worst is the LeRoPE offset gradient of the 4-block model,
  off by 25%.
- The residual stream is BF16 after every visit, the logits are FP32, and
  the profiler showed PyTorch's flash kernels forward and backward. With
  attention written out, it shows none: the six products of attention run as
  BF16 CUTLASS kernels, so Inductor's pass that rewrites written-out
  attention into SDPA did not match it.
- After an update, each BF16 parameter equals its FP32 master rounded to
  BF16, and its BF16 gradient is cleared.

## CUDA program

[`capri_milli_v2.cu`](capri_milli_v2.cu) is the same program in one CUDA file of
about 900 lines, with no library but cuBLAS. It has the same model, data split, WSD
schedule, AdamW with FP32 masters, offset cap, scores, CUDA graph and KV-cache
sampler, and it prints the same lines. Every matrix product is a cuBLAS call. The
linear layers are `cublasGemmEx` products. Attention's six products (S = QKᵀ, P·V and
the four of the backward pass) are one `cublasGemmBatchedEx` call each over every
(window, head) pair. The sampler's two products over its KV cache are one
`cublasGemmStridedBatchedEx` call each over the heads. Everything else is
written out as kernels, forward and backward: the RMS-normalized table and its
lookup, the Q/K norms with LeRoPE, the softmax with SSMax, the write
norms, SiLU, the loss, the window draws and AdamW. The first update runs eagerly,
so that cuBLAS picks its kernels. The second is captured as one CUDA graph and
replayed for every later update. The graph reads the step from a counter on the
GPU, computes the WSD rate there, and draws its own window starts.

Any shape whose width splits into heads of even width works: `--width`, `--heads`,
`--ffn`, `--context`, `--layers` and `--loops` set it. The Q/K kernels give each
(row, head) a group of lanes, a power of two up to 32, and a lane takes every
group-th band of the head. When the group spans the head's dh/2 bands, a
compile-time path keeps each lane's single band in registers. Only the training
visits keep their activations, sized for the 32 windows of an update. Scoring and
sampling keep nothing, so all their visits share one set of buffers sized for 128 windows.

One template builds two precisions. The default, BF16, follows the Python program's
recipe: BF16 weights, activations and activation gradients, every product summing in
FP32, and FP32 logits, loss, masters, offsets and gains. The norms, SiLU, softmax and LeRoPE
compute in FP32 inside each kernel. As in the Python program, the scores S, the
probabilities P and their gradients dP and dS are BF16 between the products and the
softmax. The lookup's table gradient sums in FP32 atomics, as
compiled `F.embedding` does. `--fp32` makes every buffer FP32 with exact FP32
products (no TF32), to check the arithmetic against float64.

The two programs differ in three ways:

- **Random draws.** The CUDA program draws the initial weights with `mt19937_64`
  and the window starts from a splitmix hash of (seed, update, window). The laws are
  the same, but the draws are not, so seed 0 of one program is unrelated to seed 0 of the other.
- **Attention kernels.** Both programs store S, P, dP and dS, 64 × 64 for each window
  and head. Inductor runs the products as CUTLASS kernels and fuses the mask and the
  softmax into Triton kernels. The CUDA program makes one batched cuBLAS call per
  product and has softmax kernels of its own, which compute δ = Σ P dP of the
  backward as dO · O.
- **Weight gradients.** cuBLAS writes the FP32 sums of the weight and table gradients
  straight into the optimizer's FP32 buffer. The Python program's parameters are BF16,
  so their gradients are rounded to BF16 before `MasterAdamW` widens them.

[`compare.py`](compare.py) imports the Python model and checks the CUDA program
against it. Without arguments it draws one set of weights at seed 0, with LeRoPE
offsets from N(0, 0.3) and SSMax gains from U(0.5, 2) so that neither sits at its
initial value. It also draws 8 training windows. It writes these inputs to a temporary
directory and runs `build/capri_milli_v2 check DIR`, which makes one forward pass,
one backward pass and one AdamW update. It writes the logits, the loss, the
gradients, the updated masters, and the KV-cache logits over the first window.
The same update runs in the PyTorch model in float64 and in BF16. The script
prints each result's relative error against float64. The CUDA program's shape options
set the shape of this comparison too. `--train ROUNDS` then
trains the CUDA program in BF16 and FP32 and the Python program at seeds
0, …, ROUNDS − 1, alternating, and prints the medians.

## Running

```sh
cd experiments/capri_milli_v2
uv sync                                   # torch 2.15.0+cu134, the newest CUDA build
uv run capri_milli_v2.py | tee runs/LABEL.log
uv run ty check capri_milli_v2.py compare.py

# The CUDA program (built with nvcc 13.5; BF16 products need compute capability 8.0 or later)
nvcc -O3 -std=c++20 -arch=native -o build/capri_milli_v2 capri_milli_v2.cu -lcublas
build/capri_milli_v2 [--fp32] [--width D] [--heads H] [--ffn F] [--context C] \
    [--layers L] [--loops P] [--seed S] | tee runs/LABEL.log
uv run compare.py [--width D] [--heads H] [--ffn F] [--context C] \
    [--layers L] [--loops P]                 # errors against float64
uv run compare.py --train 3                  # then three seeds of each program
```

## Runs

| Label | Setup | Updates | Seed |
| --- | --- | ---: | ---: |
| `fp32-10k` | FP32, weight decay on the SSMax gains, 10 warmup updates, then a constant rate | 10,000 | 0 |
| `fp32-10k-renamed` | As `fp32-10k`, after the KV cache and the rename | 10,000 | 0 |
| `fp32-10k-ssmax-free` | As `fp32-10k`, without weight decay on the SSMax gains | 10,000 | 0 |
| `fp32-10k-wsd` | As `fp32-10k-ssmax-free`, on the WSD schedule (2 blocks, `loops = 1`) | 10,000 | 0 |
| `fp32-10k-wsd-l4-loops1` | As `fp32-10k-wsd`, with 4 stored blocks visited once each (E = 4) | 10,000 | 0 |
| `fp32-10k-wsd-l4-loops2` | As `fp32-10k-wsd-l4-loops1`, with the middle blocks run twice (E = 6) | 10,000 | 0 |
| `mixed-10k-wsd` | As `fp32-10k-wsd`, in mixed precision with the masters in the optimizer (commit 369636202) | 10,000 | 0 |
| `mixed-10k-wsd-2` | As `mixed-10k-wsd`, rerun with every graph already in the compile cache | 10,000 | 0 |
| `mixed-10k-wsd-l4-loops2` | As `fp32-10k-wsd-l4-loops2`, in mixed precision | 10,000 | 0 |
| `bf16-10k-wsd` | As `fp32-10k-wsd`, in BF16 wherever Transformer Engine allows, with an FP32 classifier product (commit 41166c0f0) | 10,000 | 0 |
| `bf16-10k-wsd-2` | As `bf16-10k-wsd`, rerun with every graph already in the compile cache | 10,000 | 0 |
| `bf16-10k-wsd-l4-loops2` | As `fp32-10k-wsd-l4-loops2`, in BF16 | 10,000 | 0 |
| `bf16-cls-10k-wsd` | As `bf16-10k-wsd`, with the classifier's product in BF16 and FP32 logits (commit c3fd3cf6d) | 10,000 | 0 |
| `bf16-cls-10k-wsd-2` | As `bf16-cls-10k-wsd`, rerun | 10,000 | 0 |
| `bf16-cls-10k-wsd-l4-loops2` | As `bf16-10k-wsd-l4-loops2`, with the classifier's product in BF16 | 10,000 | 0 |
| `graph-10k-wsd` | As `bf16-cls-10k-wsd`, with every update after the third in one CUDA graph (the current code) | 10,000 | 0 |
| `pytorch-bf16-seed1`, `-seed2`, `-seed3` | As `graph-10k-wsd`, at seeds 1, 2 and 3 | 10,000 | 1–3 |
| `cuda-bf16-10k-wsd`, `-2`, `-3`, `-4` | The CUDA program in BF16, at four successive builds during the speed work (17.0 to 11.9 s for updates 1,000–10,000) | 10,000 | 0 |
| `cuda-bf16-seed0`, …, `-seed4` | The CUDA program in BF16 at five seeds | 10,000 | 0–4 |
| `compare-seed0-cuda-bf16-R`, `compare-seed0-cuda-fp32-R`, `compare-seed0-pytorch-bf16-R` | The first `compare.py --train 2`, both rounds at seed 0 | 10,000 | 0 |
| `cuda-bf16-seed0-2`, …, `-seed4-2` | The CUDA program in BF16 at five seeds, again | 10,000 | 0–4 |
| `graph-10k-wsd-seed0`, …, `-seed4` | As `graph-10k-wsd`, at five seeds | 10,000 | 0–4 |
| `cuda-bf16-s16-seed0`, …, `-seed4` | As `cuda-bf16-seed0-2`, …, with S and dP in BF16, each run right after its pair | 10,000 | 0–4 |
| `unfused-10k-wsd-seed0`, …, `-seed4` | As `graph-10k-wsd-seed0`, …, with attention written out (the current code), each run right after its pair | 10,000 | 0–4 |
| `compare-cuda-bf16-R`, `compare-cuda-fp32-R`, `compare-pytorch-bf16-R` | `compare.py --train 3` on the code with BF16 scores: both precisions of the CUDA program and the Python program, alternating | 10,000 | R = 0–2 |
| `cuda-bf16-s16-seed0-2`, …, `-seed4-2` | As `cuda-bf16-s16-seed0`, …, again, each run right before its pair | 10,000 | 0–4 |
| `cuda-any-shape-seed0`, …, `-seed4` | The CUDA program for any shape (the current code), each run right after its pair | 10,000 | 0–4 |

## Findings

BF16 wherever Transformer Engine allows trained the default model 2.0 times
and the looped 4-block model 2.2 times as fast as FP32. Validation changed by
no more than one seed changes it:

| Run | Precision | Validation | Test | s, updates 1,000–10,000 |
| --- | --- | ---: | ---: | ---: |
| `fp32-10k-wsd` | FP32 | 1.5109 | 1.6939 | 27.1 |
| `mixed-10k-wsd` | mixed | 1.5012 | 1.6985 | 25.4 |
| `mixed-10k-wsd-2` | mixed | 1.5085 | 1.6809 | 25.5 |
| `bf16-10k-wsd` | BF16 | 1.5088 | 1.6806 | 14.2 |
| `bf16-10k-wsd-2` | BF16 | 1.5070 | 1.6893 | 14.1 |
| `bf16-cls-10k-wsd` | BF16, BF16 classifier | 1.5122 | 1.6706 | 13.3 |
| `bf16-cls-10k-wsd-2` | BF16, BF16 classifier | 1.5112 | 1.6667 | 13.3 |
| `graph-10k-wsd` | BF16, BF16 classifier, one graph | 1.5094 | 1.6778 | 13.1 |
| `fp32-10k-wsd-l4-loops2` | FP32 | 1.4622 | 1.6536 | 79.9 |
| `mixed-10k-wsd-l4-loops2` | mixed | 1.4647 | 1.6689 | 73.4 |
| `bf16-10k-wsd-l4-loops2` | BF16 | 1.4582 | 1.6699 | 36.9 |
| `bf16-cls-10k-wsd-l4-loops2` | BF16, BF16 classifier | 1.4623 | 1.6934 | 36.5 |

Identical runs differ here by up to 0.007 on validation and 0.018 on test,
and two identical FP32 runs differed by 0.03 on test (below). At 4 blocks
with `loops = 2`, though, the four test scores rise as precision falls, from
1.6536 to 1.6934, while validation stays within 1.4582–1.4647. With one run
each and test swings of 0.03–0.05 from noise alone, this cannot say whether
precision costs anything on test. The time
column starts at update 1,000 to leave out compilation, whose length depends
on Inductor's cache: a graph compiled for the first time adds about 15 s.
For that reason `mixed-10k-wsd` and `bf16-10k-wsd` took 46.4 and 32.6 s in
all. Their reruns took 31.6 and 17.9 s, against 32.1 s for `fp32-10k-wsd`.

Alternating 300-update rounds of the three versions in one process (medians
of seven rounds) gave these times per update:

| Model | FP32, ms | Mixed, ms | BF16, ms |
| --- | ---: | ---: | ---: |
| 2 blocks | 2.941 | 2.782 | 1.538 |
| 4 blocks, `loops = 2` | 8.590 | 7.966 | 4.001 |

A profile of 100 updates at 2 blocks shows where the time goes:

| Kernels, ms per update | All | Matrix products | Inductor elementwise | Attention | AdamW |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 2.90 | 1.45 | 0.76 | 0.53 | 0.08 |
| Mixed | 2.76 | 1.15 | 0.90 | 0.51 | 0.10 |
| BF16 | 1.52 | 0.58 | 0.48 | 0.34 | 0.10 |

The products are small (2,048 rows, 128 to 512 wide). The mixed version
saved only 0.30 ms on them, and its casts added 0.15 ms of elementwise work.
BF16 also halves the bytes that every elementwise kernel moves, and moves
attention to the flash kernels. The update stays GPU-bound: its kernels take
as long as its wall time. The nine gradient conversions of `MasterAdamW`
take 18 µs per update.

The profile found one more cost. In BF16 the backward of the lookup
`table[tokens]` ran ATen's sort-based indexing kernel, 133 µs per update.
`F.embedding` computes the same lookup, and its compiled backward
accumulates in FP32 in one Triton kernel of 19 µs. The switch took the
update from 1.689 to 1.534 ms, alternated in one process. It also made the
table gradient more accurate. With 2,048 rows of gradient over 4 token ids,
`table[tokens]` summed in BF16, eager or compiled: it erred by 2.8 · 10⁻²
against the exact sum, as much as a running BF16 sum. Compiled `F.embedding`
erred by 1.6 · 10⁻³, a single BF16 rounding of the exact sum. Eager
`F.embedding` erred by 1.0 · 10⁻², so its sum is only partly FP32. BF16 autocast on
an earlier version of the code took 1.46 ms (below). That measurement used
separate processes and FP32 masters in the model, so the two times are not
directly comparable.

The last FP32 matrix product, the classifier's, now takes BF16 operands and
still returns FP32 logits. Alternated against the FP32 product in one
process, it cut the update from 1.536 to 1.438 ms at 2 blocks and from 3.987
to 3.939 ms at 4 blocks with `loops = 2`.

Until then only the forward and the backward ran as CUDA graphs. Each update
also launched 22 kernels of its own: the window starts, the offset cap,
9 gradient conversions, 7 for AdamW and the copy back, a fill and the loss
total. Together they took 127 µs of GPU time, against 1,417 µs in the graphs.
Capturing the whole update gained only 1.5%: 1.430 against 1.409 ms per
update, alternated in one process. The update was already GPU-bound, and
the CPU had queued those kernels ahead, so the graph removes only the gaps
between them. Three checks on the captured update passed:

- The learning-rate tensor matched RATE · wsd(k) at every one of the
  10,000 updates, to 2 · 10⁻¹⁰.
- At learning rate 0, five replays gave five different losses while the
  weights stayed fixed, so each replay draws new windows.
- On fixed window starts, 23 updates through the graph equal 23 eager
  updates bit for bit, in loss and in every parameter.

`fp32-10k-wsd`, the last FP32 run of the default model, ended at 1.3288 training, 1.5109
validation and 1.6939 test nats per character, its validation lowest at the
last score. The cooldown did most of it: from update 9,000 to 10,000,
validation fell from 1.5659 to 1.5109. The three runs at a constant rate
ended at 1.5541–1.5563 validation and 1.7195–1.7474 test. The validation
gain of about 0.04 is several times the 0.0007 between the two identical runs
at the last update, though it is one run. The longer warmup keeps the very
large starting loss for longer: the mean training loss of the first 250
updates was 11.02, against 5.56 with ten warmup updates. At initialization
the residual stream is the normalized embedding of the current character,
so the logit of that same character is about d = 128. On one batch of the
text at seed 0 it averaged 129.3, the other 64 logits −0.08, and the loss
was 127 nats per character.

Capri-Centi's loop reuses parameters for more visits. Two runs with the
same 4 stored blocks (794,784 parameters) differ only in `loops`:

| Run | Visits | Validation | Test | ms per update |
| --- | ---: | ---: | ---: | ---: |
| `fp32-10k-wsd` (2 blocks) | 2 | 1.5109 | 1.6939 | 3.0 |
| `fp32-10k-wsd-l4-loops1` | 4 | 1.4740 | 1.6704 | 5.9 |
| `fp32-10k-wsd-l4-loops2` | 6 | 1.4622 | 1.6536 | 8.9 |

The time per update leaves out compilation, which took about 25 s for each
new shape. It grows roughly with the number of visits. Running the middle
blocks twice lowered validation by 0.012 and test by 0.017, for 1.5 times
the time. The validation gap is larger than the 0.0007 between the two
identical runs at the last score. But those runs differed by up to 0.013
along the way and by 0.03 on test, so one run per setting cannot settle
it. All three runs are lowest at or near the last score: `loops = 2` dips
to 1.4616 at update 9,750.

`fp32-10k` (RTX 3050 Laptop, 401,560 parameters) ended at 1.3905
training, 1.5563 validation and 1.7195 test nats per character. Its lowest
validation score was 1.5537, at update 9,750, and validation was still
falling. Test runs higher than validation because the last 5% of the text
is harder. On the same split, GPTMini's best-validation models under
AMSGradW reached 1.6254 on test. Those runs used a tuned rate, early stopping
and model selection, none of which v2 has yet, so the two numbers do not
yet compare architectures.

Runs at one seed are not reproducible bit for bit on the GPU. Neither the
KV cache nor the rename changes the training arithmetic. Still,
`fp32-10k-renamed` ended at 1.3916 training, 1.5556 validation and 1.7474
test, against 1.3905, 1.5563 and 1.7195. The two curves are equal at the
first score (update 250) and first differ at update 500, by 10⁻⁴ on
validation. Over the 40 scores, they differ by at most 0.0018 in training
loss and 0.0128 in validation loss. The likely cause is the GPU's
nondeterministic reductions in the backward pass.

Like the Rust Capri-Milli trainer, the first two runs decayed the SSMax
gains toward 0, not toward their starting value of 1. At rate 3 · 10⁻³ that
pull shrinks a gain by a factor of about 0.997 over 10,000 updates.
`fp32-10k-ssmax-free` exempts the gains and ended at 1.3905 training,
1.5541 validation and 1.7403 test, with its lowest validation score,
1.5539, at update 9,750. That is within the spread of the two identical
runs above, so this run cannot show any effect of the change.

The initial draws alone move these numbers. An earlier version of the file
built the matrices with `nn.Linear` and then redrew them, which consumed the
random stream in a different order. It had the same law, seed and data order,
and ended at 1.5667 validation and 1.7669 test. A difference of 0.05 on
test is therefore within what one seed can show.

The 10,000 updates took 33.9 s after compilation, about 3 ms per
update. With the GPU clock unpinned, separate processes alternated over
two rounds (medians of five 300-update windows) gave these times per update:

| Variant | ms per update |
| --- | ---: |
| FP32 with TF32 matrix products, SDPA | 2.645, 2.652 |
| BF16 autocast, SDPA | 1.458, 1.463 |
| FP32 with TF32, attention written out | 2.736, 2.741 |
| BF16 autocast, attention written out | 1.390, 1.394 |

The update is GPU-bound: kernel time per update (2.78 ms) about equals
wall time (2.73 ms), so CUDA graphs already remove the launch overhead.
Without `mark_static_address`, every replay copied the 8 MB training text
into the graph. In a profile of the FP32 update, marking the text static cut
that int64 copy from 90 µs to 2 µs per update, and the wall time from 3.03
to 2.92 ms (one process each). These timings come from short bounded runs,
not from the full run. BF16 autocast's effect on the loss was not measured.

In FP32, alternated over two rounds, Inductor's `max-autotune` gave the
same time as `reduce-overhead` (2.898 and 2.943 ms against 2.898 and
2.949 ms). Larger batches use the GPU only a little better:

| Batch | ms per update | Characters per second |
| ---: | ---: | ---: |
| 32 | 2.898, 2.949 | 707k, 694k |
| 128 | 9.947, 10.076 | 824k, 813k |
| 512 | 38.266, 38.522 | 856k, 851k |

At about 5.3 GFLOP per update of 32 windows, batch 32 runs near
1.8 TFLOP/s, roughly a quarter of the card's FP32 peak. Its matrices are
only 128 wide. Putting several updates into one CUDA graph would save little,
because the GPU is already busy for the whole update.

The KV cache does not make sampling faster at this size. Drawing 500
characters took 0.57–0.59 s with it and 0.57–0.58 s by rerunning the last
64 positions for each character (three alternated rounds, after warm-up). At
2 blocks and 64 positions, either way issues about the same number of small
kernels per character, and the launches set the time.

The sample of `fp32-10k-wsd`, drawn through the KV cache, begins:

```
Made the letters. The holy age have return.

Second Henry tongue mantle Montague,
As I seas mething come ashing assister'd,--as were their queen foul to steel the city?
```

### The CUDA program

The CUDA program computes what the Python program does. Against the float64 model, on the
weights and 8 windows that `compare.py` draws at seed 0, with random offsets and gains,
one forward pass, backward pass and AdamW update gave these relative errors:

| Program | Logits | Loss | Gradients, median | Gradients, worst | Update, median |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 blocks: CUDA, FP32 | 4.5 · 10⁻⁷ | 6.0 · 10⁻⁹ | 1.5 · 10⁻⁶ | 8.2 · 10⁻⁶ | 8.8 · 10⁻⁵ |
| 2 blocks: CUDA, BF16 | 5.5 · 10⁻³ | 2.4 · 10⁻⁴ | 1.5 · 10⁻² | 0.15 | 0.11 |
| 2 blocks: Python, BF16 | 6.3 · 10⁻³ | 1.9 · 10⁻⁴ | 1.8 · 10⁻² | 0.075 | 0.12 |
| 4 blocks, `loops = 2`: CUDA, FP32 | 5.4 · 10⁻⁷ | 6.3 · 10⁻⁸ | 2.0 · 10⁻⁶ | 1.1 · 10⁻⁵ | 8.8 · 10⁻⁵ |
| 4 blocks, `loops = 2`: CUDA, BF16 | 8.5 · 10⁻³ | 3.2 · 10⁻⁴ | 2.8 · 10⁻² | 0.14 | 0.19 |
| 4 blocks, `loops = 2`: Python, BF16 | 9.1 · 10⁻³ | 2.0 · 10⁻⁴ | 3.0 · 10⁻² | 0.11 | 0.20 |

In FP32 the CUDA program agrees with float64 to the rounding of FP32 sums, so the
arithmetic of every kernel, forward and backward, is the model's. In BF16 its errors
are the size of the Python program's, though the two round in different places: the
CUDA program keeps the weight and table gradients FP32, where the Python program's are
BF16. The worst gradient errors fall on the SSMax gains and the LeRoPE
offsets, the smallest gradients of the model. An update's error can reach 1 there, a
flipped sign: AdamW's first step is about −rate · sign(gradient) for every parameter,
so a gradient near zero can come out with either sign. The KV-cache sampler agrees with
the forward pass over the first window to 4.3 · 10⁻⁷ in FP32 and to 4.6 · 10⁻³ in BF16
at 2 blocks, where the sampler keeps P in FP32 and the forward pass rounds it.

It also trains as well. Five seeds of each program, with five more CUDA runs and three
more Python runs that repeat seeds, land in the same range:

| Program | Runs | Validation (median) | Test (median) | s, updates 1,000–10,000 | s in all |
| --- | --- | --- | --- | --- | --- |
| CUDA, BF16 | 10: seeds 0–4, twice | 1.5037–1.5112 (1.506) | 1.6824–1.7189 (1.694) | 11.9–12.1 | 13.4–13.6 |
| Python, BF16 | 8: seeds 0–4, and 1–3 again | 1.5039–1.5133 (1.509) | 1.6677–1.7147 (1.698) | 13.1–13.3 | 17.8–18.1 |

The runs that repeat a seed show how much of this is noise. They draw the same weights
and windows and differ only in the order of the GPU's atomic sums, yet their scores
moved by up to 0.007 on validation and 0.015 on test in the CUDA program, and by up to
0.035 on test in the Python program (seed 3: 1.6797 and 1.7147). A first comparison,
with both programs at seed 0 only, had the CUDA program 0.03 worse on test with equal
validation, which the other seeds do not repeat. For that reason `compare.py --train`
runs round r of both programs at seed r.

The CUDA program is 10% faster per update: 1.33 against 1.47 ms, scores
included. Its first 1,000 updates take 1.5 s, of which 0.2 s is start-up. The Python
program's take 4.7 s, even with every graph in the compile cache.

A profile of 100 BF16 updates at 2 blocks counts 1,331 µs of kernels per update.
cuBLAS takes 782 µs of them. The largest of the written-out kernels are the SiLU
backward (94 µs per update), the SiLU forward (73), the softmax backward (68), AdamW (66),
the causal softmax (50), the residual add with its RMSNorm (47) and the Q/K backward
(44). None of them is tuned, so the elementwise half of the update is where more speed
would come from. A first version wrote attention's products out as kernels too: thread
per row, then tiled in registers. The tiled one took 95 µs forward and 234 µs backward
per visit and was bound by instruction issue (IPC 1.47 in Nsight Compute), so cuBLAS
replaced it.

All four tools of `compute-sanitizer` (memcheck, racecheck, initcheck and synccheck)
report 0 errors and 0 hazards, in BF16 and in FP32, and memcheck's leak check finds no
leak in training:

- on `check` with 4 blocks, `loops = 2` and 4 windows, which steps the KV cache past
  its 64 slots;
- on training shortened to 3 updates, scored at update 3, sampling 70 characters, with
  4 blocks and `loops = 2`. It runs the window draws, the eager first update, the
  capture and a replay of the CUDA graph, the scores and the sampler. memcheck also
  passed on 30 updates with 2 blocks and 500 sampled characters.

On training, racecheck checks only the program's own kernels. With cuBLAS's kernels
included it ran out of memory: on 30 updates it reached 27 GB of host memory before
the kernel's out-of-memory killer stopped it, and on 3 updates it passed a 6 GB cap.
On `check`, with cuBLAS's kernels included, it finished clean.

The leak check found one defect: the program left all its device memory to the
driver at exit. It now frees every buffer, the graph, the cuBLAS handle and the stream.

To repeat the shortened runs, replace `UPDATES = 10000, EVERY = 250` by
`UPDATES = 3, EVERY = 3` and `sample(chars, 500, seed)` by `sample(chars, 70, seed)` in
a copy of the file. Run each tool under a memory cap such as
`systemd-run --user --scope -p MemoryMax=8G`, with one `--kernel-name kns=NAME` per
kernel of the file for racecheck.

### Attention's scores in BF16

Transformer Engine's guide lets softmax take "low precision inputs and outputs".
Flash attention keeps the scores S and the gradient dP of the probabilities in FP32
registers, and the CUDA program first stored them as FP32 tensors. Both programs now
store them in BF16, as Transformer Engine's unfused attention does: the CUDA program
through BF16 outputs of its batched products, the Python program by writing attention
out (`attention`). Each run of the new code followed the run of the same seed of the
old one, so the pairs share their weights and windows:

| Program | S and dP | Validation, 5 seeds (median) | Test (median) | s, updates 1,000–10,000 |
| --- | --- | --- | --- | --- |
| CUDA | FP32 | 1.5037–1.5112 (1.5066) | 1.6832–1.7044 (1.6909) | 11.9–12.1 |
| CUDA | BF16 | 1.5038–1.5126 (1.5108) | 1.6797–1.7068 (1.7033) | 11.7–11.8 |
| Python | FP32, flash kernels | 1.5046–1.5130 (1.5090) | 1.6677–1.7126 (1.6797) | 13.2–13.3 |
| Python | BF16, written out | 1.4989–1.5128 (1.5047) | 1.6801–1.7199 (1.6881) | 12.6–12.7 |

The change made the CUDA program 2% faster and the Python program 4.5% faster. In a
profile of the Python update, one process for each version, the flash kernels took
392 µs per update; the six written-out products take 160 µs, and all kernels of the
update 1,599 against 1,667 µs. The CUDA program stays ahead, 1.31 against 1.41 ms per
update. `compare.py --train 3` on the current code gave medians of 1.5011 validation,
1.6961 test and 11.8 s for the CUDA program in BF16, 1.5086, 1.7014 and 28.9 s in
FP32, and 1.5103, 1.6995 and 12.7 s for the Python program.

Against float64 the errors grew a little. With 2 blocks, the BF16 logits moved from
5.5 · 10⁻³ to 5.9 · 10⁻³ (CUDA) and from 6.3 · 10⁻³ to 6.7 · 10⁻³ (Python), the median
gradient from 1.5 · 10⁻² to 1.7 · 10⁻² and from 1.8 · 10⁻² to 1.8 · 10⁻². With 4 blocks
and `loops = 2`: logits 8.5 → 8.8 · 10⁻³ and 9.1 → 9.6 · 10⁻³, gradients 2.8 → 3.2 · 10⁻²
and 3.0 → 3.3 · 10⁻². The FP32 path is unchanged.

The scores show no effect that the noise does not cover. Validation fell at all five
Python seeds, by 0.0002 to 0.006, and rose at four of five CUDA seeds, by 0.001 to
0.009: opposite directions. Test rose at four of five seeds in each program, by up to
0.020, and fell at the fifth by 0.010 and 0.025. Eight rises in ten pairs would come by
chance with probability 0.11, and two runs of one seed have differed by 0.035 on test,
so a test cost of about 0.01 is neither shown nor excluded.

All four tools of `compute-sanitizer` report 0 errors, 0 hazards and no leak on the new
kernels, in BF16 and in FP32: on training shortened to 3 updates with 4 blocks and
`loops = 2`, where racecheck watches only the program's own kernels, and on `check`,
where it watches cuBLAS's kernels too.

### Any shape

The CUDA program first accepted only heads of 2 to 64 channels, a power of two, and at
most 32 heads. Its Q/K kernels summed a head over exactly dh/2 shuffle lanes, and kept
the offset and gain sums in arrays of 32. Every visit also kept its activations for the
128 windows of a scoring pass, four times the 32 of an update. Now each (row, head) gets
a group of lanes that covers any number of bands. The offsets' and gains' block sums sit
in shared memory of dh/2 + heads floats, and `finish_backward` loops over the bands. The
sampler's attention is two strided-batched cuBLAS products around the training softmax.
Only the training visits keep activations.

`compare.py` takes the same shape options. Against float64, in FP32, with 8 windows:

| Shape | Logits | Gradients, median | Gradients, worst | KV-cache steps |
| --- | ---: | ---: | ---: | ---: |
| width 128, 4 heads, 2 blocks (default) | 4.5 · 10⁻⁷ | 1.5 · 10⁻⁶ | 9.2 · 10⁻⁶ | 3.5 · 10⁻⁷ |
| the same, 4 blocks, `loops = 2` | 5.3 · 10⁻⁷ | 1.9 · 10⁻⁶ | 9.5 · 10⁻⁶ | 4.2 · 10⁻⁷ |
| the same, 1 block | 3.6 · 10⁻⁷ | 8.0 · 10⁻⁷ | 6.0 · 10⁻⁶ | 2.9 · 10⁻⁷ |
| width 96, 2 heads of 48 | 5.2 · 10⁻⁷ | 1.5 · 10⁻⁶ | 1.2 · 10⁻⁵ | 4.8 · 10⁻⁷ |
| width 192, 2 heads of 96 (two bands on some lanes) | 5.0 · 10⁻⁷ | 2.3 · 10⁻⁶ | 9.9 · 10⁻⁶ | 2.8 · 10⁻⁷ |
| width 256, 2 heads of 128 (two bands per lane) | 5.1 · 10⁻⁷ | 2.7 · 10⁻⁶ | 3.3 · 10⁻⁵ | 3.0 · 10⁻⁷ |
| width 80, 40 heads of 2 | 9.3 · 10⁻⁷ | 2.0 · 10⁻⁵ | 1.6 · 10⁻⁴ (offset) | 1.0 · 10⁻⁶ |
| width 72, 3 heads of 24, feed-forward 300, context 100, 3 blocks, `loops = 2` | 7.4 · 10⁻⁷ | 1.7 · 10⁻⁶ | 6.0 · 10⁻⁶ | 5.4 · 10⁻⁷ |

Forty heads of 2 channels are the hard case. Each has a single band, whose offset
gradient sums 512 × 40 terms here. The median gradient error there is 13 times the
default's in FP32, and the Python program's BF16 error grows by as much, so this points
to the shape rather than to the kernels. In BF16 the CUDA program's logits stay below
the Python program's at every shape. So do its median gradients, except at 40 heads,
0.28 against 0.22. `compare.py` cannot check `loops = 0`: the middle
blocks then never run, and the Python program's `MasterAdamW` requires a gradient for
every parameter.

The sampler now rounds its scores and probabilities to BF16 where the forward pass
does, as the Python program's sampler does. At the default shape its BF16 logits moved
from 5.5 · 10⁻³ to 9.4 · 10⁻⁵ of the program's own forward pass, and from 5.4 · 10⁻³ to
5.9 · 10⁻³ of float64. At the other shapes they lie 1.2 · 10⁻⁷ to 6.2 · 10⁻³ from the
forward pass.

Device memory, counted over every allocation of the program:

| Shape | Visits | Before | Now |
| --- | ---: | ---: | ---: |
| default | 2 | 164 MiB | 118 MiB |
| 4 blocks, `loops = 8` | 18 | 816 MiB | 287 MiB |
| 3 blocks, `loops = 100` | 102 | out of memory (4 GiB GPU) | 1,133 MiB |
| width 512, 8 heads, feed-forward 2,048 | 2 | not accepted | 421 MiB |

Generality first cost 4% per update, in two places. One was a first version that
summed the 24 offset and gain gradients in cuBLAS, as products of each row's parts with
a vector of ones. Writing those parts took `qk_bwd` from 44 to 63 µs per update, and
each sum over 2,048 to 8,192 rows into 4 to 16 outputs took 6 to 9 µs. None of the
three forms I timed was fast on both shapes: a gemv, a GEMM with N = 1, and a two-stage
gemv. The sums went back into `qk_bwd`'s shared memory. The other was the lane loops,
whose trip count the compiler cannot see. At locked clocks in Nsight Compute they made
`qk_bwd` 32.4 µs per launch against 25.3 µs before, and `qk_prep` 21.1 against
19.7 µs. A compile-time path for one band per lane brought them to 25.8 and 19.4 µs.

The result trains as before. In five pairs, each new run right after the old program's
run of the same seed, updates 1,000–10,000 took 11.6–11.8 s against 11.6–11.7 s.
Validation was 1.5007–1.5105 (median 1.5080) against 1.5060–1.5087 (1.5078), and test
1.6668–1.7227 (1.7023) against 1.6906–1.7240 (1.6999). Both sit inside the spread of
repeated seeds.

All four tools of `compute-sanitizer` report 0 errors, 0 hazards and no leak on this
code, in BF16 and in FP32: five programs per tool and precision, 40 runs in all. Three
ran `check`, where racecheck watches cuBLAS's kernels too: the default heads with 4
blocks and `loops = 2`; width 192 with 2 heads of 96 (the general lane loops), 3 blocks
and `loops = 2`; and width 80 with 40 heads of 2. Two ran training shortened to 3
updates, with its scoring and a 500-character sample, where racecheck watches only the
program's own kernels: the default shape, and width 192 with 2 heads, 3 blocks and
`loops = 2`.
