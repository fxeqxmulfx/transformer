# Capri

Capri is a real causal decoder with one residual stream and a tied
vocabulary table. The projected feed-forward branch uses mask-92 ReLU
and He initialization from [capri-mini](../rotate90_analytic/README.md#capri-mini).
The inner width and middle-layer pass count are independent hyperparameters.
This experiment trains the decoder on the frozen GPT stress tasks.

## Lean specification

[`Transformer.Capri`](../../src/Transformer/Capri.lean) specifies the decoder
in exact real arithmetic. It includes the shared embedding table, the
initialization law, the positional modes, the restarted middle stack,
masked cross-entropy, the directional gradient and the AdamW WSD trajectory
on a supplied minibatch sequence. The proofs cover prefix causality,
the matching logits and loss of the real and tangent evaluators, and
the initialization marginals. The native engine evaluates in FP32 and
has separate numerical forward and backward tests.

For a rectangular token grid, use
[`Capri.Grid.generate`](../../src/Transformer/Capri/Grid/Inference.lean).
Each image pixel or quantized table value supplies one token. The default
patch is 16 × 16, giving a 64 × 64 grid of vectors for a 1024 × 1024
history. The history and the forecast are tiled separately at their shared
boundary. The supplied padding token fills partial patches and the returned
grid contains the requested forecast rows.

One checkpoint encodes each history patch, plans at the next position in
the upper 2D grid and draws each forecast patch locally. The formal rollout
retains the drawn cells and re-encodes the patch for the next prediction.
Both scales always use full axial YaRN. The upper extent covers the planned
history and forecast patches, while the local extent is the patch size.
[`Capri.Grid.train`](../../src/Transformer/Capri/Grid/Training.lean) uses
teacher forcing, trains all three calls together and scores only real cells.
The coordinate checks and training definitions are part of the Lean model.

The [binary image command experiment](../../src/Transformer/Capri/Image.lean)
uses a 1D planning stream with full YaRN and 2D local calls. Its closed loop
re-encodes each generated tile and the native `recursive-tiles` command
evaluates this variant.

The [axial specification](../../src/Transformer/Capri/AxialND.lean)
also describes video and volumes over time. Raster order increments
the last coordinate first, while each rotary band follows its assigned
axis. It proves prefix causality with full axial YaRN at fixed geometry.
[`ND.generate`](../../src/Transformer/Capri/ND/Inference.lean) applies
the whole split, encode, plan, draw, re-encode and join loop to any
positive number of axes. It extends the first axis and crops partial
edge blocks. Lean proves split/join recovery and counts one upper context
site for every observed or generated block.

### Audio in the ND input

[`Capri.Audio.encode`](../../src/Transformer/Capri/Audio.lean)
maps a signed PCM16 word to two byte tokens, low byte first. The
model geometry is frame × channel × byte. The sample rate stays in
the audio metadata. `Audio.decode` reverses the mapping exactly and
rejects a non-audio token at the affected sample. The codebook occupies
256 consecutive IDs and can move within the shared vocabulary.

[`ND.Input`](../../src/Transformer/Capri/NDInput.lean) is the dense
ND token input. `Audio.segment` encodes blocks of 128 frames by default
with the actual frame count for the last block. The same Capri weights
and full axial YaRN summarize each block locally. A mixed 1D sequence
contains text tokens, modality delimiters and marked media summaries.
For generation, `ND.planMixed` reads a modality query at the end of the
prefix, and `Audio.renderBlock` draws the corresponding bytes with
the local geometry and reassembles the samples.
[`Audio.generate`](../../src/Transformer/Capri/ND/Audio.lean) uses the
same ND rollout to continue across several audio blocks, restricts
predictions to the byte codebook and retains the channel count and rate.

The Rust CLI reads and writes RIFF/WAVE signed PCM16. It preserves
the sample rate, channel count, sample order and sample bits. Writing
uses a canonical WAV header. The token packet stores the extent,
sample rate and byte IDs in raster order. The `check` command runs
one native ND forward pass per audio block on CUDA using a fixed
initialization.

```sh
cargo +stable build --release --locked --offline
target/release/capri audio encode input.wav audio.tokens.json
target/release/capri audio decode audio.tokens.json recovered.wav
target/release/capri audio roundtrip input.wav recovered.wav
target/release/capri audio check input.wav
```

## Block

For a row at position `t` numbered from zero and a head of width `d`,
Q and K get separate per-head RMSNorm with epsilon `2^-23`. Apply LeRoPE
to both using the frequency `10000^(-2j/d) * exp(alpha[j])` for band `j`.
The log-frequency offsets are shared by all heads and layers, start at
zero and receive gradients during training. Values use their projected
coordinates. Over the `N = t + 1` visible keys, SSMax uses the score
`s * log(N) * dot(q, k) / sqrt(d)` from Nakanishi, arXiv:2501.19399,
`eq:ssmax_impl`. Each layer and head learns its own real `s`, initialized
to 1. To reuse the pinned real attention primitive, Capri multiplies
each rotated query by `s * sqrt(d)` before the primitive's `log(N) / d`
gain. The backward pass accumulates the scale gradients and returns the
query adjoint through both the scale and its rotation.

```text
gain = 1 / sqrt(2 * layers)

block(layer, x):
    a = CausalSSMax(LeRoPE(QKNorm(x @ Wq, x @ Wk)), x @ Wv, s) @ Wo
    x = x + gain * a
    n = RMSNorm(x)
    z = ReLU(RMSNorm(n @ Up))
    return n + gain * (z @ Down)

x = run_stack(E[tokens])
logits = RMSNorm(x) @ E.T
```

The mask shares `n` between the FFN input and skip. RMSNorm uses
`sqrt(mean(x²) + 1e-5)` over the row it normalizes. The FFN
normalizes its `H`-wide preactivation and projects the activation back
to the residual width `D`. It stores `Up [D,H]` followed by `Down [H,D]`
for each layer. The independent Gaussian initialization uses variance
`2/D` for the tied table and `Up`, and `2/H` for `Down`.
The attention projections use Gaussian standard deviation 0.02.

## Middle-layer loop

The one- and two-layer models apply each block once. From three stored
layers onward, Capri follows the additive replay topology of
[Inkling 2 Mini](../inkling_stress/README.md#model). The first and last
layers run once. Each middle pass starts again from the first layer's
saved output and shares the same layer weights. The last layer reads
the final pass. A model with `L >= 3` and `P` passes therefore executes
`2 + P*(L-2)` blocks. The residual multiplier uses the number of
stored layers. The default is three passes.

From the second pass onward, every middle layer adds the preceding
pass's RMS-normalized final state at the same token position. The
addition uses the fixed residual multiplier `1/sqrt(2*L)`. The
reverse pass accumulates gradients across all uses of each shared
layer, the saved prelude and the previous pass.

```text
run_stack(x):
    x = block(1, x)
    if layers == 1:
        return x
    if layers == 2:
        return block(2, x)

    prelude = x
    previous = none
    repeat P times:
        x = prelude
        for layer = 2 .. layers-1:
            if previous exists:
                x = x + gain * RMSNorm(previous)
            x = block(layer, x)
        previous = x
    return block(layers, x)
```

## Training and replay

Capri uses Rust, Kernite 0.8.0 and FP32 forward and backward arithmetic.
The decoder keeps one residual output per block application and recomputes the
internal activations of each block during the backward pass. This reuses
the same attention workspace at every layer.
The build reads the [pinned GPT checkout](../phasor_value_transport/README.md#reproducing-the-pair-address-baseline)
for matrix products, ordinary real attention, LeRoPE, stable cross-entropy
and the frozen data and scorer. Run the following from this directory.

```sh
cargo +stable test --release --locked --offline -- --include-ignored --test-threads=1
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/canonical-ssmax.XXXXXXXX)
target/release/capri train suite-boolean-and-shift 0 1000 "$out/seed0"
target/release/capri replay "$out/seed0"
```

`train CASE SEED STEPS NEW_DIR [LAYERS [FFN_WIDTH [MIDDLE_PASSES]]]`
uses the case's residual width, head count and batch size. The suffix
overrides stored depth, sets a positive FFN inner width, and sets the
positive total pass count. The defaults are the case's depth, its
residual width for the FFN inner width, and three passes. The
pinned attention kernels support head widths 16, 32 and 128. At width
16 they process adjacent heads in pairs. The trainer shuffles the
training split each epoch and uses masked cross-entropy. AdamW follows
the capri-mini WSD profile with betas `(0.9, 0.95)`, epsilon `1e-8`
and decay `1e-4`. The peak is Capri's decoder rate of `1e-3`.
For a budget of `T` updates, the warmup lasts `max(1, floor(T/50))`
updates and the rate holds through `T - floor(T/5)`. The final
`floor(T/5)` updates decay to zero on a cosine. The trainer saves
FP32 weights and scores at the requested final update.
`replay` verifies the checkpoint digest, restores the saved FFN width
and pass count, and recomputes the split scores in a separate process.
Replay checkpoints from the single-matrix FFN with build `3b290dddc`.
Use build `1d667c70`
to replay inverse-width checkpoints made before the learned scales.
Use `a81faf46` for checkpoints with three or more layers made before the
middle-layer loop. Use `be286aa2` for the gated middle-loop checkpoints
and `7f938a90` for the earlier expanded FFN with the additive loop or
with one or two layers. NIAH checkpoints with the expanded FFN also
require their original build.

## Capri-Milli ablations

When do Q/K normalization, SSMax, learned rotary bands, full YaRN and
middle-layer replay change the answer? The retrieval and replay prototype
follows [`Transformer.CapriMilli`](../../src/Transformer/CapriMilli.lean).
It uses the normalized tied table, RMSNorm after ReLU and after Down,
and the fan-in initializer for the table and both FFN projections.
Every middle replay adds the previous pass's raw residual at the same
position, scaled by `1 / sqrt(2 * layers)`.

### Attention normalization on division modulo 97

Where does RMSNorm help when a separate attention write is added to the
Capri-Norm FFN? The expanded division grid crosses nine binary switches, three
projected Q/K modes and four score normalization orders.

| Bit | Effect in a division block |
| --- | --- |
| 1 | Default input RMSNorm for all three QKV projections |
| 2 | On the output of the attention projection, before the depth gain |
| 4 | On the sum of the attention write and the skip, before the FFN |
| 8 and 16 | Together enable separate RMSNorm for each projected Q and K head before LeRoPE |
| 32 | On the attention skip before the residual sum |
| 64 | On each projected value head, before attention mixes the values |
| 128 | On the weighted value sum, before the output projection |
| 256 | On the attention write after the depth gain, before the residual sum |
| 512 and 1024 | Together reverse bit 1 for the Q and K projection inputs |
| 2048 | Across visible-key scores, after SSMax scaling and before softmax |
| 4096 | One RMS divisor for the concatenated Q and K projections of each token and head |
| 8192 | Across visible-key scores before the learned SSMax scale and length multiplier |
| 16384 | Set the attention residual write gain to 1 |
| 32768 | Apply score RMSNorm before SSMax and again after SSMax, before softmax |

The grid ties the Q and K input norms and switches V independently. For
this part of the mask, 0 leaves all inputs raw, 1536 normalizes Q and K, 1537
normalizes V, and 1 normalizes all three inputs. The standalone case
command keeps the historical meanings of bits 512 and 1024 individually.
The Q/K choices are neither norm, both with separate divisors (24), and
both with one divisor (4096). The standalone case command still accepts
historical masks with only bit 8 or only bit 16. The projection outputs
use epsilon `2^-23` per head. The other sites use epsilon `1e-5`.
In the before-scaling score mode, RMSNorm reads the dot products divided
by the square root of the head width. SSMax then multiplies the result
by the learned scale and the log of the visible prefix length. In the
after-scaling mode, RMSNorm reads the fully scaled scores.
The grid encodes the score orders as 0, 2048, 8192 and 32768. The last
mode uses epsilon `1e-5` at each normalization. For an individual run,
setting both 2048 and 8192 also enables this order. Each grid layout has
one canonical mask. Bit 16384 changes the usual `1 / sqrt(2 * layers)`
multiplier to 1 for the attention write. The FFN write uses
`1 / sqrt(2 * layers)` in every layout. At depth 128, setting this bit
gives the attention write a gain of 1 and the FFN write a gain of 1/16.

The grid uses one head, width 32, FFN width 32, depths 32, 64 and 128,
and no replay. SSMax and 1D LeRoPE are enabled in all arms.
The FFN is Up, then SiLU, then RMSNorm, then Down. The grids run before
2026-12-05 used ReLU in place of SiLU; `--activation relu` (the run
script's `ACTIVATION=relu`) trains them again, and only such a grid can use
the CPU cores, whose engine has no SiLU. Each summary records its
activation, and `--reuse` takes only cases of the grid's own activation; a
summary without the field is ReLU.
The two-token input is `[a, b]`. Only the final token predicts the quotient.
Each seed (11, 17, 23) shuffles the 9,312 divisions and splits them evenly.
The train split, held-out split, minibatch order and initial weights are
paired across all masks at each depth and seed. The split uses Capri's
native random stream. An epoch consumes nine batches of 512 and one of 48.

The attention extension of [Capri-Initialization](../../src/Transformer/CapriInitialization/Law.lean)
draws every Q, K, V and output-projection weight independently from a
centered Gaussian with variance `1 / width`. The SSMax scales start at
one and the LeRoPE log-frequency offsets at zero. Mask 24 enables the two
projection-output norms for Q and K. It is the control from the original
grid. Mask zero disables every attention RMSNorm in the table.

The FP32 runs use AdamW with betas 0.9 and 0.98, epsilon `1e-8`, weight
decay `1e-4` and ten updates of linear warmup to a constant rate.
LeRoPE offsets are clipped as a group and have zero weight decay.
The default peak rate is 0.01. Score all 4,656 held-out divisions at
initialization, every ten updates, and at the budget if needed. Stop on
100% held-out accuracy or a nonfinite loss or frequency gradient.
The run directory contains the curve and a JSON summary per case, with
the best accuracy, first perfect step and stopping reason.

The original 14-bit sweep had 2,304 masks per depth and seed. The expanded
sweep trains all 6,144 masks for each of the nine depth/seed pairs, for
55,296 runs. To train every case from initialization on one GPU stream,
run this command from the repository root with a fresh output directory.

```bash
CORES=0 bash experiments/capri/run-milli-attention-norms.sh runs/milli-division-part2-fresh 1000 0.01 1
```

For a separate reuse experiment, supply a previous run with the same update budget and learning rate while
it is training or after it finishes. The original 72-case grid always
normalized Q and K, so its masks 0–7 map to 24–31. In the later grids,
every retained mask keeps its number. The reuse mode
takes only the masks shared with the new grid. A five-bit source without
its own reuse manifest must have published its first result before it can
be identified.

```bash
bash experiments/capri/run-milli-attention-norms.sh runs/milli-division-qk-score-modes-10k 10000 0.01 4 --reuse runs/milli-division-norms-10k
```

This reserves the 72 cases from the original grid. It copies completed
legacy cases at the beginning and end, with the new mask and the original
binary checksum in each copied summary. Curves and logs are copied verbatim.
The following command collects newly completed cases during or after training.

```bash
cd experiments/capri
target/release/capri milli-division-collect runs/milli-division-qk-score-modes-10k
```

Before the batches of the next subsection, one process trained a case on
each CUDA stream, four by default, and one on each CPU core, as the
subsection after it describes. An optional fourth argument sets how many
streams. The deepest cases start first.
Each case keeps its own weights, batches and kernels. For the original 72
cases, we verified that the metric columns were bitwise identical at 60
updates with one, two, four and eight workers. The `seconds` column is wall
time while the GPU is shared. Those four runs took 143 s, 88 s, 84 s and
80 s respectively.

A case runs as three captured CUDA graphs: an update of a full batch, an
update of an epoch's last 48 examples, and the held-out score. The host
stages ten updates at a time in page-locked memory: their batches, learning
rates and AdamW corrections. Then it launches them and reads their losses
and frequency-gradient checks once, in update order. A GPU clock selects
each update's slot. The LeRoPE clipping group runs on the GPU as the host
ran it, with an FP64 norm in the same order. So no update waits for the
host. An ignored test compares the replay with the earlier loop of one update
at a time. It checks every loss, score and final weight bit for bit for seven
masks over 25 updates. A second test checks each branch of the clipping
kernel. Over 25 updates of those masks at depth 32, the frequency gradient
norm stayed below 0.11, so the grid itself rarely clips.

The grid is bound by its kernels, not by launches. One depth-128 case
alone keeps the GPU about 85% busy with blocks too few to fill it. With
several streams, each kernel takes about twice as long. We counted
completed updates at depth 128 over 40-second windows with 100-update
cases; the GPU clock was not pinned. The previous loop gave 32.0 updates/s
with four workers. The replay gave 21.2, 37.7, 37.0 and 33.7 updates/s with
one, four, eight and sixteen workers. The default stays at four. Over the
first 45 seconds of an eight-worker grid at 30 updates, all 42 finished
cases matched separate single-case runs of the previous binary. Curves
matched, and summaries matched except for `seconds`. Capturing the graphs
adds about 0.15 s to a depth-32 case and 0.36 s to a depth-128 case.

#### Many cases per launch

Why does a faster GPU not finish the grid sooner? One depth-128 case
gives each kernel too few blocks to fill the RTX 5070 Ti: its weight
gradients run in one to three blocks, and an update is some 9,000 small
kernels. Alone it trains 36 updates a second while the board draws about
65 W of its 300 W limit. More streams helped only about 2.4 times,
because the launches themselves queue up.

So each GPU stream now trains a batch of cases of one depth at once. Each
kernel of the replay is launched once for the whole batch, with one case
per block row `ctaid.y`. Each case has an arena of its own: parameters,
moments, rotary tables, held-out examples and row buffers, 50 MB at depth
128 and 41 MB at depth 32 in the first version. A pointer argument becomes the case's own by
adding the case's index times the arena's size. `build.rs` makes these
batched kernels from the replay's kernel sources by a text transform
(`build_cases.rs`), so each thread does the replay's arithmetic,
instruction for instruction.

The cases of a batch have different masks, so each arena starts with the
case's flags and scalars. A kernel that only some masks need is still
launched for the whole batch, and a block whose case lacks its flag
returns at once. Where the replay picks a buffer by mask, the batched
kernel takes both and picks one per case. The residual gains, the
projected-norm parts and the score order are per-case scalars.

A case enters at the start of a block of ten updates. An epoch is exactly
ten updates, nine of 512 examples and one of 48, so all cases of a launch
have batches of one size, and two update graphs cover every launch. A
case that is done leaves its place at the end of its block, and the next
case of the queue takes the place at the next block. The held-out score
runs all 4,656 examples as one launch of 9,312 rows. A row's loss and
prediction depend only on its own example, so they have the replay's bits,
and the host adds them up in the replay's ten chunks.

Are the bits the replay's? Ignored tests train 16 masks, which between
them reach every site and mode, in one depth-3 batch for 25 updates with
SiLU, and two with ReLU. Another loads cases into a running batch at
blocks 0, 1 and 2. Every loss, score and final weight matches a separate
replay of the same case bit for bit. A third test trains 14 cases of two
depths on a stream of three places. Every log, curve and summary matches
`train` on the replay of each case alone, except `seconds`.

How many places should a stream have? We timed blocks of a score and ten
updates of SiLU cases at depth 128, with masks spread over the grid and the
GPU clock not pinned, and read the board power from `nvidia-smi` every 200 ms.

| Places | Case updates/s | Median power |
| ---: | ---: | ---: |
| 1 | 36 | 65 W |
| 4 | 97 | 74 W |
| 8 | 146 | 152 W |
| 16 | 166 | 190 W |
| 32 | 178 | 207 W |
| 64 | 182 | 224 W |
| 128 | 175 | 232 W |

Depth 32 gives 143 updates/s alone and 710 with 64 places. Depth 64 gives
363 with 64 places. Two streams of 32 places gave 168 updates/s at depth
128, and four of 16 gave 163, so a stream takes 64 places, or fewer if the
batches would not fit in nine tenths of the free memory. That is about
4.8 times the replay's 37.7 updates/s with four streams. In the first
minute of the command below, 64 depth-128 cases reached update 180
together, at 223 W and 3.7 GB of device memory.

Why does the board stay below 300 W? At 64 places a kernel's row planes no
longer fit in the 48 MB L2, so the products and the elementwise kernels
stream from DRAM, whose fills ran at about 830 GB/s in the same profile.
Over three blocks, 22% of the kernel time went to the products, 19% to
reductions whose grids have one to sixteen blocks a case (the frequency,
position and SSMax gradients, the weight gradients and the projected-norm
backward), and 22% to the held-out score. The `seconds` column is wall
time with the batch sharing the GPU.
The table comes from an ignored test, with the power read beside it:

```bash
cd experiments/capri
nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -lms 200 > runs/batch.power &
BENCH_DEPTH=128 BENCH_PLACES=64 BENCH_BLOCKS=10 cargo test --release --locked --offline \
    -- --ignored --nocapture batch::tests::bench
kill %1
```

`BENCH_STREAMS=N` runs N streams of that many places at once.

#### Fused layers

The profile above says where the time went: each of the twenty-odd launches
of a layer streams its row planes through DRAM. But a row of this model is
only 32 floats, so one thread can hold it. `batch/fused.rs` does a layer's
work for a row in one thread, with the layer's weights staged in shared
memory:

- `forward` takes a case's rows through every layer in one launch, a thread
  to a row. An example's two rows are neighbouring lanes, so the second row
  reads the first's key and value by a shuffle.
- The reverse pass takes three launches a layer. `planes` recomputes the
  layer's planes from its input. `reverse` takes each row's gradient from the
  layer's output to its input, and stores the gradients the weight gradients
  read. `reduce` adds the rows up.

Why are the bits still the replay's? Each value takes the replay's operations
in the replay's order:
- A product of `sgemm` is a chain of fused multiply-adds over the inner index
  from +0, so one thread can compute it alone.
- A warp sum is a butterfly over lanes 1, 2, 4 and so on to 16, which leaves
  in every lane the pairwise tree of the 32 terms. A thread adds the same tree
  in the order its terms arrive, so few of them are live at once.
- Each sum over an update's rows is a chain in row order in the replay's
  kernels (`sgemm_tn`, `ssmax::backward`, `position_backward` and
  `frequency_backward`), so `reduce` gives each chain to one thread.

The tests above pass unchanged, and so do the 161 runs of
`sanitize-milli-division.sh`. Measured as above, at depth 128 with 64 places:

| Engine | Case updates/s | Median power |
| --- | ---: | ---: |
| Replay's kernels, batched | 182 | 224 W |
| Fused forward | 303 | 195 W |
| With its weights in shared memory | 326 | 202 W |
| With the fused reverse pass | 585 | 213 W |
| With tiled planes and four `reverse` blocks an SM | 647 | 219 W |
| Storing and reading only the planes a case uses | 700 | 215 W |
| One pass for a split QKV matrix in `reduce` | 717 | 225 W |
| Three forward blocks an SM | 732 | 232 W |

The batch's arena is now 43 MB at depth 128. It keeps two planes of layer
gradients in turn, not one a layer. With 64 places, depth 64 now gives 1,391
case updates/s and depth 32 gives 2,716, against 363 and 710 before. With the
fused reverse pass alone, 32 places at depth 128 gave 535 and 128 places 611,
so a stream still takes 64 places.

So why is the board still near 215 W? In an nsys profile of a block at depth
128, one layer of the reverse pass takes 249 µs in `reverse`, 144 µs in
`planes` and 159 µs in `reduce`, while the forward pass of an update takes
9 ms. Under Nsight Compute the three launches of a layer move 162, 96 and
112 MB through DRAM, at 62 to 70% of its peak throughput. At the board's
896 GB/s those 370 MB alone take 413 µs, against the 552 µs measured. So the
reverse pass is now mostly bound by DRAM, and the next gains are in bytes
moved. Three changes brought it there:
- **Tiled planes.** In the planes that only the fused kernels read, each tile
  of 32 rows keeps each four columns of its rows together. A warp's 16-byte
  loads then read 512 bytes in a run where they had touched 32 lines. Only
  `hidden` and the two gradients the replay's kernels share stay row by row.
- **Four `reverse` blocks an SM.** `reverse` had waited on memory with three
  blocks an SM: a warp issued once every 16 cycles, and its arithmetic used a
  sixth of the SMs. Four blocks are as many as its weights in shared memory
  allow. Capping it at 128 registers spills a few bytes, but the fourth
  block's warps hide more of the wait. That took `reverse` from 327 to 284 µs.
- **Only the planes a case uses.** `planes` had stored the attention's input
  beside the rotated Q, K and V, though K and V are the same and Q differs
  only by the SSMax scale, which `reverse` can apply again. It also stored
  every projection, where only those that a norm takes back are needed.
  `reverse` read the plane of each norm even when the case has no such norm,
  and `selp` then threw the value away. A warp's rows are all one case's, so
  a branch on the case's flags costs nothing. That took `planes` from 168 to
  144 µs and `reverse` from 284 to 249 µs.

`reduce` then got one more change. When a case's Q, K and V read different
inputs, the replay takes each input's weight gradient over all three parts,
with the gradient of the parts that read the other input set to zero, and
adds the two. `reduce` had chained both, so those tiles took twice the rows
of the others and set the kernel's length. The chain against zeros is +0 as
long as its input column is finite, for +0 plus either zero is +0, and NaN
once the column holds an infinity or a NaN. So one pass now chains the input
a part reads and only scans the other for values that are not finite, which
keeps every bit even for a case that diverges. That took `reduce` from 159 to
147 µs.

The forward pass last. It had double-buffered each layer's weights, 48 KB a
block, and with 220 registers two blocks fit an SM, whose schedulers then
issued on under half their cycles. One buffer and a cap of 168 registers fit
three, at the cost of a second barrier a layer and about 100 bytes of spill.
That took the forward pass of an update from 8.5 to 7.4 ms and a score from
73 to 62 ms. Four blocks an SM spill 700 bytes and are slower.

Two other attempts did not pay. Fusing `planes` into `reverse`, so that the
planes come back from cache, cost 254 registers or spills at 168, and saved
2%. Capping `planes` at 168 or 128 registers made it slower.

The grid's command:

```bash
CORES=0 bash experiments/capri/run-milli-attention-norms.sh runs/milli-division-part2-fresh 10000 0.01 1
```

#### The CPU beside the GPU

Can the machine's 28 CPU cores carry cases of the grid while the GPU
carries its own? Each core trains one case at a time on a CPU engine of
the same model (`src/engine/milli_division/cpu.rs`), and the GPU keeps its
streams. All of them take the next case from one queue, deepest first. The
cores are the places of a kernite graph engine on both NUMA nodes, so a
case's memory stays on its core's node. Each stream's host thread sits on
the second hyperthread of a core. It waits for its stream by polling an
event and sleeping, where `Stream::sync` would spin on that core. The
`device` field of each `result.json` says which trained the case. The `gpu`
field is null for a CPU case. Which device takes a case depends on timing,
and the device changes the case's bits, as below. `CORES=0` keeps the
GPU-only grid, whose metrics do not depend on the number of streams.

| Device | Arithmetic | Where a case's batch lives |
| --- | --- | --- |
| GPU stream | The replay above: FP32, `rsqrt.approx` and `ex2.approx` | Device memory, three CUDA graphs |
| CPU core | FP32 with exact roots, a degree-7 exponential and the rotation in FP64 | Sub-tiles of 16 examples, a feature per row of 32 lanes for both tokens |

The CPU engine runs the stack layer by layer over 32 sub-tiles, so a
layer's 24 KB of weights stay in L1 while the batch passes. It keeps only
each layer's input and computes the layer again in the reverse pass. The
products are a kernite x86 kernel that holds twelve FMA sums in registers
for six outputs of 16 lanes. A second kernel transposes a plane for the
weight gradients. The elementwise work is Rust that the compiler
vectorizes. The weights are the GPU's initial weights, transposed.

A CPU case is not the bits of the same case on the GPU. Its sums run in
another order, and its norms and exponentials are rounded differently.
Ignored tests train five masks for 20 updates on both devices from the
same weights. The first update's loss agrees to about `1e-8` relative, and
every loss of the first ten updates to `1e-4`. Mask 6145 starts at a loss
of 30. There the difference grows about threefold an update and reaches
`1.4e-3` at update 15. Unit tests check the CPU engine's gradient for 22
masks that cover every site and mode. They compare it at a depth-2 model
with the central differences of a plain FP64 model of the same network.
Planting a sign error in the frequency gradient or dropping a value-path
term fails every mask.

How fast is a core? We timed mask 14311 from the original grid at depth 128. On one core, an update of 512 examples takes
0.156 s and a held-out score 0.33 s, or 1.9 s per ten updates and their
score. The update's products come to 6.4 GFLOP, so the update runs at
about 41 GFLOP/s. The product kernel alone reaches 76 GFLOP/s. That is
the peak of two 8-wide FMAs a cycle at the nominal 2.4 GHz. Read by the
cycle counter, the products take about 70% of an update, so inside the
layer they reach some 59 GFLOP/s. The other 30% is elementwise work on
planes that come from L2, since a sub-tile's scratch holds 130 KB.

With 28 copies of that timing at once, one pinned to each core, an
update takes 0.184 s and a score 0.38 s, 18% slower. The cores then share
L3 and run AVX at a lower clock. That is about 126 depth-128 updates a
second with their scores. The GPU replay above gave 37.7 with four
streams, counted over 40-second windows of 100-update cases, so the two
figures are not measured alike. We have not timed the cores and the GPU
together, or the whole grid.

The run script's fourth argument still sets the GPU streams, and in a
ReLU grid `CORES=N` limits the cores (0, or at least 2). One case runs on the CPU
with `capri milli-division-norms MASK DEPTH SEED UPDATES PEAK_RATE
NEW_DIR --cpu`.

`sanitize-milli-division.sh [JOBS]` runs the tests under sanitizers, a test
to a process. valgrind's memcheck runs the CPU engine's tests; its kernels
are assembly that no compiler instruments. compute-sanitizer's memcheck
runs every GPU test of the grid. Racecheck takes 14 minutes for one of the
25-update replay tests. So racecheck, initcheck and synccheck run nine
small cases instead: a score and an update by each graph of a depth-1 case
per mask, about 12 s each, the same for a batch of two depth-1 cases, and
the clipping kernel's test.
AddressSanitizer and ThreadSanitizer run the grid's Rust tests with an
instrumented standard library, including a test of the queue on graph-engine
cores and GPU threads together. On the code this section describes, all
161 runs are clean, and the script takes about seven minutes with 28 jobs.

#### Original 14-bit results at 1,000 updates

**TL;DR** — All 196 perfect runs left the attention skip, residual sum,
and output after depth gain unnormalized. Among the layouts left, output
RMSNorm before depth gain and score RMSNorm before SSMax improved the
number of perfect runs. The best individual layout solved four of its
nine runs.

What changes if RMSNorm moves across the depth multiplier? At depth 64,
with seed 23, mask 7744 answers at most 846 of 4,656 held-out divisions.
Add RMSNorm before the multiplier (7746) and the same run gets all 4,656
by update 700. Move that norm after the multiplier (8000) and the best
score is 108. All three runs trained on CPU from the same initial
weights and minibatches.

The grid completed all 20,736 cases at peak rate 0.01. Each depth had
6,912 cases. We count a run as perfect if an evaluation reaches 4,656
correct within 1,000 updates. Peak accuracy is the highest of its
recorded evaluations, including step zero. Of the 196 perfect runs, 103
finished by update 800 and 54 first reached 100% after update 900.
Another 158 runs reached at least 99%.

| Depth | Perfect runs | Runs with peak accuracy ≥99% |
| --- | ---: | ---: |
| 32 | 125 | 234 |
| 64 | 66 | 104 |
| 128 | 5 | 16 |

At depth 128 the depth gain is 1/16. A write with RMS 2 comes out of
RMSNorm with RMS near 1. Multiply that by 1/16 and the residual receives
an update with RMS near 1/16. Reverse the operations and RMSNorm brings
the write back to RMS near 1, for a write large enough that epsilon has
little effect. The order thus changes how large each write is relative
to the skip. Normalizing the skip or the residual sum also rescales the
state carried between writes.

We paired cases by depth, seed and all other settings. Flipping any
of bits 4, 32 or 256 reduced the number of perfect runs from 196 to
zero in its 10,368 pairs. With those bits off, 196 of 2,592 runs were
perfect. Adding output RMSNorm before depth gain within those layouts
(bit 2) raised the count from 64 to 132 in 1,296 pairs and raised mean
peak accuracy by 8.27 percentage points. In the 1,110 CPU/CPU pairs the
counts were 55 and 114.

What happens if we normalize two attention scores after giving them a
learned scale? The two normalized scores have mean square at most 1,
so their gap can be at most 2. The stronger key then gets at most
`1 / (1 + exp(-2))`, about 88.1% of the attention weight. With
RMSNorm first, SSMax still multiplies the normalized gap by the learned
scale times `ln(2)`. The learned scale can change the softmax
temperature after normalization.

Fix bit 2 on and bits 4, 32 and 256 off. Each score mode now has 144
runs per depth, matched across modes. Before-SSMax RMSNorm (8192) yields
63 perfect runs versus 42 with after-SSMax RMSNorm (2048) and 27 with
no score norm. Depth 64 favors the after-SSMax mode on this metric.

| Depth | No score norm | After SSMax | Before SSMax |
| --- | ---: | ---: | ---: |
| 32 | 19 | 19 | 43 |
| 64 | 8 | 23 | 15 |
| 128 | 0 | 0 | 5 |

With the same bits fixed, using one divisor for projected Q and K
yielded 50 perfect runs, versus 43 with separate divisors and 39 with
raw projections, out of 432 per mode. The individual value-path norms
changed the counts by just two in either direction across 648 matched
pairs each. Across the entire grid, 18,911 runs used CPU and 1,825 used
GPU. CPU/CPU pairs also favor score RMSNorm before SSMax over none
(23 versus 43 perfect runs in 342 pairs under the same fixed bits).
Device assignment came from the work queue. GPU/GPU comparisons were
sparse within these layouts.

| Mask | Perfect at depth 32 / 64 / 128 | Mean peak accuracy |
| --- | --- | ---: |
| 7746 | 1 / 3 / 0 | 60.85% |
| 13827 | 1 / 1 / 1 | 64.93% |
| 8386 | 2 / 1 / 0 | 62.47% |
| 8347 | 3 / 0 / 0 | 57.20% |
| 13889 | 2 / 1 / 0 | 56.56% |
| 24, projected Q/K control | 0 / 0 / 0 | 16.00% |
| 0, no attention RMSNorm | 0 / 0 / 0 | 25.51% |

These are the five leading masks ranked by perfect runs and then mean
peak accuracy, plus the two attention controls. Mask 7746 has RMSNorm
on the Q/K inputs, projected V, projected Q/K with a shared divisor,
scores after SSMax, and attention output before depth gain. Mask 13827
reached 4,655 of 4,656 at depth 32 on seed 11 and was the only one of
the five with a perfect run at every depth. The nine runs per layout
use the same three seeds throughout the sweep. The ranking is an
in-sample comparison of layouts at this budget and learning rate.

Recompute the summary from the saved result files.

```bash
cd experiments/capri
cargo run --release --locked --offline --example milli_division_summary -- runs/milli-division-1k
```

#### Does input RMSNorm on V help through 10,000 updates?

We reran masks 12290 and 13827 from their initial weights with the same
seeds (11, 17 and 23), depths (32, 64 and 128), minibatch order and peak
rate 0.01 as the division grid. The update cap was 10,000, with
evaluation every ten updates and the same early stop at 100% on the
4,656 held-out divisions.

| Mask | Q/K projection inputs | V projection input |
| --- | --- | --- |
| 12290 | Raw | Raw |
| 13827 | Raw | RMSNorm |

Both masks share the rest of their attention configuration. Bit 1
selects RMSNorm on the V input in 13827. Its bits 512 and 1024 keep the
Q/K inputs raw. Both members of each pair at depths 32 and 64 train on
the CPU. Both members at depth 128 train on the GeForce RTX 5070 Ti.

The first 1,000 updates of this rerun give 3 of 9 perfect runs for mask
12290 and 2 of 9 for 13827. The original grid gave 2 of 9 and 3 of 9,
respectively. All ten runs with the same CPU assignment in both series
reproduced their peak and first perfect step through update 1,000. The
eight other runs changed devices. To measure what the longer budget
adds, we use the first 1,000 updates of this rerun as the reference.

The GPU run for 13827 at depth 128 and seed 23 was interrupted at
update 3,380 and restarted from its initial weights. Its 339 overlapping
evaluations reproduced the correct counts and both losses exactly.

| Mask | Perfect by 1,000 | Perfect by 10,000 | Mean peak by 1,000 | Mean peak by 10,000 |
| --- | ---: | ---: | ---: | ---: |
| 12290 | 3/9 | 6/9 | 63.82% | 86.80% |
| 13827 | 2/9 | 5/9 | 52.53% | 75.25% |

Each cell below gives the first update at 100% or the peak accuracy
for a run that used all 10,000 updates.

| Depth | Seed | 12290, raw V input | 13827, V input RMSNorm |
| ---: | ---: | ---: | ---: |
| 32 | 11 | 100% at 780 | 100% at 1,970 |
| 32 | 17 | 100% at 700 | 100% at 4,300 |
| 32 | 23 | 100% at 1,170 | 100% at 850 |
| 64 | 11 | 100% at 3,210 | 98.97% |
| 64 | 17 | 100% at 790 | 32.90% |
| 64 | 23 | 16.73% | 100% at 790 |
| 128 | 11 | 64.52% | 100% at 1,750 |
| 128 | 17 | 100% at 1,010 | 20.66% |
| 128 | 23 | 99.98% | 24.72% |

Extending the budget adds three perfect runs to each mask. At depth 64,
12290 leads on perfect runs (2/3 vs 1/3) and 13827 leads on mean peak
accuracy (77.29% vs 72.24%). The pooled mean peak advantage for 12290
comes from depth 128 (88.17% vs 48.46%), where each mask reaches
100% on a different seed and 12290 finishes one answer short on seed 23.
For these nine pairs, the pooled comparison favors raw V inputs. The
direction changes across individual seeds.

From `experiments/capri`, recreate the case list and train the paired
runs with the same device assignments.

```bash
set -euo pipefail
cargo build --release --locked --offline
out=runs/milli-division-v-input-10k
mkdir -p runs
mkdir -- "$out"
sha256sum target/release/capri > "$out/binary.sha256"
printf '14\n' > "$out/mask-bits"
printf 'device\tdepth\tseed\tmask\n' > "$out/cases.tsv"
for depth in 128 64 32; do
    if [[ $depth == 128 ]]; then device=gpu; else device=cpu; fi
    for seed in 11 17 23; do
        for mask in 12290 13827; do
            printf '%s\t%s\t%s\t%s\n' "$device" "$depth" "$seed" "$mask"
        done
    done
done >> "$out/cases.tsv"
export out
run_pair_case() {
    local device=$1 depth=$2 seed=$3 mask=$4 label="d$2-s$3-m$4"
    local -a flags=()
    if [[ $device == cpu ]]; then flags=(--cpu); fi
    target/release/capri milli-division-norms "$mask" "$depth" "$seed" 10000 0.01 "$out/$label" "${flags[@]}" > "$out/$label.log" 2>&1
}
export -f run_pair_case
awk '$1 == "gpu"' "$out/cases.tsv" | xargs -r -n4 -P20 bash -c 'run_pair_case "$@"' case &
gpu_pid=$!
awk '$1 == "cpu"' "$out/cases.tsv" | xargs -r -n4 -P12 bash -c 'run_pair_case "$@"' case &
cpu_pid=$!
status=0
wait "$gpu_pid" || status=1
wait "$cpu_pid" || status=1
(( status == 0 )) || exit "$status"
```

Render the learning curves from the saved runs.

```bash
gnuplot -c plot_milli_division_v_input.gp runs/milli-division-v-input-10k
```

#### Shared or separate RMS for projected Q and K?

We compared 12290 with 8218 by replacing the shared denominator
(4096) with a separate RMS for each projection (8 + 16). Both masks
use raw inputs to Q, K and V, score RMSNorm before SSMax (8192), and
attention output RMSNorm after the output projection and before depth
gain (2).

We reused the nine 12290 runs above and trained 8218 from initialization
for the same depth and seed pairs, with the same executable, update cap,
peak rate and device assignments. Each pair at depths 32 and 64 ran on
CPU, and each pair at depth 128 ran on the RTX 5070 Ti.

| Mask | Perfect by 1,000 | Perfect by 10,000 | Mean peak by 1,000 | Mean peak by 10,000 |
| --- | ---: | ---: | ---: | ---: |
| 12290, shared | 3/9 | 6/9 | 63.82% | 86.80% |
| 8218, separate | 0/9 | 3/9 | 25.84% | 52.32% |

| Depth | Perfect, shared | Perfect, separate | Mean peak, shared | Mean peak, separate |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 3/3 | 2/3 | 100.00% | 69.94% |
| 64 | 2/3 | 0/3 | 72.24% | 34.32% |
| 128 | 1/3 | 1/3 | 88.17% | 52.71% |

Shared Q/K RMS gave a higher peak in six pairs. In the other three,
both reached 100% and the shared variant reached it earlier. At depth
32 those first perfect updates were 780 vs 3,220 on seed 11 and 700 vs
1,600 on seed 17. At depth 128 on seed 17 they were 1,010 vs 3,290.
The clearest separation at depth 32 was seed 23, where 12290 reached
100% at update 1,170 and the peak for 8218 was 457 of 4,656 (9.82%).

These 1,000-update figures come from the same 10,000-update series.
Five 8218 runs used CPU in both this series and the original grid and
reproduced their earlier peaks through update 1,000. Four switched
devices, including the original 8218 run that reached 100% on GPU at
depth 64 and seed 17.

To recreate the 8218 runs, use the training recipe above with
`out=runs/milli-division-split-qk-10k`, `for mask in 8218; do` and
`-P6` for the CPU queue. The GPU queue limit is 20.

### ReLU versus SiLU with mask 12290

The activation changes between Up and its following RMSNorm. The output
normalization after Down uses the same RMSNorm in both arms. At a preactivation
of −1, SiLU has a slope of about 0.072, while ReLU has slope zero. In the
two-channel example `(-1, 1)`, the slope of the first normalized output
with respect to the first input is approximately 0.116 for SiLU and zero
for ReLU with epsilon 10⁻⁵.

Both arms used the same initialization per seed, residual and FFN widths
of 32, 32 blocks, one head, one middle pass, attention mask 12290, data
split and batches. The CUDA runs used the RTX 5070 Ti and the division
grid's ten-update warmup to a rate of 0.01.
Held-out scoring ran every ten updates and stopped at a perfect score
or at 1,000 updates.

| Seed | ReLU peak / 4,656 | SiLU peak / 4,656 | First perfect update |
| ---: | ---: | ---: | --- |
| 11 | 4,656 | 213 | ReLU at 730 |
| 17 | 2,727 | 979 | — |
| 23 | 3,891 | 281 | — |

The mean peak accuracy was 80.71% for ReLU and 10.55% for SiLU.
This comparison uses the same optimizer schedule for both activations.

Run from this directory. The final argument selects SiLU on CUDA.

```sh
cargo +stable build --release --locked --offline
out=runs/milli-activation-12290-d32-1k
mkdir -p runs
mkdir "$out"
for seed in 11 17 23; do
    target/release/capri milli-division-norms 12290 32 "$seed" 1000 0.01 "$out/relu-s$seed"
    target/release/capri milli-division-norms 12290 32 "$seed" 1000 0.01 "$out/silu-s$seed" --silu
done
```

Three additional matched comparisons change only the peak learning rate.
The counts for each activation are ordered by seeds 11, 17 and 23.

| Rate | ReLU peak / 4,656 | SiLU peak / 4,656 | ReLU mean peak | SiLU mean peak |
| ---: | --- | --- | ---: | ---: |
| 0.003 | 109, 108, 106 | 101, 116, 94 | 2.31% | 2.23% |
| 0.005 | 126, 792, 109 | 96, 560, 96 | 7.35% | 5.38% |
| 0.01 | 4,656, 2,727, 3,891 | 213, 979, 281 | 80.71% | 10.55% |
| 0.02 | 886, 1,011, 920 | 4,656, 1,788, 870 | 20.17% | 52.36% |

On seed 11, SiLU at 0.02 reached 90% at update 580 and 100% at 640.
ReLU at 0.01 reached those thresholds at 530 and 730. On seed 17 at
0.01, the first scored checkpoint at or above 10% was update 320
with SiLU and 370 with ReLU. SiLU peaked at 979/4,656 on that run
and ReLU passed 50% at update 890.

```sh
out=runs/milli-activation-lr-12290-d32-1k
mkdir "$out"
for rate in 0.003 0.005 0.02; do
    for seed in 11 17 23; do
        target/release/capri milli-division-norms 12290 32 "$seed" 1000 "$rate" "$out/r$rate-relu-s$seed"
        target/release/capri milli-division-norms 12290 32 "$seed" 1000 "$rate" "$out/r$rate-silu-s$seed" --silu
    done
done
```

### Retrieval and replay ablations

The trained arms use FP32 on the RTX 3050 Laptop GPU, width and FFN
width 32, one head, three stored layers and three middle passes.
Every comparison uses seeds 11, 17 and 23, with identical shared
initial draws and minibatch order within each seed and task. The
optimizer is the AdamW WSD profile above. A pair counts only when
both orders of its candidate symbols receive the correct answer.

| Test | Comparison | Training and held-out evaluation |
| --- | --- | --- |
| Proportional position | Q/K RMSNorm versus raw Q/K, SSMax versus constant-gain softmax, and LeRoPE versus fixed RoPE | Train 4,000 updates at length 8. Compare the same 120 held-out pairs per seed at lengths 8, 16, 32, 64 and 128. Every checkpoint is scored without adaptation, with NTK-by-parts, and with full YaRN. |
| Fixed relative lag | LeRoPE, fixed RoPE, learned absolute position rows, raw Q/K and constant-gain softmax | For each target lag (1 or 6), train 3,000 updates at length 16 with each other lag 1–15 eligible for the distractor. Test the same 420 near-distractor pairs at lengths 16 and 64, and 240 farther-distractor pairs at length 64. All arms use their base position scheme. |
| Replay | Three middle passes versus one on the same checkpoint | Train 2,000 updates on the masked binary relay. Test 16 held-out symbol pairs, then shorten the execution schedule. |
| Large key | Q/K RMSNorm versus raw Q/K with fixed weights | In a one-layer model, choose between a direction-aligned target and a longer, tilted distractor that carries the opposite answer. Randomize placements over 64 pairs at length 8 per seed. |
| Repeated keys | SSMax versus constant gain matched at length 8 with fixed weights | In a one-layer model, put one correct key among repeated lower-score keys carrying the opposite answer. Test 64 pairs per seed at lengths 8 and 128, applying full YaRN to both arms. |

The two trained retrieval tasks split unordered symbol pairs by
`(a + b) mod 8`, with residues 0–4 for training, 5 for validation and
6–7 for test. The absolute-position control adds a learned 32-coordinate
row to each input token and uses identity rotation. Its position rows
start independently at standard deviation 0.02. Rows 16–63 receive
no training gradient. The constant-gain softmax control retains Capri's
learned per-head scale and replaces `log(visible_keys)` by 1. In the
fixed-weight probe the control starts at scale `log(8)` to match the
SSMax logit gap at length 8. There is no optimizer in the two probes.

### Results

Across all seeds the proportional-position task gave 120/120 with
full YaRN at every length in all four arms. At length 128, full
Capri-Milli's unadapted scores were 0, 1 and 104 out of 120, and
NTK-by-parts alone already reached 120 for all three. With temperature
held off in both arms and the same NTK-by-parts recipe, the constant-gain
control got 85, 92 and 100 at length 128. With temperature enabled, both
attention rules got 120. The raw-Q/K arm also matched the full arm
when both used full YaRN.

The lag-one results below are ordered by seeds 11, 17, 23. A far
distractor is at one of lags 21, 27, 33, 39, 45, 51, 57, 63.

| Lag-one arm | Length 16, near / 420 | Length 64, near / 420 | Length 64, far / 240 |
| --- | --- | --- | --- |
| LeRoPE | 419, 420, 417 | 420, 420, 417 | 218, 240, 239 |
| Fixed RoPE | 417, 420, 420 | 377, 420, 420 | 209, 228, 213 |
| Learned absolute positions | 402, 406, 420 | 0, 0, 19 | 5, 3, 13 |
| Raw Q/K | 419, 420, 420 | 418, 420, 420 | 240, 240, 217 |
| Constant-gain softmax | 411, 420, 420 | 24, 320, 26 | 12, 181, 16 |

| Lag-six arm | Length 16, near / 420 | Length 64, near / 420 | Length 64, far / 240 |
| --- | --- | --- | --- |
| LeRoPE | 420, 420, 416 | 420, 420, 416 | 229, 235, 239 |
| Fixed RoPE | 420, 420, 420 | 420, 330, 277 | 229, 193, 162 |
| Learned absolute positions | 420, 420, 406 | 0, 0, 0 | 3, 9, 6 |
| Raw Q/K | 420, 420, 420 | 295, 420, 420 | 192, 240, 240 |
| Constant-gain softmax | 420, 420, 420 | 362, 238, 366 | 208, 136, 222 |

LeRoPE won all three lag-one far-distractor comparisons against fixed
RoPE and won two and tied one at lag six. Validation convergence moved
in both directions. For example, in the lag-six test at seed 11 the
perfect validation suffix starts at step 400 for LeRoPE and 1,400 for
RoPE. At seed 17 the corresponding steps are 2,000 and 1,500.
The raw-Q/K arm beat the normalized arm at several endpoints and lost
at others. One large trained gap is lag six with familiar distractors
at length 64 for seed 11 (420 against 295).

The relay achieved 16/16 with three passes and 0/16 with one in every
seed. The graph needs four attention edges to move a symbol to the
query. The schedules execute five and three blocks respectively.
This compares recurrence with a shorter forward pass through the same
weights. A distinct five-layer stack could also span those four edges.

In the fixed-weight probes, Q/K normalization gave 64/64 versus 0/64
for raw dot scores at length 8 in every seed. Both length gains gave
64/64 at length 8. At length 128, SSMax gave 64/64 and the matched
constant gain gave 0/64 in every seed, with full YaRN on both arms.
These probes explain mechanisms under prescribed scores. They establish
specific failure cases alongside the ties and reversals of the trained arms.

Run the full suite from this directory after preparing the pinned GPT
checkout. The output directory is new and all JSON and logs stay local.
The CUDA regression suite also checks the FP32 logits and directional
gradients against the scalar FP64 implementation, including the absolute
position parameters.

```sh
cargo +stable test --release --locked --offline -- --include-ignored --test-threads=1
bash run-milli-ablation.sh runs/milli-reproduction
```

## Recursive binary image tiles

The input is a binary `2 × 2` tile and a sequence of three commands.
`COPY`, `ROTATE` and `INVERT` respectively copy the previous tile,
rotate it clockwise by 90 degrees or invert its pixels. Together the
input tile and three outputs make a `4 × 4` image. The 16 input
bitmaps and 27 command sequences form 432 examples. The residue of
`(bitmap + 2 * program) % 5` puts 260 cases into training, 86 into
validation and 86 into test. The split holds out input/program
combinations.

Three calls use a single Capri and one set of optimizer moments.
The encoder applies axial 2D LeRoPE to the four pixel tokens and
takes one summary state at the end. The 1D stream takes one summary
vector per previous tile, the command tokens, and a query. The state
at the query conditions the local drawing call. This call uses 2D
LeRoPE to predict the four binary pixels in row-major order.
The stream contains three image vectors before the last tile plus
three command tokens and one query, for seven positions total.

Each update supervises the four pixels of one output tile, cycling
through the three tiles. Training uses true past tiles and shifted
true pixels in the drawing call. Pixel cross-entropy supplies the
adjoint for the drawing, stream and encoding calls. The reverse pass
recomputes each call, gathers the vector cotangents and sums the
shared parameter gradients before AdamW. A CUDA test checks the
complete weight gradient against finite differences.

Validation generates all three tiles greedily and re-encodes the
generated pixels for the next stream call. A complete image requires
all 12 generated pixels to match. Evaluation also scores gold past
tiles and a rollout with the drawing vector set to zero.

For seed 11 and width 64, one, two and three layers each generate
all 86 held-out images exactly after 12,000 updates. On validation,
the first checkpoint followed only by perfect scores occurs at
11,500, 2,000 and 5,000 updates respectively. The three-layer run
uses one middle pass and briefly drops below perfect after reaching
it. The two-layer model also reaches 86/86 on seeds 17 and 23 after
24,000 and 12,000 updates. Their sustained perfect validation
checkpoints start at 6,000 and 9,500. Zeroing the drawing vector on
the seed 11 two-layer checkpoint reduces the test score to 1/86
images and 522/1,032 pixels.

The narrower one-layer model continues to improve with a longer
budget. The 24,000-update run rises from 5/86 exact validation
images at update 6,000 to 37/86 at its end. The 48,000-update run
first reaches 86/86 on validation at 23,500 and stays there starting
at 34,500. Its final closed-loop test scores are below.

| Updates | Exact test images | Correct test pixels |
| ---: | ---: | ---: |
| 6,000 | 6/86 | 571/1,032 |
| 24,000 | 37/86 | 828/1,032 |
| 48,000 | 86/86 | 1,032/1,032 |

Each budget is a fresh run with the initialization fixed by the
shape and seed. The AdamW WSD warmup and decay depend on the budget.
Accuracy curves use the independent validation split every 500
updates.
Each completed run saves little-endian FP32 weights alongside
`result.json`.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/recursive-tiles.XXXXXXXX)
for spec in 'w32-short 11 6000 1 32' 'w32-medium 11 24000 1 32' \
    'w32-long 11 48000 1 32' 'w64-l1 11 12000 1 64' \
    'w64-l2 11 12000 2 64' 'w64-l3 11 12000 3 64' \
    'w64-l2-seed17 17 24000 2 64' 'w64-l2-seed23 23 12000 2 64'; do
    read -r name seed steps layers width <<< "$spec"
    target/release/capri recursive-tiles "$seed" "$steps" "$out/$name" "$layers" "$width" \
        2>"$out/$name.log"
done

curve() {
    jq -rs --arg label "$1" '
        (["update", $label, "pixels"] | @csv),
        (.[] | select(.step) |
          [.step, (100 * .rollout.images_correct / .rollout.images),
           (100 * .rollout.pixels_correct / .rollout.pixels)] | @csv)
    ' "$out/$2.log" > "$out/$2.csv"
}
curve "1 layer" w64-l1
curve "2 layers" w64-l2
curve "3 layers" w64-l3
gnuplot -c plot_recursive_tiles.gp "$out/validation-depth.png" 12000 \
    "$out/w64-l1.csv" "$out/w64-l2.csv" "$out/w64-l3.csv"
curve "6000-update budget" w32-short
curve "24000-update budget" w32-medium
curve "48000-update budget" w32-long
gnuplot -c plot_recursive_tiles.gp "$out/validation-duration.png" 48000 \
    "$out/w32-short.csv" "$out/w32-medium.csv" "$out/w32-long.csv"
cargo +stable test --release --locked --offline -- --include-ignored --test-threads=1
```

## Boolean AND shift check

At `a81faf46`, the reference case's two-layer model with seed 0 gave
128/128 exact training sequences, 7/7 on `validation/novel` and 64/64 on
`test` after 1,000 updates. Independent replay matched all reported
split scores. The tests
include a scalar FP64 forward oracle at each supported head width,
prefix causality and finite differences for the full parameter vector,
the shared LeRoPE frequencies and the learned SSMax scales. They also
check the restarted schedule and derivatives through the prelude,
shared weights and the additive connection to the previous pass.
All eight SSMax scales in the two-layer run moved from 1 into the
range 1.0134–1.0425.

In the earlier square-FFN run with He initialization, AdamW WSD and additive loop,
three stored layers execute five block applications. Seed 0 reaches
128/128 train, 7/7 novel validation and 64/64 test in 1,000 updates.
Independent checkpoint replay reproduces the scores.

On an RTX 3050 Laptop GPU with 4 GiB, the square-FFN model completes
two updates and an independent replay at 64 and 256 stored layers,
with 188 and 764 block applications respectively. At `1d667c70`,
recomputing activations produced byte-identical weights to retaining
them on the two-layer training run and the 64-layer check. Use build
`3b290dddc` for these square-FFN commands.

```sh
target/release/capri train suite-boolean-and-shift 0 1000 "$out/depth-3" 3
target/release/capri replay "$out/depth-3"
for depth in 64 256; do
    target/release/capri train suite-boolean-and-shift 0 2 "$out/depth-$depth" "$depth"
    target/release/capri replay "$out/depth-$depth"
done
```

With the projected FFN, both three-layer configurations below reached
128/128 exact training sequences, 7/7 on `validation/novel` and 64/64
on `test` after 1,000 updates at seed 0. Independent replay matched all
saved split scores for both configurations and the earlier square model.
The CUDA regression checks compare width 113 and four passes with a
scalar forward oracle and finite differences of the shared projections.

| Inner width | Middle passes | Executed layers |
| ---: | ---: | ---: |
| 64 | 1 | 3 |
| 128 | 4 | 6 |

```sh
target/release/capri train suite-boolean-and-shift 0 1000 "$out/h64-p1" 3 64 1
target/release/capri replay "$out/h64-p1"
target/release/capri train suite-boolean-and-shift 0 1000 "$out/h128-p4" 3 128 4
target/release/capri replay "$out/h128-p4"
```

## Point-read N-Hop

The [paired N-Hop experiment](../rotate90_analytic/README.md#capri-on-the-same-point-read-task)
uses one token position and a single table read per middle pass. The
attention branch reduces to the value and output projections. This
compares the Capri and capri-mini blocks on the same point-read questions.

## Position read with swapped values

The three-token task presents `[a, b, QUERY]` and asks for the token
immediately before the query. Each scored pair also includes
`[b, a, QUERY]`, with the opposite target. A pair is correct when both
prompts are answered correctly. There are 16 possible values and all
120 unordered pairs are scored in both orders at the final checkpoint.
The validation curve uses 32 separately sampled pairs and scores them
every 50 updates.

The recorded runs used one stored layer, width 32, one head, the square
mask-92 FFN and the same AdamW WSD schedule in all arms. NoPE sets every rotary
band to the identity. At the final query, its Q/K normalization, SSMax
and FFN receive the same query and the same multiset of visible rows
under a swap. Lean proves that permuting those rows preserves the
attention and block output. The pair metric therefore gives zero in
exact arithmetic even when one prompt is answered correctly.
[Permutation invariance](../../src/Transformer/Capri/Block.lean)

RoPE and LeRoPE reached 120/120 final pairs at all six seeds on an RTX
3050 Laptop GPU. NoPE gave 0/120 at every seed, with identical predictions
on the two prompts of each pair. The table gives the first validation
update from which all 32 pairs remained correct through update 5,000.

| Seed | RoPE | LeRoPE |
| ---: | ---: | ---: |
| 11 | 500 | 500 |
| 17 | 750 | 800 |
| 23 | 550 | 600 |
| 42 | 950 | 850 |
| 43 | 1,000 | 950 |
| 44 | 650 | 700 |

LeRoPE reached perfect validation first in two pairs of runs. RoPE
reached it first in three and one pair tied. Both means were 733.3
updates. The three-token test gives a clean positional control and
similar convergence times for the two rotary modes.

For longer contexts, `position-read` places the distractor one token
to either side of the target or 6, 12 or 18 tokens farther back, subject
to the available prefix. The initial 32-token, lag-six pilot scored
0/600 with NoPE, 50/600 with RoPE and 50–75/600 with LeRoPE by 3,000
updates on seeds 42, 43 and 44.

At context eight and target lag one, the distractor lags are two and
seven. Seed 42 reached 240/240 final pairs with both rotary modes.
Its perfect validation suffix began at 2,600 updates with LeRoPE and
4,000 with RoPE. The other two seeds finished at 156/240 for both
modes (43) and 56/240 for RoPE versus 72/240 for LeRoPE (44).
Fixing the distractor lag at seven isolates a separation of six tokens,
near the fastest band's initial period of `2π`. Both rotary modes
then reached 120/120 on all six seeds. LeRoPE reached a stable perfect
score first once, RoPE four times, and one pair tied. All eight-token
NoPE runs had zero correct pairs.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/position-read.XXXXXXXX)
for seed in 11 17 23 42 43 44; do
    target/release/capri position-read "$seed" 5000 "$out/seed$seed" 1 3
done
gnuplot -c plot_position_read.gp "$out" 1500
mkdir -p "$out/close-and-periodic" "$out/fixed-periodic" "$out/lag6"
for seed in 42 43 44; do
    target/release/capri position-read "$seed" 5000 "$out/close-and-periodic/seed$seed" 1 8
    target/release/capri position-read "$seed" 3000 "$out/lag6/seed$seed" 6 32
done
for seed in 11 17 23 42 43 44; do
    target/release/capri position-read "$seed" 5000 "$out/fixed-periodic/seed$seed" 1 8 7
done
```

### Position read after four relay steps

The prompt is `[a, b, R, R, R, R, R, R, QUERY]`. Its causal visibility
graph has two lanes. Positions 0 and 1 see themselves. Each relay at
position `i` sees `i` and `i - 2`. The query at position 8 sees 6, 7
and itself. Every block application uses the same graph. SSMax uses
the number of visible keys at each query in its logarithmic gain.

The query reads the bit from the right lane. The two input symbols
belong to opposite classes, with eight possible symbols per class.
Swapping the symbols reverses the target. The readout is supervised
at the query and at each intermediate relay position, and the score
tests both answers at the query. For a pair with lower and higher
symbol IDs `a` and `b`, the residue of `(a + b) % 8` places it into
training (0–3), validation (4–5) or test (6–7). These are disjoint
sets of 32, 16 and 16 unordered pairs. Every symbol appears in all
three sets.

The shortest path from either symbol to the query has four edges.
Attention can traverse one edge per application. The residual, FFN
and replay message preserve the position of their inputs. With three
applications the query's receptive field excludes both symbols and
both swapped prompts must receive the same prediction. Under NoPE,
exchanging the entire lanes preserves the visibility graph, each row's
SSMax gain and the query. The row functions are shared across positions,
so the query output is unchanged by the swap at any depth.

The recorded RTX 3050 Laptop runs used width 32, one head, 32 prompts per
minibatch, the square FFN and 2,000 updates with AdamW WSD. The
residual gain counts stored layers. The two configurations execute
four block applications through three stored layers with two middle
passes or four stored layers with one pass. The same initialization
and minibatch order are used for all positional modes within a
configuration and seed.

At every seed the final test scores are 0/16 for NoPE and 16/16 for
both RoPE and LeRoPE with four applications. Reducing the replay model
to one middle pass gives 0/16 for both rotary modes on the same weights.
The CUDA regression test also checks bitwise equality of the two
shallow query logit vectors and checks masked attention and replay
gradients against the scalar FP64 evaluator.

The first validation checkpoint that stays at 16/16 through update
2,000 is recorded below. Both rotary modes average 258.3 updates
across the six paired runs.

| Stored layers | Middle passes | Seed | RoPE | LeRoPE |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 2 | 11 | 200 | 200 |
| 3 | 2 | 17 | 300 | 350 |
| 3 | 2 | 23 | 300 | 300 |
| 4 | 1 | 11 | 200 | 200 |
| 4 | 1 | 17 | 300 | 300 |
| 4 | 1 | 23 | 250 | 200 |

The copy pilot instead supervises the original symbol identity at
the final two relays and the query. It uses all 16 answer symbols
and a separate split by circular distance. At seed 11 with three
layers and two passes, both rotary modes give 9/24 test pairs at
6,000 updates and zero with a single pass on the same weights.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/position-relay-depth.XXXXXXXX)
target/release/capri position-relay 11 6000 "$out/l3-p2-seed11" 3 2 copy
for seed in 11 17 23; do
    target/release/capri position-relay "$seed" 2000 "$out/bit-l3-p2-seed$seed" 3 2 bit
    target/release/capri position-relay "$seed" 2000 "$out/bit-l4-p1-seed$seed" 4 1 bit
done
gnuplot -c plot_position_relay.gp "$out" 1000
```

## Axial 2D LeRoPE on sparse-grid retrieval

This experiment combines the axial rotations in
`Transformer.RoPE.ReRoPE2D.Defs` with LeRoPE's learned log-offsets
(arXiv:2607.10134v1, §3.1, Eq. (5)). Band `j` rotates at
`coordinate[j % 2] * 10000^(-2j/d_head) * exp(alpha[j])`.
Even bands use the row and odd bands use the column. The frequency
grid and optimizer are shared with the 1D construction. The geometry
enters only through the Q/K angles, with the causal prefix and SSMax
staying as in Capri.

Each prompt has three distinct candidate values followed by a query.
One candidate is at the query's grid coordinate, one matches only
the row and one matches only the column. The answer is the exact
value at the query coordinate. For every test group the token IDs
stay in the same order while all six assignments of the candidates
to grid sites are evaluated. A group passes if all six answers are
correct. The correct value appears twice per group, so any model
that sees only the flat sequence is bounded by 2/6 correct. Removing
one coordinate makes the assignments indistinguishable in pairs
with distinct answers, giving a 3/6 bound.

The 220 unordered triples of 12 symbols are split by the residue
of their ID sum modulo 8. Residues 0–4 give 137 training triples,
residue 5 gives 28 validation triples and residues 6–7 give 55 test
triples. Training shuffles the token order and samples both offset
coordinates from −4, −3, 3 and 4, with query coordinates in
`[-6, 6]`. Test uses four fixed layouts at held-out query locations.

The two arms train for 4,000 AdamW WSD updates from matched seeds and
batches of 32 on a one-layer, one-head width-32 Capri. Every seed
(11, 17, 23) gives the same test counts. The one-axis controls are
evaluated using the trained axial weights.

| Mode | Correct answers | Complete groups |
| --- | ---: | ---: |
| 1D LeRoPE | 440/1320 | 0/220 |
| 2D LeRoPE | 1320/1320 | 220/220 |
| 2D with row only | 660/1320 | 0/220 |
| 2D with column only | 660/1320 | 0/220 |

The first checkpoints after which 2D validation stays perfect are
1,750, 250 and 3,000 updates for seeds 11, 17 and 23 respectively.
Validation is sampled every 250 updates.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/axial.XXXXXXXX)
for seed in 11 17 23; do
    target/release/capri axial-retrieval "$seed" 4000 "$out/seed$seed"
done
cargo +stable test --release --locked --offline -- --include-ignored --test-threads=1
```

### Full YaRN on stretched axial grids

This experiment adapts the inference recipe in LeRoPE Appendix D.2
(arXiv:2607.10134v1) to two position axes. Each learned band uses its
own axis's training extent for its rotation count and that axis's
test-to-training extent ratio for NTK-by-parts. The ramp thresholds
remain 1 and 32 rotations. Full YaRN also multiplies the attention
logits by `(1 + 0.1 * ln(s_area))^2`, where `s_area` is the ratio of
logical grid areas, clamped below by one. Each prompt contains four
observed tokens at any grid extent.

The correct candidate is at a positive offset of two or three
positions along each axis from the query. One distractor shares the
target's row and sits at the query's column. The other shares the
target's column and sits at the query's row. Training places these
positions in translated `4 × 4` windows. Test stretches the two
offset coordinates around the query independently. The 55 held-out
symbol triples and six assignments per group are the same as in the
sparse-grid retrieval test. Four layouts cover all four combinations
of the two training offsets at new query locations.

The model is one layer with two heads of width 32. Each seed trains
for 5,000 updates on the unstretched grid. The naive, NTK-by-parts and
full YaRN arms use identical checkpoint weights and test prompts.
Only the inference transformation differs. Counts are pooled over
seeds 11, 17, 23, 31, 47 and 59, with 7,920 prompts per row.

| Grid extent | 2D LeRoPE | NTK-by-parts alone | Full YaRN |
| --- | ---: | ---: | ---: |
| 4 × 4 | 7920 | 7920 | 7920 |
| 8 × 8 | 2419 | 7920 | 7920 |
| 16 × 16 | 2647 | 7920 | 7920 |
| 32 × 16 | 1453 | 7920 | 7920 |
| 16 × 32 | 2362 | 7920 | 7920 |
| 32 × 32 | 2340 | 7920 | 7920 |
| 64 × 64 | 2416 | 7920 | 7920 |

Both interpolation arms also get all 1,320 groups completely
correct at every extent. At `32 × 16`, naive 2D LeRoPE gets 1,453
prompts and 110 complete groups. NTK-by-parts alone saturates test
accuracy in this setup. The CUDA check tests the separate logit
gain against its scalar equivalent at unequal axis scales.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/axial-yarn.XXXXXXXX)
for seed in 11 17 23 31 47 59; do
    target/release/capri axial-yarn "$seed" 5000 "$out/seed$seed"
done
cargo +stable test --release --locked --offline -- --include-ignored --test-threads=1
```

## Seasonal forecasting on growing grids

The benchmark expands a causal seasonal window through `2 × 2`,
`4 × 2`, `4 × 4`, `8 × 4` and `8 × 8` cells. The axes are cycle
and phase within the period. Doubling the first axis lengthens the
history of the same templates. Doubling the second also changes
the period. The last cell is a query and each other cell is an
observed difference token. The target is the next scalar level.

The levels repeat a template with entries in `[-4, 3]`. LGT, MASH
and MASH-half use the pinned DiffGPT v4 codec at 5a37c515, lag one,
a 32-token vocabulary and a declared domain of `[-8, 8]`. The
native prefix-only encoder supplies the input and decoder anchor.
The generator checks that appending the held-out target preserves
the prefix, that there is zero clipping and that the gold token
rounds back to the correct level. At these even periods the token
at the same phase in the preceding cycle is a perfect seasonal
baseline.

A fixed hash splits different templates within each period. At
period two, all 64 templates are used, split 36/13/15 for train,
validation and test. At periods four and eight, disjoint fixed
samples of 512/128/192 templates are used. The same templates are
kept when only the history axis grows. Both geometries see the same
token sequence and minibatches. The 1D arm uses absolute sequence
indices for LeRoPE, and the 2D arm uses the cycle and phase.

The one-layer width-32 Capri keeps its weights and AdamW moments
across all five stages. Each stage runs 1,200 updates at one size.
The checkpoint from the first stage is also evaluated immediately
on all five sizes with and without inference YaRN. It receives no
larger-grid updates for those evaluations. Reported metrics include
exact source-token accuracy, rounded decoded-level accuracy and
absolute error on the reconstructed numeric level.

Rounded decoded-level test accuracy after training at each size,
pooled over seeds 11, 17 and 23. Each pair is 1D / 2D.

| Cycles × period | LGT | MASH | MASH-half |
|---|---:|---:|---:|
| 2 × 2 | 66.7% / 51.1% | 93.3% / 100% | 93.3% / 100% |
| 4 × 2 | 73.3% / 71.1% | 100% / 100% | 100% / 100% |
| 4 × 4 | 95.8% / 99.7% | 97.2% / 94.3% | 90.3% / 93.2% |
| 8 × 4 | 97.4% / 99.8% | 97.6% / 94.6% | 93.8% / 93.6% |
| 8 × 8 | 97.6% / 98.4% | 99.8% / 95.5% | 95.3% / 93.4% |

Under the frozen 2 × 2 checkpoint with YaRN, 2D MASH and MASH-half both
kept 100% at 4 × 2. Their respective 1D scores were 86.7% and 73.3%.
Each score there uses the same 15 held-out templates across seeds.
On the first grid with a longer period, 4 × 4, every frozen arm
scored below 37%. At 8 × 8 the frozen 2D scores with YaRN were
20.1%, 24.0% and 13.5% for LGT, MASH and MASH-half, respectively.
Without YaRN they were 18.1%, 12.2% and 13.2%.

The best geometry after adaptation depends on the codec and the grid.
2D improved LGT at both period-four sizes. At 8 × 8 the best result
was 1D MASH with 575 of 576 predictions correct and mean absolute
error 0.00278. Validation accuracy on the largest grid stayed within
2.1 percentage points in each arm and finished close to its value at
the first measurement across the 1,200 updates. This test measures
one-step forecasting on a synthetic seasonal series with a known period.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/forecast-grid.XXXXXXXX)
for seed in 11 17 23; do
    for codec in lgt mash mash-half; do
        name=$codec-seed$seed
        target/release/capri forecast-grid "$codec" "$seed" 1200 "$out/$name" 2>"$out/$name.log"
    done
done

for codec in lgt mash mash-half; do
    jq -rs '
        def accuracy: (map(.value_hits)|add) * 100 / (map(.examples)|add);
        . as $runs | range(0; 5) as $i |
        [$i, ([$runs[].linear.after_training[$i].test] | accuracy),
             ([$runs[].axial.after_training[$i].test] | accuracy),
             ([$runs[].linear.small_checkpoint[$i].yarn] | accuracy),
             ([$runs[].axial.small_checkpoint[$i].yarn] | accuracy)] | @csv
    ' "$out/$codec"-seed*/result.json > "$out/$codec.csv"
    jq -rs '
        def accuracy: (map(.validation.value_hits)|add) * 100 / (map(.validation.examples)|add);
        map(select(has("validation"))) | group_by(.step)[] |
        (if .[0].stage_updates == 200 and .[0].step > 200 then "" else empty end),
        ([.[0].step, (map(select(.geometry == "linear")) | accuracy),
                     (map(select(.geometry == "axial")) | accuracy)] | @csv)
    ' "$out/$codec"-seed*.log > "$out/$codec-validation.csv"
done
gnuplot -c plot_forecast_grid.gp "$out"
```

## DiffCapri on large seasonal grids

DiffCapri forecasts the next 32 scalar levels from a single causal
series, tokenized with the pinned native DiffGPT first-difference
LGT, MASH or MASH-half codec. The history is reshaped as cycles by
phase, then split into 16 × 16 patches. The history has 16, 256 or
4,096 patches at the three tested sizes of 64, 256 and 1,024 cells
per side. A phase band of width 16 has a four-phase motif
`a, 0, -a, 0` with `a` from `{-3, -1, 1, 3}`. The band amplitudes
can differ and successive cycles repeat the seasonal pattern. An
exact seasonal copy is possible for this synthetic task.

The same width-32, two-layer Capri encodes each local patch, plans
on the patch grid and draws the two successive 16-cell strips in
the next cycle. The first generated strip is padded and encoded
back into the context before the second prediction. At training
this feedback comes from the true first strip. The shared-weight
adjoint sums the encoder, planner and drawer contributions. Both
arms use 2D LeRoPE locally. The upper planner uses either 1D raster
positions or the 2D cycle-band and phase-band coordinates. Larger
planning calls use full YaRN at the respective geometries.

Exact duplicate patches share their encoder call. Each occurrence
still has its own upper-layer slot, and training sums all corresponding
adjoints into its shared latent. For one 1,024 × 1,024 history per
checkpoint, the test also encodes all 4,096 patches separately and
checks their summaries against the reused ones. The unit tests
compare the repeated token history with the full native codec and
check the shared gradient by a CUDA weight perturbation.
LGT and MASH produce the same tokens and level grid on these
zero-anchored motifs. MASH-half uses its distinct fractional anchor.

[`DiffCapri.forecast`](../../src/Transformer/Capri/DiffCapri/Forecast.lean)
starts from raw observations and decodes a requested number of levels in
the next cycle through the selected codec. The Lean model proves that
the dictionary preserves the forecast and that grouping the occurrence
cotangents preserves the encoder pullback over the reals. Its decoder
carries the reconstructed final level of the known prefix. The native
synthetic fixture starts decoding from its fixed zero anchor.

The first four phase-band amplitudes define 256 templates split into
160 training, 48 validation and 48 held-out templates. Curves use
16 fixed validation templates and greedy decoding. All test sizes
use the same 48 held-out assignments for the first four phase bands.
Larger sizes include additional phase bands. Training uses only the
64 × 64 history. Test-time weights are frozen across all three sizes.
Reported accuracy compares rounded reconstructed levels, and an
exact forecast requires all 32 levels to match.

The matched 4,000-update runs use seeds 11, 17 and 23. Each entry below
is the pooled percentage of correct levels with the 1D / 2D planner.

| History | LGT and MASH | MASH-half |
| --- | ---: | ---: |
| 64 × 64 | 90.5% / 95.1% | 85.9% / 94.8% |
| 256 × 256 | 54.1% / 80.4% | 60.8% / 78.8% |
| 1,024 × 1,024 | 61.1% / 68.3% | 61.6% / 69.3% |

At both larger sizes the 2D planner improved decoded-level accuracy
in every seed for every codec. On the largest history, whole forecasts
are much less reliable. The 2D planner got 11 of 144 fully correct for
LGT and MASH, and 15 of 144 for MASH-half. The respective 1D scores
were 3 and 7 of 144.

All 18 separately encoded million-cell histories matched the reused
summaries with maximum absolute difference zero. Encoding the 4,096
patches took 0.421–0.431 seconds per audited history on the RTX 3050
Laptop GPU. This timing covers the encoder check. The planner and
greedy drawing have separate evaluation timings in the run results.

The LGT seed 23 validation curve was still improving near the end of
the matched budget. A fresh 8,000-update run with the same seed and
a longer WSD schedule brought the 2D score at the training size
from 85.4% to 100% on the held-out test. At 1,024 × 1,024 it
scored 65.0%, compared with 66.8% for the shorter run. Both got
2 of 48 complete forecasts there.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/diffcapri.XXXXXXXX)
for seed in 11 17 23; do
    for codec in lgt mash mash-half; do
        name=$codec-seed$seed
        target/release/capri diffcapri "$codec" "$seed" 4000 "$out/$name" 2>"$out/$name.log"
    done
done
for codec in lgt mash mash-half; do
    jq -Rrs '
        def accuracy($geometry):
            map(select(.geometry == $geometry) | .validation) |
            100 * (map(.value_hits)|add) / (map(.cells)|add);
        split("\n") | map(fromjson? | select(has("validation"))) |
        group_by(.step)[] |
        [.[0].step, accuracy("linear"), accuracy("axial")] | @csv
    ' "$out/$codec"-seed*.log > "$out/$codec-validation.csv"
    jq -rs '
        def accuracy: 100 * (map(.value_hits)|add) / (map(.cells)|add);
        . as $runs | range(0; 3) as $i |
        [$i, ([$runs[].linear[$i].score] | accuracy),
             ([$runs[].axial[$i].score] | accuracy)] | @csv
    ' "$out/$codec"-seed*/result.json > "$out/$codec-test.csv"
done
gnuplot -c plot_diffcapri.gp "$out"
```

```sh
target/release/capri diffcapri lgt 23 8000 "$out/lgt-long" 2>"$out/lgt-long.log"
```

## Synchronized volume and stereo PCM16 in 5D

The five coordinates are time, depth, row, column and lane. A toy
clip supplies five voxels and two stereo PCM16 frames through the
native audio tokenizer. The suffix asks for one voxel and one
channel sample at the same time. The voxel lane is zero. The four
audio lanes hold the low and high bytes of the two microphone
channels at the scene's reference position. Each voxel distractor
differs from the target in time, depth, row or column.

Both bytes of each audio word vary independently between 0 and 128.
The first query predicts one of eight symbols encoding the voxel bit
and the two audio bytes. Three later query markers score each component
separately. The input contains neither predicted answers nor teacher
answers. All 13 observations are shuffled independently of their
values and the queried channel varies by layout.

The split groups all 8,192 value assignments by the count of positive
voxels and the multiset of four PCM16 words. Thus swapping two voxel
values or the two channels of the same frame leaves the split unchanged.
The intervention score requires both the original and changed combined
predictions to be correct. The 4D control drops the lane coordinate
while keeping all token values and order. In 1D only the shuffled
sequence indices are available. Training uses matched initialization,
scenes and layouts, width 64, three layers, two heads and batch size 64.
The held-out split is evaluated under eight fixed layouts.

The coordinate-drop evaluation uses the trained 5D checkpoint and
zeros one axis at a time. The extrapolation evaluation increases
temporal distances by four and spatial distances by two while leaving
the audio lane spacing fixed. Full YaRN adapts to those logical extents.
These tests exercise joint readout from synthetic synchronized evidence.

All three seeds reached perfect 5D accuracy on the test split.
Each seed scored the same 11,112 held-out scene and layout pairs after
6,000 updates. Combined-symbol validation stayed at 100% from steps
2,000, 3,500 and 1,000 for seeds 11, 17 and 23, respectively.

| Geometry | Combined symbol | Voxel | Exact PCM16 word |
| --- | ---: | ---: | ---: |
| 5D | 100% | 100% | 100% |
| 4D | 49.27% | 100% | 48.66% |
| 1D | 23.10% | 70.19% | 36.84% |

The 5D model correctly changed the combined prediction for all 25,248
held-out audio interventions and all 30,240 held-out voxel interventions
across seeds. Dropping time or the audio lane from the trained 5D model
reduced combined accuracy to 34.05% and 38.54%. Dropping a single spatial
axis left between 75.78% and 76.02%.

On stretched coordinates, full YaRN raised combined-symbol test accuracy
from 91.80% to 99.70%. The independently queried voxel and both PCM bytes
were jointly correct in all 33,336 stretched cases with YaRN.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/av-5d.XXXXXXXX)
for seed in 11 17 23; do
    target/release/capri av-5d "$seed" 6000 "$out/seed$seed" 2>"$out/seed$seed.log"
done
jq -Rrs '
    def accuracy($metric; $geometry):
        map(select(.geometry == $geometry) | .validation) |
        (100 * (map(.[$metric])|add) / (map(.cases)|add));
    split("\n") | map(fromjson? | select(has("validation"))) |
    group_by(.step)[] |
    [.[0].step, accuracy("joint"; "5d"), accuracy("joint"; "4d"),
      accuracy("joint"; "1d"), accuracy("all_components"; "5d"),
      accuracy("all_components"; "4d"), accuracy("all_components"; "1d")] | @csv
' "$out"/seed*.log > "$out/validation.csv"
gnuplot -c plot_av_5d.gp "$out"
```

## 4D volume and audio with a frozen choice readout

The static volume contains four observed voxels. Three distractors
differ from the target along depth, row or column. The sound segment
has two frames with two PCM16 channels per frame. Each word has two
independently varying byte tokens and goes through the same Capri
with local coordinates `frame × channel × byte` and a summary marker.
Identical PCM words reuse that local call. The gradient sums all
occurrences before the local reverse pass.

The upper 4D coordinates are depth, row, column and track. Voxels
use track zero. The four PCM summaries use tracks 2, 4, 6 and 8 in
frame-major then channel order. They are added to audio marker
embeddings. The order of the eight observations is shuffled. A
single query at the requested track and voxel location predicts
one of eight outcomes, pairing the voxel bit with an exact PCM word.
The controls see the same input rows and training batches with the
track coordinate zeroed, or with ordinary 1D positions.

The task uses ordinary next-token cross-entropy over the entire
vocabulary. After training, the checkpoint stays frozen. The
Jev-style readout uses only the queried token's logits. It applies
softmax over the caller's allowed labels and returns the selected
token and probabilities in caller order. The experiment checks
eight-option readouts, four-option subsets that include the correct
answer, reversed order and exclusion of the previous winner. All
these readouts reuse the same logit vector. Evaluation verifies that
the weights are unchanged. The JSON report includes a decoded
example with the occupancy bit and signed PCM16 for each option.

The 4,096 value assignments are partitioned by voxel population and
the multiset of PCM words. A swap of voxel values, stereo channels
or audio frames leaves that partition unchanged. A paired score
requires both the original and intervened prediction to be correct.
The test uses eight fixed layouts. This task measures synthetic
retrieval and a closed choice over known labels. See
[`Capri.VolumeChoice`](../../src/Transformer/Capri/VolumeChoice.lean) and
[`Capri.Choice`](../../src/Transformer/Capri/Choice.lean) for the
input construction and the proofs of normalization, ranking and
conditional restriction from the same logits.
[`VolumeChoice.train`](../../src/Transformer/Capri/VolumeChoice/Training.lean)
uses a single weight vector for the PCM encoder and the upper 4D query,
differentiates the mean full-vocabulary loss with respect to that vector
and applies AdamW WSD. The real and tangent computations agree on the
primal loss. The training logits agree with inference at the training
extents before the closed-choice readout.

Every 4D checkpoint answered all 4,944 test cases correctly after
6,000 updates. Across seeds 11, 17 and 23, exact validation accuracy
stayed at 100% from steps 500, 500 and 1,000, respectively.

| Geometry | Joint choice, eight options | Voxel | Exact PCM16 |
| --- | ---: | ---: | ---: |
| 4D | 100% | 100% | 100% |
| 4D with track zeroed | 54.01% | 100% | 54.01% |
| 1D | 41.27% | 77.02% | 53.71% |

The 4D model also got 14,832 of 14,832 right on the four-option lists
that contained the correct label. All candidate changes used the
same logits and left the checkpoint unchanged. It got both decisions
right for every voxel swap (11,136 pairs), channel swap (11,088)
and frame swap (11,088). The probabilities describe the available
options for this synthetic distribution.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/volume-choice.XXXXXXXX)
for seed in 11 17 23; do
    target/release/capri volume-choice "$seed" 6000 "$out/seed$seed" 2>"$out/seed$seed.log"
done
jq -Rrs '
    def accuracy($geometry):
        map(select(.geometry == $geometry) | .validation) |
        100 * (map(.correct)|add) / (map(.cases)|add);
    split("\n") | map(fromjson? | select(has("step") and (.validation | type == "object"))) |
    group_by(.step)[] |
    [.[0].step, accuracy("4d"), accuracy("no-lane"), accuracy("1d")] | @csv
' "$out"/seed*.log >"$out/validation.csv"
gnuplot -c plot_volume_choice.gp "$out"
```

## Axial video continuation in 3D and 4D

For 3D the coordinates are time, row and column. For 4D they are time,
depth, row and column. Band `j` observes axis `j % D` with Capri's
learned LeRoPE frequency. Full YaRN uses NTK-by-parts along that axis
and the D.2 temperature gain with the ratio of logical grid volumes.
The causal mask follows the order of the input and generated tokens.

The sparse test supplies `D + 1` tokens at sites in the conditioning
prefix. One site matches the first query, and each other site differs
from it along exactly one axis. The second query moves forward in
time to the matching temporal site. The model predicts the first
answer, appends its prediction at the first query's coordinates and
predicts the second answer. A case passes when both tokens are correct.
Training supervises both answers with teacher forcing. Evaluation uses
the model's own first answer. The test measures sparse lookup over
two time slices.

Each dimension uses nine symbols in total and splits its 126 distinct
candidate sets by the residue of the symbol sum modulo eight. The
training, validation and test sets have 79, 15 and 32 candidate sets,
respectively. At evaluation each set keeps the same token order for
all permutations of the coordinates at both held-out translations.
Both arms train for 6,000 updates with matched seeds, width 64, two
heads, two layers and a batch size of 64. The baseline uses ordinary
1D LeRoPE. The axial model uses logical training extents of five per
axis. Validation scores all coordinate permutations every 500 updates.

The table pools seeds 11, 17 and 23. Each axis-ablation arm uses the
trained axial weights and sets the selected coordinate to zero. At
native extents, dropping the time coordinate gives zero correct pairs
in both dimensions. Dropping a spatial coordinate leaves about half
of the pairs correct. At stretched extents the factors are
`[4, 2, 4]` for 3D and `[4, 2, 4, 2]` for 4D.
Perfect validation is sustained from the first 500-update checkpoint
in five runs and from update 1,000 in the 4D seed-23 run.

| Test geometry | 3D pairs | 4D pairs |
| --- | ---: | ---: |
| 1D LeRoPE, native coordinates | 280/4608 | 972/23040 |
| Axial LeRoPE, native coordinates | 4608/4608 | 23040/23040 |
| Stretched, unscaled | 4126/4608 | 17048/23040 |
| Stretched, NTK-by-parts only | 4608/4608 | 23040/23040 |
| Stretched, full YaRN | 4608/4608 | 23040/23040 |

Forward and frequency-gradient CUDA checks compare two through five
axes against the scalar reference. Separate YaRN checks materialize
the per-axis scaling and the volume-derived temperature directly in
the scalar model.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/axial-video.XXXXXXXX)
for axes in 3 4; do
    for seed in 11 17 23; do
        name=d$axes-seed$seed
        target/release/capri axial-video "$axes" "$seed" 6000 "$out/$name" 2>"$out/$name.log"
        jq -rs 'map(select(.geometry=="axial"))[] |
          [.step, (100 * .validation.both / .validation.cases)] | @csv' \
          "$out/$name.log" > "$out/$name.csv"
    done
done
gnuplot -c plot_axial_video.gp "$out" 6000
cargo +stable test --release --locked --offline -- --include-ignored --test-threads=1
```

## LeRoPE with YaRN on longer contexts

Karypis et al., *LeRoPE* (arXiv:2607.10134v1), §7 and Appendix D.2,
apply YaRN at inference to extend a pretrained model's context. The
NTK-by-parts ramp uses the rotations of each learned frequency during
training, with thresholds of 1 and 32 rotations. For a document of
length `L` tested after training at length `L_train`, let
`s = max(1, L / L_train)`. Each learned frequency is multiplied by
`1/s + w * (1 - 1/s)`, where `w` is the clipped rotation ramp. YaRN
also multiplies the pre-softmax attention logits by
`(1 + 0.1 * ln(s))^2`. Figure 5 uses this recipe for single-needle
retrieval. Our synthetic test isolates retrieval by relative position
with two competing symbols and no content key.

The last token queries the symbol at lag `3L/4`. A distractor at lag
`L/4` is drawn from the same 16-symbol vocabulary. All other positions
are sampled from four filler symbols. Every prompt is paired with a
second prompt that swaps the two candidates and keeps the fillers. The
target is the entire symbol ID. A pair passes when both answers are
correct. The residue of `(a + b) % 8` for the zero-based symbol IDs
partitions the 120 possible unordered pairs into training (0–4),
validation (5) and test (6–7). Each of the 30 held-out symbol pairs is
tested with four fresh filler sequences at every length.

The one-layer, width-32, single-head model trained at length 8 with
AdamW WSD and batch size 16. It used Capri's dense causal SSMax
attention and square FFN. The same weights and test prompts are
evaluated three ways at lengths 8, 16, 32, 64 and 128. The naive arm
keeps the learned frequencies and the existing SSMax scale. The
NTK-by-parts arm rescales the frequencies. The YaRN arm uses the same
interpolation and applies the additional logit multiplier.

After 6,000 updates, five of six seeds score 120/120 with YaRN at
every length. Pooled counts of correct pairs below include all six
seeds, with 720 pairs per row.

| Context | Naive | NTK-by-parts | YaRN |
| ---: | ---: | ---: | ---: |
| 8 | 624 | 624 | 624 |
| 16 | 20 | 624 | 624 |
| 32 | 86 | 624 | 624 |
| 64 | 13 | 592 | 624 |
| 128 | 39 | 565 | 624 |

At the 16× extension to 128 tokens, the temperature improves over
interpolation alone at seeds 17, 23 and 47. The per-seed results
below are out of 120 pairs.

| Seed | Naive | NTK-by-parts | YaRN |
| ---: | ---: | ---: | ---: |
| 11 | 27 | 120 | 120 |
| 17 | 8 | 105 | 120 |
| 23 | 4 | 108 | 120 |
| 31 | 0 | 120 | 120 |
| 47 | 0 | 88 | 120 |
| 59 | 0 | 24 | 24 |

Seed 59 also scores 24/120 at the training length after 6,000
updates. A fresh run with a 12,000-update schedule reaches 120/120
at length 8 and through length 64 with YaRN. At length 128 it
scores 0/120 naive and 56/120 with either scaling method.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/yarn.XXXXXXXX)
for seed in 11 17 23 31 47 59; do
    target/release/capri yarn-retrieval "$seed" 6000 8 "$out/seed$seed"
done
target/release/capri yarn-retrieval 59 12000 8 "$out/seed59-long"
cargo +stable test --release --locked --offline -- --include-ignored --test-threads=1
```

## LeRoPE multi-key retrieval

Karypis et al., *LeRoPE: Learnable RoPE Frequencies Improve Language
Modeling* (arXiv:2607.10134v1), report validation perplexity for 52M to 2.52B
decoders pretrained on English C4 with 2,048-token contexts (§§4.1, 5.1).
Their Figure 2 then tests the 2.52B models on multi-key
Needle-in-a-Haystack (§5.2), with 2, 4, 8, 16 or 32 keys and the target
pair placed at eleven relative depths from 0% to 100%. It averages exact
retrieval accuracy across depths for each key count.

Capri ports that grid to a controlled token-level experiment. One of the
distinct key–value pairs supplies the answer, the other pairs are
distractors, and the query at the end names the key to look up. Each
prompt draws from disjoint banks of 64 keys, 64 values and 31 filler
tokens. Depth is the target pair's relative index among the available
two-token slots before the query. Training samples the key count uniformly
from the five settings and the target position uniformly from all slots.
The model receives supervision on the answer token only. Evaluation uses
the same context length, a separate RNG stream and 32 examples per cell
in the paper's depth grid. It scores the full-vocabulary argmax.
Each variant sees the same training and evaluation examples and starts with
the same shared model weights.

| Position encoding | Rotary frequencies |
| --- | --- |
| RoPE | Fixed, base 10,000 |
| p-RoPE | Same frequencies for the fastest 75% of bands, zero for the slowest 25% |
| LeRoPE | All bands learn one shared log-offset per band from zero, with a separate unit gradient norm cap and no weight decay on the offsets (§3.1) |

This port uses three Capri layers, five block applications, width 64, two
heads, batch size 8 and the Capri optimizer for the other weights. It
uses synthetic filler and task-specific training instead of the paper's
natural text and C4 pretraining. The command supports even context
lengths from 66 to 2,048. The JSON report includes counts and mean
answer NLL at each depth, depth-averaged accuracy by key count and the
final log-frequency offsets.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/lerope-niah.XXXXXXXX)
target/release/capri lerope-test 42 3000 128 "$out/seed42"
target/release/capri lerope-test 43 3000 128 "$out/seed43"
jq '.variants[] | {position, keys: [.evaluations[] | {keys, correct, examples}]}' "$out/seed42/result.json"
```

In the 128-token pilot on an RTX 3050 Laptop GPU at `a17326af`, each
variant used the gated loop, trained for 3,000 updates and answered 1,760
held-out queries per seed.

| Seed | RoPE | p-RoPE | LeRoPE |
| ---: | ---: | ---: | ---: |
| 42 | 38/1,760 (2.16%) | 54/1,760 (3.07%) | 55/1,760 (3.13%) |
| 43 | 50/1,760 (2.84%) | 61/1,760 (3.47%) | 63/1,760 (3.58%) |

Uniform guessing among the 64 value tokens gives 1.56% expected
accuracy. LeRoPE leads p-RoPE by one and two answers across the two
seeds. The low retrieval accuracy in all three variants limits
what this pilot can say about the effect of learned frequencies.

### Paired check of learned frequencies

The earlier square-FFN model also ran the original single-query grid
at context 66, seed 42 and 3,000 updates. RoPE, p-RoPE and LeRoPE scored
49, 53 and 63 of 1,760 queries, respectively.

`niah-lerope` pairs fixed and learned frequencies on the two- and
four-key groups, with supervision at each distinct query from the
haystack. Both variants use the same initial weights, every training
example, and validation and test cohorts. The context is 64 tokens.
Accuracy is logged at initialization and every 500 updates on a
separate validation stream. The final grid contains 352 test queries
per key count. Both budgets start from initialization with their own
WSD schedules.

| Updates | Seed | RoPE correct | LeRoPE correct | LeRoPE with offsets reset | Changed predictions after reset |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3,000 | 42 | 235 | 265 | 265 | 39 |
| 3,000 | 43 | 198 | 219 | 220 | 34 |
| 3,000 | 44 | 230 | 130 | 141 | 98 |
| 6,000 | 42 | 264 | 276 | 283 | 42 |
| 6,000 | 43 | 232 | 290 | 287 | 36 |
| 6,000 | 44 | 267 | 273 | 273 | 54 |

Counts are out of 704. Resetting only the learned log-frequency offsets
in the trained LeRoPE model changes 36–54 predictions at the larger
budget. Its exact counts improve over the independently trained RoPE
on all three seeds at 6,000 updates. The fixed-weight reset produces
similar exact counts on this grid, so the endpoint gap also reflects
the weights learned during training.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/lerope-paired.XXXXXXXX)
target/release/capri lerope-test 42 3000 66 "$out/grid-seed42"
for budget in 3000 6000; do
    mkdir -p "$out/cap$budget"
    for seed in 42 43 44; do
        target/release/capri niah-lerope "$seed" "$budget" 64 "$out/cap$budget/pair-seed$seed"
    done
    gnuplot -c plot_lerope_pair.gp "$out/cap$budget" "$budget"
done
```

### Multiple training queries and replay depth

The Inkling 2 Mini [Basis Recall Easy
experiment](../inkling_stress/README.md#results) supervises eight queries
per table and evaluates different numbers of passes at fixed weights.
Capri's `niah-queries` tests both ideas with fixed RoPE. The arms share
the initialization, optimizer, update count and sampled haystacks. In
training they reserve the last 16 tokens for the query suffix. Both arms
have the same last query. The single-query arm fills the rest of the
suffix with filler tokens. The multiple-query arm asks up to eight
distinct keys from the table and supervises each query. In the query
suffix, answers appear only as labels.

Evaluation uses the existing single-query NIAH grid, including the same
prompts as the frequency experiment for each seed. Each trained model
runs that grid with one, two and three middle passes on the same
parameters, for three, four and five layer applications, respectively.
The report records the number of supervised training targets and exact
counts and NLL by key count and depth. It also records the hashes of the
two saved weight files. Training uses three middle passes.

`niah-query-swap` reloads the saved weights, verifies their digests and
reproduces the original three-pass scores. It also asks for another
key from each unchanged haystack. It reports changed predictions and
the number of haystacks answered correctly for both queries.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/niah-queries.XXXXXXXX)
target/release/capri niah-queries 42 3000 128 "$out/seed42"
target/release/capri niah-queries 43 3000 128 "$out/seed43"
jq '.variants[] | {training, supervised_targets, passes: [.evaluations[] | {passes, correct, examples}]}' "$out/seed42/result.json"
for seed in 42 43; do
    target/release/capri niah-query-swap "$out/seed$seed" > "$out/seed$seed/query-swap.json"
done
```

Both RTX 3050 Laptop GPU runs at `be286aa2` used the gated loop, 3,000
updates, context length 128 and 24,000 training sequences per arm.
The multiple-query arms supervised 143,908 and 143,824 targets, about
six times as many as the single-query arms. Each entry counts exact
answers out of 1,760.

| Seed | Training queries | 1 pass | 2 passes | 3 passes | Both keys correct at 3 passes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Single | 36 | 34 | 33 | 0 |
| 42 | Multiple | 241 | 319 | 326 | 9 |
| 43 | Single | 60 | 51 | 60 | 0 |
| 43 | Multiple | 256 | 275 | 286 | 3 |

Most of the gain from replay in the multiple-query arms appeared on the
second pass. A uniform guess among the values in the haystack would yield
341 expected correct answers across the balanced grid. The multiple-query
models changed only 75 and 134 predictions when the queried key changed.
They both showed weak key-dependent retrieval at this update budget.

### Inkling relative bias versus LeRoPE

Inkling 2 Mini projects each query token's hidden state into 16 relative
channels per head. A learned per-channel scale and an L2 norm cap of 8
prepare the relative query. It selects a learned distance profile by
taking its dot product with the bank's column for lag `t - j`. The
result is added to the attention score before softmax. [Reference implementation](https://github.com/huggingface/transformers/blob/046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L215)

```text
relative = split_heads(x[t] @ W_relative[layer]) * scale_relative[layer]
relative = relative * min(1, 8 / (L2(relative) + 1e-6))
bias[t, h, j] = dot(relative[h], bank[layer][:, t - j])
score[t, h, j] = SSMax(q[t, h], k[j, h]) + bias[t, h, j]
```

Capri uses the bias with unrotated normalized Q/K and full causal SSMax.
Each layer has its own projection, scales and bank. A bank is shared
across the layer's heads and holds `min(max_context, 1024)` lags. More
distant visible keys receive zero bias. The tested context is 128
tokens, where Inkling's long-context log scale is one. The projection
and bank start with a standard deviation of 0.02, and scales start at one.

`niah-position` trains LeRoPE and the Inkling bias from identical shared
weights, training prompts and optimizer schedules. It uses up to eight
training queries per haystack, evaluates the single-query NIAH grid,
and replaces the queried key to measure correct answers for both keys
on the same haystack. The LeRoPE offsets are shared across heads and
layers and use their separate clipping group and zero decay. The bias
parameters use Capri's ordinary AdamW group.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/inkling-position.XXXXXXXX)
target/release/capri niah-position 42 3000 128 "$out/seed42"
target/release/capri niah-position 43 3000 128 "$out/seed43"
target/release/capri niah-position 43 6000 128 "$out/seed43-long"
target/release/capri niah-position 43 12000 128 "$out/seed43-12000"
```

The RTX 3050 Laptop GPU runs use width 64, two heads, three stored layers
and five executed layers. The LeRoPE model has 71,702 trainable scalars.
The relative bias model has 84,070. Each budget starts from the same
seeded initialization and uses its own WSD schedule. All counts below
are out of 1,760 haystacks.

| Seed | Updates | LeRoPE exact | Inkling bias exact | LeRoPE both keys | Inkling bias both keys |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 3,000 | 300 | 348 | 6 | 11 |
| 43 | 3,000 | 84 | 61 | 0 | 0 |
| 43 | 6,000 | 340 | 329 | 9 | 13 |
| 43 | 12,000 | 337 | 317 | 15 | 13 |

A uniform choice among present values gets 341 exact answers in
expectation on this grid. The paired key substitution measures whether
the model can retrieve two different values from the same haystack.
On seed 43, increasing the budget from 3,000 to 6,000 helps both arms.
From 6,000 to 12,000, mean held-out answer NLL falls from 3.224 to 2.392
for LeRoPE and from 2.418 to 2.319 for the relative bias. Exact counts
stay near the random-present-value reference. At 12,000 updates all
paired successes are from the two- and four-key groups. The 3,000-step
exact ranking flips between seeds. At the longer budgets only seed 43
was tested.
