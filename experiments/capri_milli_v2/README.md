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

A float64 version of the FP32 model (the code up to commit 8ca0bc011) was
checked against an independent loop-by-loop reference with 4 heads,
7 positions, and random LeRoPE offsets and SSMax gains. The logits agreed to
within 1.1 · 10⁻¹⁴. The mixed-precision checks are under Precision.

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

Each update is one CUDA graph replay of the compiled forward and backward,
followed by fused AdamW on FP32 masters (see Precision). The text and the
masters stay on the GPU at static addresses.

Sampling uses a KV cache. Each visit keeps the rotated keys and the values
of the last 64 positions in a ring buffer. A looped block has one cache per
visit, because it sees a different input each time. Each new position is computed
once and attends to them. LeRoPE turns by the absolute position, which
leaves every score unchanged, and SSMax takes the query's row in its window.
For the first 64 positions this is the model itself. Past 64, it is the
model with a sliding window: a later block's key still carries what its
position saw before the window, unlike rerunning the model on the last 64
characters. In float64, before mixed precision, `step` agreed with `forward`
on the first positions to 5 · 10⁻¹⁵. Over 13 positions with a window of 5, it agrees with an
independently written forward under a band mask to 9 · 10⁻¹⁵. With 4 blocks
and `loops = 3`, i.e. 8 visits in the order 0, 1, 2, 1, 2, 1, 2, 3, the same
reference walks the visits itself and computes γ = 1/√16 on its own.
`forward` agrees with it to 1.1 · 10⁻¹⁴ within the window and `step` to
1.2 · 10⁻¹⁴ over 13 positions.

## Precision

The matrix products of Q, K and V, the attention output, Up, Down and the
tied classifier take BF16 operands and sum them in FP32 (`torch.mm` with
`out_dtype`). Their backward products multiply the FP32 incoming gradient by
the same BF16 operands in TF32 and return FP32 sums. Everything else is FP32:
attention (SDPA's memory-efficient kernel), RMSNorm, LeRoPE, SSMax, SiLU, the
residual stream, the loss, the table, the LeRoPE offsets and the SSMax gains.
This is the split that the Field Notes article on Capri-Milli v1 proposes,
with one change. The model stores Q, K, V, output, Up and Down in BF16, and
their FP32 masters live in the optimizer beside the AdamW moments, by the
user's choice of 2026-12-12. NVIDIA Transformer Engine's guide to
low-precision training describes both placements of the masters, in the
model or in the optimizer. Since the model holds only BF16 matrices, the
backward products see the weights' BF16 values, where the article's recipe
rounds FP32 weights to TF32.

Autograd rounds a gradient to the dtype of its tensor, so a BF16 matrix
would get a BF16 gradient. `Linear` therefore returns the FP32 weight
gradient as the gradient of the matrix's FP32 master, which it receives but
does not read, as Megatron's `main_grad` does. `MasterAdamW` runs fused
AdamW on the masters, the table, the offsets and the gains, then rounds the
masters into the BF16 matrices. Plain `torch.autocast` with FP32 parameters
does not keep these gradients: every input and weight gradient of its linear
layers was a BF16 value, though stored in FP32.

Checks against float64 on the GPU:

- `Linear` alone, 8 × 64 rows, 128 inputs, 256 outputs, against float64
  products of the same BF16 operands: forward to 1.3 · 10⁻⁷ relative error,
  input and weight gradients to 2.1 · 10⁻⁴ with TF32 and 2–3 · 10⁻⁷ without.
  The weight gradient arrives in FP32 and is not BF16-representable.
- A model of width 32 with 4 blocks and `loops = 2` (10 visits) and random
  offsets and gains, against a float64 band-mask reference that rounds every
  product operand to BF16: the logits agree to 2.6 · 10⁻⁸ relative. Against
  the reference without rounding they differ by 2.3 · 10⁻³, the size of the
  BF16 rounding itself.
- `step` equals `forward` bit for bit within the window. Over 13 positions
  with a window of 5, it agrees with the rounded reference to 2–4 · 10⁻⁸ at
  the first 9 positions, then by 2 · 10⁻³ at position 9, fading to
  6 · 10⁻⁴: an operand that rounds to the other BF16 neighbour in one of the
  two. With `Linear` replaced by a float64 product, the same `step` agrees
  with the unrounded reference to 1.8 · 10⁻¹⁴.
- The gradients of the cross entropy that reach the optimizer (the 16
  masters, the table, the offsets and a gain) agree with the rounded
  reference's to 1.2 · 10⁻⁶ or better, all in FP32. These products are small
  and show no TF32 rounding; presumably cuBLAS chose non-tensor-core
  kernels for them.
- After an update, each BF16 matrix equals its master rounded to BF16.

## Running

```sh
cd experiments/capri_milli_v2
uv sync                                   # torch 2.15.0+cu134, the newest CUDA build
uv run capri_milli_v2.py | tee runs/LABEL.log
uv run ty check capri_milli_v2.py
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
| `mixed-10k-wsd` | As `fp32-10k-wsd`, in mixed precision with the masters in the optimizer (the current code) | 10,000 | 0 |
| `mixed-10k-wsd-2` | As `mixed-10k-wsd`, rerun with every graph already in the compile cache | 10,000 | 0 |
| `mixed-10k-wsd-l4-loops2` | As `fp32-10k-wsd-l4-loops2`, in mixed precision | 10,000 | 0 |

## Findings

Mixed precision changed the loss by no more than one seed does, and the time
per update by 5–8%:

| Run | Precision | Validation | Test | s, updates 1,000–10,000 |
| --- | --- | ---: | ---: | ---: |
| `fp32-10k-wsd` | FP32 | 1.5109 | 1.6939 | 27.1 |
| `mixed-10k-wsd` | mixed | 1.5012 | 1.6985 | 25.4 |
| `mixed-10k-wsd-2` | mixed | 1.5085 | 1.6809 | 25.5 |
| `fp32-10k-wsd-l4-loops2` | FP32 | 1.4622 | 1.6536 | 79.9 |
| `mixed-10k-wsd-l4-loops2` | mixed | 1.4647 | 1.6689 | 73.4 |

The two identical mixed runs differ by 0.007 on validation and 0.018 on
test, and two identical FP32 runs differed by 0.03 on test (below). The time
column starts at update 1,000 to leave out compilation. `mixed-10k-wsd` took
46.4 s in all because the validation graph compiled for the first time,
uncached, after update 250 (16 s); the rerun took 31.6 s, against 32.1 s
for `fp32-10k-wsd`.

Alternating 300-update rounds of the committed FP32 code and the mixed code in
one process (medians of seven rounds) gave 2.905 against 2.763 ms per update
at 2 blocks, and 8.489 against 7.943 ms at 4 blocks with `loops = 2`. A
profile of 100 updates at 2 blocks shows where the time goes:

| Kernels, ms per update | All | Matrix products | Inductor elementwise | Attention | AdamW |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 2.88 | 1.44 | 0.76 | 0.52 | 0.08 |
| Mixed | 2.75 | 1.15 | 0.90 | 0.51 | 0.10 |

The products are small (2,048 rows, 128 to 512 wide), so BF16 and TF32 save
only 0.29 ms on them, and the casts add 0.15 ms of elementwise work.
Attention and the elementwise work stay FP32 by design. The 1.46 ms of BF16
autocast (below) also ran attention, SiLU and the backward products in BF16.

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
