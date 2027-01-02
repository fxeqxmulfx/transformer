# Capri-Milli v7

**Capri-Milli v7 uses Norm-E.** The N-Hop Lookup model has 666,152 parameters.
It repeats the two middle layers of [v6](../capri_milli_v6) and feeds
both reads directly into the gate controller. Training draws one to five
passes per update for 30,000 updates. Inference defaults to **five passes**.

Norm-E keeps B3's direct gate inputs and adds per-head value RMSNorm, unit
directions for all 40 projection matrices' columns and eight gate gains.
The [three paired KL0 runs](#three-paired-kl0-runs-per-architecture)
gave Norm-E 122,878 correct predictions out of 122,880 (**99.9984%**) on
the same 40,960 questions at five passes. Five was the best depth for
each checkpoint in the [pass sweep](#how-many-passes-do-the-norm-e-checkpoints-need).
The [division experiment](#does-norm-e-transfer-to-modular-division)
gave B3 the higher mean at 160,000 updates. Limited model capacity is
one possible explanation for the difficult runs. We kept width and depth
fixed, so this comparison cannot isolate its effect.

The previous pass leaves four normalized writes. Each controller reads them
with its own learned query. With four prior weights of 1/√4 the total weight
is two. Both the controller and the gate use this scaled memory read.

```text
input = read(depthSources, depthQuery)
message = 2 · weighted_sum(softmax(memory · messageQuery / √128), memory)
hidden = narrow(concatenate(input, message))
forget, admit = split(gain · expand(hidden))
output = (1 − tanh(forget)) · input + tanh(admit) · message
```

The first pass uses the depth read directly. On later passes the gate adds
no normalization of its inputs or output. The embedding, Q, K and V per
head, and each Out and Down write receive RMSNorm. Norm-E initializes
the expansion gains to zero. The original B3 control passes projected
values directly into the attention sum and starts each controller's
output matrix at zero.

Every RMSNorm divides by √(mean of squares + ε) with ε = 10⁻⁵. The
checkpoints and results in this README were trained and measured with
ε = 2⁻²³ in the per-head norms of Q, K and V; the kernels use 10⁻⁵ there
since 2026-12-29.

Five passes compute 2 + 5 × 4 + 2 = 24 branch writes. Only the last
pass contributes its four middle-layer writes to the final depth read.
That read sees the embedding and 2 + 4 + 2 = 8 branch writes at every
pass count, so γ stays 1/√8. The recurrent read always sees four writes
from the preceding pass, keeping its multiplier at 2.

## What can we prove about the loop?

The [Lean model](../../src/Transformer/CapriMilli/V7.lean) uses real arithmetic.
Its [forward pass](../../src/Transformer/CapriMilli/V7/Replay.lean) counts
repetitions after the first pass, so five passes use `extra = 4`. With all
eight gains zero, every pass count produces the single-pass logits. With
arbitrary gains, [later tokens cannot affect earlier logits](../../src/Transformer/CapriMilli/V7/Causality.lean).
The [scaling proofs](../../src/Transformer/CapriMilli/V7/Scaling.lean) and
[geometry proofs](../../src/Transformer/CapriMilli/V7/Geometry.lean) separate
the fixed read coefficients from the length of the mixture.

The [division proofs](../../src/Transformer/CapriMilli/V7/Division.lean)
take the measured counts as inputs. At each of the five measured depths,
omitting seed 101 is the only single omission that reverses the pooled
lead. These proofs cover neither floating-point kernels nor optimization.

Run the checks from the repository root.

```sh
LAKE_ARTIFACT_CACHE=false lake build Transformer.CapriMilli.V7
LAKE_ARTIFACT_CACHE=false lake env lean scripts/CapriMilliV7Axioms.lean
```

## Train and use v7

Run in this directory with CUDA 13 and cuBLAS on device zero.
The single-model trainer keeps all 64 windows and all five training
depths. It allocates 2,677,806,240 bytes for Norm-E, or 2,692,551,840
with ordered reductions, plus CUDA and cuBLAS overhead. Inference sizes
the workspace for the requested depth and the classifier checks.
Frozen evaluation reuses forward storage after each tensor's last use.
Norm-E needs 148,583,264 bytes for two through ten passes including
classifier checks. The architecture study and division
binary retain the original full allocation.

During training the [workspace planner](src/workspace.rs) keeps every forward
value in place. An adjoint can reuse another adjoint's storage only after the last
command using any view of that reservation. The old two fixed arenas took
2 × 1,320,000,000 × 4 = 10,560,000,000 bytes. On the 4 GiB RTX 3050 Laptop
GPU the two-pass ordered gradient, AdamW moments and updated weights
matched separate arenas at nonzero gate gains. Checked training also
reproduced both checkpoint files across a restart. To repeat the checks,
run the following in this directory with CUDA on the library path.

```sh
cargo test --release --locked --lib live_adjoint_views -- --nocapture
cargo test --release --locked --lib frozen_plans -- --nocapture
cargo test --release --locked --lib frozen_logits -- --ignored --test-threads=1
cargo test --release --locked --lib -- --ignored --test-threads=1 compact_training_matches checked_column_training
```

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo build --release --locked
target/release/capri-milli-v7 train --seed 101 --kl0
target/release/capri-milli-v7 evaluate runs/v7-norm-e-kl0-seed-101
target/release/capri-milli-v7 evaluate runs/v7-norm-e-kl0-seed-101 --passes 7
target/release/capri-milli-v7 predict runs/v7-norm-e-kl0-seed-101 --tokens 5,0,6,1,7,2,8,3,9,4,65,10,6,11,9,12,7,13,5,14,8,66,12
```

The [optional NVFP4 experiment](#how-much-does-nvfp4-perturb-norm-e-training)
changes only the projection adjoints of Norm-E.

`train` runs a single v7 model. It defaults to seed 100 and saves under
`runs/v7-norm-e-seed-<seed>` or `runs/v7-norm-e-kl0-seed-<seed>` with
`--kl0` as in the paired study. The explicit `--normalize-projections`
option still selects Norm-E. Use `--original` to reproduce B3 under
`runs/v7-seed-<seed>` or `runs/v7-kl0-seed-<seed>`.
The file `model.txt` records the architecture, seed and
schedule length. Set `--updates` to change the full schedule. Use
`--stop-at 2500` to stop early and repeat the command without that option
to resume. The trainer saves weights, both AdamW moments and the curriculum
bound in `resume.bin` every 2,500 updates and at the requested stopping point.
At completion it writes `final.bin`. A matching completed run is left intact.

`evaluate` reports accuracy and the ten per-hop counts on the original 40,960
test questions. Both inference commands accept a directory containing
`final.bin` or the path to a weights file, including historical B3 checkpoints
such as `runs/lookup/v7-B3-seed-100/final.bin`. They accept `--passes` from 1
to 10. The loader identifies bare Norm-E weights by their eight extra
parameters. Keep `model.txt` and any study `scores.csv` beside older
weights. B3 and the value-only control have identical file sizes and
default to seven passes. Without metadata this size is treated as B3.

`predict` returns the highest-scoring letter index at the last input position.
Supply up to 144 unpadded token IDs. The first five pairs associate names
5–64 with letters 0–4. Each table starts with 65 and contains five name
pairs, in reverse table order. A question starts with 66 followed by the
name to look up. In the example, 12 maps to 7 and the answer for 7 is 2.

The [Rust interface](src/lib.rs) exposes `train`, `CapriMilliV7::load` and
`CapriMilliV7::with_passes`. Reuse the loaded model for `logits`, `predict`
or `evaluate` calls. The classifier scores the five answer letters using
the normalized embedding table.

### Using the existing B3 weights

For a local demonstration with the original study artifacts, load the
selected seed 105 checkpoint directly. It answered all 40,960 questions
on this fixed test at seven passes. This is the highest score in the
study, so use the [twelve-seed results](#is-the-b3-result-stable-across-training-seeds)
to assess typical B3 accuracy.

```sh
target/release/capri-milli-v7 evaluate runs/lookup/v7-B3-seed-105
target/release/capri-milli-v7 predict runs/lookup/v7-B3-seed-105/final.bin --tokens 5,0,6,1,7,2,8,3,9,4,65,10,6,11,9,12,7,13,5,14,8,66,12
```

At the B3 default of seven passes, `evaluate` reproduced the original per-hop
counts in `passes.csv` for all twelve frozen checkpoints (seeds 100–111).

### Standalone B3 training checks

Two additional training runs used the same 30,000-update schedule. These
reruns are separate from the twelve original B3 checkpoints. The table
gives accuracy on the 40,960 fixed questions in percent.

| Seed | Training | Final curriculum bound | 5 passes | 7 passes | 10 passes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100 | Restart after update 2,500 | 1 | 19.68 | 19.78 | 19.89 |
| 101 | Uninterrupted | 7 | 67.95 | 84.08 | 98.08 |

Seed 100 stayed near chance. Its validation counts already differed from
the original B3 run at update 250, before the restart. The two runs here
use different seeds and cannot isolate the effect of restarting. GPU
gradient accumulation uses atomic additions, so fixing the seed does
not fix the training trajectory.

At seven passes seed 101 answered all 32,768 questions of lengths one
through eight correctly. It answered 854 of 4,096 nine-hop and 818 of
4,096 ten-hop questions correctly. At ten passes those counts rose
to 4,096 and 3,315. The run made four mistakes on shorter questions.

Run the following in a fresh output directory for each seed.

```sh
target/release/capri-milli-v7 train --original --seed 100 --stop-at 2500
target/release/capri-milli-v7 train --original --seed 100
target/release/capri-milli-v7 train --original --seed 101
for seed in 100 101; do
    for passes in 5 7 10; do
        target/release/capri-milli-v7 evaluate "runs/v7-seed-$seed" --passes "$passes"
    done
done
```

## How much does NVFP4 perturb Norm-E training?

Use `train --nvfp4 weights` to fit only the scales of the effective
projection weights. The decoded policies round both operands in **both**
adjoints of every linear projection. This is an opt-in N-Hop experiment.
The five-letter classifier runs inside a separate loss kernel. Its
arithmetic, the batched attention products, the training forward pass,
nonlinear derivatives, FP32 accumulation, optimizer and inference are
unchanged. Each update runs a single backward pass. There is no reference
gradient or replay buffer in the trainer. Two additional
[integer policies](#can-the-input-adjoint-use-int8-tensor-cores)
use INT32 accumulation in GW. Choose `--nvfp4 integer` for four-bit
operands throughout the projection adjoints, or `--nvfp4 hybrid`
for eight-wide weights with INT8 incoming derivatives. To reduce the
error further, [spend more NVFP4 products](#how-much-can-extra-nvfp4-products-buy)
within the same backward pass. Both `--nvfp4 tight` and
`--nvfp4 triple` took 32.00 s for 250 updates. Both stayed below 1%
relative RMS on the frozen five-pass comparison.
The [nearest peak rule](#can-a-smaller-scale-improve-the-residual)
also takes three levels below 0.1% in this comparison.

### Which errors matter in this particular network?

One pass visits 4 × 6 = 24 linear projections. Each extra pass adds two
blocks of six and eight pairs of controller matrices. At five passes the
graph uses 24 + 4 × (12 + 16) = 136 projections from 40 distinct matrices.
The single-product policies use 272 backward products and 544 operand
draws. Many weights are shared. Reusing the same random rounding of a
weight would correlate its error with the derivatives that reach its
next occurrence.

To see why the error at a weight matters, write the forward product as
Y = XWᵀ and let G be the incoming derivative. The exact adjoints are GW
and GᵀX. For centered, independent operand errors U and V the input error
is UW + GV + UV. Conditioning on either error eliminates the three pairwise
cross terms. In particular

$$
\mathbb E\|GV\|_F^2 = \mathrm{tr}(G^\mathsf{T}G\,\mathbb E[VV^\mathsf{T}])
= \sum_i\|G_{:,i}\|^2\sum_j\mathrm{Var}(V_{ij})
$$

when errors in different rows of V are uncorrelated. Each error in a
128 × 128 weight matrix can therefore affect all 9,216 token rows.
Fitting 16,384 weight entries costs far less than fitting all
9,216 × 128 incoming derivatives. We minimize the unweighted sum of
block variances as a cheap approximation. The exact weights in this
formula and the remaining network Jacobians can both change the ranking.

For instance, Norm-E accumulates a column's weight derivative h across
all passes before differentiating the column normalization. For a raw
nonzero column w, set u = w/‖w‖. Its effective value is s·u, where s
includes the shape multiplier and any gate gain. Differentiating gives
s(h − u⟨u,h⟩)/‖w‖. The component parallel to u disappears from this
raw column gradient. For a gated expansion it still contributes to the
gain derivative. The diagnostic therefore reads **all 666,152 parameter
derivatives** after this operation and before rotary offset clipping
and AdamW. The [general variance identity](../../src/Transformer/CapriFourBit/GradientVariance.lean)
assumes centered errors on a fixed linear backward trajectory. The
empirical test below measures departures from the ordinary v7 gradient.
It does not establish exact unbiasedness under cuBLAS arithmetic.

### What runs on the GPU?

The [encoder](src/kernels/nvfp4.kernite) groups 16 consecutive entries
along the inner product axis. For strided operands one lane keeps all
16 entries of a column block in registers. Adjacent lanes read and
write adjacent columns. Contiguous blocks use half a warp each.
If M is the maximum absolute value of a nonzero operand, the tensor
multiplier is the larger of 2⁻¹⁰⁰ and 2^(⌊log₂ M⌋ − 10). Zero tensors
use the lower bound. Thus M divided by the multiplier is below 2,048,
within the E4M3 and E2M1 range 448 × 6. The first covering E4M3 factor
is rounded upward. A fitted block tests that factor and up to three
successors. For a magnitude x bracketed by l and h, the ideal probability
of rounding up is (x − l)/(h − l), with exact grid points kept fixed.
Multiplying the two squared errors by their probabilities and adding
gives (x − l)(h − x). The encoder minimizes this sum before drawing ranks.

| Option | Scale search |
| --- | --- |
| `--nvfp4 cover` | First covering factor everywhere |
| `--nvfp4 weights` | Four candidates for effective matrices in GW |
| `--nvfp4 fit` | Four candidates for every operand of GW and GᵀX |
| `--nvfp4 conditional` | Fit G and X as above, then exhaust covering scales for W using the realized G |

The [planner](src/nvfp4.rs) reuses maxima of immutable forward values
and of the same incoming derivative shared by two consecutive adjoints.
This reduces 544 peak reductions to 304 at five passes. Each occurrence
still gets separate counters. The key comes from the training seed and
absolute update in the existing input upload. A captured graph therefore
changes its draws on replay and resumes the same sequence from a checkpoint.
The 24-bit pseudorandom ranks and FP32 comparisons approximate ideal draws.

The RTX 3050 Laptop GPU runs **decoded NVFP4**. E2M1 and E4M3 have at
most two and four significant bits respectively. Their product needs
at most six. A power-of-two tensor multiplier changes only the exponent,
so BF16 stores the decoded values exactly in the tested range. cuBLAS
multiplies those BF16 operands with FP32 accumulation. The measured
times include conversion. Native Blackwell FP4 MMA performance remains
untested. The largest checked one-product plan uses 2,698,458,272 bytes.

### What changed at a fixed checkpoint?

Freeze the original KL0 seed 101 checkpoint at step 250. Use the next
64 training windows with the hop bound set to five, ten training
questions per window, and 32 paired rounding draws. The reference uses
the same saved forward values and ordinary v7 products. For reference
gradient g the relative RMS is √(mean ‖ĝ − g‖²)/‖g‖. The two single-adjoint
rows are diagnostic ablations. Later errors depend on earlier draws, so
the two squared errors need not add to the joint measurement.

| Rounded products | One pass | Five passes |
| --- | ---: | ---: |
| GW only, cover | 8.407% | 8.092% |
| GᵀX only, cover | 2.963% | 2.641% |
| Both, cover | 8.943% | 8.538% |
| Both, weights | 8.680% | 8.287% |
| Both, fit | 8.575% | 8.186% |

At five passes, fitting only projection weights reduced mean squared
error by 1 − (0.082866/0.085381)² ≈ 5.8%. Full fitting saved 8.1%.
The cheaper search captured about 72% of the measured reduction.
The relative errors of the three sample means were 1.55%, 1.51% and
1.50%. The estimated sampling errors were 1.51%, 1.46% and 1.45%,
computed as √((RMS² − mean_error²)/31) under independent sampling.
A small systematic bias could be hidden by sampling noise.

For each draw, subtract the weights policy's squared error from cover's
and divide by ‖g‖². At five passes the average of these paired differences
was 0.00042310, with an estimated standard error of 0.00005451 from the
sample standard deviation divided by √32. This uncertainty describes the
rounding draws at one frozen model and batch. It excludes variation across
training seeds, batches and checkpoints.

### Does it train faster?

Keep the 30,000-update schedule, seed 101, KL0 checks, 64 windows and
the original curriculum. Time the first 250 updates of each method once,
including the scheduled 512-question check. The training timer starts
after graph capture. The four runs on the same laptop GPU gave

| Mode | Seconds | Correct at bound zero out of 512 |
| --- | ---: | ---: |
| Ordinary v7 | 23.60 | 90 |
| NVFP4 weights | 29.15 | 101 |
| NVFP4 cover | 29.18 | 104 |
| NVFP4 fit | 34.34 | 99 |

The weights search took essentially the same time as cover, with lower
gradient error. It took 29.15/23.60 − 1 ≈ 23.5% longer than ordinary v7.
For a decoded NVFP4 experiment, start with `--nvfp4 weights`. The original
mode remains the default. None of the runs advanced the curriculum by
this point. These short runs measure cost and check the implementation.
They cannot rank convergence or final lookup accuracy.

Run the following in Bash from `experiments/capri_milli_v7`. The dispersion
test reads the original run's 250-step checkpoint. Use separate directories
for longer runs. A saved manifest rejects a change of rounding policy on
resume. The ordered restart test compares both checkpoint files byte for
byte and audits the reloaded classifier.

```bash
set -e
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo build --release --locked
for policy in original weights cover fit; do
  options=()
  if [[ $policy != original ]]; then options+=(--nvfp4 "$policy"); fi
  target/release/capri-milli-v7 train --kl0 --seed 101 --updates 30000 \
    --stop-at 250 --save "runs/nvfp4-v7/$policy" "${options[@]}"
done
cargo test --release --locked --lib nvfp4::study -- --include-ignored --test-threads=1 --nocapture
```

### Can we keep the same draws and skip the transpose?

For an entry at row r and column c of a matrix of width C, the old
16 × 8 shared tile assigned counter
128(⌊r/16⌋ C/8 + ⌊c/8⌋) + 16(c mod 8) + (r mod 16).
Collecting terms gives 16(⌊r/16⌋ C + c) + (r mod 16). The new column
kernel uses the parenthesized index for its thread and visits all
16 remainders in order. Its binary tree adds the same adjacent pairs
as the four shuffle stages. Both layouts find E2M1 neighbors by
comparisons with exact multiples of the scale.

To round a peak up to the E4M3 grid, multiply by the FP32 reciprocal
of six. Its relative error is +2⁻²⁵. At a grid point s, multiplying
6s by this reciprocal rounds back to s because the excess is less
than half an upward FP32 spacing. A normal FP32 peak immediately
above 6s is at least 2⁻²⁴ higher in relative terms. Its product is
strictly above the rounding midpoint at s, even when s is a power
of two. Monotonicity covers all other peaks. The minimum scale handles
zero and tiny inputs. Division by the grid spacing now reflects the
exponent of an exact power of two. The CUDA codebook test includes
each reachable unit-tensor boundary and its two FP32 neighbors.

Use the preceding 250-step commands with a fresh output directory.
Compare each `resume.bin` with the corresponding file from commit
`49b00f2c1` using `cmp`. On the same RTX 3050 Laptop all three files
matched byte for byte, including both AdamW moments. In one run each,
cover took 26.52 s, weights 26.49 s and fit 27.77 s. Repeating weights
gave 26.57 s. Two interleaved reruns of the old weights binary took
29.17 and 29.21 s. The means give 1 − 26.53/29.19 ≈ 9.1% less time.
These times include KL0 and validation. The ordinary trainer still
finished faster in the earlier comparison.

### Can we optimize the product with a single multiplication?

Freeze the current input derivative G, effective weights W and the
actual NVFP4 draw H of G. Write V for the rounding error of W. The
new scale rule can now depend on H. In exact arithmetic with fresh,
conditionally centered weight errors, the error in the input adjoint is

$$
H(W+V)-GW=(H-G)W+HV.
$$

Given H, the first term is constant and the second has mean zero.
Squaring and taking conditional expectations therefore leaves

$$
\|(H-G)W\|_F^2+
\sum_{r,j}\sum_{i,k}H_{ri}H_{rk}\,
  \mathbb E[V_{ij}V_{kj}\mid H].
$$

If errors in different rows of the same column are conditionally
uncorrelated, the terms with i ≠ k vanish. For an entry of magnitude
x between adjacent endpoints l and h, the variance is (x − l)(h − x).
Thus each 16-entry weight block in column j can independently minimize

$$
\sum_{i\text{ in block}} d_i(x_{ij}-l_{ij})(h_{ij}-x_{ij}),
\qquad d_i=\sum_r H_{ri}^2 .
$$

[The kernel](src/kernels/conditional.kernite) reads H from the decoded
operand already used by the multiplication. It reduces the column
energies in fixed order. Starting with the first covering E4M3 factor,
it evaluates successors through the first scale s ≥ 2 max x or the
largest representable factor. Beyond that point all magnitudes are
in [0, s/2], where the contribution d x (s/2 − x) is nondecreasing.
This covers the minimum over all nonclipping E4M3 scales at fixed tensor
multiplier. The [independent test](src/nvfp4/conditional_tests.rs)
enumerates all 126 positive factors and checks every sampled value
on three matrix shapes, including columns with zero energy.

This optimum concerns the conditional local squared error in GW
under the stated assumptions. It fixes the draw H, ignores downstream
Jacobians and uses FP32 costs on the device. For example, on the
same frozen model and batch, `conditional` gave 8.093% relative RMS
at one pass and 7.640% at five. Compared with `fit` the five-pass
mean squared error fell by 1 − (0.076397/0.081864)² ≈ 12.9%.
The training run took 27.59 s for 250 steps, versus 27.27 s for
`fit`. Each used 272 projection products at five passes. Run the
preceding training command with `--nvfp4 conditional` and a fresh
directory, then run the `nvfp4::` test command below.

### Can the input adjoint use INT8 Tensor Cores?

Kang et al., [Integer-Exact Microscaling](https://arxiv.org/abs/2611.00486),
§ “The format family”, study inference with quantized weights. For
Milli v7 we apply the integer factorization to **GW in training**.
At five passes this replaces 136 products. The other 136 products
GᵀX contract over 9,216 tokens and retain the decoded cover policy.
All policies leave the same forward arithmetic in place.

Doubling the positive E2M1 magnitudes gives 1, 2, 3, 4, 6, 8 and 12.
An integer block multiplier m from 1 to 10 keeps every signed code
within 120. In [the packing kernels](src/kernels/microscaling.kernite)
one base covers the whole effective weight matrix and one base covers
each row of G. For a tensor with peak M, set its tensor multiplier
T to max(2⁻¹⁰⁰, 2^(⌊log₂ M⌋ − 9)), using the floor for zero.
Choose the smallest power of two β at least T/1024 with 120β covering
the relevant peak. This always works by β = 16T since M < 1024T.
The corresponding E4M3 factor 2mβ/T is between 1/512 and 320.
It is exact because m ≤ 10 has at most four significant bits and
the smallest base gives integer multiples of 1/512.

* `integer` uses 16-wide blocks for both operands. The restricted
  factors form a subset of the NVFP4 grid. For G use the smallest
  covering multiplier. For W minimize the sum of ideal stochastic
  rounding variances over **all** covering multipliers at this base.
* `hybrid` uses the paper's eight-wide W4A8 design for GW. Each group
  of eight weights chooses its own multiplier. The incoming derivative
  rounds between adjacent integers in units of its row base. This
  changes both the block width and the precision of G relative to
  `integer`. It is a mixed-format experiment.

The base choices and stochastic rounding adapt the inference method
to changing operands. Both modes materialize signed bytes for the
current product. The [matrix kernel](src/kernels/integer_projection.kernite)
uses signed integer matrix instructions, then multiplies each output by
the two bases and adds any existing derivative. At most 256 terms give
an absolute sum bounded by 256 × 120² = 3,686,400 < 2²⁴. The dot product
fits in INT32 and converts exactly to FP32. This exactness concerns
the sampled operands. Rounding still perturbs the original gradient.
The [scalar check](src/nvfp4/integer_tests.rs) verifies each packed
byte and every output with and without accumulation for 64 × 256,
128 × 128 and 256 × 64 projections.

The following comparison uses the same frozen checkpoint, 32 draws,
and separate timed training runs as above. Each time includes the
first 250 checked updates. The first three rows use the faster encoder.
The original timing column predates specialization of the recurrent
reads. All policies share the same read kernels within each column.

| Backward policy | One pass RMS | Five passes RMS | Before read specialization (s) | Current (s) |
| --- | ---: | ---: | ---: | ---: |
| cover | 8.943% | 8.538% | 26.52 | 26.15 |
| weights | 8.680% | 8.287% | 26.49 | 25.91 |
| fit | 8.575% | 8.186% | 27.77 | 27.27 |
| integer | 8.818% | 8.389% | 26.11 | 25.51 |
| hybrid | 7.359% | 7.113% | 26.10 | 25.48 |
| Ordinary reference | — | — | 23.60 | 22.98 |

For hybrid the five-pass mean squared error fell by
1 − (0.071127/0.082866)² ≈ 26.3% relative to weights. Relative to
cover, the paired decrease was 0.00223072 with standard error
0.00006301. The norm of the hybrid mean error was 1.265% of the
reference norm and the estimated sampling error was 1.257%.
These draws cannot resolve a small bias. Before read specialization,
repeating integer and hybrid gave 26.18 and 26.14 s. Each reproduced
its first checkpoint byte for byte. The current column contains one
run per mode. Comparing `resume.bin` with `cmp` against the corresponding
run before specialization gave byte identity in all six rows.
The two integer modes are too close to rank by time. Both still took
about 11% longer than ordinary training on this GPU. No full-schedule
convergence comparison was run.

Run after creating the original checkpoint in the preceding example.
The checked restart test compares both AdamW moments and the model
weights for weights, integer and hybrid.

```bash
set -e
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo build --release --locked
for policy in integer hybrid; do
  target/release/capri-milli-v7 train --kl0 --seed 101 --updates 30000 \
    --stop-at 250 --save "runs/nvfp4-v7/$policy" --nvfp4 "$policy"
done
cargo test --release --locked --lib nvfp4:: -- --include-ignored --test-threads=1 --nocapture
```

### How much can extra NVFP4 products buy?

At the same frozen checkpoint and batch, what if a second four-bit
operand represents only what the first one missed? The following
rows use the same seeds, 32 draws and reference as the preceding
diagnostic. Each time is a separate run of the first 250 checked
updates on the RTX 3050 Laptop, including validation, excluding
graph setup. Products count only the 136 pairs of projection
adjoints at five passes. Each product uses two NVFP4 operands
decoded to BF16. More products also mean more operand storage.

| Policy | GW + GᵀX per projection | Products | One pass RMS | Five passes RMS | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary BF16 | 1 + 1 | 272 | — | — | 22.98 |
| fit | 1 + 1 | 272 | 8.575% | 8.186% | 27.27 |
| conditional | 1 + 1 | 272 | 8.093% | 7.640% | 27.59 |
| residual | 2 + 1 | 408 | 4.585% | 4.028% | 28.85 |
| triple | 3 + 3 | 816 | 1.008% | 0.950% | 32.00 |
| expanded | 4 + 4 | 1,088 | 0.884% | 0.844% | 34.13 |
| three-levels | 6 + 6 | 1,632 | 0.148% | 0.141% | 40.42 |
| four-levels | 10 + 10 | 2,720 | 0.102% | 0.100% | 51.30 |
| aligned | 10 + 10 | 2,720 | 0.0525% | 0.0465% | 51.20 |

Relative to fit, triple reduced five-pass mean squared error by
1 − (0.009500/0.081864)² ≈ 98.65% at 32.00/27.27 − 1 ≈ 17.3% more time.
The largest four-level training plan used 2,730,308,768 bytes.
The short runs establish cost and error at this checkpoint. They
do not establish improved convergence or a global optimum.

#### Why does the third product include the cross term?

Write A and B for the two operands of either adjoint, including
the appropriate transpose. With the forward values and current
backward state fixed, take nearest NVFP4 values A₀ and B₀. Define
the remainders R = A − A₀ and S = B − B₀. Write Q for a fresh,
conditionally unbiased NVFP4 draw. In exact arithmetic the
[three-product estimator](src/nvfp4/residual.rs) is

$$
A_0B_0+A_0 Q(S)+Q(R)Q(B).
$$

The two factors of the last product use independent ideal draws.
Hence the conditional mean is A₀B₀ + A₀S + RB = AB.
Using B₀ in the last product would lose RS. The expanded policy
instead multiplies both two-term sums (A₀ + Q(R))(B₀ + Q(S))
using all four products. The cheaper residual policy keeps fit
for GᵀX and uses H W₀ + H Q(W − W₀) in GW, where H is one draw
of G with the fit rule. Each policy uses one reverse traversal.

#### How far can the expansion go?

At depth p, write R₀ = A and successively remove nearest digits
Aᵢ from Rᵢ, leaving Rᵢ₊₁ = Rᵢ − Aᵢ. Stop after p − 1 digits
and set Aₚ₋₁ = Rₚ₋₁ for the algebra only. Use the same construction
for B with remainders Sⱼ. For i < p − 1 multiply Aᵢ by the first
p − 1 − i digits of B and one fresh draw of the remaining tail.
The last row uses Q(Rₚ₋₁)Q(B). Thus each row has conditional mean
AᵢB and the product count is p + (p − 1) + … + 1 = p(p + 1)/2.
For three levels, for instance, the terms are

$$
A_0B_0+A_0B_1+A_0Q(S_2)+A_1B_0+A_1Q(S_1)+Q(R_2)Q(B).
$$

The [encoder](src/kernels/residual.kernite) keeps the same tensor
multiplier at every level and chooses a fresh covering scale for each
16-entry remainder block. Zero belongs to the grid, so nearest rounding
cannot increase any remaining magnitude. For a block with peak M,
the desired scale is M/6. In the normal E4M3 range, the next grid
point is at most 9/8 times as large. The largest gap between E2M1
values is twice the scale. Nearest rounding leaves a remainder at
most half that gap, hence at most ρM with ρ = 3/16. Below the normal
range the spacing δ is the tensor multiplier divided by 512. Including
this floor gives Mᵢ₊₁ ≤ ρMᵢ + δ, hence
Mᵢ ≤ ρⁱM₀ + δ(1 − ρⁱ)/(1 − ρ).

For a quantitative bound let Eⱼ = Q(Sⱼ) − Sⱼ and F = Q(Rₚ₋₁) − Rₚ₋₁.
Subtracting AB gives the exact error

$$
\sum_{i=0}^{p-1} A_i E_{p-1-i} + F B + F E_0.
$$

With independent centered draws the cross terms vanish in expected
squared Frobenius norm. Even the two terms sharing E₀ are orthogonal
in expectation by conditioning on E₀ and averaging F. The terms sharing
F cancel by averaging E₀. Suppose all nonzero blocks stay in the normal
range and draws are independent across entries. For A of shape m × k
and B of shape k × n with absolute maxima M and N, respectively,

$$
\mathbb E\|\widehat C-AB\|_F^2
\le mnk M^2 N^2 \rho^{2p}
\left((p-1)(1+\rho)^2+2+\rho^2\right).
$$

Indeed a draw on an interval of length at most twice the scale has
standard deviation at most the scale. Thus F and Eⱼ have entrywise
standard deviations at most ρᵖM and ρʲ⁺¹N. Each deterministic digit
has magnitude at most (1 + ρ)ρⁱM by subtracting successive remainders.
That gives the first p − 1 terms in parentheses. The final remainder
has magnitude at most ρᵖ⁻¹M, giving one unit, FB gives another, and
FE₀ contributes ρ². Each output sums k uncorrelated terms and there
are mn outputs. When the scale floor is active use the additive
recurrence above in place of geometric decay.

This is a local bound. With a fixed forward trajectory and linear
reverse maps, the [full-gradient identity](../../src/Transformer/CapriFourBit/GradientVariance.lean)
adds the mean squares **after** each error passes through the remaining
Jacobians. Conditional centering suffices for the ideal mean to follow
that fixed trajectory. The identity does not remove forward error,
rounding of accumulators or nonlinear optimizer operations. Nor do
disjoint counters prove independence of pseudorandom values.

#### What would imply an unbiased full gradient?

Fix the batch, parameters and pass count. Let the exact real-valued
network at a differentiable point have reverse states $s_t$ with
$s_{t+1}=J_t s_t$. Include all live derivatives and accumulated
parameter contributions in each state. Let $P$ read out the final
parameter gradient. The saved numerical forward values define different
linear maps $K_t$ when treated as constants in exact arithmetic.
For the actual reverse computation define
$b_t=\mathbb E[\hat s_{t+1}-K_t\hat s_t\mid\mathcal F_t]$,
where the history includes the incoming derivative and all earlier draws.
Write $e_t=\mathbb E[\hat s_t]-s_t$. Taking expectations gives

$$
e_{t+1}=K_t e_t+(K_t-J_t)s_t+\mathbb E b_t.
$$

Set $D_T=P$ and $D_t=D_{t+1}K_t$. Multiplying by $D_{t+1}$
and summing cancels every intermediate $D_te_t$. The triangle
inequality then gives

$$
\|\mathbb E\hat g-\nabla L(W)\|
\le \|D_0 e_0\|+
\sum_{t=0}^{T-1}\left(
\|D_{t+1}(K_t-J_t)s_t\|+\|D_{t+1}\mathbb E b_t\|
\right).
$$

Dependence of the incoming derivative on earlier draws is allowed.
With exact starting derivatives and exact forward values, conditionally
centered local errors suffice. With a rounded forward pass, even perfect
conditional centering leaves the first two contributions uncontrolled.
This bound identifies the missing terms. The measurements below do
not evaluate them against a real-arithmetic oracle.

#### Does the mean still differ from ordinary v7?

The ordinary projection path requests fast BF16 products. The
`aligned` encoder rounds the saved X and effective W to BF16 in
registers before extracting four NVFP4 levels. This changes the
fixed maps in the preceding calculation. It keeps the ideal conditional
mean linear in the incoming G. Rounding G to BF16 before the expansion
would break that property. The trainer never computes a second gradient.

For a fixed ordinary v7 gradient $g_{v7}$ define
$z_i=(\hat g_i-g_{v7})/\|g_{v7}\|$. The squared norm of a sample
mean includes noise from each draw paired with itself. Remove those
diagonal terms to obtain the [estimate](src/nvfp4/bias.rs)

$$
U=\frac{\|\sum_i z_i\|^2-\sum_i\|z_i\|^2}{n(n-1)}.
$$

Under independent identically distributed draws every remaining
inner product has expectation $\|\mathbb E z_i\|^2$. The estimate
can be negative. Its square root, when defined, is a descriptive
magnitude. For leave-one-out estimates $U_{-i}$ the reported jackknife
standard error of U is $\sqrt{(n-1)\sum_i(U_{-i}-U)^2/n}$.
Noise RMS is the square root of the difference between the mean
squared norm and U.

Take three successive batches starting with the one above, each
with hop bound five and five passes. Keep step 250 fixed. Use 32
paired draws per batch, with draw indices 0–31, 32–63 and 64–95.
The uncertainties describe variation across draws at a single batch.

| Batch | Policy | U × 10⁹ | Standard error × 10⁹ | √U | Noise RMS | Total RMS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | four-levels | 966.72 | 2.30 | 0.0983% | 0.0164% | 0.0997% |
| 0 | aligned | 193.80 | 0.68 | 0.0440% | 0.0149% | 0.0465% |
| 1 | four-levels | 1,105.73 | 3.23 | 0.1052% | 0.0176% | 0.1066% |
| 1 | aligned | 210.75 | 1.19 | 0.0459% | 0.0159% | 0.0486% |
| 2 | four-levels | 1,079.83 | 2.47 | 0.1039% | 0.0176% | 0.1054% |
| 2 | aligned | 236.66 | 1.90 | 0.0486% | 0.0157% | 0.0511% |

Most remaining error in these runs is systematic relative to the
ordinary v7 computation. Even eliminating the measured noise at the
same mean would only take batch 0 from 0.0465% to 0.0440%. In a
[diagnostic](src/kernels/reference_operand.kernite) rounding only G
to BF16 gave 0.0978% for √U and 0.0323% noise RMS on batch 0. Rounding
both G and the saved operands gave 0.0286% and 0.0318% respectively,
with total RMS 0.0427%. This last comparison improves agreement with
the numerical reference at the cost of a nonlinear reverse step.

Use the original step-250 checkpoint from the earlier example and fresh
output directories for the training runs. The tests also check the
digit pairs and counts, rounding against explicit codebooks, and
restart equivalence of weights and both AdamW moments.

```bash
set -e
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo build --release --locked
for policy in conditional residual triple expanded three-levels four-levels aligned; do
  target/release/capri-milli-v7 train --kl0 --seed 101 --updates 30000 \
    --stop-at 250 --save "runs/nvfp4-variance/$policy" --nvfp4 "$policy"
done
cargo test --release --locked --lib nvfp4:: -- --include-ignored --test-threads=1 --nocapture
```

### Can a smaller scale improve the residual?

Consider a 16-entry block whose largest magnitude is 49. At unit tensor
multiplier the first covering scale is 9, so its largest digit is 54.
The next residual has magnitude 5 at this coordinate. A scale of 8
would leave only 1. A stochastic draw between neighboring grid points
needs coverage to have mean 49. A deterministic digit can undershoot
because the next level keeps the signed remainder.

For each deterministic digit [choose](src/kernels/residual.kernite)
the positive E4M3 scale s minimizing |M − 6s| for the current block
maximum M. If a and b bracket M/6, scales below a or above b cannot
improve this objective. Compare M with 3(a + b), choosing b at a tie.
Look up the spacing just below b to handle powers of two. Stochastic
draws still use the first covering scale, including every sampled tail.
This minimizes the error of the top grid endpoint. The other 15
coordinates could favor different scales.

For normal scale factors, b/a ≤ 9/8. At the midpoint the ratios
|M − 6s|/M attain their worst case (b − a)/(a + b) ≤ 1/17.
Inside the grid each digit is at most s from its input, and
s/M ≤ b/(3(a + b)) ≤ 3/17. Thus the residual peak is bounded
by **3M/17**. The block starting with 51 and 45 attains the bound.
At 51 the tie selects 9. The next entry 45 is halfway between 36
and 54, leaving magnitude 9 = 3 × 51/17.

At level i let the tensor multiplier be Tᵢ = T₀/4ⁱ and its minimum
scale δᵢ = Tᵢ/512. Below the normal range the adjacent scales differ
by δᵢ. The top endpoint error is at most 3δᵢ between these scales.
If M < 6δᵢ the smallest scale covers the block with digit error
at most δᵢ. With r = 3/17 this gives

$$
M_{i+1} \le \max(r M_i,3\delta_i),\qquad
M_i \le \max(r^i M_0,3\delta_{i-1})\quad (i\ge 1).
$$

The second bound follows by induction since r < 1/4. The initial peak
is at most 2048 T₀, including possible rounding up to a power of two
in BF16. Each subsequent peak divided by its new multiplier is at
most max(4r × 2048, 12/512) < 2048. This stays within 448 × 6 without
another tensor reduction. All bounds assume finite operands in range.

For the local variance bound above, keep γ = 3/16 for the stochastic
draws and use r for deterministic remainders. In the normal range
the standard deviation of a draw error at depth j is now bounded by
γrʲ times the initial peak. Substituting this and the digit bound
(1 + r)rⁱM into the same orthogonal sum gives

$$
\mathbb E\|\widehat C-AB\|_F^2
\le mnk M^2N^2 \gamma^2 r^{2p-2}
\left((p-1)(1+r)^2+2+\gamma^2\right).
$$

At p = 3 the ratio of the new and old upper bounds is
(r/γ)⁴ × (2(1 + r)² + 2 + γ²)/(2(1 + γ)² + 2 + γ²) ≈ 0.776.
This comparison of upper bounds alone cannot rank empirical errors.

#### Where should the next product go?

An error in GW continues into earlier layers. An error in GᵀX
enters the accumulated parameter gradient. The tapered policy tries
an extra level only for GW. The following runs share the step-250
reference, batch 0, five passes and 32 draws described above. The new
policies all align saved operands to BF16. The tight and tapered
policies keep G linear in the ideal conditional mean. The matched
policies round G to BF16 before splitting it and therefore target
the numerical v7 product with a nonlinear reverse step.

| Policy | Levels GW + GᵀX | Products | Relative RMS | Noise RMS | 250 updates (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| triple | 2 + 2 | 816 | 0.9500% | — | 32.00 |
| tight | 2 + 2 | 816 | 0.8397% | 0.8376% | 32.00 |
| tapered | 3 + 2 | 1,224 | 0.2855% | 0.2821% | — |
| tight-three | 3 + 3 | 1,632 | 0.0892% | 0.0779% | 40.52 |
| four-levels | 4 + 4 | 2,720 | 0.0997% | 0.0164% | 51.30 |
| aligned | 4 + 4 | 2,720 | 0.0465% | 0.0149% | 51.20 |
| tight-four | 4 + 4 | 2,720 | 0.0461% | 0.0134% | — |
| matched | 4 + 4 | 2,720 | 0.0422% | 0.0310% | — |
| matched-five | 5 + 5 | 4,080 | 0.0359% | 0.0267% | 64.91 |

Times are single runs on the same RTX 3050 Laptop with the earlier
controls. A dash denotes an unreported measurement. Against four-levels,
tight-three used 1 − 1632/2720 = 40% fewer products and took
1 − 40.52/51.30 ≈ 21% less time. This comparison changes both the scale
rule and the precision of the saved operands. The aligned and tight-four
rows isolate the scale changes at equal depth up to the random streams.
In particular, most of the improvement over four-levels was already
possible at that depth by matching saved operands to the forward pass.

Repeat on the same three batches used for aligned. Each entry below
reports the relative RMS followed by the off-diagonal estimate √U
of the relative mean shift. Use the same 32 draw keys within each
batch. All three matched-five estimates remain positive even after
subtracting twice their jackknife standard error from U. For instance,
on batch 0 the estimate is 57.59 × 10⁻⁹ with standard error 0.61 × 10⁻⁹.
These are empirical comparisons to the ordinary v7 computation.

| Batch | tight-three RMS | tight-three √U | matched-five RMS | matched-five √U |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0892% | 0.0433% | 0.0359% | 0.0240% |
| 1 | 0.0934% | 0.0465% | 0.0378% | 0.0256% |
| 2 | 0.0954% | 0.0480% | 0.0382% | 0.0258% |

The [transition diagnostic](src/kernels/reference_operand.kernite)
also tried replacing the BF16 step at a midpoint by a linear ramp in G.
With four levels in both adjoints, ramp widths of 1/2, 1/4, 1/8 and 1/16
of a BF16 interval gave 0.0412%, 0.0400%, 0.0408% and 0.0416% RMS on
batch 0. Narrowing the ramp reduced the estimated mean shift and
increased noise. These values use a separate diagnostic copy of G.

The [counter check](src/nvfp4/residual_tests.rs) covers all pass counts.
At five passes each of the 272 adjoints in the new policies reserves
six slots of 9,216 × 256 counters,
enough for one left draw and five right draws. The total fits in 32 bits.
The largest plan here uses 2,740,925,600 bytes. The tests also compare
against explicit codebooks and probe both sides of every reachable
midpoint between successive peak scales at unit tensor multiplier.

Run from the experiment directory with the original step-250 checkpoint
and fresh output directories. Other policies can use the same schedule.

```bash
set -e
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo build --release --locked
for policy in tight tight-three matched-five; do
  target/release/capri-milli-v7 train --kl0 --seed 101 --updates 30000 \
    --stop-at 250 --save "runs/nvfp4-digits/$policy" --nvfp4 "$policy"
done
cargo test --release --locked --lib nvfp4:: -- --include-ignored --test-threads=1 --nocapture
```

### How closely can a continuous map follow BF16 rounding?

Just below a BF16 midpoint, rounding G gives the lower neighbor.
Just above it, the result jumps by one full interval. A small incoming
gradient error can therefore change the product by much more than the
size of that error. Can we follow the BF16 rule while limiting this
amplification?

Consider two adjacent finite BF16 magnitudes a and b. Write h = b − a
for their spacing and m for their midpoint. For a slope limit k ≥ 1,
use the following map on the magnitude and restore the sign afterwards.

$$
f_k(x)=\min\{b,\max\{a,m+k(x-m)\}\}.
$$

This is constant away from an interval of width h/k around m. The
pieces agree at each endpoint, so the entire map is k-Lipschitz.
In particular, an incoming perturbation of Frobenius norm ε can
change the transformed G by at most kε. This bound applies before
NVFP4 sampling.

There is a precise local optimum here. Assume uniform input within
one interval and minimize squared distance to nearest BF16 rounding
over **all** k-Lipschitz scalar functions. Pair m − t with m + t
for 0 < t ≤ h/2. The two targets are h apart, while any admissible
function's outputs differ by at most 2kt. The two absolute errors
u and v must sum to at least max(0, h − 2kt). The identity
$2(u^2+v^2)=(u+v)^2+(u-v)^2$ bounds the sum of their squares
below by half the square of that gap. The ramp attains this bound
for each pair by splitting the gap equally. Integrating,
the minimum mean squared error is

$$
\frac{1}{h}\int_0^{h/(2k)}\frac{(h-2kt)^2}{2}\,dt
=\frac{h^2}{12k}.
$$

There is also a cost relative to leaving G linear. The largest
displacement from x occurs at a ramp endpoint and equals
(1 − 1/k)h/2. For normal BF16 intervals, h ≤ |x|/128. Thus this
deterministic contribution to the input adjoint has norm at most
$(1-1/k)\|G\|_F\|W\|_2/256$ for fixed W, by submultiplicativity.
For the weight adjoint replace W by X. Tiny values require the
absolute spacing bound. These bounds leave the optimal training
slope and the mean shift of the full gradient open. Actual input
fractions can have mass at the midpoint.

To see how this enters the [full-gradient bound](#what-would-imply-an-unbiased-full-gradient),
split the reverse graph into cuts with one adjoint per cut. At cut t
write $B_t$ for the fixed right operand and $I_t$ for insertion of
the product into the reverse state. Let $G_t$ be the actual incoming
derivative, including all earlier randomness. With ideal conditionally
centered digit draws and exact accumulation, the drift relative to the
linear rule at an input adjoint is
$b_t=I_t((f_k(G_t)-G_t)B_t)$. Transpose the first factor at a weight
adjoint. For normal spacing and zero entries, the ramp's contribution
to the gradient mean is bounded by

$$
\left\|\sum_{t\in\mathcal P} D_{t+1}\mathbb E b_t\right\|
\le \frac{1-1/k}{256}\sum_{t\in\mathcal P}
\|D_{t+1}I_t\|_{F\to 2}\,\|B_t\|_2\,\mathbb E\|G_t\|_F .
$$

Here $\mathcal P$ contains the modified adjoints. Apply the triangle
inequality to the sum, move each norm inside the expectation as an
upper bound and use the operator norm from the product to the final
gradient. This accounts for feedback through reused weights.
Forward errors and finite arithmetic remain separate. We have not
measured these propagation norms.

The [fused encoder](src/kernels/residual.kernite) reads the low 16
bits of each FP32 magnitude as a fraction q in units of 1/65536.
It replaces q by kq − (k − 1)32768 clipped to [0, 65536]. Adding
65536 to the truncated bit pattern carries into the next BF16 value.
This needs no new gradient buffer. The [codebook test](src/nvfp4/residual_tests.rs)
compares the emitted row and column digits against the arithmetic
ramp for all 65,536 fractions in both signs below 2.

Use the same three frozen batches and paired draw keys. The
`smooth` policy uses k = 4, selected on batch 0, with four levels
per adjoint. The `smooth-tapered` policy tries a narrower transition
(k = 8) with an extra level for GW only. Both use BF16 saved operands.
The second comparison changes depth and slope together.

| Batch | smooth RMS | smooth √U | smooth-tapered RMS | smooth-tapered √U |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0400% | 0.0351% | 0.0400% | 0.0359% |
| 1 | 0.0446% | 0.0394% | 0.0436% | 0.0397% |
| 2 | 0.0451% | 0.0401% | 0.0424% | 0.0383% |

At the same 2,720 products, smooth reduced RMS relative to aligned
on all three batches. The mean shift and noise can move in opposite
directions. On batch 0 changing from tight-four to smooth took √U
from 0.0441% to 0.0351% while noise RMS rose from 0.0134% to 0.0194%.
The extra 680 products in smooth-tapered had little effect on that
batch. On the other two batches this policy remained less accurate
than matched-five with 4,080 products.

Use `smooth-tapered` and `smooth` as the two policy names in the
preceding training loop. The CUDA tests in that example include
`compare_smooth_gradients` and `smooth_operands_match_arithmetic_ramps`.

#### Which policy fits the budget?

Give each batch equal weight after dividing errors by its own ordinary
v7 gradient norm. The pooled RMS is the square root of the average of
the three squared RMS values. The mean shift column takes the square
root of the average of the three U estimates. This keeps shifts on
different batches from canceling. The timing column comes from
separate checked 250-update training runs on the RTX 3050 Laptop.
The ordinary BF16 baseline took 22.98 s.

| Policy | Products at five passes | Pooled RMS | Mean shift | Seconds |
| --- | ---: | ---: | ---: | ---: |
| four-levels | 2,720 | 0.1039% | 0.1025% | 51.30 |
| tight-three | 1,632 | 0.0927% | 0.0460% | 40.52 |
| aligned | 2,720 | 0.0488% | 0.0462% | 51.20 |
| smooth | 2,720 | 0.0433% | 0.0383% | 51.63 |
| smooth-tapered | 3,400 | 0.0420% | 0.0380% | 60.44 |
| matched-five | 4,080 | 0.0373% | 0.0252% | 64.91 |

For a conditional mean linear in the incoming derivative, tight-three
stayed below 0.1% on each of these batches. To minimize discrepancy
from ordinary v7 among the tested policies, matched-five reduced the
pooled RMS relative to aligned by 1 − 0.037327/0.048755 ≈ 23.4%.
It took 64.91/51.20 − 1 ≈ 26.8% more time. The extra BF16 rounding
of G changes the mathematical target. These comparisons leave
convergence and native FP4 throughput open.

### Can the recurrent reads avoid a second load?

Each [read](src/kernels/reads.kernite) uses between two and nine source
matrices. In the reverse pass a warp computes the online softmax
normalizer, then applies the derivatives for each source. Specializing
the source count keeps four values and one score per source per lane
across these phases. This removes the second set of source loads and
score dot products. The order of the softmax updates and of the
gradient contributions stays fixed. The [four-row test](src/tests/reads.rs)
checks the forward output and both gradient accumulation paths against
an independent FP64 implementation at all eight source counts.

With `--nvfp4 weights`, summing CUDA Graph kernel durations over
22 updates on the RTX 3050 Laptop gave 322.23 ms for ordered reverse
reads before specialization and 275.16 ms afterwards, a 14.6% reduction
for those kernels. The forward read totals were 178.59 and 178.95 ms.
Use a fresh directory and report name for each binary. The profile
excludes the training runs used for the timing table.

```bash
mkdir -p runs/read-profile
nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node \
  --export=sqlite --output=runs/read-profile/trace \
  target/release/capri-milli-v7 train --nvfp4 weights --kl0 --updates 30000 \
  --stop-at 22 --seed 101 --save runs/read-profile/checkpoint
sqlite3 runs/read-profile/trace.sqlite "
  select substr(value,1,21), sum(end-start)/1e6
  from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on demangledName=id
  where graphNodeId>0 and value like 'read<%' group by substr(value,1,21)"
cargo test --release --locked --lib specialized_reads -- --ignored
```

## KL0 and reproducible training

The [Capri-RL definition](../../src/Transformer/CapriRL/Mismatch.lean)
requires identical sampler and trainer distributions at the same weights.
N-Hop uses supervised labels and predicts by argmax. Its KL0 check compares
the five FP32 logits and probabilities used for training with those from
inference on the same prefix and pass count. Both paths use the
[same classifier](src/kernels/objective.kernite). To expose mistakes in
causal masking and batch indexing, inference removes later questions and
shifts every prefix to a different window.

```sh
runner=target/release/capri-milli-v7
"$runner" kl0 runs/lookup/v7-B3-seed-105
"$runner" kl0 runs/v7-seed-101 --passes 7
"$runner" train --seed 100 --kl0
"$runner" curriculum runs/checked-curriculum 100 --kl0
```

The standalone audit replays all 640 questions in a fixed batch sampled at
bound ten, once per pass count from one to ten by default. It checks both
training paths. During checked training, each update checks one question
from each of the 64 windows, cycling through the ten question positions.
A single different bit or a nonfinite value stops the run before AdamW
changes the weights. Checked B3 runs use `runs/v7-kl0-seed-<seed>` by default.
Use a separate root for a checked curriculum experiment. A checkpoint
cannot switch execution modes when resumed.

Forward equality alone does not ensure identical gradient sums. The
checked mode also replaces atomic gradient additions for the embedding,
classifier, gains, rotary offsets and read queries with
[fixed-order reductions](src/kernels/ordered.kernite). Each group owns
32 rows. A warp combines the group sums for one output coordinate in a
fixed order. The restart check compares raw checkpoint bytes, including
both AdamW moments and the curriculum bound. Reproducibility here concerns
repeated runs on the same GPU and software stack. Changing the reduction
order can change the training trajectory relative to the original mode.

On the RTX 5070 Ti the original B3 seed 105 checkpoint passed the audit
at all ten pass counts. The two training classifiers also matched
inference at seven passes on each of the six curriculum checkpoints.
For checked training, two independent seed 100 runs agreed byte for
byte after 2,500 updates, including when the second run resumed after
update 750. Each run checked 160,000 question prefixes before updates.
Both runs were still at bound one at that point. Matching trajectories
alone does not address slow learning.

To repeat the restart check with the 30,000-step learning rate schedule,
use fresh directories.

```sh
root=runs/checked-replay
runner=target/release/capri-milli-v7
"$runner" train --original --seed 100 --kl0 --save "$root/continuous" --stop-at 2500
"$runner" train --original --seed 100 --kl0 --save "$root/split" --stop-at 750
"$runner" train --original --seed 100 --kl0 --save "$root/split" --stop-at 2500
cmp "$root/continuous/resume.bin" "$root/split/resume.bin"
```

## Does normalizing each value head help?

How much of a token's contribution should its value length control? If two
tokens get equal attention and one value is twice as long, the corresponding
term in the weighted sum is twice as long. If this changes the direction
of the Out projection, dividing that projection by one scalar leaves the
new direction intact.

| Run | Projected queries and keys | Projected values before the weighted sum |
| --- | --- | --- |
| Original v7 (B3) | Per-head RMSNorm | Raw |
| v7 with `--normalize-values` | Per-head RMSNorm | Per-head RMSNorm |

The [head kernel](src/kernels/attention.kernite) divides each 32-coordinate
value by √(mean of squares + 10⁻⁵), using the same denominator formula as
for queries and keys. The runs in this section used 2⁻²³ in place of 10⁻⁵,
the head ε before 2026-12-29. Values receive no rotation or learned gain.
Both models keep the same 666,144 parameters and the B3 controller. Keep `model.txt`
next to `final.bin` when copying these checkpoints. The loader reads the
architecture there for evaluation, prediction and KL0. A bare weights file
of this size without metadata defaults to original B3.

Compare final accuracy at seven passes on the fixed 40,960 test questions.
Check five and ten passes separately. Both runs in each pair use identical
initial parameters, pass draws, the original sampler and 30,000 updates
with KL0 and fixed reductions. Each run advances its own curriculum, so
the actual questions can diverge once the bounds differ.

```sh
runner=target/release/capri-milli-v7
root=runs/value-normalization
mkdir -p "$root"
for seed in 100 101 102; do
    for variant in original normalized; do
        directory="$root/$variant-$seed"
        set -- --kl0 --seed "$seed" --save "$directory"
        if [ "$variant" = normalized ]; then set -- "$@" --normalize-values
        else set -- "$@" --original
        fi
        "$runner" train "$@" >>"$directory.log" 2>&1
        for passes in 5 7 10; do
            "$runner" evaluate "$directory" --passes "$passes" >"$directory/passes-$passes.csv"
        done
        "$runner" kl0 "$directory" --passes 7
    done
done
```

## Norm-E · What if each projection stores directions?

Can a reader control the contribution of an input coordinate even when
the learned column for that coordinate grows longer? Norm-E starts from
the value-normalized variant above and changes the 24 block projections
and the 16 controller projections. The historical controller called
`v7-E` is a separate experiment. Norm-E retains the B3 controller inputs.

For a projection with n inputs and m outputs, let each nonzero column
of the weight matrix have direction uᵢ = wᵢ / ‖wᵢ‖₂. The
[column kernel](src/kernels/directions.kernite) computes the effective
weights once per forward pass. All uses of the matrix share them.
The output is √(m/n) times the sum of the input coordinates times their
directions. A zero column maps to zero with zero derivative by convention.

Why √(m/n)? For fixed unit directions and uncorrelated inputs with zero
mean and unit variance, the cross terms in the expected squared length
vanish. Each of the n terms contributes one. Scaling by √(m/n) changes
that expected squared length from n to m, or one per output coordinate
on average. Real residual inputs need not satisfy these assumptions.

| Projection | Inputs → outputs | Multiplier on each unit column |
| --- | --- | --- |
| Query, key, value, Out, Up, Down | 128 → 128 | 1 |
| Controller input | 256 → 64 | ½ |
| Controller output | 64 → 256 | 2 × learned gain |

The eight controller outputs each have one scalar gain initialized to
zero. Their directions start from a separate random stream. This keeps
the initial gate equal to the identity and preserves the original draws
for all other matrices. At zero gain, only the gain can receive a nonzero
gradient through that controller. The gain update can then open the gate.
The gains are excluded from AdamW weight decay along with the other
controls. Norm-E has **666,152 parameters**, eight more than the
value-normalized model. A comparison includes the change in gate
parameterization as well as column normalization.

The tied token table retains its row normalization. The attention head
gains still start at one. Q, K and V keep their per-head RMSNorm. The
training schedule, KL0 checks, seeds and evaluation match the value
experiment. Keep each `model.txt` with its weights.

```sh
runner=target/release/capri-milli-v7
root=runs/value-normalization
mkdir -p "$root"
for seed in 100 101 102; do
    directory="$root/projections-$seed"
    "$runner" train --kl0 --normalize-projections --seed "$seed" --save "$directory" >>"$directory.log" 2>&1
    for passes in 5 7 10; do
        "$runner" evaluate "$directory" --passes "$passes" >"$directory/passes-$passes.csv"
    done
    "$runner" kl0 "$directory" --passes 7
done
```

### Three paired KL0 runs per architecture

**Norm-E made two errors at five passes across the three seeds.** Seed 100
missed one nine-hop and one ten-hop question. Seeds 101 and 102 answered
all 40,960 questions correctly. At the primary seven-pass setting Norm-E
also had the highest mean. Original v7 led at ten passes.

All entries are final accuracy in percent. Each seed saw the same fixed
test, so a pooled count covers three predictions per question.

| Model | Seed | 5 passes | 7 passes | 10 passes |
| --- | ---: | ---: | ---: | ---: |
| Original v7 | 100 | 77.6807 | 91.3770 | 100.0000 |
| Original v7 | 101 | 99.9634 | 99.8340 | 99.2871 |
| Original v7 | 102 | 67.9126 | 83.9380 | 99.9976 |
| Value RMSNorm | 100 | 60.0415 | 76.0156 | 98.4277 |
| Value RMSNorm | 101 | 99.9976 | 86.5063 | 93.2275 |
| Value RMSNorm | 102 | 99.9951 | 99.9097 | 98.4985 |
| Norm-E | 100 | 99.9951 | 99.9023 | 97.6758 |
| Norm-E | 101 | 100.0000 | 99.8169 | 99.6387 |
| Norm-E | 102 | 100.0000 | 99.3604 | 97.1582 |
| Original v7 | Mean | 81.8522 | 91.7163 | **99.7616** |
| Value RMSNorm | Mean | 86.6781 | 87.4772 | 96.7179 |
| Norm-E | Mean | **99.9984** | **99.6932** | 98.1576 |

At seven passes the value-only change lost on seeds 100 and 101 and
won on 102. Norm-E answered 122,503 of 122,880 correctly, versus 112,701
for original v7 and 107,492 with value RMSNorm alone. These are new
checked runs. The twelve historical B3 checkpoints used a different
reduction order. Three paired seeds give limited evidence about the
frequency of training failures.

Would more training help? The first update with at least 461 correct
answers on 512 ten-hop validation questions at five passes is shown
below. A dash means the run never cleared that threshold.

| Model | Seed 100 | Seed 101 | Seed 102 |
| --- | ---: | ---: | ---: |
| Original v7 | — | 8,000 | — |
| Value RMSNorm | — | 8,500 | 5,000 |
| Norm-E | 10,500 | 6,500 | 5,750 |

Original v7 on seed 100 cleared six hops at update 29,750, leaving
only 250 updates for seven hops during the cooldown. Norm-E had at
least 19,500 updates left after clearing ten hops on every seed. Two
errors at five passes leave little room for improvement on this test.
These runs all stopped at 30,000 updates, so they cannot establish
the effect of a longer schedule.

### How many passes do the Norm-E checkpoints need?

After comparing five, seven and ten passes, we evaluated the other
seven depths on the same frozen weights. Five passes gave the highest
accuracy on each seed. A sixth pass raised the pooled error count from
2 to 15, and a seventh raised it to 377. Training sampled one through
five passes. The sweep describes these checkpoints on a fixed test and
does not predict the best depth for a new task.

| Passes | Correct out of 122,880 | Accuracy | Ten-hop accuracy out of 12,288 |
| ---: | ---: | ---: | ---: |
| 1 | 61,125 | 49.7437% | 19.6940% |
| 2 | 83,533 | 67.9793% | 20.8252% |
| 3 | 103,245 | 84.0210% | 34.7168% |
| 4 | 118,590 | 96.5088% | 66.5934% |
| 5 | 122,878 | **99.9984%** | **99.9919%** |
| 6 | 122,865 | 99.9878% | 99.9756% |
| 7 | 122,503 | 99.6932% | 99.6826% |
| 8 | 121,349 | 98.7541% | 96.3135% |
| 9 | 120,251 | 97.8605% | 89.6159% |
| 10 | 120,616 | 98.1576% | 88.5498% |

All three Norm-E checkpoints passed the standalone KL0 audit at five
and seven passes. The following commands complete the sweep above.

```sh
runner=target/release/capri-milli-v7
for seed in 100 101 102; do
    directory="runs/value-normalization/projections-$seed"
    for passes in 1 2 3 4 6 8 9; do
        "$runner" evaluate "$directory" --passes "$passes" >"$directory/passes-$passes.csv"
    done
    "$runner" kl0 "$directory" --passes 5
done
```

## Does Norm-E transfer to modular division?

Can the model predict `(a / b + c) mod 97` when the pair consisting of
the quotient and the shift never appeared in training? Use the
[v6 split and optimizer protocol](../capri_milli_v6#paired-comparison-at-rate-0001-and-decay-01).
For each seed the [generator](../capri_milli_mixed/src/data.rs) holds
out 500 pairs in full. For a given quotient, each of the 96 nonzero
denominators determines one numerator. This gives 48,000 hidden
triples, in addition to 403,632 other held-out triples. The training
half contains 451,632 triples. The split changes with the seed.

| Division variant | Block projections | Value heads | Parameters |
| --- | --- | --- | ---: |
| `original` | B3 | Raw | 669,856 |
| `v7` (alias `projections`) | Norm-E with eight gate gains | RMSNorm | 669,864 |

The [division executable](src/bin/division.rs) uses the shared v7
planner. It changes the vocabulary to 97 and the context to three
positions. A [three-token causal attention kernel](src/kernels/division.kernite)
handles each head. The normalized token table also classifies the last
state over all 97 answers. The original and Norm-E runs share training
examples and the draw of one to five core passes on every update.
The comparison includes the changes in values, projection columns
and gate initialization together.

Train on batches of 2,048 triples through update 160,000 of the v6
441,047-update schedule. AdamW uses peak rate 0.001, decay 0.1,
β₁ = 0.9, β₂ = 0.98 and ε = 10⁻⁸. At five passes, evaluate the first
16,384 shuffled hidden triples every 250 updates and all three splits
at the endpoint. Also evaluate frozen weights at 1, 3, 7 and 10 passes.
The primary comparison fixes five passes for both variants. Matching
updates to the older single-pass v6 runs does not match compute.

The trainer uses fixed-order reductions. At the start of training and
on each checkpoint evaluation, it checks that all 97 logits for 2,048
triples match bit for bit between the training graph and a cyclic
permutation of the inference batch. The [tests](src/division/tests.rs)
check the split, the original model against the binary64 [reference](src/reference.rs)
with closed gates, and directional derivatives through three Norm-E passes.

### Paired division results at update 160,000

**Each variant passed 90% on two seeds, with a different slow seed.**
At five passes B3 answered 117,774 of 144,000 hidden triples correctly
(81.79%). Norm-E answered 95,706 (66.46%). The historical v6 runs reached
98.86% on average on the same splits. The table shows full-set accuracy
in percent. First 90% is the first report with at least 14,746 correct
answers on the 16,384-example hidden sample. A dash means no crossing.

| Model | Seed | First 90% | Training | Other held-out | Hidden | Hidden correct / 48,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B3 | 100 | 32,750 | 99.998 | 99.999 | 100.000 | 48,000 |
| B3 | 101 | 54,500 | 99.985 | 99.986 | 99.304 | 47,666 |
| B3 | 102 | — | 77.508 | 76.446 | 46.058 | 22,108 |
| Norm-E | 100 | 48,750 | 99.987 | 99.986 | 99.940 | 47,971 |
| Norm-E | 101 | — | 15.194 | 1.779 | 1.169 | 561 |
| Norm-E | 102 | 73,500 | 99.321 | 99.272 | 98.279 | 47,174 |

On seed 101 Norm-E never exceeded 1.18% on the hidden sample. On seed
102 B3 was still improving. Its last 160 reports averaged 30.86%, with
45.85% at the final report. Over the same 40,000 updates the sampled
mean across seeds was 76.55% for B3 and 66.10% for Norm-E. Three pairs
cannot establish the probability of convergence on new seeds.

Can more inference passes rescue either slow run? These counts use the
same frozen weights and the full hidden splits. At seven and ten passes
the net gain over five was at most 170 correct answers for B3 on seed
102. The count for Norm-E on seed 101 stayed at 561.

| Model | Seed | 1 pass | 3 passes | 5 passes | 7 passes | 10 passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B3 | 100 | 47,971 | 47,999 | 48,000 | 48,000 | 48,000 |
| B3 | 101 | 47,417 | 47,668 | 47,666 | 47,666 | 47,665 |
| B3 | 102 | 5,013 | 21,419 | 22,108 | 22,278 | 22,252 |
| Norm-E | 100 | 47,913 | 47,967 | 47,971 | 47,970 | 47,970 |
| Norm-E | 101 | 541 | 562 | 561 | 561 | 561 |
| Norm-E | 102 | 44,990 | 47,173 | 47,174 | 47,179 | 47,180 |

Training through the last report averaged 1,117.5 seconds for B3 and
1,134.9 seconds for Norm-E on the RTX 5070 Ti. The historical v6 runs
averaged 158.1 seconds. Each timing includes intermediate evaluations.
Reloading all six v7 and Norm-E checkpoints reproduced the five-pass
scores byte for byte on this GPU.

### Reproduce the paired division runs

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo build --release --locked
cargo test --release --locked -- --include-ignored --test-threads=1
runner=target/release/division
root=runs/division
mkdir -p "$root"
for version in projections original; do
    for seed in 100 101 102; do
        directory="$root/$version-$seed"
        "$runner" train "$version" "$seed" "$directory" >>"$directory.log" 2>&1
        "$runner" evaluate "$version" "$seed" "$directory" 160000 5 >"$directory/replay.csv"
        tail -n 4 "$directory.log" | cmp - "$directory/replay.csv"
        for passes in 1 3 7 10; do
            "$runner" evaluate "$version" "$seed" "$directory" 160000 "$passes"
        done
    done
done
```

An optional last argument to `train` changes the stopping update on
the same schedule. Repeat the command to resume at the last saved
step. The trainer saves weights and AdamW moments every 5,000 updates
and at the stopping point. The separate `weights-STEP.bin` file and
`division.txt` identify each evaluation checkpoint.

### Would more training help the slow B3 run?

We continued only B3 seed 102 after inspecting the 160,000-update
scores. The copy carries both AdamW moments and the original schedule
with decay 0.1. At five passes, full hidden accuracy rose by 23.42
percentage points over the next 80,000 updates. The best single sample
reached 78.09% at update 232,000. The last column averages 160 reports
on the fixed hidden sample during the 40,000 updates ending at each
checkpoint. This continuation cannot tell us whether the run will
eventually clear 90% or how the other models would do at this budget.

| Update | Training | Other held-out | Hidden correct / 48,000 | Hidden | Last 40,000 mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 160,000 | 77.51% | 76.45% | 22,108 | 46.06% | 30.86% |
| 200,000 | 84.72% | 84.01% | 28,759 | 59.91% | 50.27% |
| 240,000 | 85.33% | 84.77% | 33,351 | 69.48% | 62.45% |

```sh
source=runs/division/original-102
directory=runs/division/continued/original-102
mkdir -p "$directory"
cp "$source/division.txt" "$source/resume.bin" "$directory/"
for update in 200000 240000; do
    target/release/division train original 102 "$directory" "$update" >>"$directory.log" 2>&1
    cp "$directory/resume.bin" "$directory/resume-$update.bin"
done
```

### Does reducing weight decay help Norm-E?

Repeat Norm-E from initialization with AdamW decay 0.01
instead of 0.1. Keep the peak learning rate at 0.001, the schedule,
initialization, split, minibatches, pass draws and evaluation depths
unchanged. The [optimizer kernel](src/kernels/objective.kernite) now
multiplies each decayed weight by 1 − 0.001 × 0.01 = 0.99999 at peak
rate, compared with 0.9999 in the first runs. The control parameters
remain exempt from decay. We chose this comparison after observing the
failure on seed 101.

Only seed 101 completed the reduced-decay comparison. Seed 100 was
stopped after the report at 14,250 updates and seed 102 was never started.
At five passes the smaller decay increased training accuracy by 8.86
percentage points using unrounded counts. Both hidden scores stayed
near the 1/97 uniform baseline. The comparison covers one selected seed.

| Decay | Training correct / 451,632 | Other held-out correct / 403,632 | Hidden correct / 48,000 | Hidden accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 68,622 | 7,181 | 561 | 1.17% |
| 0.01 | 108,650 | 7,086 | 459 | 0.96% |

The `--decay` option comes last on both commands. Pass the same value
when resuming or evaluating. The trainer checks it in `division.txt`
before loading weights. A missing decay line means the original 0.1.

```sh
runner=target/release/division
root=runs/division/decay-0.01
mkdir -p "$root"
for seed in 101; do
    directory="$root/projections-$seed"
    "$runner" train projections "$seed" "$directory" 160000 --decay 0.01 >>"$directory.log" 2>&1
    for passes in 5 1 3 7 10; do
        "$runner" evaluate projections "$seed" "$directory" 160000 "$passes" --decay 0.01
    done
    tail -n 4 "$directory.log" | cmp - "$directory/scores-160000-5.csv"
done
```

## Does sampling more long chains help?

The `curriculum` command retains the original B3 architecture in both arms.

The original sampler first draws a table count uniformly from zero to the
current bound, then draws the starting pool uniformly. At bound b a question
requires b lookups with probability 1/(b + 1)². The focused sampler forces
16 of the 64 windows per update to use b tables and start all ten questions
at the first table. The remaining 48 windows use the original generator.
At the same seed, update and bound, those windows agree token for token.

| Bound | Original share at the bound | Focused share at the bound |
| ---: | ---: | ---: |
| 1 | 25.00% | 43.75% |
| 7 | 1.56% | 26.17% |
| 10 | 0.83% | 25.62% |

For each seed, branch at update 500 from the same weights, optimizer
moments and bound. Keep the pass schedule, 640 questions per update,
30,000 total updates, optimizer and advancement test identical. Each arm
advances independently. Compare when each arm passes the one-hop and
seven-hop tests, whether it reaches bound ten and its final accuracy at
seven passes. Evaluate five and ten passes as additional checks.
The command resumes incomplete arms and alternates their order by seed.

```sh
runner=target/release/capri-milli-v7
root=runs/curriculum
mkdir -p "$root"
for seed in 100 101 102; do
    "$runner" curriculum "$root" "$seed" >>"$root/pair-$seed.log" 2>&1
    for policy in original focused; do
        directory="$root/$policy-$seed"
        for passes in 5 7 10; do
            "$runner" evaluate "$directory" --passes "$passes" >"$directory/passes-$passes.csv"
        done
    done
done
```

### Three paired seeds

**The focused sampler helped on longer chains during training. It did
not speed up the first lookup.** Both policies passed one hop at step
750 on seeds 101 and 102. Seed 100 took 8,250 more steps with the
focused sampler. Increasing the one-hop share from
25% to 43.75% did not reliably resolve that early plateau.

Each entry below is the first update with at least 461 correct answers
on the 512 validation questions at that length, using five passes.
A dash means the run never passed that check. Both samplers reached
bound ten on two seeds. Seed 100 finished at bound six with the
original sampler and eight with focused sampling.

| Seed | Sampling | 1 hop | 7 hops | 10 hops |
| ---: | --- | ---: | ---: | ---: |
| 100 | Original | 10,750 | — | — |
| 100 | Focused | 19,000 | 29,500 | — |
| 101 | Original | 750 | 5,250 | 8,500 |
| 101 | Focused | 750 | 3,250 | 4,250 |
| 102 | Original | 750 | 5,750 | 7,000 |
| 102 | Focused | 750 | 3,500 | 4,500 |

Final accuracy in percent on the same 40,960 test questions per run
depends on how many times the core runs at inference.

| Seed | Original 5 | Focused 5 | Original 7 | Focused 7 | Original 10 | Focused 10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 60.0269 | 80.2563 | 76.0107 | 83.3374 | 99.6558 | 81.5259 |
| 101 | 99.9927 | 100.0000 | 84.6802 | 86.8530 | 91.9653 | 99.8779 |
| 102 | 99.9976 | 100.0000 | 99.9146 | 85.0000 | 99.0894 | 100.0000 |
| Mean | 86.6724 | 93.4188 | 86.8685 | 85.0635 | 96.9035 | 93.8013 |

At five passes seed 100 contributed 8,286 of the 8,290 extra correct
answers. At seven passes the gain on seeds 100 and 101 was smaller than
the loss on seed 102. That focused checkpoint made zero errors at both
five and ten passes, yet missed 6,144 questions at seven. Extra passes
need their own evaluation. Keep the original sampler as the default.

These three pairs used the ordinary GPU reductions. The arms share an
exact starting state, but later gradient sums can differ in rounding.
Three seeds cannot establish a reliable change in failure probability.
Focusing also changes the number of tables per window and how often
questions repeat within a window. The comparison measures those changes
together.

## Architecture study

The following experiments retain their original variant labels, including
`v7-B3` for the controller selected before Norm-E. Use `study DIRECTORY` to reproduce the
comparisons. The original directory-first invocation also works for the
paths below.

Can a second attention over depth, reading four writes from the previous pass,
extend how many lookups the [v6](../capri_milli_v6) model can follow? Compare
the three message scales below with and without restoring the scale of the
current input. The primary comparison uses the same weights at five and ten
passes. Training never calls for more than five.

| Model | Signal | Output | Parameters |
| --- | --- | --- | ---: |
| v6 | No feedback | Original v6 read | 402,976 |
| v7-A | Mean under learned attention | Direct | 666,144 |
| v7-B | Twice the mean | Direct | 666,144 |
| v7-C | RMSNorm of the mean | Direct | 666,144 |
| v7-D | Mean under learned attention | Preserve | 666,144 |
| v7-E | Twice the mean | Preserve | 666,144 |
| v7-F | RMSNorm of the mean | Preserve | 666,144 |
| v7-B3 | Twice the mean, no controller RMSNorm | Direct | 666,144 |

## Which checkpoint wins on seeds 100–105?

**B at five passes** made 116 mistakes in 245,760 predictions across six
training seeds. It averaged 99.95% and its lowest seed scored 99.74%. On the
first three seeds B scored 99.91%. On the three replication seeds it missed
only one question in 122,880 predictions. All runs used the same 40,960
test questions, so the six seeds measure training variability on a fixed test.
The [follow-up on seeds 106–111](#is-the-b3-result-stable-across-training-seeds)
found two substantially weaker five-pass runs for both B and B3.

At 30,000 updates v6 averaged **36.00%**, compared with **91.90%** for
five-pass B trained for the same number of matrix multiply-adds. At the
larger budget of 30,000 v7 updates, v6 averaged **38.65%** after retraining
for about 89,000 updates. On ten-hop questions that longer v6 averaged
20.06%, close to chance, and B scored 99.68%. This comparison matches
training matrix work only. The v7 models have more parameters and five
passes cost more at inference than one. The experiment compares the whole
feedback design with v6 and does not isolate the contribution of the second
attention from the gates or weight sharing.

Each entry is a percentage averaged across seeds 100–105. The first two
columns use the early checkpoint at the matrix work of 30,000 v6 updates.
The next two use the final checkpoint after 30,000 v7 updates. The last two
restrict that final evaluation to the longest chains, 4,096 questions per seed.

| Model | Early, 5 passes | Early, 10 passes | Final, 5 passes | Final, 10 passes | 10 hops, 5 passes | 10 hops, 10 passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 85.06 | 83.98 | 93.73 | 94.20 | 86.64 | 78.82 |
| B | 91.90 | 96.55 | **99.95** | 95.01 | **99.68** | 81.71 |
| C | 74.08 | 81.80 | 77.91 | 84.15 | 59.68 | 74.74 |
| D | 82.09 | 95.28 | 89.30 | 96.32 | 73.27 | 85.01 |
| E | 90.70 | 95.72 | 97.10 | 97.70 | 86.58 | 83.64 |
| F | 87.44 | 96.35 | 90.29 | 98.28 | 73.64 | 92.70 |
| [B3](#does-b-need-the-two-controller-normalizations) | **94.29** | **97.81** | 97.22 | **98.99** | 86.63 | **97.10** |

The same B weights score 42.13%, 60.44%, 76.90% and 99.95% at one, two,
three and five passes. With one pass the feedback path is closed. Increasing
the pass count beyond the training range hurts B on five seeds and ties on
the sixth. On seed 103, for example, nine-hop accuracy falls from 99.98% to
36.45% at ten passes, while ten-hop accuracy falls from 100% to 94.38%.

### D versus F

Both preserve the current input scale and feed a normalized message to the
controller. F also normalizes the message being admitted to the stream.
The following percentages cover all chain lengths at the final checkpoint.

| Training seeds | D, 5 passes | F, 5 passes | D, 10 passes | F, 10 passes |
| --- | ---: | ---: | ---: | ---: |
| Original, 100–102 | 89.22 | 93.89 | 92.67 | 99.11 |
| Replication, 103–105 | 89.38 | 86.69 | 99.97 | 97.45 |
| All six | 89.30 | 90.29 | 96.32 | 98.28 |
| Lowest individual score | 67.71 | 60.08 | 87.86 | 96.06 |

At ten passes D won four of six paired comparisons, including every replication
seed. D lost enough on seeds 100 and 101 to give F the higher mean. This is
why we would choose F for a fixed ten passes if the priority is avoiding poor
runs. Six seeds give limited evidence for a general advantage.

The curriculum helps interpret the spread. D finished at a bound of seven
hops on seeds 102 and 103. Its five-pass accuracy on ten-hop questions was
19.56% and 20.48%, close to chance. Running the same weights for ten passes
raised those scores to 99.39% and 99.80%. Conversely, on seed 101 D reached
the full curriculum and its ten-hop accuracy fell from 99.98% to 26.56%
with the extra passes. The curriculum adapts to each run, so this association
alone cannot tell us why the effect reverses.

## One token across passes

The model has width 128, four heads and four layers, each with feed-forward
width 128. The normalized table has 68 rows, including the five answer letters.
The classifier reads only those five rows at the question positions. Ordinary
depth attention uses the normalized embedding with weight 1 and each normalized
Out and Down write with weight γ = 1/√8. With learned query q, it returns

```text
probabilities = softmax(log(weights) + rows · q / √128)
input = sum(weights) · weighted_sum(probabilities, rows)
```

The first layer runs once. Every pass of layers two and three starts with the
same three sources left by layer one. The first pass bypasses feedback. Every
later pass reads the previous pass's four normalized core writes in order,
two from each layer. Both layers consult that same previous set while making
their own fresh writes. Only the last pass's four writes reach layer four.
It runs once, leaving nine sources for the final read. There is no dependence
of γ on the pass count.

Each core layer has separate message queries and rank-64 controllers for Q, K,
V and the feed-forward input. Q, K and V start with the same ordinary read.
The feed-forward read includes the latest attention write. For a current
input x, write N for RMSNorm with ε = 0.00001. All products below outside
matrix projections are coordinatewise.

```text
message = weighted_sum(softmax(memory · messageQuery / √128), memory)
hidden = narrow(concatenate(N(x), N(message)))     for A through F
hidden = narrow(concatenate(x, 2 · message))        for B3
mixed = (1 − tanh(forget(hidden))) · x + tanh(admit(hidden)) · signal(message)
direct = mixed
preserve = mixed · sqrt((mean(x²) + ε) / (mean(mixed²) + ε))
```

The narrow matrices start Gaussian with standard deviation 1/16. The two output
matrices and all depth and message queries start at zero. Both output rules
give x when the gate is closed. The gradient follows all uses of the shared
weights and all previous messages. The first pass has no controller path.
[Model and reverse pass](src/model.rs) · [gate](src/kernels/gate.kernite) ·
[depth reads](src/kernels/reads.kernite)

## Paired comparison

We use the synthetic answer-first [N-Hop Lookup task](../capri_milli_v3#the-task).
Each table maps five names bijectively to the next pool of five. Options come first, the tables
in reverse order next, and the questions last. All models use the same Rust
generator and the same initial v6 parameters at each seed, 100, 101 and 102.
The window draw depends on the seed, update, window index and current curriculum
bound. The bound starts at zero and rises by one up to ten when the model answers
at least 90% of 512 validation questions at the bound. We check every 250 steps
using one pass for v6 and five for v7. Different learning speeds can therefore
change the training questions. Test questions stay identical across runs.

Each of 30,000 updates has 64 windows of ten questions. Training samples zero
to the current bound of tables and starts each question at a random pool.
Causal attention pads the 140-token maximum to 144. The padding is after all
questions and has no targets. For v7, the update draws one to five passes
uniformly with the [v3 pass schedule](../capri_milli_v3/capri_milli_v3.cu#L563).
We optimize the final pass only. AdamW has peak rate 0.001, decay 0.1,
β₁ = 0.9, β₂ = 0.98 and ε = 10⁻⁸. The rate warms up for 300 updates and
decays by cosine over the last 3,000. The embedding and projection matrices
decay. Queries, gains and rotary offsets do not. The rotary offset gradient
has norm capped at one.

The common GPU implementation uses Rust, Kernite and cuBLAS, with CUDA graphs
per pass count. We use FP32 storage and accumulation and request the cuBLAS
fast BF16 mode for products. Atomic additions to shared gradients can change
the trajectory between reruns. This is a fresh v6 baseline on N-Hop.

We score each model after 30,000 updates. We also save v7 at the last whole
update whose cumulative matrix multiply-add count fits the v6 training budget.
This includes the projections, controller matrices, dense attention products,
five-way classifier and their reverse passes. At one pass this costs
3 × (9,216 × 4 × (6 × 128² + 2 × 144 × 128) + 640 × 5 × 128) multiply-adds.
Each extra pass adds 3 × 9,216 × (2 × (6 × 128² + 2 × 144 × 128) + 8 × 32,768).
Depth reductions, normalization, optimizer work and evaluation are excluded.
The matched checkpoint is early in the original schedule, before cooldown.
This comparison measures matrix work. Elapsed time is logged separately.

Test accuracy uses 4,096 fresh single-question windows per hop count from one
to ten. A question starts at the first table and chance is 20%. The v6
prediction is independent of the pass count, so we evaluate it once.
The study evaluates each v7 checkpoint at 1, 2, 3, 5 and 10 passes.

## Reproduce the architecture study

Run in this directory with CUDA 13, cuBLAS and at least 11 GiB free on device
zero. The original runs use an RTX 5070 Ti. Run the GPU tests and the cohort
separately. Each process reserves its own scratch.

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo build --release --locked
cargo test --release --locked -- --include-ignored --test-threads=1 --nocapture
cargo clippy --release --locked --all-targets -- -D warnings
mkdir -p runs/lookup
target/release/capri-milli-v7 study runs/lookup >>runs/lookup/progress.log 2>&1
target/release/capri-milli-v7 study runs/lookup --report >runs/lookup/comparison.csv
```

Use a fresh directory to start over. Run the same command in the existing
directory to skip complete runs and resume the remaining ones. Each seed
directory has the latest 2,500-step checkpoint with AdamW moments, the final
weights, the matched weights for v7, and the per-hop counts in `scores.csv`.
The binary checkpoints store the update and curriculum bound as little-endian
32-bit unsigned integers, then the FP32 weights and, for resume, both moment
vectors. The [tests](src/tests.rs) compare against the binary64
[reference](src/reference.rs) of the v6 forward pass with the v7 head ε,
check closed and open feedback, causality, and directional derivatives
through three passes of all seven feedback variants. They also check the
exact controller input and gradient accumulation in B3. A restart test
checks every restored weight and AdamW moment, the next batch at a nonzero
curriculum bound, and the next optimizer step against a CPU calculation
using the actual GPU gradients. The generator and budget tests run on CPU
alone.

The report can also run during training. It reads only complete score files,
checks every per-hop count against the row total and the requested seed,
budget, step and pass count, and reports percentages. Empty seed cells mark
unfinished runs. Only compare pooled percentages once all three seeds are present.

## Follow-up at the full v7 budget

The early matched v7 checkpoint precedes its cooldown. To compare two finished
schedules at equal matrix work, train a new v6 from the original initialization
at each seed. Take the sum of the costs of the 30,000 actual v7 updates on
that seed and divide by the cost of one v6 update, rounding down. Both the
warmup and cooldown follow the resulting schedule. This gives 89,050, 88,764
and 89,076 v6 updates for seeds 100, 101 and 102. No v6 run continues from
a cooled-down checkpoint.

```sh
target/release/capri-milli-v7 study runs/lookup --long-baseline >>runs/lookup/extended.log 2>&1
target/release/capri-milli-v7 study runs/lookup --report >runs/lookup/comparison.csv
```

We repeated the full protocol on seeds 103, 104 and 105 after observing
variation in the first group. The long v6 schedules used 89,081, 89,536 and
89,381 updates respectively. The replication changes only the seeds of the
training draws, pass counts and initialization. The validation and test
questions stay fixed.

```sh
target/release/capri-milli-v7 study runs/lookup --replicate >>runs/lookup/replication.log 2>&1
target/release/capri-milli-v7 study runs/lookup --replicate --long-baseline >>runs/lookup/replication.log 2>&1
target/release/capri-milli-v7 study runs/lookup --replicate --report >runs/lookup/replication.csv
```

## Does B need the two controller normalizations?

On seeds 100–105 B had the highest mean accuracy at five passes and B3 had
the highest at ten. We added B3 after seeing the results for A through F and
reused the same six training seeds and fixed test questions.

| Final accuracy (%) | 1 pass | 2 passes | 3 passes | 5 passes | 10 passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | 42.13 | 60.44 | 76.90 | **99.95** | 95.01 |
| B3 | **45.80** | **63.94** | **80.40** | 97.22 | **98.99** |

At five passes, 6,836 of B3's 6,842 errors came from seed 100. Its
curriculum reached nine hops. It answered 810 of 4,096 nine-hop questions
and 813 of 4,096 ten-hop questions correctly, close to the 20% chance
rate. At ten passes those counts rose to 4,096 and 4,071 with the same
weights. The other five seeds together made six errors at five passes,
compared with nine for B. The difference in the six-seed mean therefore
depends on one run. These data cannot establish how often that happens.

At ten passes B3 beat B on five seeds and tied on seed 105. Its lowest
score was 96.19%, compared with 82.81% for B. Within B3, going from five
to ten passes gave 6,811 more correct answers on seed 100 and one more on seed 105,
but reduced accuracy on seeds 101–104.

B3 uses the same four normalized writes and the same learned memory attention
as B. Let m denote their weighted mean. The signal admitted by the gate is
2m in both variants. Only the input to the controller changes.
The narrow projection in B takes the concatenation of N(x) and N(m), while
B3 takes x and 2m. This factor of two puts the same memory signal on both
paths in B3. The output projection still starts at zero. Neither variant
rescales the mixed output.

Train B3 from scratch with the same six seeds as B. The second command
compares both variants using the B runs from the two original cohorts.
Each seed has the same initialization, pass schedule and matrix work in B
and B3. The curriculum can advance at different times. The primary metric
is test accuracy at five passes after 30,000 updates.

```sh
target/release/capri-milli-v7 study runs/lookup --unnormalized-controller >>runs/lookup/controller.log 2>&1
target/release/capri-milli-v7 study runs/lookup --unnormalized-controller --report >runs/lookup/controller.csv
```

## Is the B3 result stable across training seeds?

**The five-pass ranking reversed.** On the new training seeds, B3 averaged
94.33% and B averaged 92.29%. Both exceeded 99% on four of the six seeds.
On seed 107, B3 trailed B by 3.24 percentage points. On seed 110, B3 led
by 15.49 points. Each of the four other pairs differed by at most one
answer in 40,960. Pooling all twelve seeds gives B a 0.35-point lead,
too sensitive to individual runs to establish a clear advantage.

The table shows final accuracy in percent. The first six seeds selected
**five passes for B and seven for B3**. In the next six, those settings
scored 92.29% and 96.47% respectively. B3 won only two of those six pairs,
on seeds 107 and 110. At equal cost in passes, B reached 96.42% at seven,
leaving a gap of just 0.05 percentage points on the new seeds.

| Passes | B 100–105 | B3 100–105 | B 106–111 | B3 106–111 | B all 12 | B3 all 12 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 42.13 | 45.80 | 45.50 | 43.23 | 43.82 | 44.52 |
| 2 | 60.44 | 63.94 | 63.32 | 61.28 | 61.88 | 62.61 |
| 3 | 76.90 | 80.40 | 78.57 | 75.31 | 77.73 | 77.86 |
| 4 | 88.62 | 89.25 | 87.82 | 85.71 | 88.22 | 87.48 |
| 5 | 99.95 | 97.22 | 92.29 | 94.33 | 96.12 | 95.77 |
| 6 | 99.35 | 98.53 | 95.02 | 96.78 | 97.18 | 97.65 |
| 7 | 96.80 | 99.68 | 96.42 | 96.47 | 96.61 | 98.07 |
| 8 | 96.23 | 99.39 | 95.39 | 95.72 | 95.81 | 97.56 |
| 9 | 95.70 | 99.08 | 95.75 | 97.10 | 95.72 | 98.09 |
| 10 | 95.01 | 98.99 | 94.76 | 97.29 | 94.89 | 98.14 |

At ten passes B3 beat B on nine seeds and tied on one. But taking B3 from
seven to ten passes added only 0.07 points to the pooled average and lowered
ten-hop accuracy from 96.40% to 91.38%. Seven passes are the first point
where pooled B3 accuracy exceeds 98%. Across twelve runs the lowest B3
accuracy at seven passes was 88.09%. These averages do not guarantee that
more passes help any particular set of weights.

At inference the first pass uses 4.983 billion matrix multiply-adds per
batch of 64 questions, including the five-way classifier at one position per
window. Each extra pass adds 4.907 billion from the repeated core and its
controllers. Using the projection counts above without the backward pass
gives 24.61 billion at five passes and 34.43 billion at seven, about 40%
more matrix work. This estimate excludes normalization and other reductions.

The original seed 100 shows how much a single extra pass can change. With
five passes B3 got 19.78% on nine-hop questions and 19.85% on ten-hop
questions. Six passes raised nine-hop accuracy to 96.12% while ten-hop
accuracy stayed at 19.90%. Seven passes raised ten-hop accuracy to 93.29%.
The best overall score on this particular checkpoint was 99.96% at
nine passes.

### Protocol

Seed 100 supplied almost all the original five-pass errors of B3. Freeze the
original twelve final checkpoints and fill in the missing pass counts to see
how quickly that run recovers. Choose one fixed B3 pass count by the highest
mean accuracy across seeds 100–105, breaking ties in favor of fewer passes.
Apply the same rule to B. Keep five passes as the primary comparison and
ten as a separate check of extrapolation.

Train both models from scratch on six new paired seeds, 106–111. Keep the
optimizer, training budget, curriculum rule, pass sampling and question
generator unchanged. Compare the two fixed choices on these new training
seeds. The 40,960 test questions stay fixed throughout, so this checks
training variability on one test set.

```sh
target/release/capri-milli-v7 study runs/lookup --pass-sweep >runs/lookup/initial-passes.csv
target/release/capri-milli-v7 study runs/lookup --controller-replication >>runs/lookup/stability.log 2>&1
target/release/capri-milli-v7 study runs/lookup --controller-replication --report >runs/lookup/stability.csv
target/release/capri-milli-v7 study runs/lookup --controller-replication --pass-sweep >runs/lookup/replication-passes.csv
```

Each sweep requires the six pairs of final checkpoints and their original
`scores.csv` files. It reuses the verified one-, two-, three- and ten-pass
counts and evaluates four through nine passes on the GPU. It checks the
five-pass result against the original counts for each hop length before
writing `passes.csv` in each run directory. The two sweep reports give
percentages for each seed and each hop length at all ten pass counts.

## Inspect the paired results

```sh
target/release/capri-milli-v7 study runs/lookup --explore
```

Open `runs/lookup/lookup-accuracy.html` locally. It starts with D and F at ten
passes. Select either model, the seed group, the training budget and the v7
pass count to compare accuracy at each chain length. The difference is the
second model minus the first in percentage points. The page reads no external
files. Regenerate it to include new results. Only seeds with all eight original
runs, including the long baseline, are included so every pair uses the same
seeds. B3 becomes available once its six runs are complete.

## Which dense product fits these projections?

The [standalone comparison](examples/dense.rs) uses 9,216 tokens and the three
forward projection shapes from the experiment. Run on an idle GPU. Times below
are microseconds per product on the RTX 5070 Ti, taking the median of three
processes. Each process warms up for three graph launches and measures the
median of eleven launches, each repeating the same product 64 times.

```sh
cargo build --release --locked --example dense
for trial in 1 2 3; do
    target/release/examples/dense > "runs/lookup/dense-$trial.csv"
done
```

| Kernel | 128 → 128 | 256 → 64 | 64 → 256 |
|---|---:|---:|---:|
| cuBLAS as requested by the training runner | 10.882 | 10.732 | 11.235 |
| Kernite Dense 0.11.0, one warp | 9.044 | 10.314 | 10.133 |
| Four warps | 14.826 | 12.129 | 25.648 |
| Shared memory | 13.873 | 18.663 | 14.987 |
| Packed, repack both operands | 16.223 | 25.466 | 19.351 |
| Packed, reuse weight panels | 15.469 | 24.671 | 18.566 |

The input is FP32. All methods receive the same BF16-rounded weight values,
stored in FP32 for cuBLAS and in BF16 for Dense. Weight conversion from an
optimizer master is outside these timings. Dense's packed kernel works in
rounds of 192 elements and panels of 128 tokens and 128 output coordinates.
It pads these short inner dimensions and packs each new input. The unshared
one-warp kernel has the lowest measured time here. The relative Euclidean
errors against binary64 sampled across 32 tokens range from 0.00161 to
0.00167 for the one-warp kernel, 0.00039 to 0.00051 for packed Dense and
0.00020 to 0.00021 for cuBLAS. Switching would change training arithmetic.

At three passes the forward projections include 48 ordinary products and
16 of each controller shape. Multiplying the isolated differences by those
counts gives about 113 µs, under 1% of a measured 13.24 ms training step.
This estimate excludes backward products, attention, reductions and changes
in cache behavior. The training backend stayed fixed for every model.
