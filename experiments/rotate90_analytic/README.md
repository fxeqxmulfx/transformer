# Analytic activation controls for the Rotate90 grokking lab

Does replacing the published model's ReLU with SiLU or a near-budget SwiGLU
branch improve generalization on the same modular division task? This is
M9.3 of the Landscape research plan (`fb8d3dc51:landscape_grokking_plan.md`).

The source is `grokking_abmod/web/own-channel/python/rotate90.py` and
`README.md` at `f49969393a7482490d45483d8a4fd3046b1adede`, the W128 Fast
preset of the [published lab](https://fxeqxmulfx.github.io/grokking_abmod/).
The shared E, pairwise quarter-turn, residual, pre-branch and final RMSNorm
with epsilon 1e-5, bias-free matrices and 97-way cross-entropy are retained.

| Run prefix | Residual branch on normalized r | Intermediate width | Parameters | Change from source |
| --- | --- | ---: | ---: | --- |
| relu | ReLU(r A) | 128 | 28,800 | Baseline |
| silu | SiLU(r A) | 128 | 28,800 | Scalar activation only |
| swiglu | (SiLU(r G) * (r U)) D | 43 | 28,928 | Three projections and multiplicative gate |

Each has seeds 11, 17 and 23. Within a seed, initialization E, the 4,656-row
train split, 4,656-row held-out split and every minibatch order agree.
The SiLU control also starts with exactly the baseline A. E starts with
variance 1/128; A and G with 2/128, U with 1/128 and D with 1/43. Matrices
use independent sequential Box-Muller draws from the source's SplitMix64
stream. SwiGLU's additional projections change both its parameterization
and initialization; this is recorded rather than attributed to analyticity.

The baseline's seed-11 checkpoint, both split fingerprints and 21 minibatches
across three epochs match independently recorded source fixtures. Tests
also check complete tied gradients by finite differences and against three
independent copies of E for its three roles. An unmodified source export is
vendored in `third_party/rotate90/reference.py`. On the current CPU runtime,
20 complete updates through the lab match that export exactly, including
warmup, short epoch tails, every evaluated loss and accuracy, and every final
parameter. This reference computes its own initialization, split and updates.

Training uses AdamW, learning rate 0.01, decay 1, betas (0.9, 0.98), epsilon
1e-8 and ten inclusive warmup updates. Nine batches of 512 and one of 48
make an epoch. The 10,000-update budget is 1,000 complete epochs; both
splits are evaluated every epoch, and checkpoints save every 100 epochs.
Every update records the gradient norm; observations record parameter,
embedding and zero-embedding norms. Each observation also orders the nonzero
embedding rows by powers of the smallest generator (5 for modulus 97) and
records the centered geometry:

- Participation rank: `tr(X X.T)^2 / ||X X.T||_F^2`.
- Operand overlap: `||X (J X).T||_F / ||X X.T||_F`. Zero means that the two
  centered operand subspaces are orthogonal; one includes a J-invariant plane.
- Common-row energy and every conjugate Fourier pair's share of nonconstant
  energy, with the dominant character's frequency and order.

These observers use detached float64 values and do not change updates. Tests
distinguish a position-separated faithful character from a J-invariant one
and handle a constant embedding without inventing ratios. Crossings in the
result use updates; divide by ten to compare with browser epochs.

The dense branch uses 16,384 matrix multiply-accumulates per example and the
SwiGLU projections use 16,512, before their shared readout. These counts do
not price activation functions, normalization or the optimizer; runtime is
measured rather than described as an equal-FLOP comparison.

Deliberate backend differences: this uses the lab's locked PyTorch
2.14.1+cu126 and its eager CUDA AdamW implementation, rather than the
source export's PyTorch 2.10 CPU loop or the native/browser FP32 kernels.
All variants share this backend. Training continues for the whole budget
after the first 99% crossing; the browser pauses there. First crossings
alone do not certify the browser's plateau-and-rise grokking criterion.

The Lean models in `Transformer.Landscape.Neural.SiLU` and `.SwiGLU`
(commit `00d36dd8`) prove analytic loss functions in these actual shared
parameters and the local Lojasiewicz inequality. They do not prove that
the models generalize or that AdamW follows the M8 gradient-descent orbit.

```sh
./run.py check experiments/rotate90_analytic
./run.py show experiments/rotate90_analytic swiglu-s11
./run.py run experiments/rotate90_analytic
./run.py report experiments/rotate90_analytic
```

## Findings

The source port passes its independently recorded initial checkpoint,
train/test split and continuing sampler fixtures. All three branches pass
finite-difference checks for every parameter, and the tied E gradient equals
the sum of separate operand-a, operand-b and readout gradients. A complete
small training run also passes through the lab's sampler, optimizer,
evaluation and checkpoint interfaces. The complete 20-update source replay
and the independently specified geometry examples pass on the updated stack.

All nine CUDA runs completed 10,000 updates. Every final train and held-out
accuracy is 100%. The table reports epochs (ten updates per epoch). The
last column is the first epoch after which every recorded observation stays
at or above 99% through epoch 1,000; it is a finite-budget observation.

| Branch | First held-out 99%, seeds 11 / 17 / 23 | Worst held-out accuracy after first 99% | At least 99% thereafter through the budget |
| --- | --- | --- | --- |
| ReLU | 29 / 31 / 30 | 99.08% / 99.38% / 99.31% | 29 / 31 / 30 |
| SiLU | 28 / 26 / 27 | 99.18% / 99.27% / 99.31% | 28 / 26 / 27 |
| SwiGLU | 14 / 15 / 16 | 94.05% / 95.25% / 86.10% | 967 / 926 / 909 |

SwiGLU reaches the first crossing about twice as quickly but has 24, 14 and
12 later observations below 99%. At its worst held-out observations,
training accuracy also falls to 93.84%, 95.88% and 86.13%. These are losses
of fit on both splits. ReLU and SiLU have no later observations below 99%.
Thus a first-crossing comparison alone would conceal the gated model's
instability at the ReLU baseline's learning rate. The
[step-size controls](../rotate90_swiglu_stability/README.md) find no such
relapses at 0.003 or 0.001 through nearly equal nominal optimizer times.
An analytic activation alone does not supply that stability guarantee.

The learned embeddings also develop a specific geometry. They begin with
participation rank 53.78--54.88 and J overlap 0.631--0.646.

| Branch | Final participation rank | Final J overlap | Character pairs carrying 90% of centered E energy |
| --- | --- | --- | --- |
| ReLU | 19.43--21.20 | 0.091--0.167 | 9--10 |
| SiLU | 18.14--20.84 | 0.072--0.137 | 9--10 |
| SwiGLU | 8.41--13.64 | 0.027--0.032 | 5--7 |

Predetermined checkpoint ablations retain 0, 1, 2, 4, 8, 16 or all 48
conjugate character pairs, chosen only by E's energy. They keep its row
mean and zero row, with every branch matrix fixed, and replace all three
tied uses of E together. Keeping eight pairs preserves 100% held-out
accuracy in every run; training accuracy is 100% except for one missed row
in `relu-s23` (99.9785%). Keeping all 48 reconstructs every FP32 parameter
exactly and reproduces both recorded losses and accuracies. Four pairs
already preserve at least 99.44% held-out accuracy in eight runs, but only
78.67% in `swiglu-s23`. Concentration in one dominant character is therefore
an inadequate description of the trained networks.

These results support a character representation with separated operand
subspaces. They do not yet explain how typical initialization finds it,
prove that the character projection preserves the real-valued function, or
resolve the scalar MLP's gradient-access question. The comparison remains
at one fixed prime with known operand values; it does not test new numbers.

Portable evidence is in [results.json](results.json), the full 9,009-row
performance and geometry curves in [curves.csv](curves.csv), and the exact
lab file hashes in [engine_code.json](engine_code.json). Raw checkpoints,
per-update gradients and full character spectra remain under `runs/`; their
hashes are exported. The runs began at `ae7e920d` with the lab changes later
committed as `c59d4426`; the recorded engine hashes match that committed
implementation. Analysis verifies the experiment, engine, complete budget,
every checkpoint's original metrics and the full-reconstruction control.
Runtime was recorded during concurrent CPU regression testing; the
comparisons here use update counts.

To regenerate the portable artifacts from the retained runs, run this from
`fb8d3dc51:python/` with the recorded lab implementation and PyTorch runtime:

```sh
uv run --locked python ../experiments/rotate90_analytic/analyze.py
```

## First attainment with Peri-RMSNorm

For each unsigned 32-bit seed, does the dense SiLU model below reach 100% on
its own held-out half after 1 to 10,000 updates of ordinary bias-corrected AdamW?
It uses the W128 Fast parameter shapes, initialization and training protocol. Let `N` be
parameter-free RMSNorm across 128 channels with epsilon 1e-5, and `J` the
quarter turn on each pair of adjacent channels.

```text
U[q] = N(E[q])                       for each class q
x    = N(U[a] + J(U[b]))
h    = N(x + N(SiLU(x A)))
z[q] = dot(h, U[q])
```

E and A are the trainable matrices. Gradients flow through the same normalized
row table U on input lookup and on output scoring. Top-1 chooses the first
maximum in token order 0 through 96. [Lean forward](../../src/Transformer/Landscape/Neural/SiLU.lean)

Each seed determines the split, initial parameters and every minibatch. A
proof must connect the training gradients to the ordering of the 97 class logits
on the held-out rows in real arithmetic. All 4,656 quotients must be correct at a single
update, which may differ by seed. Later predictions are unrestricted.
The conjecture is open. [Lean statement](../../src/Transformer/Rotate90/Reference/FirstHit.lean)

### Paired Kernite 0.8.0 GPU runs

The original dense SiLU and the Peri-RMSNorm model were trained in FP32 on a
GeForce RTX 3050 Laptop GPU. Both used the same E and A at initialization, the same split and
minibatches for a given seed, and the ordinary W128 Fast AdamW settings.
Each run scored all 4,656 held-out equations every ten updates and stopped at
the first observed perfect score or at 10,000 updates.

| Seed | Original first perfect update | Peri-RMSNorm best correct | Best update | Best accuracy | Peri-RMSNorm correct at 10,000 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 340 | 4,382 | 7,440 | 94.12% | 4,077 |
| 17 | 310 | 4,286 | 5,510 | 92.05% | 4,065 |
| 23 | 340 | 4,450 | 4,450 | 95.58% | 4,265 |

The original forward reproduced the three archived first perfect observations.
The normalized-row Peri-RMSNorm model learned many held-out divisions, with
at least 206 errors at every recorded checkpoint across the three seeds.
The residual-gain experiment below measures the intervening updates. At update 300,
median elapsed time including evaluation was 0.126 s for the original and
0.131 s for Peri-RMSNorm in this six-run screen.

At initialization the Peri-RMSNorm model predicted the numerator `a` on
all 4,656 held-out equations for each seed. This gives 88, 87 and 85 correct
answers respectively, precisely the cases with `a = 0` or `b = 1`.
The original model predicted the numerator on 458, 513 and 413 rows.
Both `h` and `U[q]` have length close to √128 at initialization, so their
inner product is approximately 128 times their cosine similarity.
Dividing the same Peri-RMSNorm logits by √128 took mean held-out
cross-entropy from 62.41–62.77 to 6.01–6.03. A positive scalar preserves
every prediction at fixed weights. These forward-only measurements isolate
the effect on initial loss. Whether a fixed or learnable logit scale improves
first attainment during training remains open.

From this directory, build with Rust 1.100 or later and a local checkout of
`fxeqxmulfx/grokking` containing commit `a9a2231893f3dc64683bf6e2d8574960b4739d60`.
The build reads the FP32 matrix product, classification, AdamW and RNG code
from that commit. The local Rotate90 lookup and its adjoint adapt the same
implementation to widths 32 and 128. The remaining kernels implement SiLU and
RMSNorm with epsilon 1e-5. The fixture test checks archived hashes of the seed-11
weights, both split halves and the first 21 minibatches. The GPU check compares
both forwards and selected tied-embedding and A gradients with an independent
scalar FP64 loss and central differences.

```sh
export GROKKING_SOURCE=/path/to/grokking
cargo test --release --locked
cargo build --release --locked
target/release/rotate90-analytic check
for seed in 11 17 23; do target/release/rotate90-analytic initial-readout "$seed"; done
mkdir -p runs
out=$(mktemp -d runs/kernite080-paired.XXXXXXXX)
for trial in peri:11 original:11 original:17 peri:17 peri:23 original:23; do
    arm=${trial%:*}
    seed=${trial#*:}
    target/release/rotate90-analytic "$arm" "$seed" 10000 10 "$out/$arm-$seed.csv"
done
```

### A learnable scalar on the normalized FFN output

Does learning the amplitude of the FFN branch help the Peri-RMSNorm model
reach a perfect held-out step? In `peri` the residual is `x + N(SiLU(x A))`.
In `peri-gain` it is `x + γ N(SiLU(x A))`. The extra parameter is a single
unconstrained FP32 scalar initialized to 1. All 28,801 parameters receive
the same ordinary AdamW update, including weight decay 1. The output table,
logit scale, batch order, initialization of E and A, and other hyperparameters
match within each seed. Both models scored all 4,656 held-out equations
after every update through 10,000 on the same Kernite 0.8.0 GPU backend.

| Seed | Fixed γ best correct (step) | Learned γ best correct (step) | Learned γ correct at 10,000 | Minimum γ (step) | Final γ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 4,410 (7,439) | 232 (8,420) | 189 | 0.5311 (265) | 0.8936 |
| 17 | 4,292 (7,759) | 102 (132) | 75 | 0.1250 (1,086) | 0.8429 |
| 23 | 4,467 (4,449) | 1,647 (5,659) | 1,341 | 0.5073 (287) | 0.9676 |

The best held-out accuracy fell on each seed, from 94.72%, 92.18% and
95.94% to 4.98%, 2.19% and 35.37%. All six trajectories stayed below 99%
at every one of the 10,000 updates. Training-half accuracy at the final
step also fell. The fixed runs solved 4,468, 4,425 and 4,490 training
equations, and the learned-gain runs solved 285, 123 and 2,155. These
observations apply to a scalar trained with the specified weight decay.

The arms had bit-identical held-out logits at initialization on each seed.
Every fixed run reproduced all 1,001 shared held-out scores and recorded
losses from the ten-update evaluation schedule. The `check` command also
tests the first AdamW gain update and compares its gradient at γ = 0.625
with independent FP64 central differences on both a full batch and the
48-row epoch tail. The largest absolute discrepancy was 1.3e-6.

Using the release binary built above, run from this directory. Each CSV
contains the held-out count and loss at every update. The `peri-gain`
curves also include the learned scalar in the `branch_gain` column.

```sh
out=$(mktemp -d runs/kernite080-residual-gain.XXXXXXXX)
for trial in peri-gain:11 peri:11 peri:17 peri-gain:17 peri-gain:23 peri:23; do
    arm=${trial%:*}
    seed=${trial#*:}
    target/release/rotate90-analytic "$arm" "$seed" 10000 1 "$out/$arm-$seed.csv" > "$out/$arm-$seed.log"
done
```

### Switching off input normalization with a fixed final RMSNorm

Does removing the normalization of the input embeddings or their rotated sum
help the model reach 100%? Let `N` be parameter-free RMSNorm with epsilon
1e-5. The lookup table `T` and the initial residual state `x` vary across
the four models. All four use the same Peri-LN sublayer and readout.

```text
r    = T[a] + J(T[b])
h    = N(x + N(SiLU(N(x) A)))
z[q] = dot(h, N(E[q]))
```

The FFN input and output each have their own normalization, as in Kim et al.,
§3.3, Eq. (3). When `x = N(r)`, the FFN receives `N(N(r))` and the direct
residual receives `N(r)`. The earlier `peri` run fed `N(r)` into both paths.
Every model trains only E and A (28,800 weights), with exactly the same
initialization, split, minibatches and W128 Fast AdamW settings within each
seed. The output rows always use the shared E after row normalization.
[Peri-LN, Eq. (3)](https://arxiv.org/pdf/2502.02732v3#page=4)

Each table entry is the best held-out count out of 4,656 with the first
update that attained it. The row table and the initial state are the two
controlled changes.

| Run | Operand table T | Initial state x | Seed 11 best (step) | Seed 17 best (step) | Seed 23 best (step) |
| --- | --- | --- | ---: | ---: | ---: |
| `input-both` | N(E) | N(r) | 4,321 (4,749) | 4,372 (9,250) | 4,445 (8,489) |
| `input-rows` | N(E) | r | 103 (30) | 101 (8,411) | 97 (8,861) |
| `input-sum` | E | N(r) | 4,490 (2,787) | 4,438 (4,729) | 4,399 (4,186) |
| `input-none` | E | r | 4,570 (7,918) | 4,593 (6,539) | 4,607 (2,749) |

Raw operand rows and a raw residual state together gave the highest
accuracy on each seed (98.15%, 98.65%, 98.95%). With raw operand rows,
removing the normalization of the sum improved every peak. With normalized
operand rows, the same change dropped every peak below 2.22%. The effect
of normalizing the sum therefore depended on how the operands were scaled.
All 12 FP32 trajectories stayed below 99% over 10,000 updates each. The
closest point was three correct answers short of the 4,610 required for 99%.

The release binary scores all 4,656 held-out equations after each update
and stops at the first perfect step or at 10,000. Its `check` command also
compares each forward and tied gradients with an independent FP64 reference.
From this directory run the following commands after building the binary.

```sh
mkdir -p runs
out=$(mktemp -d runs/kernite080-input-norm.XXXXXXXX)
for arm in input-none input-both input-rows input-sum; do
    for seed in 11 17 23; do
        target/release/rotate90-analytic "$arm" "$seed" 10000 1 "$out/$arm-$seed.csv" > "$out/$arm-$seed.log"
    done
done
```

### Width 32 with raw embeddings and readout

Can a width-32 Rotate90 model with 4,128 learned weights reach a perfect
held-out step? E has shape 97 × 32 and A has shape 32 × 32. Both arms use
raw operand rows, the direct residual `r = E[a] + J(E[b])`, and the logits
`z[q] = dot(h, E[q])`. Their only architectural difference is the FFN branch.

```text
plain32       h = r + SiLU(r A)
ffn-norm32    h = r + N(SiLU(N(r) A))
```

`N` is RMSNorm across the 32 channels with epsilon 1e-5 and fixed unit
gain. The matrix initialization uses variances 1/32 for E and 2/32 for A.
Each seed determines the same weights, split and batch order in both arms.
The batch size is 512 with a 48-row epoch tail. Ordinary AdamW uses betas
(0.9, 0.98), epsilon 1e-8, and ten updates of linear warmup followed by a
constant learning rate. Each step is scored on all 4,656 held-out rows.

Each entry gives the best held-out count and the first update that attained it.

| Branch | Learning rate | Weight decay | Seed 11 best (step) | Seed 17 best (step) | Seed 23 best (step) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `plain32` | 0.01 | 1 | 85 (193) | 84 (34) | 87 (11) |
| `plain32` | 0.1 | 0.0001 | 4,573 (9,039) | 4,607 (9,113) | 4,575 (9,944) |
| `ffn-norm32` | 0.1 | 0.0001 | 2,614 (6,929) | 3,686 (9,799) | 2,059 (7,279) |

At learning rate 0.1 and weight decay 0.0001, adding RMSNorm immediately
before and after the FFN lowered the held-out peak on all three seeds, from
98.22%, 98.95% and 98.26% to 56.14%, 79.17% and 44.22%. The best run was
three correct answers short of 99%. All nine runs finished 10,000 updates
below the 99% threshold at every step. The two optimizer settings differ
in both learning rate and decay.

The GPU validation compares every one of the 4,128 gradient coordinates
against central differences of a separate FP64 loss on five equations.
The maximum absolute gradient error was 4.6e-8 for `plain32` and 2.5e-7
for `ffn-norm32`. At learning rate 0.1 and weight decay 0.0001 the first
AdamW update agreed with a separate FP64 calculation for every weight.

```sh
mkdir -p runs
out=$(mktemp -d runs/kernite080-width32.XXXXXXXX)
for seed in 11 17 23; do
    target/release/rotate90-analytic plain32 "$seed" 10000 1 "$out/control-$seed.csv" 0.01 1
    for arm in plain32 ffn-norm32; do
        target/release/rotate90-analytic "$arm" "$seed" 10000 1 "$out/$arm-$seed.csv" 0.1 0.0001
    done
done
```

### Published grokking_abmod W32 Fast

Does the published W32 Fast model reach 100% on the held-out half? The
source model has one dense ReLU branch. The same raw E supplies both operand
lookups and all 97 output classes. The skip carries the raw sum.
[Source architecture](https://github.com/fxeqxmulfx/grokking_abmod/blob/f24b8a399d213baa5159f188303f5f04727a2124/web/own-channel/README.md#architecture-and-initialization)

```text
r = E[a] + J(E[b])
h = N(r + ReLU(N(r) A))
logits = h Eᵀ
```

E is 97 × 32 and A is 32 × 32, giving 4,128 parameters. Both RMSNorms
use epsilon 1e-5 and fixed unit gain. Both matrices have zero-mean normal
initialization, with variance 1/32 for E and 2/32 for A. The seed determines
the weights, 50/50 split and minibatch order. Each epoch visits 4,656
training rows with nine batches of 512 and one of 48. The loss is mean
answer-token cross entropy. AdamW uses a learning rate of 0.1, weight decay
of 0.0001 on both matrices, betas (0.9, 0.98) and epsilon 1e-8. The rate
rises linearly for ten updates and then stays at 0.1.
[Source optimizer preset](https://github.com/fxeqxmulfx/grokking_abmod/blob/f24b8a399d213baa5159f188303f5f04727a2124/web/own-channel/src/optimizer-profiles.ts#L18-L22)

Kernite 0.8.0 scored all 4,656 held-out rows at initialization and after
every AdamW update, stopping at the first perfect held-out step.

| Seed | First update ≥99% | Held-out correct then | First update at 100% | Training correct at that update |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 389 | 4,610 | 580 | 4,656 |
| 17 | 430 | 4,614 | 779 | 4,655 |
| 23 | 269 | 4,617 | 481 | 4,656 |

Sampling these curves at epoch boundaries gives the first ≥99% at epochs
39, 43 and 27, matching the source Rust/CUDA runs. Loading the three
first-hit checkpoints into the source W32 SIMD WebAssembly evaluator
reproduced the table's training and held-out scores. The minimum held-out
gap between the correct logit and its strongest competitor was 0.20675,
0.16579 and 0.07524 respectively. These measurements cover three FP32
trajectories. [Source first-hit table](https://github.com/fxeqxmulfx/grokking_abmod/blob/f24b8a399d213baa5159f188303f5f04727a2124/web/own-channel/README.md#optimizer-presets)

The GPU check compared all 4,128 gradients to central differences of a
scalar FP64 loss. The maximum absolute difference was 2.05e-7 or less.
The seed-11 initialization matches the source checkpoint SHA-256.
The following command uses the Fast defaults and saves the first perfect
weights beside each CSV as little-endian FP32, first E then A, both row-major.

```sh
mkdir -p runs
out=$(mktemp -d runs/kernite080-abmod32.XXXXXXXX)
for seed in 11 17 23; do
    target/release/rotate90-analytic abmod32 "$seed" 10000 1 "$out/abmod32-$seed.csv"
done
```

### Normalizing the W32 Fast FFN output

W32 Fast already normalizes the FFN input and the residual sum. This run
adds a parameter-free RMSNorm immediately after ReLU, before residual addition.
With `r = E[a] + J(E[b])`, its hidden state is
`h = N(r + N(ReLU(N(r) A)))` and its logits are `h Eᵀ`.
The three RMSNorms use epsilon 1e-5. Seed 11 fixes the same initialization,
split and batch order as the W32 Fast control above. Ordinary AdamW trains
the 4,128 weights of E and A with learning rate 0.1 and weight decay 0.0001.

Scoring all 4,656 held-out rows after each update gave a maximum of 4,408
(94.67%) at update 9,599. At update 10,000 the scores were 4,290 held-out
(92.14%) and 4,474 training (96.09%). The run stayed below 99% throughout.
The W32 Fast control on the same seed reached 99% at update 389 and 100% at
update 580.

At update 10,000, coordinate `E[x, 3]` (zero-based) separates all 96
nonzero residues by quadratic character. For the 48 squares its range is
−0.8441 to −0.3306. For the 48 nonsquares it is +0.4956 to +0.9559.
The checkpoint contains 97 rows of E followed by 32 rows of A. The text
dump preserves every FP32 bit when parsed back.

```sh
mkdir -p runs
out=$(mktemp -d runs/kernite080-abmod32-ffn.XXXXXXXX)
base="$out/abmod32-ffn-norm-11"
target/release/rotate90-analytic abmod32-ffn-norm 11 10000 1 "$base.csv"
target/release/rotate90-analytic dump-w32 "$base.f32" > "$base.weights.txt"
```

### Pre-normalizing both W32 sums

Does class-row normalization help when both arguments of each vector sum
receive RMSNorm? W32 Fast uses the same 4,128 raw weights, ReLU, and
parameter-free row-wise RMSNorm `N` with epsilon 1e-5. The normalized
operand sum `s` supplies both the skip and the input to the FFN.

```text
U[i] = N(E[i])
s    = N(U[a] + J(U[b]))
h    = N(s + N(ReLU(s A)))
z[q] = dot(h, E[q])   or   dot(h, U[q])
```

Seed 11 fixes the same initialization, 50/50 split and minibatch order in
both Kernite 0.8.0 runs. AdamW uses the W32 Fast learning rate of 0.1 and
weight decay of 0.0001. Every update was scored on all 4,656 held-out rows.

| Class vector | First update ≥99% | Best held-out correct | First update at best | Held-out correct at 10,000 |
| --- | ---: | ---: | ---: | ---: |
| Raw `E[q]` | 1,523 | 4,650 (99.87%) | 7,449 | 4,641 |
| Normalized `U[q]` | 5,616 | 4,650 (99.87%) | 9,176 | 4,643 |

Both runs had 4,611 correct at their first crossing of 99% and learned the
entire training half by update 10,000. The raw readout reached 99% 4,093
updates earlier. Both runs still made six held-out errors at their best.
On a five-equation batch, the maximum absolute error in the 4,128 GPU
gradients against FP64 central differences was below 1.41e-7 with raw class
rows and below 2.43e-6 with normalized class rows.

```sh
mkdir -p runs
out=$(mktemp -d runs/kernite080-abmod32-sum.XXXXXXXX)
for arm in abmod32-sum-raw-readout abmod32-sum-norm; do
    base="$out/$arm-11"
    target/release/rotate90-analytic "$arm" 11 10000 1 "$base.csv"
    target/release/rotate90-analytic dump-w32 "$base.f32" > "$base.weights.txt"
done
```

### Operand normalization and embedding weight decay

Do raw operand rows help once the classifier uses raw `E[q]`? Does AdamW
need to shrink E for the model to reach 100%? The operand table `T` is
either raw E or row-wise RMSNorm(E). In both cases
`s = N(T[a] + J(T[b]))`, `h = N(s + N(ReLU(s A)))`, and the logits are
`h Eᵀ`. Seed 11, the split, batches and learning rate of 0.1 are shared.
Matrix A has weight decay 0.0001 throughout. Only the decay on E varies.
The normalized-operand run with decay on E also appears in the preceding table.

| Operand rows | Decay on E | First update ≥99% | Best held-out correct out of 4,656 | First update at best |
| --- | ---: | ---: | ---: | ---: |
| Raw | 0 | 1,425 | 4,656 (100%) | 9,009 |
| Raw | 0.0001 | 1,338 | 4,655 (99.98%) | 8,677 |
| Normalized | 0 | 1,861 | 4,638 (99.61%) | 5,546 |
| Normalized | 0.0001 | 1,523 | 4,650 (99.87%) | 7,449 |

Raw operands gave an earlier 99% crossing and a higher peak at each decay
setting. Decay on E brought the first 99% crossing forward in both pairs.
With raw rows and zero decay on E, all 9,312 training and held-out equations
were correct at the same update. The other three runs scored every update
through 10,000. At update 9,009 the root mean square of the 97 raw embedding
row lengths was 47.923 with zero decay and 47.482 with decay 0.0001 in the
raw-operand runs. The fixed-step replay matched the original held-out
counts and losses through that update.

```sh
mkdir -p runs
out=$(mktemp -d runs/kernite080-abmod32-embedding-decay.XXXXXXXX)
for arm in abmod32-sum-raw-rows abmod32-sum-raw-readout; do
    for decay in 0 0.0001; do
        target/release/rotate90-analytic "$arm" 11 10000 1 "$out/$arm-$decay.csv" 0.1 0.0001 "$decay"
    done
done
target/release/rotate90-analytic abmod32-sum-raw-rows 11 9009 1 "$out/raw-decay-at-9009.csv" 0.1 0.0001 0.0001
for checkpoint in "$out/abmod32-sum-raw-rows-0.f32" "$out/raw-decay-at-9009.f32"; do
    target/release/rotate90-analytic dump-w32 "$checkpoint" | awk '/^E\[/ { ++n; for (i=2; i<=NF; i++) s+=$i*$i } END { print sqrt(s/n) }'
done
```

### Three residual normalization formulas with raw FFN input

With raw tied embeddings, set `r = E[a] + J(E[b])`, `f = ReLU(r A)`
and `logits = h Eᵀ`. Only the formula for `h` varies. All three seed-11
runs used the same W32 initialization, half-table split, minibatches and
AdamW settings with learning rate 0.1, zero decay on E and 0.0001 decay on A.
Every update was scored on the full held-out half.

| Hidden state | First update ≥99% | Best held-out correct out of 4,656 | First update at best |
| --- | ---: | ---: | ---: |
| `N(r + f)` | 733 | 4,656 (100%) | 1,584 |
| `N(r + N(f))` | — | 4,178 (89.73%) | 9,249 |
| `r + N(f)` | — | 2,396 (51.46%) | 6,540 |

The first model solved both halves at update 1,584. The other two ran to
10,000 updates. To reproduce this comparison after the release build, run
the following commands in the experiment directory.

```sh
mkdir -p runs
out=$(mktemp -d runs/kernite080-abmod32-h.XXXXXXXX)
for placement in sum branch-and-sum branch; do
    target/release/rotate90-analytic "abmod32-raw-norm-$placement" 11 10000 1 "$out/$placement.csv" 0.1 0.0001 0
done
```

### Exhaustive RMSNorm sweep

Run all **512** one-block W32 ReLU configurations on seed 11 with a limit of **3,000
AdamW updates per configuration**. From the repository root, start or resume
with the first command. The other two commands read the live report from
another terminal.

```sh
./experiments/rotate90_analytic/sweep.sh run
./experiments/rotate90_analytic/sweep.sh status
./experiments/rotate90_analytic/sweep.sh watch
```

The script builds the Rust release binary with Kernite 0.8.1 and runs it on
CUDA. The build uses the local `grokking` checkout described above.
Set `SWEEP_DIR` for a different output directory. The default is
`experiments/rotate90_analytic/runs/w32-rms-seed11-cap3000-wd0.0001`.
The earlier queue with zero embedding decay used `runs/w32-rms-seed11-cap3000`
in this experiment directory. To read its report, set `SWEEP_DIR` to that
directory when invoking `sweep.sh status`.
The runner checks the saved protocol before resuming a queue.

Each mask from 0 through 511 switches nine vector normalizations independently.
In the equations, `N_i` is parameter-free RMSNorm with epsilon 1e-5 when
bit `i` is set and the identity otherwise. Bits 2 and 3 act on separate
uses of the same raw sum `r`. The repeated use of E ties the raw weights.

```text
r      = N_0(E[a]) + J(N_1(E[b]))
t      = N_2(r) A
f      = ReLU(N_4(t))
h      = N_6(N_3(r) + N_5(f))
z[q]   = dot(h, N_7(E[q]))
scores = N_8(z)
```

The last normalization runs over the 97 logits of one equation before
cross-entropy. The other eight operate over 32 channels. The split, initial
weights and minibatches are identical across masks. AdamW uses the original
W32 Fast preset with learning rate 0.1, a ten-update linear warmup,
betas (0.9, 0.98), epsilon 1e-8 and weight decay 0.0001 on both the tied
embedding E and the FFN matrix A. All 4,656 held-out equations are scored at
initialization and after every update. Each run stops at its first perfect
held-out score or at the update limit. Mask 64 normalizes only the residual
sum. At the sweep's 3,000-update limit, two runs on seed 11 compared the
current preset with the earlier zero-embedding-decay setting.

| Decay on E | First update ≥99% | First update at 4,656/4,656 |
| ---: | ---: | ---: |
| 0 | 733 | 1,584 |
| 0.0001 | 767 | 1,630 |

Both runs classified all 4,656 training equations correctly at their first
perfect held-out score. Zero decay reached that score 46 updates earlier
on this mask and seed. Run the pair from the experiment directory.

```sh
mkdir -p runs
out=$(mktemp -d runs/w32-mask64-decay.XXXXXXXX)
for decay in 0 0.0001; do
    target/release/rotate90-analytic abmod32-raw-norm-sum 11 3000 1 \
        "$out/decay-mask64-$decay.csv" 0.1 0.0001 "$decay"
done
```

| Output | Contents |
| --- | --- |
| `report.md` | The masks in training, their update and their highest peak, 99% and 100% counts, and the ten leading completed cases. Refreshed every 100 updates. |
| `summary.csv` | One row per completed case, with the nine switches, stopping score, earliest best step and first 99% and 100% steps. |
| `active/` | The case that is being written. Its rename to a case directory completes it. |
| `case-000/` through `case-511/` | Final curve, result and one `best.f32` containing E followed by A in row-major little-endian FP32. Ties retain the earliest step. |

Masks train 128 at a time. All 512 share the seed, so every mask of such a wave
takes the same update on the same minibatch, and one kernel launch advances
them all. A mask that stops leaves its wave, which goes on without it, and
its case is then written from what the host has kept. The results are those of
masks trained one at a time. The GPU tests compare the curve, the statistics
and the saved weights bit for bit.

In a terminal, this sweep, the depth sweeps and the projected grid keep a progress
bar below their messages, redrawn after every chunk of updates. Output to a
file or a pipe has no bar.

```text
[██████░░░░░░░░░░░░░░░░░░░░░░░░] 22.3%, about 1m 18s left, 1s elapsed, 2560/4096 masks of d8-relu-h32 (cell 1/2)
```

The bar is the share of the mask-updates that need no more training. A stopped
mask counts for its whole budget. The elapsed time is of this launch, and the
cases that an earlier one finished count as done but not toward the rate. The
time left is an estimate. It assumes the rate since the GPU began to train,
which includes how often masks stopped early, and is at least what the longest
running mask needs. The grid prices the cells that have not begun by their
number of weights, at the rate of the cell in training, so the estimate shifts
when a cell with another activation or FFN width begins.

Ctrl+C interrupts the sweep. The same launch command keeps completed cases
and starts the masks of the interrupted wave that had not stopped again at
update zero. A writer lock protects the queue. Updated reports and completed
case directories are published by rename so readers can inspect them while
training continues.

The column `elapsed_seconds` counts from the first update of the wave to the end
of the row's update on the GPU clock, scoring included. The masks of a wave
share it. It is the time of the wave and says nothing about one mask. A
curve of an earlier run measures its mask alone.

To discard all completed cases and a partly written case, stop the writer and run
`./experiments/rotate90_analytic/sweep.sh reset` from the repository root.
This removes their curves and best weights, resets the reports to 0/512 and
leaves the queue idle. The next launch starts at mask 0. Reset honors
`SWEEP_DIR`, verifies the sweep protocol and takes the same writer lock as training.
An explicit reset targeting the earlier queue also prepares that directory
for uniform decay after deleting its old results.

The 512 weight files total 8.06 MiB. At 3,000 updates per case the curves
and results together with the weights are estimated at 60–70 MiB from the
seed-11 CSVs. A clean release build used another 49 MiB on the test machine.

The GPU diagnostic compares the forward pass and sampled gradient coordinates
of the single-model engine against a scalar FP64 reference for every mask. Masks
281, 454 and 511 check all 4,128 gradient coordinates. The GPU tests of the queue
train masks through it and compare them with the single-model engine: 39 masks
over 40 updates, a mask that stops by itself at update 1,009 inside a wave, mask 3
against an explicit AdamW run with a single weight decay, and three mask curves
against the original residual formulas. The tests of the cohort compare scores,
gradients, AdamW updates and loss sums with the single-model engine bit for bit and
with plain Rust FP64 within rounding.

```sh
target/release/rotate90-analytic check
cargo test --release --locked sweep::tests::gpu_ -- --ignored --test-threads=1
cargo test --release --locked cohort::tests -- --ignored --nocapture --test-threads=1
```

### capri-mini

capri-mini is the real Rotate90 W32 model with mask 92 and a shared
multiplier `1/sqrt(2*L)` across `L` ReLU blocks. The input is the raw
tied embedding sum with a quarter-turn on the second operand. Each block
has its own width-32 matrix.

The embeddings and FFN matrices start from centered Gaussian weights with
variance `2/32` and standard deviation `1/4`. This is the `embedding-he`
configuration from the initialization sweep.

```text
x = E[a] + J(E[b])
for j = 1, …, L:
    n = RMSNorm(x)
    f = ReLU(RMSNorm(n A[j]))
    x = n + f / sqrt(2*L)
h = RMSNorm(x)
z[q] = dot(h, E[q])
```

Mask 92 normalizes the FFN input, the skip, the pre-ReLU activations and
the final hidden state before the tied readout.
All RMSNorms use epsilon `1e-5`. The common multiplier is the largest
one that guarantees a one-half budget on the sum of squared local writes
in the ReLU blocks for all weights and inputs.
[Lean theorem](../../src/Transformer/Rotate90/Scale/Sharp.lean)
[Lean model and initialization](../../src/Transformer/Rotate90/CapriMini/Defs.lean)

From the repository root:

```sh
./experiments/rotate90_analytic/sweep.sh capri-mini
./experiments/rotate90_analytic/sweep.sh capri-mini 256 11 20000
./experiments/rotate90_analytic/sweep.sh capri-mini 256 11 3000 64
```

The arguments are layers, seed, maximum updates and FFN width, with defaults
16, 11, 20,000 and 32. The W32 FFN uses the depth sweep's BF16 forward
products, FP32 backward pass and W32 Fast AdamW. It scores all 4,656
held-out rows every update and stops at the first perfect score, the cap
or a nonfinite loss. The default output directory is
`runs/capri-mini-w32-depth<LAYERS>-seed<SEED>-cap<MAX_UPDATES>-mask92`
under this experiment. The `rotate90` benchmark command uses Gaussian
embedding variance `1/32`, accepts an optional mask after the budget
and records its results under `runs/rotate90-w32-*`.
Set `SWEEP_DIR` to override the output path. Each directory contains the
protocol, report, summary and the case's curve and best weights when it
has a finite evaluation. Rerunning the same command retains its completed case.

With seed 11, the first perfect held-out scores came at updates 2,019,
917 and 2,174 for depths 16, 256 and 512, respectively. The depth-256
and depth-512 scores, losses and best weights reproduced the corresponding
`embedding-he` runs exactly.

#### Inner FFN width at depth 256

The inner width `H` is a separate hyperparameter. The native command uses the
original single-matrix block at 32. Its projected widths 64, 128 and 256
use a learned projection back to the 32 residual channels and append
`-ffn<H>` to the default output directory. A projected layer computes
`n = RMSNorm(x)`, `f = ReLU(RMSNorm(n @ Up))` and
`x = n + (f @ Down) / sqrt(2*L)`. The two matrices have shapes
`[32, H]` and `[H, 32]` and Gaussian fan-in variances `2/32` and
`2/H`. A saved checkpoint stores the tied table followed by each
layer's row-major Up and Down matrices.

The [Lean forward model](../../src/Transformer/Rotate90/CapriMini/Projected.lean)
treats `H` as any positive integer independent of residual width and depth.
For residual width `D` and depth `L`, it gives `D * (97 + 2 * L * H)`
parameters and specifies the two fan-in variances and checkpoint offsets.
The squared local write is the mean square of `f @ Down` times
`1/(2*L)`. The one-half total bound above applies to the original
single-matrix block, whose write is directly bounded by pre-ReLU RMSNorm.

The [real-arithmetic optimizer model](../../src/Transformer/Rotate90/CapriMini/ProjectedTraining.lean)
uses the same split and minibatches and differentiates both projections.
`CapriMini.Projected.fast 64 256 11 3000` gives the configuration of the
width-64 comparison arm. The existing W32 and compact trajectories and
their certificates use the original single-matrix model in
[`CapriMini.Training`](../../src/Transformer/Rotate90/CapriMini/Training.lean).

The depth-256 comparison uses seed 11, the same embedding initialization,
split, minibatch order, and W32 Fast AdamW with a 3,000-update budget.
Width 32 uses the fused W32 kernels and evaluates every update. Projected
widths use layer-by-layer GEMM with BF16-rounded forward operands, an FP32
backward pass and evaluation every ten updates and at the cap. Both paths
score all 4,656 held-out equations at an evaluation.

| FFN width | Parameters | First ≥99% | First 100% | Peak correct | Last update | Wall time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 (×1) | 265,248 | 406 | 917 | 4,656 | 917 | 4.41 |
| 64 (×2) | 1,051,680 | — | — | 73 | 3,000 | 143.78 |
| 128 (×4) | 2,100,256 | — | — | 69 | 3,000 | 175.61 |
| 256 (×8) | 4,197,408 | — | — | 78 | 3,000 | 226.68 |

The original capri-mini reproduced its held-out curve and best weights.
All three projected widths peaked at initialization and finished with
33 correct. Wall time includes setup, training and scoring on the RTX 3050
Laptop GPU. The runs compare the original block with three learned
down-projection variants under one optimizer setting and one seed.

```sh
cd experiments/rotate90_analytic
cargo build --release --locked
mkdir -p runs
out=$(mktemp -d "$PWD/runs/capri-ffn-width.XXXXXXXX")
for width in 32 64 128 256; do
    /usr/bin/time -f '%e' -o "$out/ffn$width.seconds" \
        target/release/rotate90-analytic capri-mini 256 11 3000 "$out/ffn$width" "$width"
done
```

#### Normalization across the projected FFN

Does normalizing the output of the down projection improve the projected
FFN at depth 256, and how does it interact with the other RMSNorm sites?
The sweep runs all 1,024 combinations in the projected model. For each
mask from 0 to 511, adding 512 turns on RMSNorm after `Down` before
multiplying by the residual gain. Masks 92 and 604 are one such pair.

| Bit value | RMSNorm site |
| ---: | --- |
| 1 | Numerator embedding |
| 2 | Denominator embedding before the quarter-turn |
| 4 | FFN input before `Up` |
| 8 | Residual skip |
| 16 | After `Up`, before ReLU |
| 32 | After ReLU, before `Down` |
| 64 | Final hidden state before tied scoring |
| 128 | Class embedding |
| 256 | Logits |
| 512 | After `Down`, before the residual gain |

The comparison uses residual width 32, FFN width 64, 256 layers, seed 11,
He initialization, gain `1/sqrt(512)` and Fast AdamW. The seed fixes the
initial weights, the equal train and held-out splits, and the minibatch
order in all arms. Held-out scoring runs every ten updates. Each
arm stops at 100% held-out accuracy or 10,000 updates.

The width-64 sweep runs in the fused depth-sweep engine in `src/stacks`.
It trains masks in parallel GPU slots, uses BF16 tensor-core
products in the forward pass and uses unrounded FP32 factors in the
backward pass. Each inner RMSNorm spans all 64 channels. The final
`best.f32` checkpoints use the row-major embedding, Up and Down layout
described above. The command below skips completed masks on rerun.

```sh
cd experiments/rotate90_analytic
cargo build --release --locked
target/release/rotate90-analytic capri-projected-norms 256 11 10000 \
    runs/capri-projected-norms-1024-d256-h64-s11-cap10000 64
```

The seed and depth replay uses the 74 masks from this sweep that reached
100% held-out accuracy with both operand norms enabled or both disabled.
It keeps the FFN width and update budget and uses the residual gain
`1/sqrt(2*depth)` at each depth. The optional mask IDs after the width
restrict the queue. With no IDs, the command still runs all 1,024 masks.

```sh
cd experiments/rotate90_analytic
cargo build --release --locked
masks=(
    16 20 68 71 116 144 148 199 208 243 512 515 523 528 532 535 539 544
    560 563 564 567 575 576 579 580 583 588 592 595 604 607 612 615 620
    627 631 636 640 644 656 660 672 676 679 688 691 692 704 707 708 711
    720 727 736 740 743 752 755 756 776 779 796 811 828 843 895 907 912
    920 940 943 963 983
)
for depth in 256 128 512; do
    for seed in 17 23; do
        target/release/rotate90-analytic capri-projected-norms "$depth" "$seed" 10000 \
            "runs/projected-norms-74/d${depth}-s${seed}" 64 "${masks[@]}" || exit
    done
done
```

The extended grid adds three independent RMSNorm sites, a choice of activation
and a switch of the residual gain.

| Bit value | Choice when enabled |
| ---: | --- |
| 1024 | Normalize the full sum after every residual addition |
| 2048 | Normalize `E[a] + J(E[b])` once before the stack |
| 4096 | Use SiLU in every layer |
| 8192 | Normalize the branch after multiplying it by the residual gain |
| 16384 | Add the branch without the residual gain `1/sqrt(2*depth)` |
| 32768 | Use SwiGLU in every layer |

SwiGLU is `(SiLU(x G) * (x U)) D`, with a gate `G` and a value `U` of 32 by 96 and a `D` of
96 by 32, without biases. Its 9,216 weights per layer are 1.125 times the 8,192 of a
pointwise layer of width 128. Bit 16 normalizes both Up outputs, `x G` and `x U`, each by its
own RMS, and bit 32 the product of the two after the activation. A mask has at most one of
bits 4096 and 32768. The initialization is He normal, with variance 2 / fan-in in each
matrix.

The previous skip switch continues to normalize only the skip operand before
addition. Bit 8192 adds `RMSNorm(gain * write)` to that operand, where
`write` includes the norm selected by bit 512. The original projected
command with no mask IDs still sweeps its
1,024 ReLU masks. At widths 32, 64 and 128 it also accepts explicit expanded IDs
of ReLU and SiLU, from 0 through 32,767, and at width 96 those of SwiGLU, from 32,768
through 65,535. Bits 16 and 32 then refer to the sites before and after the
selected activation. Width 128 ran in the single-model engine before; its runs are not
mixed with those after.

One switch of the grid normalizes the rows of the embedding table wherever they are read:
bits 1, 2 and 128 (131 together, RMSNorm of each row of `E[a]`, of `E[b]` before the quarter-turn, and of
`E[q]`) are on together or off together. The norm of `E[a] + J(E[b])`, bit 2048, is a switch of its own.
The grid runs all 2,048 settings of the other ten normalization sites (that one among them) and the
residual gain with the embeddings raw and normalized, which are 2,048 pairs of masks
`m` and `m + 131`, for each pair of depth (128, 256, 512) and
activation (ReLU and SiLU at FFN width 128, SwiGLU at 96), for 36,864 configurations
at the given seed. The default budget is 1,000 updates per mask. The nine output
directories are restartable and use the residual gain for their own depth.

The grid used to keep bits 1 and 2 off and had bit 128 as a switch of its own. Its masks without
bit 128 are the raw half of this one, and `--reuse DIRECTORY` copies the finished ones into the new
directory, whose `protocol.txt` has to have the same settings apart from the list of masks. A copied case has
a `source.txt`. The masks with bit 128 alone are not part of the grid any more. A directory of the earlier
grid is refused as an output, because its masks are others.

The grid saves learning curves and results. Use the explicit mask command
to save a best-weight checkpoint for a selected configuration.
The budget is a screening endpoint and defines which runs can reach 100%
in this grid.

```sh
cd experiments/rotate90_analytic
cargo build --release --locked
target/release/rotate90-analytic capri-projected-norms-grid 11 \
    runs/capri-projected-joint-input-grid-s11-cap1000
```

`--depths`, `--activations` and `--ffn-width` choose a part of the grid, or pointwise layers of
width 32 or 64. A cell at another width than the grid's has it in its directory, as in `d32-relu-h32`.
This is ReLU at FFN width 32 (x1), depths 32, 64 and 128, with the raw half of the first
seed from the earlier grid:

```sh
target/release/rotate90-analytic capri-projected-norms-grid 11 \
    runs/capri-projected-embedding-grid-x1-s11-cap1000 1000 \
    --depths 32,64,128 --activations relu --ffn-width 32 \
    --reuse runs/capri-projected-joint-input-grid-x1-s11-cap1000
```

The grid ends with a report, which `capri-embedding-report DIRECTORY` prints again. It reads the cells'
`summary.csv` and fails if the columns `numerator`, `denominator` and `class` differ in a row, if they are not
the bits of its mask, or if a mask has no partner. Per depth and mode it counts the masks that reach at least
99% and exactly 100%, and names the masks that reach 100% first.

After seeds 11, 17 and 23 finish this width-32 ReLU grid at all three
depths, export those nine cells to SQLite:

```sh
cd experiments/rotate90_analytic
./export_embedding_grid_db.sh
sqlite3 -header -column runs/capri-projected-embedding-grid-x1.sqlite3 \
    'SELECT seed, depth, COUNT(*) AS masks, COUNT(first100) AS perfect
     FROM sweeps JOIN masks ON masks.sweep_id = sweeps.id
     GROUP BY seed, depth ORDER BY seed, depth;'
```

The exporter reopens each completed grid with the release binary in a
temporary directory with CUDA hidden. It compares the regenerated
protocols and summaries byte for byte. The database stores the binary's
SHA-256, each cell's protocol, every mask's result and every saved
evaluation. An optional output path creates the database under a
different name.

**Another 1,000 updates for masks 663, 675 and 2624.** How many of the runs
still short of 100% at update 1,000 get there by update 2,000? The grid saved
the curves without optimizer state. We replayed those nine runs from
initialization on the RTX 3050 with the binary identified by
`build_info.binary_sha256` in the grid database. Every recorded held-out
score and loss through update 1,000 matched the original curve. The 18 runs
that already reached 100% keep their original results. Each replay stops at
the first recorded perfect score or at update 2,000.

| Mask | Reached 100% by 1,000 | Reached 100% by 2,000 | Mean peak accuracy by 2,000 | Mean updates to 99% (hits) | Mean updates to 100% (hits) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 663 | 7/9 | 8/9 | 95.41% | 532.5 (8/9) | 676.3 (8/9) |
| 675 | 8/9 | 9/9 | 100.00% | 660.0 (9/9) | 785.6 (9/9) |
| 2624 | 3/9 | 6/9 | 99.99% | 574.4 (9/9) | 980.0 (6/9) |

At depth 128 with seed 23, mask 675's peak rose from 2,309 correct answers
at update 990 to 4,656 at update 1,700. It first recorded 99% at update
1,280. Mask 663 reached 100% with that same depth and seed at update 1,260.
Its depth-128 run with seed 11 peaked at 2,734 correct (58.72%) at update
1,180. All three of mask 2624's remaining runs reached a peak of 4,655
correct (99.98%). The threshold times in the table average only the runs
that reached the corresponding threshold.

With the three width-32 ReLU grids above available, run this from
`experiments/rotate90_analytic`:

```sh
cargo build --release --locked
out=runs/capri-projected-three-mask-cap2000
bin=target/release/rotate90-analytic
"$bin" capri-projected-norms 32 11 2000 "$out/s11-d32" 32 2624
"$bin" capri-projected-norms 128 11 2000 "$out/s11-d128" 32 663 2624
"$bin" capri-projected-norms 32 17 2000 "$out/s17-d32" 32 2624
"$bin" capri-projected-norms 64 17 2000 "$out/s17-d64" 32 2624
"$bin" capri-projected-norms 64 23 2000 "$out/s23-d64" 32 2624
"$bin" capri-projected-norms 128 23 2000 "$out/s23-d128" 32 663 675 2624
gnuplot -c plot_projected_three_masks.gp
```

**The 32 masks retained by steps 1–7 through 10,000 updates.** Does
normalizing the shared embedding rows help even when we give the raw rows
more time? The
[mask condition for steps 1–7](../../src/Transformer/Rotate90/Scale/ProjectedFirstSeven.lean)
leaves five switches free. We pair each mask with the mask that differs
only in bits 1, 2 and 128. Each side has 16 masks and 144 runs across
depths 32, 64 and 128 and seeds 11, 17 and 23, with FFN width 32 throughout.

The original grid recorded 126 first hits at 100% by update 1,000. The
extension above recorded two more for the masks in these pairs. We kept
those first-hit times and replayed the other 160 cases from initialization
on the RTX 3050 using the binary SHA-256 recorded in the grid database.
Each run stops at the first measured 100% or at 10,000 updates, with an
evaluation every ten updates.

The 162 extended curves match the original held-out scores and losses
through update 1,000. At that cutoff the normalized rows give 30 more
perfect runs. By update 10,000 the lead is five.

| Update budget | Raw rows (out of 144) | Normalized rows (out of 144) |
| ---: | ---: | ---: |
| 1,000 | 48 | 78 |
| 2,000 | 85 | 113 |
| 5,000 | 110 | 122 |
| 10,000 | 118 | 123 |

In 102 pairs both runs reach 100%. The normalized run gets there first
in 67 pairs, the raw run in 34, and one pair ties. Another 21 pairs
reach 100% only with normalized rows and 16 only with raw rows. Neither
run reaches it in the last five pairs.

| Raw mask | Normalized mask | Raw hits by 10,000 (out of 9) | Normalized hits by 10,000 (out of 9) |
| ---: | ---: | ---: | ---: |
| 512 | 643 | 7 | 8 |
| 516 | 647 | 9 | 8 |
| 528 | 659 | 9 | 8 |
| 532 | 663 | 9 | 8 |
| 544 | 675 | 8 | 9 |
| 548 | 679 | 8 | 8 |
| 560 | 691 | 7 | 8 |
| 564 | 695 | 7 | 7 |
| 2560 | 2691 | 8 | 8 |
| 2564 | 2695 | 8 | 7 |
| 2576 | 2707 | 4 | 7 |
| 2580 | 2711 | 6 | 6 |
| 2592 | 2723 | 7 | 9 |
| 2596 | 2727 | 7 | 8 |
| 2608 | 2739 | 8 | 8 |
| 2612 | 2743 | 6 | 6 |

For the pair 544 and 675, the raw mask catches up in five more runs
after update 1,000. The last of those is the depth-128 run with seed 17,
which reaches 100% at update 7,500 with raw rows and 600 with normalized
rows. At depth 128 with seed 23, mask 544 peaks at 4,648 of 4,656 correct
by the cap, while mask 675 reaches 100% at update 1,700.

With the grid database and the earlier 2,000-update extension available,
run the following in Bash from `experiments/rotate90_analytic`. The Rust
runner saves each group's curves and summary in the corresponding
directory under `runs/`.

```sh
set -euo pipefail
raw=runs/capri-projected-first-seven-raw-cap10000
normalized=runs/capri-projected-first-eight-cap10000
db=runs/capri-projected-embedding-grid-x1.sqlite3
bin=target/release/rotate90-analytic
read -r binary_hash _ < <(sha256sum "$bin")
test "$binary_hash" = "$(sqlite3 -readonly "$db" 'SELECT binary_sha256 FROM build_info;')"

replay() {
    local out=$1 row_bits=$2 handled_separately=$3
    local depth seed mask_ids
    local -a masks
    mkdir -p "$out"
    sqlite3 -readonly -separator $'\t' "$db" "
        SELECT depth, seed, group_concat(mask, ' ' ORDER BY mask)
        FROM sweeps JOIN masks ON masks.sweep_id = sweeps.id
        WHERE (mask & (16384 | 8192 | 512 | 8 | 1024 | 256 | 64)) = 512
          AND (mask & 131) = $row_bits AND (mask & (4096 | 32768)) = 0
          AND first100 IS NULL AND nonfinite_at IS NULL
          $handled_separately
        GROUP BY depth, seed ORDER BY depth, seed;" > "$out/replay-plan.tsv"
    while IFS=$'\t' read -r depth seed mask_ids; do
        read -ra masks <<< "$mask_ids"
        "$bin" capri-projected-norms "$depth" "$seed" 10000 \
            "$out/s${seed}-d${depth}" 32 "${masks[@]}"
    done < "$out/replay-plan.tsv"
}

replay "$normalized" 131 'AND NOT (depth = 128 AND ((mask = 663 AND seed IN (11, 23))
                                                OR (mask = 675 AND seed = 23)))'
"$bin" capri-projected-norms 128 11 10000 "$normalized/s11-d128-case-663" 32 663
replay "$raw" 0 ''
```

For each budget, count a run if its `first100` is at most that budget.
Use the original grid for its 126 completed runs, the earlier extension
for depth 128 and seed 23 with masks 663 and 675, and the new
`summary.csv` files for the other 160 runs.

**Two more seeds for the eight masks retained by steps 1–9.** With only
three seeds, the gap at 10,000 updates was three runs for both RMSNorm
sites around ReLU. We chose seeds 29 and 31 before running the eight
[retained masks](../../src/Transformer/Rotate90/Scale/ProjectedFirstNine.lean).
The new seeds add 48 runs at depths 32, 64 and 128. Each run uses FFN
width 32, the original optimizer and binary, and one held-out evaluation
every ten updates. The run stops at the first measured 100% or at 10,000
updates. The original three seeds and the two new seeds give 15 runs per
mask, or 60 matched pairs per switch.

The new seeds reach 100% in 43 of 48 runs. Across all five seeds the
count is 108 of 120. At 10,000 updates the largest gap is for RMSNorm
of the operand sum, with four more perfect runs when it is off. The
off setting leads at each depth, with 20 versus 18 at depth 32, 19
versus 18 at depth 64, and 17 versus 16 at depth 128.

| RMSNorm site | Bit | New seeds off / on (out of 24 each) | All seeds off / on (out of 60 each) |
| --- | ---: | ---: | ---: |
| Before ReLU | 16 | 21 / 22 | 55 / 53 |
| After ReLU | 32 | 22 / 21 | 53 / 55 |
| Operand sum | 2048 | 23 / 20 | 56 / 52 |

| Mask | New seeds reaching 100% (out of 6) | All seeds reaching 100% (out of 15) |
| ---: | ---: | ---: |
| 643 | 6 | 14 |
| 659 | 5 | 13 |
| 675 | 6 | 15 |
| 691 | 6 | 14 |
| 2691 | 5 | 13 |
| 2707 | 6 | 13 |
| 2723 | 4 | 13 |
| 2739 | 5 | 13 |

Both 675 and its pre-ReLU RMSNorm partner 691 reach 100% in all six new
matched runs. Mask 691 gets there first in four. Across all 15 runs,
only 675 reaches 100% every time. Turning on operand-sum RMSNorm alone
in 675 gives mask 2723, which reaches 100% in four of the six new runs
and 13 of 15 overall.

With the original grid database available, run the following in Bash
from `experiments/rotate90_analytic`. Use `first100` in the new and
earlier summaries to compare runs at the same depth and seed.

```sh
set -euo pipefail
out=runs/capri-projected-first-nine-seeds29-31-cap10000
db=runs/capri-projected-embedding-grid-x1.sqlite3
bin=target/release/rotate90-analytic
masks=(643 659 675 691 2691 2707 2723 2739)
read -r binary_hash _ < <(sha256sum "$bin")
test "$binary_hash" = "$(sqlite3 -readonly "$db" 'SELECT binary_sha256 FROM build_info;')"
for depth in 32 64 128; do
    for seed in 29 31; do
        "$bin" capri-projected-norms "$depth" "$seed" 10000 \
            "$out/s${seed}-d${depth}" 32 "${masks[@]}"
    done
done
```

**Five more seeds for the four masks retained by steps 1–10.** With the
operand-sum switch fixed off, the remaining choices are RMSNorm before
and after ReLU. The original five seeds gave a gap of two perfect runs
for each switch at 10,000 updates. We chose seeds 37, 41, 43, 47 and 53
for all four [retained masks](../../src/Transformer/Rotate90/Scale/ProjectedFirstTen.lean).
The 60 added runs use the original binary and optimizer at FFN width 32
and depths 32, 64 and 128. We evaluate every ten updates and stop each
run at the first measured 100% or at 10,000 updates.

The five added seeds reach 100% in 53 of 60 runs. For both sites, the
on setting has one more perfect run on the added seeds. Across all ten
seeds, the largest gap is three runs for the normalization after ReLU.

| RMSNorm site | Bit | Added seeds off / on (out of 30 each) | All seeds off / on (out of 60 each) |
| --- | ---: | ---: | ---: |
| Before ReLU | 16 | 26 / 27 | 55 / 54 |
| After ReLU | 32 | 26 / 27 | 53 / 56 |

| Mask | Added seeds reaching 100% (out of 15) | All seeds reaching 100% (out of 30) |
| ---: | ---: | ---: |
| 643 | 13 | 27 |
| 659 | 13 | 26 |
| 675 | 13 | 28 |
| 691 | 14 | 28 |

Masks 675 and 691 differ only at bit 16. Both reach 100% in 28 runs
across all ten seeds. On the five added seeds there are 12 pairs where
both reach 100%. Mask 691 is earlier in eleven and 675 is earlier in
one.

**The operand-sum check on the same ten seeds.** Before fixing step 10,
four other masks have bit 2048 set. They differ from 643, 659, 675 and
691 only by that bit. We ran all four on the same five added seeds
at each depth, giving 60 additional runs and 120 matched pairs for
the operand-sum comparison across all ten seeds.

The five added seeds give 53 perfect runs with the bit off and 47 with
it on, out of 60 per setting. Across all ten seeds the counts are 109
and 99 out of 120. In 19 pairs only the off setting reaches 100% and
in nine only the on setting does.

| Depth | Operand-sum norm off (out of 40) | Operand-sum norm on (out of 40) |
| ---: | ---: | ---: |
| 32 | 40 | 36 |
| 64 | 35 | 32 |
| 128 | 34 | 31 |

Mask 675 reaches 100% in 28 of 30 runs and its partner 2723 in 27 of
30. On the five added seeds alone the counts are 13 and 14 out of 15.
The pooled comparison over the four mask pairs favors clearing bit
2048 at the 10,000-update cutoff.

Run both groups in Bash from `experiments/rotate90_analytic`. Match
each `first100` with the other setting at the same depth and seed.

```sh
set -euo pipefail
db=runs/capri-projected-embedding-grid-x1.sqlite3
bin=target/release/rotate90-analytic
read -r binary_hash _ < <(sha256sum "$bin")
test "$binary_hash" = "$(sqlite3 -readonly "$db" 'SELECT binary_sha256 FROM build_info;')"

run_cells() {
    local out=$1 depth seed
    shift
    for depth in 32 64 128; do
        for seed in 37 41 43 47 53; do
            "$bin" capri-projected-norms "$depth" "$seed" 10000 \
                "$out/s${seed}-d${depth}" 32 "$@"
        done
    done
}

run_cells runs/capri-projected-first-ten-seeds37-53-cap10000 643 659 675 691
run_cells runs/capri-projected-first-nine-seeds37-53-cap10000 2691 2707 2723 2739
```

**The last two masks on twenty more seeds.** Mask 675 leaves bit 16 clear
and mask 691 enables RMSNorm immediately before ReLU. We chose twenty
new seeds before running either mask. Each seed is shared by both masks
at each of depths 32, 64 and 128, giving 60 new matched pairs. We used the
original binary and optimizer at FFN width 32. We evaluate every ten
updates and stop at the first measured 100% or at 10,000 updates.

At a common hidden state, let `u` be the raw Up output and `a = ReLU(u)`.
Both paths can use the raw Down projection of `a` and one RMSNorm with an
effective epsilon. It is `eps * (eps + meanSquare(a))` for 675 and
`eps * (eps * (eps + meanSquare(u)) + meanSquare(a))` for 691. Their
difference is `eps² * (eps + meanSquare(u) - 1)`. The two full forward
passes start at the same operand sum and evaluate this expression on
their own states in each layer.
[Exact block and logit equations in Lean](../../src/Transformer/Rotate90/Scale/ProjectedPreReluNorm.lean)

Each mask reaches 100% in 53 of 60 runs on the added seeds and 81 of 90
on all thirty seeds. The added seeds include five pairs where only
675 succeeds and five where only 691 succeeds.

| Depth | Added seeds 675 (out of 20) | Added seeds 691 (out of 20) | All seeds 675 (out of 30) | All seeds 691 (out of 30) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 18 | 19 | 28 | 29 |
| 64 | 19 | 19 | 28 | 28 |
| 128 | 16 | 15 | 25 | 24 |
| All | 53 / 60 | 53 / 60 | 81 / 90 | 81 / 90 |

Among the 48 added pairs in which both masks reach 100%, 691 gets there
first in 26 and 675 in 22. Across all seeds, both reach it in 74 pairs.
Mask 691 is earlier in 43 and 675 in 31. Across those same 74 pairs, the
mean counts are 1,123.1 updates for 675 and 1,123.6 for 691. Seven pairs
succeed only with each mask and two with neither.

**Step 12 selects capri-norm.** The two masks have the same overall
attainment rate and nearly the same mean update count on shared
successes. Clearing bit 16 skips the extra Up reduction and rescaling
in the CUDA forward pass and the extra normalization-gradient reduction
and Up recomputation in the backward pass. We select mask 675 on
per-update work. In this configuration, capri-micro traverses each
projected ReLU layer once in order.
[CUDA implementation](src/stacks/program.rs) ·
[Lean model](../../src/Transformer/Rotate90/CapriMicro/CapriNorm.lean)

**How far chance explains steps 7–12.** Steps 1–11 each keep the setting
with more perfect runs, however small the margin; step 12 finds a tie and
decides on cost. Only pairs at the same depth and seed in which exactly one
setting reaches 100% separate the two settings. If a switch did nothing,
each such pair would be a fair coin. The table gives those pairs and the
exact two-sided sign-test probability of a split at least as uneven. The
sweep rows pair all 4,096 masks at 1,000 updates. Steps 7 and 8 pair the
masks left by steps 1–6 at 1,000 updates, and the other rows pair the
retained masks at 10,000 updates.

| Comparison | Only off | Only on | p |
| --- | ---: | ---: | ---: |
| Sweep, embedding rows (bits 1, 2, 128) | 381 | 325 | 0.038 |
| Sweep, before ReLU (bit 16) | 270 | 280 | 0.70 |
| Sweep, after ReLU (bit 32) | 300 | 296 | 0.90 |
| Step 7, final state (bit 64), 1,000 updates | 84 | 34 | 5·10⁻⁶ |
| Step 8, embedding rows, final norm off, 1,000 updates | 19 | 49 | 0.0004 |
| Step 8, embedding rows, final norm on, 1,000 updates | 34 | 20 | 0.076 |
| Sweep outside the step-8 pool, embedding rows | 362 | 276 | 0.0008 |
| Step 8, embedding rows, final norm off, 10,000 updates | 16 | 21 | 0.51 |
| Step 8 pool, first to 100% at 10,000 updates (raw, normalized) | 34 | 67 | 0.0013 |
| Step 9, FFN input (bit 4), seeds 11/17/23 | 9 | 2 | 0.065 |
| Step 9, before ReLU (bit 16), seeds 11/17/23 | 12 | 5 | 0.14 |
| Step 10, operand sum (bit 2048), decision seeds 11–31 | 8 | 4 | 0.39 |
| Step 10, operand sum, check seeds 37–53 | 11 | 5 | 0.21 |
| Step 10, operand sum, all ten seeds | 19 | 9 | 0.087 |
| Step 11, after ReLU (bit 32), ten seeds | 4 | 7 | 0.55 |
| Step 12, before ReLU (bit 16), thirty seeds | 7 | 7 | 1 |

The sign test asks whether a switch does anything at all. It treats every
pair as an independent coin, which overstates how well a direction is
established: every pair at 1,000 updates, and every step-8 pair at 10,000,
comes from seeds 11, 17 and 23 at three depths, and the pairs of one
seed-and-depth cell share their initial weights and data split. The cells
differ more than one shared coin allows. In the sweep's row switch, seed 17
splits 21–5 for raw rows at depth 128 and 19–44 against them at depth 64,
and a test that all nine cells share one proportion gives chi-square 28.9
on 8 degrees of freedom (p = 0.0003). The second table takes each cell as
one unit: the cells and seeds whose split agrees with the pooled direction,
and a two-sided one-sample t-test on the nine per-cell differences, which
itself assumes independent cells. With three seeds, no test with the seed as
its unit can go below 0.25.

| Comparison | Cells agreeing | Seeds agreeing | t-test on cells |
| --- | ---: | ---: | ---: |
| Step 7, final-state norm off | 8 of 9 | 3 of 3 | 0.019 |
| Step 8 pool, normalized rows | 6 of 9 | 3 of 3 | 0.047 |
| Step 8, final norm on, raw rows | 5 of 9 | 2 of 3 | 0.27 |
| Step 8, reversal between the two pools | 7 of 9 | 3 of 3 | 0.032 |
| Sweep, raw rows | 6 of 9 | 3 of 3 | 0.25 |
| Sweep outside the step-8 pool, raw rows | 8 of 9 | 3 of 3 | 0.065 |
| Step 8, first to 100% at 10,000 updates, normalized rows | 7 of 9 | 3 of 3 | 0.042 |

The reversal row takes, in each cell, the raw-row lead with the final norm
on minus the raw-row lead with it off. Steps 7 and 8 are not inert, and all
three seeds agree on the direction of step 7, of the step-8 pool, of the
reversal and of the step-8 speed lead; the pooled Fisher test of the
reversal (p = 0.0001) overstates it as the sign tests do. At 10,000
updates the step-8 pool no longer separates on success, and normalized
rows win on speed instead: of the 101 untied pairs where both reach 100%,
they finish first in 67. In step 12 the 74 pairs that both solved split 31
for 675 and 43 for 691 on which got there first, with p = 0.20. No
decision of steps 9–11 has a sign-test probability below 0.05, and pairs
sharing a cell would only make those probabilities larger: under this rule
they are tie-breaks, and the same runs would have allowed the other
setting. Run from `experiments/rotate90_analytic`:

```sh
./paired_splits.sh            # or ./paired_splits.sh PATH_TO_RUNS
```

The real-arithmetic forward bound at residual width `n` and depth `L`
is `|logit| ≤ n (2 + L g)`, where `g = 1 / sqrt(2 L)`. The two normalized
operand rows contribute at most `2 sqrt(n)` to the hidden-state norm.
Each residual write can add at most `g sqrt(n)`. At width 32 and depth
128, this gives `|logit| ≤ 320` for every class and all weights.
[Forward bounds in Lean](../../src/Transformer/Rotate90/CapriMicro/ForwardBounds.lean)

For the real backward pass, let `U` and `D` be a layer’s Up and Down
matrices. Let `r_relu` and `r_down` be the RMSNorm divisors evaluated at
that layer’s ReLU output and Down output. The layer can amplify the state
cotangent by at most `1 + g ‖U‖_F ‖D‖_F / (r_relu r_down)`. The
factors multiply in reverse layer order. Each matrix gradient uses only
the factors above its layer, and each tied embedding row receives the
readout gradient plus one contribution for each operand position that
reads it. The cross-entropy cotangent on the logits has Euclidean norm
at most `sqrt(2)`.
[Layer bounds in Lean](../../src/Transformer/Rotate90/CapriMicro/StackAdjoint.lean) ·
[Tied embedding and loss bounds in Lean](../../src/Transformer/Rotate90/CapriMicro/RowAdjoint.lean)

Run the following in Bash from `experiments/rotate90_analytic`. Pair the
`first100` entries in each summary by depth and seed.

```sh
set -euo pipefail
out=runs/capri-projected-first-eleven-seeds59-151-cap10000
db=runs/capri-projected-embedding-grid-x1.sqlite3
bin=target/release/rotate90-analytic
seeds=(59 61 67 71 73 79 83 89 97 101 103 107 109 113 127 131 137 139 149 151)
read -r binary_hash _ < <(sha256sum "$bin")
test "$binary_hash" = "$(sqlite3 -readonly "$db" 'SELECT binary_sha256 FROM build_info;')"
for depth in 32 64 128; do
    for seed in "${seeds[@]}"; do
        "$bin" capri-projected-norms "$depth" "$seed" 10000 "$out/s${seed}-d${depth}" 32 675 691
    done
done
```

**Scores divided by √32 in capri-norm.** Step 6 tested RMSNorm of the
scores (bit 256), and step 7 tested RMSNorm of the final state (bit 64).
Neither tested a fixed divisor. Without either norm, mask 675 starts with
held-out cross-entropy 31.05–32.09, well above ln 97 ≈ 4.57. Its class rows
are normalized to length √32, and the final state is not normalized. Does
multiplying every score by 1/√32 change attainment? The `--logit-scale`
option of `capri-projected-norms` multiplies the scores by 1/√32 in FP32. It
does so in the score kernel, the training forward pass and the score
gradient. The option is written to `protocol.txt` as
`logit_scale=1/sqrt(32)`. We ran mask 675 with and without the option on
the same binary. Both arms use seeds 11, 17 and 23 at depths 32, 64 and 128,
FFN width 32 and the original optimizer. Each run is evaluated every ten
updates and stops at the first measured 100% or at 10,000 updates. Every
held-out score and loss of the nine runs without the option matched the
saved curves exactly. Eight saved curves come from the grid; for depth 128
and seed 23 the match was checked against the 2,000-update extension.

The divisor brings the initial loss down to 6.35–6.48. It reaches 100% in 5
of 9 runs, against 9 of 9 without it.

| Depth | Seed | 675: updates to 100% | 675 with scores ÷ √32 |
| ---: | ---: | ---: | --- |
| 32 | 11 | 440 | not reached; peak 1,571 correct at 9,270 |
| 32 | 17 | 820 | 260 |
| 32 | 23 | 360 | 580 |
| 64 | 11 | 630 | not reached; 3,343 correct at 10,000, still rising |
| 64 | 17 | 770 | not reached; peak 1,065 correct at 430 |
| 64 | 23 | 880 | 920 |
| 128 | 11 | 870 | 830 |
| 128 | 17 | 600 | 1,180 |
| 128 | 23 | 1,700 | not reached; peak 926 correct at 500 |

Four pairs reach 100% only without the divisor, and none only with it
(two-sided sign test p = 0.125). The failures span all three seeds. On the
five pairs that both solve, the divisor is first in two. The mean is 754
updates with it and 706 without. Three of the four failures stall: held-out
loss reaches its minimum of 1.50–1.68 by update 1,320 and climbs to
3.2–6.2 by update 10,000, while accuracy stays below 34%. In the fourth
(depth 64, seed 11) loss is still falling at the cap. A fixed divisor of √32
does not help capri-norm on these seeds. The kernel and its FP64 reference
are checked by `gpu_scaled_scores_match_the_fp64_stack` and
`projected_gradient_matches_central_differences`. Run the following in Bash
from `experiments/rotate90_analytic`:

```sh
set -euo pipefail
cargo build --release --locked
out=runs/capri-projected-logit-scale-cap10000
bin=target/release/rotate90-analytic
for depth in 32 64 128; do
    for seed in 11 17 23; do
        "$bin" capri-projected-norms "$depth" "$seed" 10000 "$out/baseline/s${seed}-d${depth}" 32 675
        "$bin" capri-projected-norms "$depth" "$seed" 10000 "$out/scaled/s${seed}-d${depth}" 32 \
            --logit-scale 675
    done
done
```

**How it runs.** A slot's update is two launches of `train_projected`, its phases 1 and 2.
The first runs the halves of the batch forward, with a block of 256 threads per slot, and
leaves the rows of every layer, the gradient at the output of the last one and the keys'
gradients in global memory. The second
goes back through the layers once. In each layer it takes the halves in turn and updates the layer's
weights, moments and BF16 fragments before it goes to the layer below. The weights
are in the order of the tensor-core tiles, so the fragments are an element-wise
conversion. A layer's matrices stay in shared memory, and the sums of their gradients are in global
memory. The kernels are instances of the activation and the number of tiles of 32 inner columns. A warp without rows skips the loops over them and goes through the same
barriers as the others. `update_words`, the tables and `score` (every tenth update)
are separate kernels. The number of slots is a multiple of the GPU's
multiprocessors: 64 for the command above.

**Speed.** On the RTX 3050 laptop, with its clock unpinned. "Earlier" is the engine of
`b7f11cce`.

| Measured | Earlier | Now |
| --- | ---: | ---: |
| 32 masks, 3,000 updates | 759 s | 98 s |
| The same per mask and update | 7.9 ms | 1.02 ms |
| 64 masks, per mask and update | — | 0.93 ms |
| The command above at a cap of 20, all 1,024 masks | 171 s | 26 s |

The 98 s and the 26 s were measured before the last correctness fixes, which made a
full batch 0.7% slower. At the last rate, 1,024 masks that all reach the cap of
10,000 updates take an extrapolated 2.6 hours, against 22 hours before. Neither was
run. Masks that stop early take less.

The rescue of the norms and the split into phases came after these numbers. In alternating
short runs (64 masks, 20 updates, setup included) the rescue cost 2.4% and the split 1.2%.

Kernel times of a column of 64 slots are 58.7 ms for a full batch, 22.4 ms for the
batch of 48 rows and 44.1 ms for `score`. What made the difference, in the order
that it was done (each by alternating runs; full batches at 48 slots):

- Conditionals in Kernite (`if pred { … }`) become a predicate on every instruction,
  which kept temporaries alive across the layer loop: `train` spilled 2,368 bytes
  per thread. Branches (`bra.uni`) ended that: 374 ms to 56 ms per column.
- The backward pass, the update and the refresh in one kernel: the update and the
  refresh moved 13 ms of DRAM traffic per column.
- The sums of the matrix gradients in shared memory, not in a global buffer:
  48.1 to 46.1 ms.
- Addresses derived where they are used, not kept in registers around the loop:
  46.0 to 44.3 ms.
- Warps without rows skip the loops over their rows: a batch of 48 rows takes
  17 ms against 23 ms.

Tried and not kept: reloading `x` early, loading the scratch gradients early,
fetching the forward fragments a phase ahead (within 1% or slower), and two teams of
four warps with their own barriers (55 ms against 48 ms). One slot's block takes
14.7 ms, 16 take 18.6, 32 take 32.0 and 48 took 48.3: the kernel is bound by the
latency of a block's eight warps, not by the memory. The GPU draws 84 to 86 W at
1,890 MHz under it, with the software power limit active.

These are numbers of the kernels before they became instances of the activation and the width.
Medians of five rounds of the current ones (`gpu_projected_grid_profile`, masks spread over the grid, clock unpinned), in
ms per column of a full batch; `score` runs on every tenth update. The time per mask and update is
computed for an epoch of nine full batches and one of 48 rows, and leaves out the start, the reports
and the last waves:

| FFN | Depth | Slots | Phase 1 | Phase 2 | `score` | Per mask and update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 32 | 32 | 128 | 2.3 | 8.7 | 6.2 | 0.09 |
| ReLU 32 | 64 | 128 | 4.1 | 17.5 | 11.9 | 0.17 |
| ReLU 32 | 128 | 128 | 7.5 | 34.8 | 24.4 | 0.33 |
| ReLU 64 | 256 | 64 | 8.8 | 58.6 | 41.7 | 1.06 |
| SiLU 64 | 256 | 64 | 8.6 | 58.6 | 44.8 | 1.09 |
| ReLU 128 | 256 | 32 | 5.2 | 83.6 | 48.9 | 2.79 |
| SiLU 128 | 256 | 32 | 5.6 | 103.2 | 55.1 | 3.39 |
| SwiGLU 96 | 256 | 32 | 7.2 | 110.9 | 75.9 | 3.73 |

The columns of the widths 96 and 128 are of the same kernels in a session before. Those of the width 64, and all
three widths' batches of 48 rows, are of kernels earlier than the last changes. At these rates the x1 command above, without `--reuse`, takes 40 minutes per seed if every
mask reaches the cap of 1,000, and the whole grid of 36,864 configurations 39 hours per seed, where
the depths 128 and 512 are taken to cost in proportion to the depth. Neither was run to the cap.

**Correctness.** Every kernel of `src/stacks`, `src/dense` and `src/lookup` has a plain
Rust function in the tests that shares no code with it (`src/stacks/reference.rs`,
`plain.rs`, `plain_projected.rs`, `src/dense/tests.rs` and `src/lookup/tests.rs`;
`gate` in `src/activations/tests.rs`). Those of `src/cohort` and `src/deep` have theirs
in their own tests. The errors that the tests print:

| Kernel | Compared with | Error |
| --- | --- | --- |
| `weights`, `tiles`, `tile_fragments` | same operations in Rust | same bits |
| `tables` | FP64 norms | 6e-8 relative; keys same BF16 |
| `gate` | FP64 and central differences | 2e-5 bound |
| `score`, one tile | FP64 stack | 0.025, worst loss of a row |
| `score`, projected | FP64 stack | 2.4e-4, worst sum of 32 losses, of 32 plus the sum |
| `train` | FP64 stack | 2.5e-4 relative, gradients |
| `train_projected` | FP64 stack | 1e-4 relative, gradients, with the BF16 turns explained; AdamW and fragments same bits |
| `update_words` | FP64 and AdamW in FP32 | 9e-8 relative, gradients; AdamW and SGD same bits |
| `update_matrices`, `finish` | same operations in Rust | same bits |
| `round_bf16`, `half_readout`, `gain_residual`, `scaled_residual`, `relu`, `sgd` | same operations in Rust | same bits |
| `gain_backward`, `gain_sum`, `norm` (7 widths, both ways), `silu` | FP64 | at most 7e-7 |
| `embed`, `embed_bwd`, `predict` | same operations in Rust | same bits |

The forward products take factors in BF16, so a gradient differs from the FP64 one
where a factor lies within rounding of two BF16 numbers. Most masks agree to 2e-7,
and a few have such a factor. 17 deliberate errors in the kernels were each caught by
a test, after two were missed the first time and the tests were given the case.

**Rows above 1.8e19.** Rows of an unnormalized FFN can grow from layer to layer, and their
squares overflow FP32 above 1.8e19. The norms then took `1 / sqrt(inf) = 0` and made the row
zero without any sign of it. Mask 138 trained with a matrix gradient of exactly 0 from update
712 to 722 (FP64 on the same weights and four rows of the batch: 0.18 to 0.34 largest, in the
three of these updates that were compared), and stopped at a loss that is not finite at
730, the first score after its weights were NaN at 723. Masks 8, 9, 10, 11 and 72 spent
91 to 99.7% of their evaluations at a loss of exactly ln 97, an output of zero, and were
recorded as runs of 10,000 updates. The norms of `src/stacks`, `src/dense`, `src/cohort` and
`src/deep` now sum the rows whose reciprocal RMS came out as 0 again, in FP64, which every
finite row fits. Rows that fit FP32 keep their bits, and nothing is clipped. The
same overflow was in the norms of the pinned upstream `ops.rms`, which this program does not
call.

That fix does not make these masks converge: their activations leave FP32. With the final
kernels, masks 138, 8, 10, 11 and 72 stop at a loss that is not finite, at updates
500, 1,020, 690, 2,010 and 70, and mask 9 runs all 10,000 and answers 50 of 4,656. None of
their scores is ln 97. A continuation in FP64 with unrounded factors of mask 138 from its
state at update 711 of the earlier kernel is finite at update 731, with rows of 3.6e41.

**The derivative of the softmax at the target.** It was `p - 1`, which FP32 has no digits of
once the loss of the row is under 1e-7, and it went through AdamW, whose update does not
depend on the size of a gradient. Mask 17 of the projected sweep reached 100% at update 6,480;
at update 6,400 the mean loss of its batch was 6e-8 and the kernel's gradient of the matrices was
48% off FP64 (29% at E), with 0.2% off at update 4,000. The derivative is now minus the share of
the other classes, summed apart, and a batch at such a loss agrees with FP64 to 1e-4 over the
112 masks of the stress test. It is in `stacks`, in the single-model engine (`dense::loss`, which is the
pinned `ops::loss` with another derivative at the target: loss, hit and the other derivatives have its
bits, and the pinned kernel itself is left as it was), and in `cohort` and `deep`, which have the bits of
the engine. The derivative at the target is within 4e-6 of FP64 in `dense::loss`, 2e-4 in `cohort` and 4e-5 in `deep`,
for rows with a share of the others down to 1e-30, where `p - 1` is 0.

It changes the bits of every training run. Comparisons of runs before and after, of the same masks,
batches and seeds, six seeds of 512 masks up to 3,000 updates at depth 1, count the masks
that answered every held-out equation:

| Kernels | before | after | only before | only after |
| --- | ---: | ---: | ---: | ---: |
| `stacks` | 143 | 150 | 58 | 65 |
| `cohort` | 176 | 181 | 31 | 36 |

There is no sign of a systematic effect at depth 1, and it is not measured at depth 256. The protocols of the runs before,
which are not mixed with those after, are `rotate90-capri-projected-fused-v1` (and `v2`, with the first change of these and no
published results), `rotate90-w32-stack-rms-v2`, `rotate90-w32-rms-v2`,
`rotate90-capri-projected-v1` and `rotate90-capri-sgd-dense-v1`, and the five are now
`v3`, `v3`, `v3`, `v2` and `v2`. `sweep-reset` takes the directories of `rotate90-w32-rms-v1` and `v2`.

Timing of the softmax, five alternating runs with one test thread: `cohort` train +1.3 to +2.2%, `deep` train
2 to 15% faster, whose cause was not looked for.

**Stress tests.** Every kernel has a test of hostile numbers, or of weights of every magnitude
where the numbers are weights, of the sizes around a warp, a half and a block, and between guards
where the memory is the test's own. They use `src/stress.rs` and are in the `stress` modules: `dense`, `lookup`, `engine/product`, `stacks`, `cohort`, `deep`, and
`ops_stress` for the kernels of the pinned commit. They run by name:

```sh
cargo test --release --locked -- --ignored --nocapture stress
```

`round_bf16`, `half_readout` and `relu` take all 2^32 numbers, and `silu` every finite one,
at 3.7e-6 relative forward and back (156 s). Where a gradient of `train_projected` differs from
FP64 by more than 2e-5, the row has to be the FP64 row with at most four of its BF16 factors on the
other side of the turn of their rounding, and the kernel's class rows are checked to be such turns. The
64 best ways to turn are followed at a time, and at most four more turns may bring the sums over the batch to 1e-4,
since a factor of the last layer can be in the sums and in no row's. The search stops at the bound, so that
its worst errors are near it. 242 masks (212 of SwiGLU), 18 sizes of batch and four scales of the
weights hold it, with 1,863 such rows at FFN width 32, 2,453 at 64, 3,791 at 128 and 3,982 of SwiGLU. The tests
fail when the rescue of a norm is taken away (in `tables`, `cohort` and `deep`), when the softmax
is `p - 1` again and when one shuffle of its sum is removed.

Found by the stress tests and fixed: the norm overflow in `dense`, `cohort` and `deep`, and
the softmax in `stacks`, `cohort`, `deep` and the engine. The test of the engine's loss, and of
`cohort` and `deep`, fail when `p - 1` is put back, in the fast and in the careful path of `deep`. Removing any one of the 12 barriers of `train_projected` is reported by racecheck.

`compute-sanitizer` 2026.4 (memcheck with `--leak-check full --padding 64`, synccheck,
initcheck in global and shared memory, and racecheck) reports no error, leak or hazard
in the kernels of `src/stacks`, `src/dense`, `src/lookup`, `src/cohort`, `src/deep`, the complex
products and the pinned `ops` and `gemm`. Two bugs of the fused
kernel were found this way and fixed: an idle warp reached a block barrier through
another instruction than the busy ones (synccheck), and the first half of a batch read
shared memory that was not written yet (initcheck). Reading the fix of the first found
a third: an idle warp would have loaded rows that the forward pass no longer saved.
racecheck was checked to report a removed barrier, and memcheck an out-of-bounds write. `gpu_sanitizer_workload` is a short run
of every kernel and instance, in `stacks`, `cohort` and `deep`, with rows that overflow FP32:

```sh
cargo test --release --locked --no-run
compute-sanitizer --tool racecheck --racecheck-report all <test binary> \
    stacks::tests::kernels::gpu_sanitizer_workload --ignored --test-threads=1
```

Its cost follows the layers, not the masks: one slot at depth 256 takes racecheck 48 s for
one update, against 0.3 s natively, and the layers all run the same barriers. So
`gpu_sanitizer_masks_projected` has two layers, the fewest that show what a layer leaves for
the next, and 242 masks (212 of SwiGLU): every one and two of the fifteen sites, on and off. A batch of 512 rows
takes racecheck 21 to 32 s for all of them at the widths 64 to 128. `COUNT` picks the rows; 48, 288 and 512 have one half
and two, with idle warps. `WIDTH` picks the FFN, 32, 64, 128, or 96 of SwiGLU. The four tools report no error, leak or
hazard at the four widths and three counts.

**The trajectories changed.** The sum of a batch's gradient is in another order, so
a mask does not follow the earlier engine's trajectory bit by bit. From weights that
the earlier engine trained (masks 588, 604 and 636, best checkpoints), a step of both
engines at depth 256 on the same batch, for 11 masks and batches of 48 and 512 rows,
differs by at most 5e-7 in the gradient. The five masks that overflow at the weights of 604 do in both. A run's outcome still depends on rounding: 32 copies of mask 636 whose
initial weights differ by a few units in the last place peaked anywhere from 127 to
4,656 of 4,656 by update 3,000 with this engine, and from 135 to 4,656 with the
earlier one. 7 of 28 distinct trajectories of this engine passed 99%, and 3 of 31 of
the earlier (Fisher's exact test: p = 0.17); at 90% it is 9 and 3 (p = 0.05, the
threshold chosen after the fact). A single run of a mask says little about its mean
outcome, and runs of the two engines should not be mixed in a comparison.

#### capri-micro at W128 × D16, FFN ×4

Can AdamW bring capri-norm to 100% of the held-out divisions in few epochs once it is
four times wider? The model is mask 675 with residual width 128, 16 layers and FFN width
512, 2,109,568 weights. Its initialization, split, minibatches and BF16 forward products
are those of the projected engine above. An epoch is nine batches of 512 and one of 48.
All 4,656 held-out equations are scored before the first update and after every epoch,
and a run stops at the first epoch without a mistake or at its budget.

```sh
cd experiments/rotate90_analytic
cargo build --release --locked
target/release/rotate90-analytic capri-micro 128 16 512 \
    runs/capri-micro-w128-d16-ffn512/fixed-betas.csv 11,17,23 \
    hold:40,400,0.01,0.1,0.1,0.9,0.98,1e-8
```

A trial is `SCHEDULE,EPOCHS,LR,WD,EMBEDDING_WD,BETA1,BETA2,EPSILON`. `hold:N` warms the
rate up linearly over `N` updates and then holds it; `anneal:N` decays it by a cosine to
zero at the last update, and `wsd:N:M` holds it until a cosine to zero over the last `M`
updates. The table gets a row per trial and seed with the first epochs
at 99% and 100%, the best epoch and its count, and the whole held-out curve. A rerun
skips the rows it has. `--race` leaves a trial at its first seed without a perfect epoch,
`--whole` trains through the budget, and `--random=SEED,COUNT,EPOCHS` samples
log-uniform trials in place of the listed ones. `--task=ROWS` trains every seed on the fixed
split of a file that `convex-stress-arithmetic-data export` writes, in place of its own
division split; an epoch then covers that training half, and 99% and 100% count its
held-out half. The file's vocabulary, 2, 4, 17, 97 or 193, sets the model's tokens and
classes: the embedding rows, the tied readout and the loss. The loss kernel takes the
class count as a parameter; at 97 it keeps the bits of the pinned `ops::loss`, and at 2,
4, 17 and 193 it matches FP64 on rows of every magnitude, to 3.3e-7 relative in the loss and
7.4e-6 in the derivatives. compute-sanitizer 2026.4 reports no error, leak or hazard in
any of its five instances or in a two-layer pass of the engine with each vocabulary. The
AdamW kernel takes both moments and
epsilon as arguments and gives the bits of the pinned `ops::adamw` at 0.9, 0.98 and 1e-8.
compute-sanitizer 2026.4 (memcheck, synccheck, initcheck and racecheck) reports no error,
leak or hazard in it, in the norm of 512 columns or in a two-layer pass of the engine at
W128 with FFN width 512.

No setting reached 100% within 400 epochs on seeds 11, 17 and 23. The cells give the
first epoch at 99% and the most correct held-out equations, for seeds 11, 17 and 23.
Each run takes about 36 s on the RTX 3050 Laptop GPU.

| AdamW | Warmup updates | First 99% | Best of 4,656 |
| --- | ---: | --- | --- |
| lr 0.1, wd 1e-4, betas 0.9 and 0.98 | 10 | 122, 97, 93 | 4,649, 4,650, 4,654 |
| lr 0.01, wd 0.1, betas 0.9 and 0.98 | 40 (1%) | 98, 96, 119 | 4,636, 4,633, 4,634 |
| lr 0.001, wd 0.1, betas 0.9 and 0.98 | 40 (1%) | — | 99, 91, 95 |

Epsilon is 1e-8, and both decays apply to the embeddings and the FFN alike. At lr 0.01
the held-out count stays at or below 111 for 20 epochs and passes 88% by epoch 60 on all
three seeds. From epoch 150 it moves between 4,395 and 4,636 at the constant rate. It falls
below 99% in 228 of 302, 263 of 304 and 231 of 281 of the epochs after its first 99%.
At lr 0.001 it stays between 77 and 99 for all 400 epochs. The stress tests
first took lr 0.01 and wd 0.1 with a constant rate as their default.

Does a cosine cooldown at the end close the last errors? At lr 0.01, wd 0.1 and betas
0.9 and 0.98, 1,000 epochs warm up over 100 updates and end with a cosine to zero over
the last 20% or 10% of the 10,000 updates (`wsd:100:2000` and `wsd:100:1000`). The two
are the same through epoch 800 and first reach 99% at epochs 96, 124 and 196. Neither
reaches 100% on seeds 11, 17 and 23.

| Cooldown | At epoch 800 | At epoch 1000 | Best of 4,656 (epoch) |
| --- | --- | --- | --- |
| Last 20% | 4,602, 4,568, 4,550 | 4,652, 4,640, 4,644 | 4,652 (972), 4,640 (967), 4,644 (972) |
| Last 10% | 4,602, 4,568, 4,550 | 4,642, 4,633, 4,638 | 4,649 (951), 4,633 (524), 4,642 (960) |

The longer cooldown ends each seed at its best, unchanged over the last 20 epochs.

With wd 0.01 and the 10% cooldown, the seeds first reach 99% at epochs 109, 193 and
177 and end at 4,653, 4,651 and 4,646. They stop changing long before the cooldown:
seed 11 holds 4,653 from epoch 612, seed 17 holds 4,651 from epoch 894 and seed 23
holds 4,646 from epoch 381. None reaches 100%. The stress tests first took this
setting as their default.

Which learning rate and weight decay close the last errors with this schedule? A grid of
lr 0.003 to 0.1 and wd 0.001 to 1, on seed 11 first, gives 100% at lr 0.03 and wd 0.01
(epoch 494) and at lr 0.1 and wd 0.1, there only in the cooldown (epoch 985). Below lr
0.01 or above wd 0.1 at lr 0.03 the count stays far from 99%. The settings near the first
one on all three seeds:

| lr | wd | lr × wd | First 99% | 100% | Best of 4,656 (epoch) | Missed at the best |
| ---: | ---: | ---: | --- | --- | --- | ---: |
| 0.05 | 0.01 | 5e-4 | 87, 92, 114 | 521, —, 519 | 4,656, 4,647 (477), 4,656 | 9 |
| 0.02 | 0.03 | 6e-4 | 77, 117, 165 | 674, —, — | 4,656, 4,655 (771), 4,655 (894) | 2 |
| 0.03 | 0.015 | 4.5e-4 | 88, 101, 97 | —, —, 876 | 4,654 (578), 4,655 (899), 4,656 | 3 |
| 0.07 | 0.007 | 4.9e-4 | 121, 95, 93 | —, —, 873 | 4,652 (889), 4,655 (985), 4,656 | 5 |
| 0.02 | 0.025 | 5e-4 | 95, 134, 122 | —, 446, — | 4,651 (338), 4,656, 4,655 (926) | 6 |
| 0.03 | 0.01 | 3e-4 | 88, 113, 137 | 494, —, — | 4,656, 4,651 (702), 4,655 (789) | 6 |
| 0.04 | 0.0125 | 5e-4 | 107, 98, 139 | —, 760, — | 4,653 (874), 4,656, 4,652 (882) | 7 |
| 0.05 | 0.003 | 1.5e-4 | 88, 117, 122 | — | 4,651, 4,653, 4,652 | 12 |
| 0.02 | 0.01 | 2e-4 | 141, 114, 137 | — | 4,649, 4,653, 4,652 | 14 |
| 0.02 | 0.003 | 6e-5 | 109, 166, 178 | — | 4,649, 4,655, 4,647 | 17 |
| 0.03 | 0.003 | 9e-5 | 106, 149, 110 | — | 4,654, 4,650, 4,643 | 21 |
| 0.03 | 0.02 | 6e-4 | 118, 105, 128 | — | 4,642, 4,652, 4,649 | 25 |
| 0.05 | 0.03 | 1.5e-3 | 65, 132, 90 | — | 4,645, 4,650, 4,645 | 28 |
| 0.03 | 0.03 | 9e-4 | 103, 124, 131 | — | 4,643, 4,645, 4,643 | 37 |

Every weight of capri-norm is scale-invariant, and the products from 3e-4 to 6e-4 miss
the fewest equations, with one exception at 6e-4. No setting reaches 100% on all three
seeds; each seed reaches it under some setting, and which one changes from seed to seed.
lr 0.05 and wd 0.01 reach it on two seeds, near epoch 520, and the stress tests take them
as their default. Three seeds rank these settings only roughly.
[Stress tests for capri-micro](../../stress_tests_for_capri_micro.md)

The stress tests train every case with this default, one table per case:

```sh
cd experiments/convex_stress_arithmetic_data
cargo +stable run --release --offline --locked -- \
    export ../rotate90_analytic/runs/capri-micro-w128-d16-ffn512/stress-data
cd ../rotate90_analytic
cargo build --release --locked
./capri_micro_stress.sh target/release/rotate90-analytic \
    runs/capri-micro-w128-d16-ffn512/stress-data runs/capri-micro-w128-d16-ffn512/stress \
    0.05 0.01 arithmetic-add division-p17 two-block-equality
```

The script warms up over 1% of a case's updates and cools down over the last 10%, so a
case of 136 training rows, one update an epoch, runs `wsd:10:100`, and one of 18,528 rows
runs `wsd:370:3700`.

A random search on seed 11 with a 40-epoch budget was stopped after 54 of its 300
trials (`--random=1,300,40`). None reached 100%. The best, `anneal:2` with lr 0.022,
wd 1.4 and betas 0.956 and 0.979, first reached 99% at epoch 39 and ended at 4,612.

#### The smallest capri-micro that divides modulo 97

How few weights and how few epochs does capri-micro need to get all 4,656 held-out
divisions right? A shape counts as solved when one of seeds 11, 17 and 23 reaches 100%.
The model, split and minibatches are those of the W128 runs above: batches of 512, ten
updates an epoch, AdamW with betas 0.9 and 0.98, epsilon 1e-8 and the same decay on every
weight. Width `W`, depth `D` and FFN width `H` give `97 W + 2 D W H` weights. Shapes whose
FFN is narrower than the residual are left out.

| Search | Shapes | Trials | Tables in `runs/capri-micro-sizes/` |
| --- | --- | --- | --- |
| Default | W32, W64, W128 at D1, 2, 4, 8, 16 with FFN 32 to 512 below 68,640 weights; W32 D32 FFN32; W16 D1 FFN16; W24 D1 FFN24 | `wsd:100:1000`, 1,000 epochs, lr 0.05, wd 0.01 | `wW-dD-ffnH.csv` |
| Wide | W24/FFN24 and W32/FFN32 at D1 | 112: constant over 1,000 epochs, or a cosine to zero, or a cosine over the last half or fifth, over 100 or 300 epochs; lr 0.01, 0.03, 0.1, 0.3; wd 0.001, 0.01, 0.1, 1 | `*-wide.csv` |
| Short | 29 shapes from W16/D1/FFN16 to W32/D8/FFN32 | a cosine to zero over 50, 100, 200 or 400 epochs after 1% warmup; lr 0.05, 0.1, 0.2, and 0.02 on the five first shapes; wd 0.01, 0.03 | `*-short.csv` |

Depth buys epochs at little cost in weights. No shape on the front has one layer. The
fewest epochs at each size, from the short search:

| Shape | Weights | First 100% | Trial | Seeds solved |
| --- | ---: | ---: | --- | ---: |
| W16 D4 FFN16 | 3,600 | 152 | `anneal:20,200`, lr 0.2, wd 0.01, seed 17 | 1 |
| W16 D4 FFN24 | 4,624 | 148 | `anneal:20,200`, lr 0.2, wd 0.01, seed 17 | 2 |
| W24 D2 FFN24 | 4,632 | 116 | `anneal:20,200`, lr 0.05, wd 0.01, seed 17 | 2 |
| W16 D8 FFN16 | 5,648 | 40 | `anneal:5,50`, lr 0.2, wd 0.03, seed 17 | 3 |
| W32 D8 FFN32 | 19,488 | 28 | `anneal:20,200`, lr 0.1, wd 0.01, seed 17 | 3 |

"Seeds solved" counts the seeds that reach 100% under some trial. Each cell is the
best of up to 32 trials and three seeds, so it says what is reachable, not what one
setting gives. The fastest runs of W16 D8 FFN16 on seeds 11, 17 and 23 reach 100% at
epochs 90, 40 and 122. Every other shape of the short search is slower or larger: W32 D4 FFN32,
11,296 weights, first reaches 100% at epoch 40 too. A wider FFN at the same width and
depth does not speed it up: W16 D8 reaches 100% at epochs 40, 92 and 57 with FFN 16, 24
and 32, and W16 D4 at 152, 148, 82 and 135 with FFN 16, 24, 32 and 64.

Below 3,600 weights no shape reached 100%. Within 400 epochs, W16 at D1 or D2 with FFN 16
to 24 and W16 D1 FFN32 peak between 2,010 and 4,473 correct. W16 D2 FFN32, also 3,600
weights, peaks at 4,645. The one-layer shapes are slow at every width. With the default
trial, W32 D1 FFN32 reaches 100% only on seed 11 at epoch 970, in its cooldown, and in the
short search it peaks at 4,634. The wide search on it and on W24 D1 FFN24, 336 runs each,
reaches no 100%: the best counts are 4,651 (constant lr 0.3 and wd 0.001) and 4,485. W24 D1
FFN24 peaks between 3,523 and 4,504 with the default lr and wd over 5,000 epochs (seeds 11,
17, 23) and 10,000 epochs (seeds 11, 17). W16 D1 FFN16 peaks at 2,652, 1,692 and 2,860 with
the default trial. The fastest one-layer solve is W32 D1 FFN64, 7,200 weights, at epoch 262.
At width 8, W8 D8 FFN8, 1,800 weights, peaked at 1,944 in the 61 short runs it finished
before the search was stopped (`w8-d8-ffn8-short.csv`). No other width-8 shape was run.

The default trial, first 100% on seeds 11, 17 and 23, or the best count:

| Shape | Weights | First 100% |
| --- | ---: | --- |
| W32 D1 FFN32 | 5,152 | 970, 4,627, 4,583 |
| W32 D1 FFN64 | 7,200 | 4,653, 360, 661 |
| W32 D2 FFN32 | 7,200 | 373, 447, 711 |
| W32 D1 FFN128 | 11,296 | 247, 387, 390 |
| W32 D2 FFN64 | 11,296 | 90, 141, 286 |
| W32 D4 FFN32 | 11,296 | 76, 141, 83 |
| W64 D1 FFN64 | 14,400 | 923, 4,642, 4,638 |
| W32 D8 FFN32 | 19,488 | 52, 95, 58 |
| W32 D16 FFN32 | 35,872 | 289, 51, 42 |
| W64 D4 FFN64 | 38,976 | 48, 65, 57 |
| W128 D1 FFN128 | 45,184 | 4,623, 4,361, 4,651 |
| W32 D32 FFN32 | 68,640 | 102, 58, 45 |

The other default shapes are in the tables. W32 D32 FFN32 has 3% of the weights of the
reference W128 D16 FFN512 and solves all three seeds by epoch 102. The reference solves
two, at epochs 521 and 519.

Each command below runs from `experiments/rotate90_analytic`. The short search on one shape:

```sh
cargo build --release --locked
trials=$(for budget in 50 100 200 400; do for lr in 0.05 0.1 0.2; do for wd in 0.01 0.03; do
    echo "anneal:$((budget / 10)),$budget,$lr,$wd,$wd,0.9,0.98,1e-8"; done; done; done)
target/release/rotate90-analytic capri-micro 16 8 16 \
    runs/capri-micro-sizes/w16-d8-ffn16-short.csv 11,17,23 $trials
```

The default search passes `wsd:100:1000,1000,0.05,0.01,0.01,0.9,0.98,1e-8` instead. The
wide search passes, for each lr and wd, `hold:10,1000,LR,WD,WD,0.9,0.98,1e-8` and, for
budgets of 100 and 300 epochs (`U` = 10 × budget updates), `anneal:U/100`,
`wsd:U/100:U/2` and `wsd:U/100:U/5`.

#### Four-block Capri Micro v1 on Blackwell and after

Can a change in AdamW recover the same modular-division capacity for SiLU and ReLU?
At 3,600 weights, both activations learned every quotient on seed 17. With the
settings selected for each, neither repeated on seeds 31, 47 and 71. This measures
attainable performance and its sensitivity to initialization, split and minibatch
order. One seed controls all three.

The v1 controls share mask 675, the tied normalized embedding, ten minibatch
updates per epoch, and Capri Initialization v1. Embedding and Up entries have
variance `1/W`, Down entries `1/H`. For each seed the two gates start from
identical weights. A solve requires correct argmax on all 9,312 ordered pairs
with nonzero divisor. We ran the sweep on one Blackwell GPU. We evaluate the 4,656
held-out pairs every epoch and the 4,656 training pairs whenever held-out
accuracy reaches 100%. The timer
includes evaluation and excludes engine setup and weight initialization.
Four Over Six has a tensor-wide scale, so its exhaustive score refers to
the recorded split order in batches of up to 512.

**Historical reproduction.** On the original ReLU/He recipe, W16/D4/H16
first repeated the archived perfect held-out score at epoch 152 on seed 17.
It still missed two training equations then and first solved all 9,312 at
epoch 165. W16/D8/H16 repeated epoch 40 and solved the whole table at that
same epoch, using 5,648 weights. Nsight Systems on a three-epoch W16/D4
trace attributed 75.6% of GPU kernel time to the two SGEMM kernels. The
optional narrow GEMM accumulates in the same order and rounds BF16 operands
in registers. It eliminated 1,260 separate rounding launches in the trace.
Five paired runs to epoch 152 produced identical held-out counts at every
epoch. Median elapsed time fell from 1.02 s to 0.75 s (1.36×).

**Optimizer comparison.** Each gate received the same 17 schedules and seed
set (11, 17, 23), for 51 runs per gate. Twelve trials cross two schedules,
three learning rates and two decays over 200 epochs. Five more include
smaller rates and 400–800 epochs. Both gates reached perfect held-out
accuracy twice. The fastest settings were then evaluated on the full table.

| Gate at W16/D4/H16 | Peak LR | Weight decay | Warmup / final cosine, updates | Epoch budget | Seed 17, first full epoch | Other five seeds solved |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| SiLU | 0.10 | 0.01 | 20 / 500 | 200 | 195 (0.92 s) | 0 |
| ReLU | 0.02 | 0.03 | 40 / 1,000 | 400 | 381 (1.78 s) | 0 |

**Capacity at four blocks.** Width and FFN width are equal in the table.
W16 uses the gate-specific settings above. W24–W64 use the same 100-epoch
cosine, ten warmup updates, peak LR 0.1 and weight decay 0.03. Entries
count full-table solves over seeds 11, 17, 23, 31, 47 and 71. The fastest
time is conditional on success and includes the final full-table check.

| Width | Weights | SiLU solves / 6 | ReLU solves / 6 | Fastest SiLU full epoch | Fastest SiLU time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 3,600 | 1 | 1 | 195 | 0.92 s |
| 24 | 6,936 | 2 | 0 | 73 | 0.34 s |
| 32 | 11,296 | 4 | 2 | 59 | 0.28 s |
| 64 | 38,976 | 4 | 5 | 27 | 0.14 s |

All five four-block shapes below 3,600 weights supported by this trainer
were tested on three seeds and three schedules, including an 800-epoch
cosine. None of the 45 SiLU runs solved. W16/H8 came closest at 4,631
of 4,656 held-out equations. This establishes the smallest observed solver
in this search. A longer run or a different optimizer could move that boundary.

A W64 SiLU trial with peak LR 0.05, decay 0.01, ten warmup updates and a
final 500-update cosine solved all three search seeds within 100 epochs.
It solved four of six additional seeds (31, 47, 71, 101, 137, 181).
An alternate 150-epoch cosine that also solved the first three solved only
two of those six.

Across the 14 dense shape/gate settings in `full` and the 24 matched
Quartet settings in `final`, the fastest mean time per attempt was
about 0.31 s for both W64 dense gates, including runs that exhausted the
budget. At that time ReLU solved five of six, SiLU four of six. The
difference in mean time (under 0.002 s) is below the per-run CSV timer
resolution of 0.01 s. The best individual SiLU run and the highest
success count therefore answer different questions.

**Quartet training.** All rows below use SiLU and the same six seeds and
width-specific optimizers as the capacity table. `eden` implements Quartet II
Algorithm 1 (MS-EDEN), `lane` uses independent stochastic rounding between
covering NVFP4 neighbors, and `pivot` uses the sequential, Gram-guided
repair. We apply a shared signed Hadamard transform to both operands
along the contraction axis, reuse its signs in every 128-value panel of
the product and zero-pad incomplete panels. The Four Over Six option
chooses a scale per 16 values by forward reconstruction error, retains
both decoded factors, and re-quantizes them for the two backward products.
The original control follows Algorithm 1 with stochastic final scales,
including subnormals. For an exact RTN midpoint it takes the smaller
signed code, matching the scalar reference. Appendix A also describes a
hardware underflow shortcut. GPU timings include software decoding and FP32
summation. The master weights, AdamW, normalization and gates use FP32.
Native FP4 Tensor Core throughput and packed memory savings require a
separate hardware measurement. [Quartet II, §§3–5 and Appendix A](https://arxiv.org/abs/2601.22813) · [Backward rounding repairs](../quartet_sr_evaluation/README.md)

| Forward | Backward | W16 solves / 6 | W24 | W32 | W64 |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | Original MS-EDEN | 1 | 2 | 2 | 2 |
| BF16 | Independent lane repair | 0 | 0 | 1 | 4 |
| BF16 | Pivot repair | 0 | 1 | 1 | 1 |
| Four Over Six | Original MS-EDEN | 0 | 0 | 0 | 2 |
| Four Over Six | Independent lane repair | 0 | 0 | 0 | 0 |
| Four Over Six | Pivot repair | 0 | 0 | 0 | 0 |

With BF16 forward, MS-EDEN solved W16 on seed 71 at epoch 187 (1.25 s).
With Four Over Six forward, its two W64 solves took 40 and 53 epochs
(0.39 and 0.52 s). An earlier pilot randomized each 128-value panel
separately and produced a W16 pivot solve. The shared-rotation repetition
peaked at 4,651 of 4,656 held-out pairs there.

Giving the full Four Over Six models 200 epochs changed which runs solved.
On W64/H64, seeds 11, 17 and 23, a cosine after 20 warmup updates
(LR 0.05, decay 0.03) gave MS-EDEN 3/3 solves at epochs 78, 146 and
100. The same run on six additional seeds solved 2/6, at epochs 123 and
45. At the same setting the lane repair solved 2/3 and the pivot repair
1/3. Switching to a 1,000-update final cosine (LR 0.08, decay 0.01) gave
2/3 for each method. The pivot's fastest solve there took 3.12 s at epoch
77. W128/H128, with 143,488 weights, solved only once across both
schedules and all three methods. Increasing capacity alone did not
reliably improve training.

**How much width does the quantized model need?** Keeping original MS-EDEN
and the 200-epoch cosine fixed, we ran every supported four-block residual/FFN
shape through 19,488 weights on seeds 11, 17 and 23. Only three of the
26 shapes solved. With 14,616 weights, W24/H64 was the smallest, solving at
epochs 144 and 154 (1.47 and 1.59 s). W64/H24 solved once at epoch 145.
W32/H64 solved all three and then five of six additional seeds. Its one
miss, seed 31, reached 4,655 of 4,656 held-out quotients. Starting at W32/H32,
the three search seeds all missed. Raising only H to 64 solved three.
Raising only W to 64 solved one.

At W32/H64 the three encoders used the same initialization, optimizer,
order of equations and forward quantizer. Mean time includes attempts that
ran to the 200-epoch cap.

| Backward encoder | Search seeds solved / 3 | Additional seeds solved / 6 | Mean seconds per attempt | Seconds for successful runs |
| --- | ---: | ---: | ---: | ---: |
| Original MS-EDEN | 3 | 5 | 1.51 | 0.82–1.80 |
| Independent lane repair | 2 | 3 | 1.78 | 1.21–1.91 |
| Pivot repair | 3 | 2 | 6.61 | 4.60–7.41 |

**Lean bounds.** The v1 formalization covers real arithmetic at any
checkpoint. If the residual gain is `g = 1/√(2D)`, each normalized write
moves the hidden norm by at most `g√W`. Each logit has magnitude at most
`W(2+Dg)`, about 54.63 at W16/D4. Along the realized forward trajectory,
let `Kᵢ` be the product of the local branch Jacobian norm bounds. The
cotangent norm lies between its incoming norm times `∏ max(0,1−gKᵢ)`
and its incoming norm times `∏ (1+gKᵢ)`. Signed directional bounds cover
all trainable weights, including both appearances of the tied embedding.
At the zero checkpoint all first-order logit weight derivatives vanish.
Quantized training curves above are empirical. [Forward and initialization](../../src/Transformer/Rotate90/CapriMicro/V1.lean) · [Stack adjoint](../../src/Transformer/Rotate90/CapriMicro/V1Stack.lean) · [Weight derivatives](../../src/Transformer/Rotate90/CapriMicro/V1LogitGradient.lean)

Run in this directory with a checkout containing the grokking commit pinned
by `build.rs`. The sweep records raw curves and both first-perfect epochs.
`all` runs the accuracy and timing experiments. `profile` records a fresh
pair of Nsight traces. Individual stages are listed in the script.

```sh
export GROKKING_SOURCE=/path/to/grokking
cargo build --release --locked
./micro-v1-sweep.sh all runs/micro-v1
./micro-v1-sweep.sh profile runs/micro-v1
cargo test --release --locked
cargo test --release --locked engine::quartet::tests -- --ignored --test-threads=1
cargo test --release --locked gpu_projected_ffn_matches_scalar_forward_and_gradients -- --ignored
```

#### Capri-Micro v2 on this engine

`capri-micro-v2 W D H TABLE SEEDS TRIAL...` trains [Capri-Micro v2](../capri_micro_v2/README.md)
on this layer-by-layer engine: mask 643 (mask 675 without the RMSNorm after the activation),
SiLU, the v1 initialization, and FP32 operands in every forward product as in the backward
ones. It takes no precision option. Its trials and table are those of `capri-micro`, with the
`constant` schedule for a rate with no warmup or decay. It is the reference that the safe
Kernite 0.10 kernels of `capri_micro_v2` are checked against: their held-out counts match it
epoch by epoch. `gpu_capri_micro_v2_matches_scalar_fp32_forward_and_gradients` checks it against
the binary64 forward pass and central differences.

```sh
target/release/rotate90-analytic capri-micro-v2 16 4 16 runs/capri-micro-v2/probe 11,17 \
    constant,5,0.01,0.01,0.01,0.9,0.98,1e-8 --whole
cargo test --release --locked gpu_capri_micro_v2 -- --ignored
```

#### BF16 forward and TF32 backward on W16/D4/H16 SiLU

Can 3,600 weights still divide modulo 97 when both RMSNorm and AdamW use
`epsilon = 1e-5`? The dense forward path rounds both inputs to each Up,
Down and readout product to BF16 and accumulates in FP32. In backward,
`--backward=tf32` rounds the FP32 operands of the input- and weight-gradient
products to TF32 and uses native `m16n8k4` Tensor Core instructions with
FP32 accumulators. `--backward=tf32-ffn` keeps both readout gradients
in FP32. Both modes keep the residual stream, SiLU, normalization, softmax
loss, embedding-gradient sums, master weights and AdamW moments in FP32.
RMSNorm retains its existing FP64 fallback for an overflowing sum of squares.

All runs used a Blackwell GPU, seeds 11, 17, 23, 31, 47 and 71, peak LR
0.1, weight decay 0.01, and AdamW betas 0.9 and 0.98. Each seed trains on
4,656 equations and is evaluated on the other 4,656 after every epoch.
A full solve requires both halves to be perfect at the same epoch.

| Schedule | AdamW epsilon | Backward products | Full solves | Seed 17 best held-out / 4,656 |
| --- | ---: | --- | ---: | ---: |
| 200 epochs, last 500 updates cosine | 1e-8 | FP32 | 1/6, epoch 195 | 4,656 |
| 200 epochs, last 500 updates cosine | 1e-8 | TF32 FFN / FP32 readout | 0/6 | 4,655 |
| 200 epochs, last 500 updates cosine | 1e-8 | TF32 | 0/6 | 4,655 |
| 200 epochs, last 500 updates cosine | 1e-5 | FP32 | 0/6 | 4,494 |
| 200 epochs, last 500 updates cosine | 1e-5 | TF32 FFN / FP32 readout | 0/6 | 3,600 |
| 200 epochs, last 500 updates cosine | 1e-5 | TF32 | 0/6 | 3,050 |
| 1,000 epochs, last 500 updates cosine | 1e-5 | FP32 | 1/6, epoch 994 | 4,656 |
| 1,000 epochs, last 500 updates cosine | 1e-5 | TF32 FFN / FP32 readout | 0/6 | 3,853 |
| 1,000 epochs, last 500 updates cosine | 1e-5 | TF32 | 0/6 | 4,098 |
| 1,000 epochs, cosine after warmup | 1e-5 | TF32 | 1/6, epoch 629 | 4,656 |

The two 1,000-epoch TF32 schedules use the same 20-update warmup. Starting
the cosine immediately after warmup gave seed 17 a perfect table. Delaying
it until epoch 950 gave a peak of 4,597 held-out answers across the six
seeds. These comparisons vary the matrix products and keep the precision
of the nonlinear operations fixed.

```sh
cargo build --release --locked
cargo test --release --locked tf32_mma_rounds_both_factors_and_handles_partial_tiles -- --ignored
target/release/rotate90-analytic capri-micro-v1-silu 16 4 16 runs/tf32-silu \
    11,17,23,31,47,71 anneal:20,1000,0.1,0.01,0.01,0.9,0.98,1e-5 \
    --narrow --backward=tf32 --full-table
```

**10,000 epochs on all six seeds.** These runs train to the last update
even after a perfect table. The trainer scores the held-out half after
every epoch, checks the training half at each perfect held-out epoch, and
scores both halves at the endpoint. Both epsilons are `1e-5`. Extending
the budget stretches the cosine for `anneal:20` and postpones the final
500-update cooldown to the end of epoch 9,950 for `wsd:20:500`.

With TF32 on all backward projections and the cosine immediately after
warmup, seeds 17 and 47 first solved at epochs 6,204 and 2,775. Both
finished perfect. Their held-out scores first stayed perfect through the
end from epochs 9,137 and 8,637, respectively.

| Seed | First full solve | Final training / 4,656 | Final held-out / 4,656 |
| ---: | ---: | ---: | ---: |
| 11 | — | 4,612 | 4,433 |
| 17 | 6,204 | 4,656 | 4,656 |
| 23 | — | 4,630 | 4,514 |
| 31 | — | 4,584 | 4,342 |
| 47 | 2,775 | 4,656 | 4,656 |
| 71 | — | 4,653 | 4,627 |

```sh
target/release/rotate90-analytic capri-micro-v1-silu 16 4 16 runs/tf32-silu-10000 \
    17,11,23,31,47,71 anneal:20,10000,0.1,0.01,0.01,0.9,0.98,1e-5 \
    --narrow --backward=tf32 --full-table --whole
```

At eight blocks, each FFN still has width 16 and the model has 5,648
weights. The residual multiplier is now 1/4, following the same
`1/sqrt(2D)` rule. With the 10,000-epoch cosine, BF16 forward and TF32
backward, four of six seeds solved and finished perfect. Their first
full-table epochs were 2,944 (seed 11), 689 (23), 1,708 (31) and 409
(47). Seeds 17 and 71 finished at 4,530 and 4,440 held-out answers.

Across the 10,000-epoch controls, each entry counts complete-table solves
at any epoch and at the final epoch out of the same six seeds. Both
epsilons are `1e-5`. The late cosine spans the final 500 updates.

| Forward | Backward | LR schedule | Four blocks, ever / final | Eight blocks, ever / final |
| --- | --- | --- | ---: | ---: |
| BF16 | FP32 | Late cosine | 1 / 1 | 5 / 3 |
| BF16 | TF32 FFN, FP32 readout | Late cosine | 0 / 0 | 6 / 5 |
| BF16 | TF32 | Late cosine | 0 / 0 | 6 / 4 |
| BF16 | TF32 | Cosine after warmup | 2 / 2 | 4 / 4 |
| TF32 | TF32 | Late cosine | — | 5 / 2 |
| TF32 | TF32 | Cosine after warmup | — | 4 / 2 |

`--forward=tf32` runs every Up, Down and classifier product on the same
native TF32 Tensor Core kernel used by `--backward=tf32`. Both training
and evaluation use the selected forward. The dense BF16 comparison uses
BF16 operands with a sequential FP32 dot product. The comparison therefore
changes both operand precision and the order of accumulation.

To control for the matrix kernel, `--forward=bf16-mma` first rounds each
operand to BF16, then passes its exact FP32 expansion to the same TF32 MMA
kernel. All finite BF16 factors in these runs are representable in TF32.
Comparing the two native modes holds the accumulation algorithm fixed.
Comparing the BF16-input modes holds operand rounding fixed.

On D8 seed 17, the 10,000-epoch cosine with both epsilons at `1e-5`
ended at 4,530/4,656 held-out answers with BF16 sequential products,
4,654 with the same BF16 inputs on MMA, and 4,652 with TF32 inputs on
MMA. All three fit every training row at the endpoint. Only the middle
run solved the whole table, first at epoch 3,052. Changing the matrix
kernel with operand rounding fixed was sufficient to change whether
this seed ever solved.

**Learning rate and AdamW epsilon at D8.** With TF32 forward and backward,
each cell below used the same six seeds, ten updates per epoch, weight
decay 0.01, AdamW betas 0.9 and 0.98, and RMSNorm epsilon `1e-5`.
The 200-epoch schedule warmed up for 20 updates, held the peak through
epoch 150 and ended with a 500-update cosine. Runs continued through
epoch 200. The entries count full solves at any epoch.

| AdamW epsilon | Peak LR 0.05 | Peak LR 0.1 | Peak LR 0.2 |
| ---: | ---: | ---: | ---: |
| 1e-8 | 3/6 | 1/6 | 0/6 |
| 1e-5 | 2/6 | 2/6 | 2/6 |

At `1e-8`, the three LR 0.05 solves first appeared at epochs 184, 174
and 175 for seeds 11, 31 and 47. Seeds 31 and 47 were still perfect
at epoch 200. At `1e-5`, LR 0.2 gave the earliest solve of this grid,
seed 11 at epoch 107. The larger rate changed which seeds solved.
At epoch 195 the LR 0.1 baseline had already decayed to 0.00245.
The 10,000-epoch late-cooldown run was still at 0.1 then.

With the 1,000-epoch cosine starting immediately after warmup, the
following counts give full solves at any epoch and at the final epoch
for the same six seeds and TF32 projections in both directions.

| AdamW epsilon | LR 0.05, ever / final | LR 0.1, ever / final | LR 0.2, ever / final |
| ---: | ---: | ---: | ---: |
| 1e-8 | 4 / 3 | 5 / 2 | 2 / 0 |
| 1e-5 | 3 / 2 | 2 / 0 | 3 / 0 |

With AdamW epsilon fixed at `1e-8`, RMSNorm epsilon at `1e-5` and
TF32 backward throughout, the two forward modes solved all six seeds
on the 10,000-epoch cosine. BF16 still solved three complete tables at
the final epoch and TF32 solved two. The same seeds and splits gave
the following results at the shorter budgets.

| Budget and peak LR | BF16 forward, ever / final | TF32 forward, ever / final |
| --- | ---: | ---: |
| 200 epochs, late cosine, LR 0.05 | 1 / 1 | 3 / 2 |
| 200 epochs, late cosine, LR 0.1 | 2 / 2 | 1 / 1 |
| 1,000 epochs, cosine after warmup, LR 0.1 | 4 / 2 | 5 / 2 |
| 10,000 epochs, cosine after warmup, LR 0.1 | 6 / 3 | 6 / 2 |

#### Choosing RMSNorm epsilon at W16

For a row with mean square `s`, RMSNorm divides each coordinate by
`sqrt(s + eps)`. A maximum local gain `G > 0` at every possible row
requires and suffices for `eps >= 1/G²`, for positive epsilon. Equality
in the Jacobian bound occurs at the zero row. On a nonzero row, the
fraction of the ideal normalized length retained is `sqrt(s/(s + eps))`.
Retaining at least a fraction `k > 0` requires and suffices for
`eps <= s/k² - s`. For example, a row of RMS 0.01 retains at least 99%
at epsilon `1e-6` and falls below 99% at `1e-5`. With zero epsilon,
opposite constant rows of arbitrarily small magnitude still produce a
gap of two in each normalized coordinate. These statements describe
one real-valued normalization in the forward or backward calculation.
[Lean proof and examples](../../scripts/CapriMicroRMSEpsilon.lean)

Check the proof and its axiom dependencies from the repository root.

```sh
LAKE_ARTIFACT_CACHE=false lake env lean -DwarningAsError=true scripts/CapriMicroRMSEpsilon.lean
```

The native Micro v1 command accepts `--rms-eps=VALUE` for every RMSNorm
in training and scoring. Its default is `1e-5`. The last field of each
trial sets AdamW epsilon independently. From the experiment directory,
run the paired 200-epoch BF16 arm as follows. Add `--forward=tf32` for
the corresponding TF32 arm. Use `anneal:20,10000` in place of
`wsd:20:500,200` for the long cosine schedule.

```sh
for eps in 0 1e-6 1e-5 1e-4; do
    target/release/rotate90-analytic capri-micro-v1-silu 16 8 16 runs/rms-epsilon \
        11,17,23,31,47,71 wsd:20:500,200,0.1,0.01,0.01,0.9,0.98,1e-8 \
        --rms-eps="$eps" --narrow --backward=tf32 --whole --full-table
done
```

All 48 paired runs completed 200 epochs. Each cell gives the number of
seeds that solved all 9,312 rows at least once, followed by the number
still perfect at epoch 200. The median counts correct held-out equations
at epoch 200 out of 4,656. AdamW epsilon was `1e-8` throughout.

| RMSNorm epsilon | BF16 full solves, ever / final | BF16 median held-out | TF32 full solves, ever / final | TF32 median held-out |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2 / 2 | 4,303 | 0 / 0 | 4,252 |
| 1e-6 | 2 / 2 | 4,635.5 | 0 / 0 | 3,843.5 |
| 1e-5 | 2 / 2 | 3,182.5 | 1 / 1 | 4,619 |
| 1e-4 | 2 / 2 | 3,925 | 2 / 1 | 3,681 |

On BF16 seed 17, epsilon `1e-6` solved at epoch 176 and zero solved at
180. The two larger values ended with 3,409 and 2,612 held-out answers,
respectively. At `1e-5` seeds 23 and 71 solved. The matched
default-epsilon reruns reproduced all recorded epoch counts
for both forward modes.

The 10,000-epoch cosine on the original BF16 seed 17 gave a different
ordering. Each positive epsilon solved at least once and fitted every
training example at epoch 10,000. This long epsilon comparison covers
one seed.

| RMSNorm epsilon | First perfect held-out epoch | First perfect full table | Final held-out / 4,656 |
| ---: | ---: | ---: | ---: |
| 1e-6 | 7,250 | 7,250 | 4,654 |
| 1e-5 | 676 | 676 | 4,656 |
| 1e-4 | 2,854 | 3,487 | 4,654 |

#### Reaching eight of nine with repaired Quartet II

Can a repair solve the same seeds as the original MS-EDEN run without
increasing the size of the model? We kept W32/D4/H64 (19,488 weights),
SiLU, Capri Initialization v1, Four Over Six forward, and the original
per-seed splits. Success is the first epoch with all 9,312 equations
correct. Every trial gets one initialization per seed. There are ten AdamW
updates per epoch.

**The independent lane repair reached 8/9 in 200 epochs.** Use peak LR
0.035, weight decay 0.03 for every weight, AdamW betas 0.9 and 0.98, and
epsilon `1e-8`. Warm up over 20 updates, hold the LR constant, then
apply the cosine cooldown over the last 500 updates (`wsd:20:500`).
The historical seeds that solved first did so at epochs 143–184. Seed
137 reached 4,635 of 4,656 held-out equations. On a separate cohort of nine seeds, the same recipe solved
9/9 at epochs 118–186. A 400-epoch cosine after 30 warmup updates,
with the same LR and decay, solved 9/9 in each cohort. Its latest solve
was epoch 326. Seed 137 solved at epoch 97 under that schedule. Original MS-EDEN also solved both cohorts with the
400-epoch recipe.

The historical cohort is 11, 17, 23, 31, 47, 71, 101, 137 and 181.
We used this cohort to compare optimizer settings. The confirmation seeds
are 211, 223, 227, 229, 233, 239, 241, 251 and 257. The trainer uses the
same seed for initialization, split and sampling across encoders. The
counts below refer to full-table successes under one setting, with no
restarts or per-seed selection.

Each cell shows solves on the historical nine followed by solves on the
confirmation nine. The original 200-epoch cosine used LR 0.05. Both
retuned columns use LR 0.035. All three use weight decay 0.03.

| Backward encoder | Original cosine, 200 epochs | Hold + cosine, 200 epochs | Retuned cosine, 400 epochs |
| --- | ---: | ---: | ---: |
| Original MS-EDEN | 8, 8 | 9, 6 | 9, 9 |
| Independent lane repair | 5, 7 | **8, 9** | **9, 9** |
| Minimum-variance scale among eight candidates | 4, 6 | 8, 7 | 9, 8 |
| Same scales with stratified rounding of repeated lanes | 7, 6 | **8, 8** | 8, 8 |

At the short tuned setting the lane repair averaged 1.72 s per attempt
on the Blackwell GPU, including its miss and all evaluation. The stratified
variant averaged 1.66 s. These are decoded FP32 software-emulation timings.
The short schedule was selected on the historical lane results. A cosine
after warmup at the same LR and decay had solved 6/9 in 200 epochs on
those seeds.

The `variance` encoder ports the CPU `lane-8` rule to the GPU. If adjacent
decoded values are `a ≤ x ≤ b`, stochastic rounding with mean `x` has
expected squared error `(x−a)(b−x)`. For each group of 16 values the encoder
sums that quantity for eight consecutive covering E4M3 scales, selects the
lowest-cost scale, and then draws the FP4 values. Choosing the scale before
any draw preserves the coordinate mean in real arithmetic with ideal
uniform coins. The kernel uses FP32 and keyed 24-bit draws.
[CPU rounding experiment](../quartet_sr_evaluation/README.md)

The `stratified` variant shares rounding randomness across exact repeats
in a zero-padded Hadamard panel. For example, padding a contraction of 32
to length 128 produces four copies of every transformed value. The copies
use `u`, `u+1/4`, `u+1/2` and `u+3/4` modulo one. Each coordinate keeps
its uniform marginal, and the number of upward roundings differs from its
expectation by less than one when the four brackets agree. The two matrix
operands use separate rounding keys. Full panels keep independent lane
draws. CUDA tests compare decoded values with a scalar reference and
check the product on incomplete and zero panels.

For a single repaired full-table run on the seed that the 200-epoch lane
recipe missed, run the 400-epoch recipe from this directory.

```sh
target/release/rotate90-analytic capri-micro-v1-silu 32 4 64 runs/lane-replay 137 \
    anneal:30,400,0.035,0.03,0.03,0.9,0.98,1e-8 --backward=lane --forward46 --narrow --full-table
```

Run the historical and confirmation comparisons after building the Rust
release binary as above. The CSVs record the entire
held-out curve, training hits at the first perfect held-out epoch, and
the first full-table epoch.

```sh
./micro-v1-sweep.sh repair runs/quartet-eight
```

#### A paired comparison on 64 fresh division seeds

Does the lane repair beat MS-EDEN once the optimizer choice is fixed
before training? We froze two 200-epoch recipes from the preceding
18-seed experiment. MS-EDEN's better observed recipe used peak LR 0.05
and a cosine after 20 warmup updates (16/18 solves). The lane repair's
better recipe used LR 0.035, 20 warmup updates, and a final 500-update
cosine (17/18). Their comparison is the primary one. We also crossed
both encoders with both recipes to compare rounding at a common schedule.

Seeds 50000 through 50063 each supply the same split, initial weights and
minibatches to all four arms. Width 32, four blocks, FFN width 64, Four
Over Six forward, and weight decay 0.03 are common to all arms. Each
seed gets one run per combination. We count success only when all 9,312
equations are correct at one checkpoint. Execution order rotates through
the four timing positions. Mean elapsed time includes capped failures.
The primary two-sided exact McNemar test counts seeds solved by only
one of the two selected recipes. The two same-schedule comparisons are
descriptive.

| Encoder | Cosine solves | Mean seconds | Hold + cosine solves | Mean seconds |
| --- | ---: | ---: | ---: | ---: |
| MS-EDEN | 42/64 | 1.661 | 58/64 | 1.716 |
| Lane repair | 41/64 | 1.748 | 56/64 | 1.807 |

The selected lane recipe solved 18 seeds missed by the selected MS-EDEN
recipe and missed four that MS-EDEN solved (38 both, four neither, exact
paired p = 0.00434). Holding the schedule fixed, MS-EDEN solved one more
seed under cosine (p = 1.00) and two more under hold + cosine (p = 0.727).
The schedule accounts for the observed advantage over the original recipe.
Times are for decoded FP32 GEMMs on the Blackwell GPU.

```sh
./micro-v1-sweep.sh paired64 runs/quartet-paired64
```

#### NVIDIA NVFP4 and Quartet II on the same four-block model

Does the NVIDIA training recipe solve more modular divisions when the optimizer,
initial weights, train/held-out split, minibatches, and scoring rule are shared?
We used SiLU Capri Micro v1, W32/D4/H64, 19,488 parameters, and the 200-epoch
hold-and-cosine recipe above (peak LR 0.035, WD 0.03). The nine historical seeds
are reported separately from seeds 61000–61031. Three arms run in rotating order.
A solve requires all 4,656 training and 4,656 held-out equations correct at the
same epoch. Means include runs that reach the cap. The primary comparison is
the number of fresh-seed solves using the same high-precision layer placement.

| Training recipe | Quantized residual maps | Tied readout | Quantized products |
| --- | --- | --- | --- |
| Quartet II baseline | All 8 | Four Over Six | Four Over Six forward, MS-EDEN backward |
| Quartet II, matched precision | First 7 | BF16 | Same Quartet encoders |
| NVIDIA v2 | First 7 | BF16 | Forward weights RTNE on 16×16 tiles, activations RTNE on 1×16 groups. Dgrad reuses the forward weight and stochastically rounds the incoming gradient. Wgrad rotates the raw transposed activation and output gradient in blocks of 16, then uses RTNE and SR respectively. |

The final Down projection is the one high-precision residual map (1/8).
The tied embedding/output head also uses high precision, following §4.1.
BF16 GEMM operands with FP32 accumulation are used for those exempt maps in
both passes. Both mixed arms retain the trainer's FP32 master weights, residual
and activation buffers and AdamW state. Each model seed fixes one 16-sign
vector for every NVIDIA Wgrad product in its run. Appendix B scaling uses
tensor maximum divided by 2,688 and RTNE for each E4M3 scale. These are
decoded GPU implementations with FP32 accumulation. Training time includes
evaluation and early stopping and does not measure packed Tensor Core throughput.
The paper's 12B comparison used an FP8 baseline. This experiment uses modular
division to compare the two FP4 methods directly.
[NVIDIA paper, §§4.1–4.4 and Appendices B–C](https://arxiv.org/html/2509.25149v2)

| Recipe | Historical solved / 9 | Fresh solved by epoch 100 / 32 | By epoch 150 | By epoch 200 | Fresh mean capped epochs | Fresh mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quartet II baseline | 9 | 2 | 4 | 30 | 166.31 | 1.691 |
| Quartet II, matched precision | 9 | 10 | 23 | 31 | 119.50 | 1.074 |
| NVIDIA v2 | 9 | 9 | 20 | 30 | 128.44 | 1.178 |

Against the baseline, NVIDIA solved two fresh seeds missed by Quartet and
missed two solved by Quartet. It reached its stopping epoch earlier on 27/32.
Against matched-precision Quartet, NVIDIA solved 30 of the same seeds, missed
one additional seed, and both missed one (two-sided exact McNemar p = 1.00).
NVIDIA stopped earlier on 16, later on 15, and tied on one. At this schedule
keeping the last Down and head in BF16 made a larger difference to speed
than switching between the two remaining FP4 recipes. The results leave
the population solve-rate ordering uncertain. A replay of seed 61000 from
the final build reproduced every epoch's held-out count and the full-table
stopping epoch in all three arms.

The Lean module proves that 2D weight quantization commutes with transpose
and that the shared block Hadamard map preserves the real dot product before
rounding. It also gives a normal-range clipping witness. If the tensor peak
is 2,688 and the group peak 1,542, Eq. 3 stores 256 for an ideal scale of
257. The largest FP4 code is 6, so every coin returns 1,536. The two-point
rounding mean equals its target when the target lies between the endpoints.
On the forward side, for the same tensor scale, Four Over Six can always pick
NVIDIA's cap-six candidate for a 1×16 activation group. For the group
`[4, 3, 0, …, 0]` at tensor peak 2,688, its cap-four branch is exact while
NVIDIA incurs squared error 5/64.
[Checked arithmetic and comparison](../../src/Transformer/NvidiaNVFP4/Section4_Training.lean)

To reproduce from the experiment directory, use the build dependencies above.

```sh
cargo build --release --locked
cargo test --release --locked engine::quartet::tests -- --ignored --nocapture --test-threads=1
bash micro-v1-sweep.sh nvfp4 runs/nvidia-v2-micro
```

Build the proof at the repository root with
`LAKE_ARTIFACT_CACHE=false lake build Transformer.NvidiaNVFP4.Section4_Training`.
The local paper is `papers/arXiv-2509.25149v2/paper.pdf`, SHA-256
`8f0a2eeab9cdd71c36af759922f7e41a43c00cc6fc3cd8525e23b2c8d0d82565`.

#### How biased is the complete Capri NVFP4 gradient?

As of 2026-12-30, `--recipe=capri-nvfp4` corrects the **whole batch gradient**
before AdamW. It runs the original four-bit pass on every update and an
additional FP32 pass on about half the updates. Use `--recipe=capri-nvfp4-v1`
for the previous four-bit rule and its original filenames. The historical
sweeps below select v1 explicitly. The corrected filenames include
`-capri-nvfp4-replay`. The rotation, coverage, native backend and rounding
flags describe the four-bit pass. Evaluation still uses the four-bit model.

**A counterexample even with ideal coins.** Take the second coordinate vector
as the input, one weight column beginning (6, 4.5, 0, …) and loss output²/2.
The tensor scale is 1/448. The two proposed first-group scale codes are
672 and 448, so both decode at 448 and the combined scale is one. The input
is exact, and 4.5 is nearer to 4 than to 6. Only the second gradient entry
is nonzero. Its mean is 4 while the real loss derivative is 4.5. Scaling all
weights by any positive factor scales the bias norm of 0.5 by the same factor.
[Lean checks the entire column for any RHT signs](../../src/Transformer/CapriFourBit/GradientCounterexample.lean).

To see how depth enters, fix the example batch and the forward values. In
reverse order let Aᵢ be the exact linear map on the live derivatives and
accumulated parameter gradients, and Bᵢ the corresponding map with saved
forward data and the prescribed backward rule. With integrable states and
conditional mean Bᵢ applied to the current state, total expectation gives
mᵢ₊₁ = Bᵢmᵢ for the mean. Write rᵢ₊₁ = Aᵢrᵢ for full precision. Subtracting
gives Bᵢ(mᵢ − rᵢ) + (Bᵢ − Aᵢ)rᵢ. Thus start at b₀ = ‖m₀ − r₀‖, the change of
the terminal loss derivative, and take bᵢ₊₁ = ‖Bᵢ‖bᵢ + ‖(Bᵢ − Aᵢ)rᵢ‖. The
triangle inequality and operator norm give ‖mᵢ − rᵢ‖ ≤ bᵢ by induction.
Reading out the parameter slots multiplies the bound by at most the norm
of that projection. [Lean bound and correction](../../src/Transformer/CapriFourBit/GradientBias.lean).

**One extra bit per update.** Let q be the complete gradient from v1,
including the tied lookup and readout contributions. Independently choose
between q and 2g − q with equal probability. Only the second branch computes
g, the gradient on the same weights, tokens and labels with all FP4 and
BF16 casts disabled. The midpoint is g for every q, including biased draws.
The deviations q − g and g − q have equal squared lengths. This removes
bias in real arithmetic at unchanged mean squared error. An independent
fair bit and a real reference gradient would give E[estimate] = ∇L(W) for
the fixed batch. With FP32 reference g and reflection rounding residual
δ, the actual pair has midpoint g + δ/2. Its distance to ∇L(W) is at most
‖g − ∇L(W)‖ + ‖δ‖/2. Neither the minibatch sampling law nor AdamW's nonlinear
update is covered by this identity.

**Full-vector check.** Freeze the initial SiLU weights and division split
of seed 11. Use the first 512 or 48 training rows, with 256 rounding seeds
0–255. The reference uses a separate FP32 engine with all 19,488 parameters.
For each q the test forces both bit outcomes and checks the reflected
coordinates against one fused FP32 multiply-add. The first two columns of
numbers are ‖mean − g‖/‖g‖ before correction and after averaging the two
branches per draw. The last is √mean(‖q − g‖²)/‖g‖. The paired mean exhausts
the extra bit. A training step uses only one branch.

| Four-bit pass | Rows | Original mean error | Paired mean error | Original relative RMS |
| --- | ---: | ---: | ---: | ---: |
| Mixed, RHT | 512 | 0.125800 | 1.88 × 10⁻⁹ | 0.162534 |
| Mixed, RHT | 48 | 0.126237 | 2.25 × 10⁻⁹ | 0.160227 |
| All weights, RHT | 512 | 0.204632 | 6.56 × 10⁻¹⁰ | 0.275669 |
| All weights, RHT | 48 | 0.208736 | 7.30 × 10⁻¹⁰ | 0.273064 |
| All projections, identity | 512 | 0.167204 | 6.46 × 10⁻¹⁰ | 0.271417 |
| All projections, identity | 48 | 0.176253 | 7.30 × 10⁻¹⁰ | 0.305645 |

**Training check.** On an RTX 3050 Laptop GPU with decoded NVFP4, mixed
coverage, 4x8 draws and RHT, run both arms for 200 epochs, alternating
order by seed. The table gives the first epoch with all 9,312 answers
correct and the time for the entire budget. A dash means no such epoch.

| Seed | v1 epoch | Corrected epoch | v1 seconds | Corrected seconds | FP32 replays / 2,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65000 | 110 | 192 | 2.58 | 3.20 | 1,035 |
| 65001 | 129 | — | 2.44 | 3.18 | 1,021 |
| 65002 | 115 | 185 | 2.53 | 3.18 | 998 |
| 65003 | — | — | 2.38 | 3.14 | 1,004 |

The corrected arm solved 2/4 versus 3/4 for v1 and took 12.70/9.93 − 1 ≈
27.9% longer in total. A mean aligned with the FP32 objective gave no
observed improvement on quantized evaluation in this small comparison.
These timings do not measure packed Blackwell kernels.

Run from `experiments/rotate90_analytic` with Bash. Each new corrected
run reads independent bytes from `/dev/urandom` and saves one bit per
update, low bit first, in a file keyed by CSV stem, seed and update budget.
Runs sharing that file reuse the bit sequence. The four small files under
`fixtures/gradient_replay` are the original random inputs for this comparison.
Use a fresh destination and omit the copy to sample new bits.

```bash
cargo build --release --locked --offline
cargo test --release --locked --offline full_gradient_replay -- --ignored --nocapture
set -e
destination=runs/gradient-replay-check
mkdir -p "$destination"
prefix=capri-micro-v1-silu-w32-d4-h64-narrow-capri-nvfp4-replay-coins-4x8-full
for seed in 65000 65001 65002 65003; do
  cp "fixtures/gradient_replay/$seed.bits" "$destination/$prefix.$seed-2000.bits"
  recipes=(capri-nvfp4-v1 capri-nvfp4)
  if ((seed%2)); then recipes=(capri-nvfp4 capri-nvfp4-v1); fi
  for recipe in "${recipes[@]}"; do
    target/release/rotate90-analytic capri-micro-v1-silu 32 4 64 "$destination" "$seed" \
      wsd:20:500,200,0.035,0.03,0.03,0.9,0.98,1e-8 --recipe="$recipe" \
      --decoded-nvfp4 --narrow --full-table --whole
  done
done
```

#### Can we avoid computing a second gradient?

Use `--recipe=capri-nvfp4-backward` to keep the original weights and
activations for backpropagation. Training runs one FP32 forward pass. Each
of the nine projections in the four-block SiLU model then uses NVFP4
operands for both backward products, including the final Down and the tied
head. The gradient sums, nonlinear derivatives, lookup additions, optimizer
and buffers retain FP32 arithmetic. There is no reference backward pass,
replay buffer or bit file. Evaluation uses the same mixed NVFP4 forward
pass as the two controls. The coverage is fixed in this mode.

Why does this work? In the bias bound above, keeping the forward values
makes the initial derivatives identical and makes Bᵢ = Aᵢ at every step.
Specifically the input product uses W itself and the parameter product
uses X from the original trajectory. Derivatives of nonlinearities are
evaluated there too. Every term of the recursion vanishes. Thus for a
fixed differentiable batch loss, real arithmetic, integrable states and
fresh exact rounding probabilities, the full gradient has the original
mean. [The conditional mean argument](../../src/Transformer/CapriFourBit/GradientBias.lean)
allows noisy incoming derivatives. Retaining the old quantized forward
pass and only replacing the saved weights would still leave the wrong
loss derivative in the one-column example.

**Why use 24 random bits for a four-bit operand?** The extra bits resolve
the chance of choosing the upper neighbor. On the decoded RTX 3050 Laptop
GPU path, the following diagnostic compares 2,048 rounding seeds at fixed
initial weights and training rows from seed 11. Only the test computes a
separate FP32 gradient g. Divide the mean error and root mean square error
by ‖g‖. With a relative mean error e and relative RMS r, the estimated
root mean square sampling error is √((r² − e²)/(2,048 − 1)). Subtracting
the squared sample mean from the second moment centers the errors.
Dividing by 2,047 accounts for the sample variance correction and averaging
2,048 draws. This estimate assumes independent draws across seeds.

| Batch rows | Draw | Mean error | Estimated sampling error | Relative RMS |
| ---: | --- | ---: | ---: | ---: |
| 512 | 24-bit default | 0.403% | 0.400% | 18.10% |
| 512 | 4x8 | 4.252% | 0.407% | 18.90% |
| 48 | 24-bit default | 0.380% | 0.380% | 17.18% |
| 48 | 4x8 | 3.808% | 0.388% | 17.97% |

At 24 bits the observed discrepancy is near the sampling error. Finite
draws and FP32 arithmetic still preclude inferring exact unbiasedness on
hardware. The test also checks matching FP32 training logits, matching
mixed evaluation logits and exactly 18 encoded backward products per step.

**Does it run faster?** Keep the mixed evaluation criterion of 9,312
correct answers. On seeds 65000–65003, train for 200 epochs with and
without early stopping in separate runs. Rotate recipe order by seed.
Then compare the two single-pass methods on seeds 65004–65011, alternating
order. All times are sums of the per-run CSV seconds. The stopped totals
include the full 200 epochs for any failure.

| Seeds | Recipe | Solves | First full epochs or failure | Fixed seconds | Stopped seconds |
| --- | --- | ---: | --- | ---: | ---: |
| 65000–65003 | v1 | 3/4 | 110, 129, 115, — | 10.56 | 6.74 |
| 65000–65003 | FP32 replay | 2/4 | 192, —, 185, — | 12.93 | 12.48 |
| 65000–65003 | NVFP4 backward only | 4/4 | 76, 135, 90, 69 | 10.84 | 4.47 |
| 65004–65011 | v1 | 8/8 | 187, 101, 98, 168, 127, 101, 42, 150 | — | 11.91 |
| 65004–65011 | NVFP4 backward only | 7/8 | —, 194, 97, 89, 118, 107, 80, 117 | — | 12.01 |

At equal budget the new method took 1 − 10.84/12.93 ≈ 16.2% less time than
replay and 10.84/10.56 − 1 ≈ 2.7% more than v1. With stopping, both
single-pass methods solved 11/12. The new method took 4.47 + 12.01 =
16.48 seconds versus 6.74 + 11.91 = 18.65 for v1. The gain came from the
first four pairs. The additional eight give no evidence of a consistent
time advantage over v1. These measurements cover decoded NVFP4 only.

Run in Bash from `experiments/rotate90_analytic`. The copied bits serve
only the replay control. Omit the diagnostic test and use just
`--recipe=capri-nvfp4-backward` to train without any FP32 gradient baseline.

```bash
set -e
cargo build --release --locked --offline
cargo test --release --locked --offline backward_only_gradient -- --ignored --nocapture
prefix=capri-micro-v1-silu-w32-d4-h64-narrow-capri-nvfp4-replay-coins-4x8-full
for destination in runs/backward-only runs/backward-only-solve; do
  mkdir -p "$destination"
  options=()
  if [[ $destination == runs/backward-only ]]; then options+=(--whole); fi
  for seed in {65000..65011}; do
    if ((seed < 65004)); then
      cp "fixtures/gradient_replay/$seed.bits" "$destination/$prefix.$seed-2000.bits"
      recipes=(capri-nvfp4-v1 capri-nvfp4 capri-nvfp4-backward)
    else
      if [[ $destination == runs/backward-only ]]; then break; fi
      recipes=(capri-nvfp4-v1 capri-nvfp4-backward)
    fi
    for offset in "${!recipes[@]}"; do
      recipe=${recipes[(seed+offset)%${#recipes[@]}]}
      target/release/rotate90-analytic capri-micro-v1-silu 32 4 64 "$destination" "$seed" \
        wsd:20:500,200,0.035,0.03,0.03,0.9,0.98,1e-8 --recipe="$recipe" \
        --decoded-nvfp4 --narrow --full-table "${options[@]}"
    done
  done
done
```

#### How much noise reaches the full gradient?

Suppose two copies of 1.25 each round to 1 or 1.5 with equal probability.
Independent draws give sums of 2, 2.5 and 3 with probabilities ¼, ½ and ¼.
The variance is ¼ × 0.5² + ¼ × 0.5² = ⅛. Make opposite choices and the sum
is always 2.5. Each copy still has the original distribution. Does the
improvement survive all the other products in backpropagation?

**Measure an error where it matters.** Fix the batch, weights and forward
trajectory. At cut i in the backward pass let the state include the live
activation derivatives and all parameter accumulators, including any
shared weights. Write Aᵢ for the next exact linear update, eᵢ for the
difference between the computed and exact states and P for final
parameter readout. The initial derivative is shared, so e₀ = 0.
The new error is ξᵢ = eᵢ₊₁ − Aᵢeᵢ. It includes only the error made on the
actual incoming state. To propagate a perturbation to the parameters,
start with Rₙ = P and work backwards by Rᵢ = Rᵢ₊₁Aᵢ. These maps contain
the products of the remaining Jacobians, with additions for residual
connections. For a fixed forward pass the equations below are exact.

$$
R_{i+1}e_{i+1}=R_i e_i+R_{i+1}\xi_i,\qquad
\widehat g-g=P e_n=\sum_{i=0}^{n-1} R_{i+1}\xi_i.
$$

Square the first identity. Its cross term is twice the inner product of
the two terms on the right. Conditional on eᵢ, the first vector is fixed.
If E[ξᵢ | eᵢ] = 0, the average of the second vector in that group is zero.
The cross term therefore averages to zero. Sum over i to cancel the
intermediate squared norms. For square-integrable errors this gives

$$
\mathbb E\|\widehat g-g\|^2
=\sum_{i=0}^{n-1}\mathbb E\|R_{i+1}\xi_i\|^2
=\sum_{i=0}^{n-1}\mathbb E\,\mathrm{tr}
\left(R_{i+1}\,\mathrm{Cov}(\xi_i\mid e_i)\,R_{i+1}^{\mathsf T}\right).
$$

The last equality uses ‖v‖² = tr(vvᵀ) in Euclidean coordinates and zero
conditional means. Without centering, add the expected cross terms to
the middle expression. [The finite-sample Lean proof](../../src/Transformer/CapriFourBit/GradientVariance.lean)
establishes the first equality by grouping outcomes by state and also
proves the count bound below. It assumes the linear maps and centering.
It does not establish these hypotheses for the GPU.

**Which part can we minimize cheaply?** A 128-point Walsh transform
of a zero-padded vector repeats after the next power of two covering its
nonzero prefix. In the butterfly stages beyond that prefix the other half
is zero, so the sum and difference match. For widths 32 and 64 there
are r = 4 and r = 2 copies. A 48-row tail also has two. The matching
coordinates on both sides of a dot product have the same multiplicity.

Let a magnitude lie between levels l and l + Δ. Write p = (x − l)/Δ.
Use one uniform U, shifted modulo one by j/r for copy j, and choose
the upper level if the shifted draw is below p. Every copy still has
probability p. On the circle the r points are equally spaced, so an
interval of length p contains either m = ⌊rp⌋ or m + 1 points. Their
count K has mean rp, hence the probability of m + 1 is f = rp − m.
The sum of the rounded magnitudes is rl + ΔK. Its variance is
Δ²[(1 − f)f² + f(1 − f)²] = Δ²f(1 − f). For any integer count with that
mean, (K − m)(K − m − 1) ≥ 0. Expanding its expectation gives
Var(K) − f(1 − f) ≥ 0. This proves optimality for the sum with fixed
brackets and unbiased marginals. With independent copies the variance
would be rΔ²p(1 − p).

For a repeated pair of signed values a and b, let u and v be the vectors
of rounding errors across copies. The dot error is
b ∑uⱼ + a ∑vⱼ + uᵀv. With centered independent operands its three terms
are pairwise uncorrelated by conditioning on either operand. The last
term has second moment ∑ⱼₖ E[uⱼuₖ] E[vⱼvₖ] = tr(Cᵤ Cᵥ), where C denotes
covariance. Coordinating the copies minimizes the first two variances
at fixed scales. It can increase the third. For example, with two copies
and both probabilities ½, opposite errors on each side double this last
term relative to independent copies. The full objective also weights
these errors by Rᵢ₊₁ and later rounding depends on earlier draws. The
local optimum therefore leaves a global optimization problem open.

**How can we see the Jacobians without storing them?** In the diagnostic,
run the first i products with NVFP4 and finish with FP32. Call the resulting
parameter gradient gᵢ. Repeat with the same random seed for each cut from
0 to 18. The shared prefix fixes the incoming derivative. In exact
arithmetic gᵢ₊₁ − gᵢ = Rᵢ₊₁ξᵢ. Squaring this difference measures the cost
of the new error after it has propagated through the whole network. The
test also checks that the last cut agrees with the normal training path.
Only the diagnostic runs the extra passes.

The following entries are means of squared norms divided by ‖g₀‖² over
128 rounding seeds at initialization with split 11. Each row sums the
contributions from one head Dgrad, eight block Dgrads and all nine
Wgrads. The residual is the measured total minus those contributions.
It includes the sample cross terms and floating-point effects.

| Rows | Draws | Head Dgrad | Block Dgrads | Wgrads | Residual | Total |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 24 | .0127331 | .0050931 | .0148773 | +.0000033 | .0327068 |
| 512 | 24-stratified | .0127331 | .0020691 | .0148398 | −.0000453 | .0295967 |
| 512 | 24-head | .0109697 | .0020680 | .0129090 | −.0000257 | .0259210 |
| 512 | 24-fitted | .0109697 | .0016308 | .0117878 | +.0000040 | .0243923 |
| 48 | 24 | .0131771 | .0058275 | .0104926 | +.0000103 | .0295075 |
| 48 | 24-stratified | .0131771 | .0024496 | .0062539 | +.0000254 | .0219061 |
| 48 | 24-head | .0112854 | .0024482 | .0045243 | −.0000346 | .0182233 |
| 48 | 24-fitted | .0112854 | .0019472 | .0039596 | −.0000207 | .0171715 |

The 512-row head Wgrad alone contributes .008084. Together the two head
products account for (.0127331 + .008084)/.0327068 ≈ 64% of the baseline.
Neither contraction length, 97 or 512, gives a repeated Walsh tail. This
suggests spending the extra scale search there first.

| `--rounding-coins` | Handling of copies | Products with scale search |
| --- | --- | --- |
| `24` (default for backward only) | Separate draws | None |
| `24-stratified` | Cyclic shifts | None |
| `24-head` | Cyclic shifts | Both tied head products |
| `24-fitted` | Cyclic shifts | All 18 |

All four use the first covering E4M3 factor as a starting point. The
search considers it and up to seven successors through 448. Each group
of 16 picks the smallest sum of Δ²f(1 − f), breaking ties toward the
smaller scale. At r = 1 the cost reduces to the ordinary two-point
variance. The search uses FP32 in units of the tensor multiplier and
runs inside the encoding kernel. The two operands have separate keys.
Shifting a 24-bit rank by j/r is a permutation of the discrete grid
because r divides 2²⁴. This preserves its marginal distribution, including
any discrepancy from ideal continuous draws. The identity rotation skips
the shifts. No variant adds a gradient buffer or an extra training pass.

**Does the ranking persist after training?** The next table gives
relative RMS error of the entire gradient, including the tied table.
The first model uses split 11 at initialization and 2,048 rounding seeds.
The second uses split 65008 after a separate 60-epoch run with the default
24-bit backward recipe, then freezes the weights for 512 rounding seeds.
All modes see the same first 512 or first 48 training rows of each split.
Compare columns within each row. Changing the weights or the batch
also changes the norm in the denominator.

| Model | Rows | 24 | 24-stratified | 24-head | 24-fitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 512 | 18.10% | 17.23% | 16.08% | 15.60% |
| Initial | 48 | 17.18% | 14.79% | 13.52% | 13.12% |
| Trained | 512 | 47.66% | 47.08% | 41.71% | 41.40% |
| Trained | 48 | 43.13% | 41.22% | 37.12% | 36.96% |

For example, fitting the head reduces initial 512-row mean squared error
by 1 − (0.1608298/0.1809773)² ≈ 21.0%. The full search saves about 25.7%.
For the same batch the relative errors of the sample means are 0.403%,
0.382%, 0.361% and 0.350% in column order. Each is within twice the
estimated sampling error defined above, as are the other three rows.
These observations leave room for a small systematic bias.

**What does the reduction cost?** Use the SiLU model and full-table
criterion above on the RTX 3050 Laptop GPU, decoded NVFP4. Rotate the
four methods by seed. The first eight seeds always run 200 epochs.
A separate group of twelve stops at the first complete table, charging
all 200 epochs for a failure. Times sum the CSV seconds and exclude process
startup. The two groups of seeds are disjoint.

| Draws | 200 epochs, solves | Fixed seconds | Early stop, solves | Stopped seconds |
| --- | ---: | ---: | ---: | ---: |
| 24 | 7/8 | 20.37 | 11/12 | 14.71 |
| 24-stratified | 8/8 | 20.42 | 11/12 | 15.55 |
| 24-head | 7/8 | 20.90 | 12/12 | 14.11 |
| 24-fitted | 8/8 | 23.53 | 10/12 | 20.56 |

For this model, start with `--recipe=capri-nvfp4-backward --rounding-coins=24-head`
when balancing error and cost. The head search cost 20.90/20.37 − 1 ≈ 2.6%
at fixed budget. With stopping it took 1 − 14.11/14.71 ≈ 4.1% less time.
One additional solve can account for a difference that small. Across
both groups the baseline solved 18/20, the head search and cyclic shifts
each solved 19/20, and the full search solved 18/20. The lowest gradient
error did not predict the quickest solution. These small samples with
one width and one optimizer do not justify changing the default.

From `experiments/rotate90_analytic`, reproduce the diagnostics and runs
in Bash. Training needs only the build and the loop.

```bash
set -e
cargo build --release --locked --offline
cargo test --release --locked --offline --bin rotate90-analytic -- \
  --ignored --nocapture --test-threads=1 backward_only_gradient \
  stratified_cover_matches_count_variance_reference
variants=(24 24-stratified 24-head 24-fitted)
for seed in {65000..65007} {65012..65023}; do
  destination=runs/gradient-variance
  options=(--whole)
  if ((seed >= 65012)); then
    destination=runs/gradient-variance-stopped
    options=()
  fi
  mkdir -p "$destination"
  for offset in "${!variants[@]}"; do
    draws=${variants[(seed+offset)%${#variants[@]}]}
    target/release/rotate90-analytic capri-micro-v1-silu 32 4 64 "$destination" "$seed" \
      wsd:20:500,200,0.035,0.03,0.03,0.9,0.98,1e-8 --recipe=capri-nvfp4-backward \
      --rounding-coins="$draws" --decoded-nvfp4 --narrow --full-table "${options[@]}"
  done
done
```

**Can we recover the extra encoding time?** Each backward step takes
maxima for two operands in each of 18 products. The decoded path used
to clear one scalar for each maximum, launching a tiny kernel 36 times.
It now clears 256 consecutive slots together, as the native path already
did. One stream orders all readers before the next clear. Over a long
run the backward products need 36/256 ≈ 0.14 clears per step on average,
plus the separate demand from evaluation. The extra storage is
(256 − 1) × 4 = 1,020 bytes per encoder.

The earlier tables used the single-slot version at `5a0c06aee`.
To isolate the effect, rotate four variants on seeds 65024–65027,
each with 200 full epochs. For each rounding policy, switching slot counts
preserved every epoch's held-out correct count and the final parameter
values in every pair. Times are totals in seconds on the same decoded GPU.

| Rounding | One slot | 256 slots | Time saved |
| --- | ---: | ---: | ---: |
| 24 | 10.1571 | 9.5672 | 5.8% |
| 24-head | 10.2980 | 9.7875 | 5.0% |

The batched head search took 1 − 9.7875/10.1571 ≈ 3.6% less time than the
original single-slot baseline. At equal slot counts it took
9.7875/9.5672 − 1 ≈ 2.3% more time than the batched baseline.
The native backend already used 256 slots, so the launch savings apply
only to decoded execution. Four pairs on one GPU give a local timing
comparison. They do not establish the same speedup on other devices.

```bash
cargo test --release --locked --offline --bin rotate90-analytic \
  decoded_peak_slots_preserve_training -- --ignored --nocapture
```

#### Capri NVFP4 (WIP) and Mosaic on modular division

Can a backward dot be unbiased even though the forward pass rounds to
nearest? Take a true dot of 0.1. With an incoming gradient of
`e₀ + 0.1 e₁` and a transposed weight of `e₁`, Mosaic returns **101/510
in expectation**, about 0.19804. Four Over Six represents the forward
weight and its rotated backward copy exactly on this example. The bias
of 5/51 comes from the MS-EDEN gradient. The same construction applies
to a weight-gradient entry. Lean verifies the mean for each of the shared
128-point Hadamard sign patterns, averaging over the initial uniform scale
coins. The paper reuses a scale-coin pattern across steps in its main
experiments. The expectation here averages over that initial draw.
[Mosaic recipe, Table 1 and §4.1](https://arxiv.org/abs/2610.24343v1) ·
[Lean counterexample](../../src/Transformer/MosaicNVFP4/Section4_Gradients.lean)

**Capri NVFP4 (WIP)** keeps the Four Over Six forward pass. Within each
16-value group it tries nominal caps four and six and selects the encoding
with the smaller squared error. In backward, Dgrad uses the incoming
gradient and the saved, decoded forward weight. Wgrad uses the raw forward
activation and the incoming gradient. For either product, the two operands
undergo the same signed Hadamard rotation along the contraction axis or
both use the identity. Each tensor then uses its own maximum divided by
2,688. Each nonzero group takes the first E4M3 scale large enough for its
peak to fit inside the E2M1 range. Each value rounds to one of its two
neighboring codes, with independent coins across operands in the model.

Covering the peak makes the original value the mean of that two-point draw.
Independence gives the product of the means at each coordinate. Summing
recovers the supplied dot, and a shared orthogonal transform preserves that
dot for every sign pattern. Lean checks this with both rotation settings,
including coordinate products from tensors of different sizes with their
own global maxima. The guarantee concerns one backward multiplication
conditioned on its operands. The deterministic forward approximation still
changes the weights and activation trajectory. The GPU implementation uses
FP32 arithmetic and seeded, separately keyed 24-bit pseudorandom draws.
[Lean proofs for both modes](../../src/Transformer/MosaicNVFP4/Section4_Gradients.lean)

The CUDA witness used 2,048 run seeds per row and measured a single dot.
The numbers after ± are one Monte Carlo standard error.

| Backward recipe | Lean expectation | Dgrad GPU mean ± SE | Wgrad GPU mean ± SE |
| --- | ---: | ---: | ---: |
| Mosaic | 101/510 | 0.197862 ± 0.000079 | 0.197919 ± 0.000076 |
| Capri, shared RHT | 1/10 | 0.099954 ± 0.000251 | 0.100044 ± 0.000248 |
| Capri, identity | 1/10 | 0.100749 ± 0.000749 | 0.100993 ± 0.000753 |

The literal **Four Over Six forward + NVIDIA backward** hybrid retains
NVIDIA's 16-point Wgrad rotation and round-to-nearest activation. On
`x = e₀ + e₁/8` and `g = e₁`, every sign pattern and rounding draw yields
3/16 for a dot of 1/8. The relevant forward activations are represented
exactly. Lean also exhibits two forward weight groups whose decoded values
cannot share a single reverse-direction NVFP4 scale after transposition.
[Lean hybrid analysis](../../src/Transformer/NvidiaNVFP4/Section4_Hybrid.lean)

All arms trained the same four-block SiLU model with Capri Initialization v1,
width 32, FFN width 64, and 19,488 parameters. Seven of its eight residual
projections use the specified recipe. The final Down projection and the tied
output head use BF16 operands. A solve requires all 9,312 valid `(a,b)`
pairs to be correct at one checkpoint, including all 4,656 held-out pairs.
We cap failures at 200 epochs in the means. The Blackwell GPU decodes FP4
before GEMM and accumulates in FP32. Seconds measure this trainer, including
evaluation and early stopping. Packed Tensor Core throughput requires a
separate measurement.

For Mosaic we used the paper's resampled 128-point RHT on both backward
products, MS-EDEN on the gradient, and Four Over Six on the other operand.
We keyed the fixed scale pattern by run, layer and GEMM and used the raw
transposed activation in Wgrad. All five arms shared WSD with peak LR 0.035,
20 warmup updates, 500 final cosine updates and weight decay 0.03. Seeds
11–181 are the nine historical runs, 61000–61031 are the previous control
cohort, and 62000–62031 were fresh. All 41 earlier control curves replayed
exactly for NVIDIA and matched-precision Quartet.

| Recipe | Historical solves / 9 | Previous solves / 32 | Fresh by epoch 100 / 32 | By 150 | By 200 | Fresh mean capped epochs | Fresh mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched-precision Quartet II | 9 | 31 | 11 | 20 | 30 | 126.78 | 1.110 |
| NVIDIA v2 | 9 | 30 | 4 | 14 | 30 | 150.06 | 1.353 |
| Four Over Six + NVIDIA backward | 9 | 27 | 7 | 19 | 29 | 137.78 | 1.158 |
| Mosaic NVFP4 | 9 | 30 | 11 | 18 | 30 | 126.25 | 1.123 |
| Capri NVFP4 (WIP), RHT | 9 | 30 | 7 | 18 | 32 | 142.44 | 1.261 |

On the fresh seeds, Capri with RHT solved two more than Mosaic and two more
than Quartet. The two-sided exact paired McNemar p-value was 0.50 for each
comparison. Both controls averaged fewer epochs. These measurements concern
modular division on a small model. The paper's 8B and 30B-A3B language
model experiments ran up to one trillion tokens.

We also ran both Capri modes in alternating order on all 73 seeds. Both
used the same padding, per-coordinate rounding stream keys and optimizer.
All 73 RHT learning curves replayed the original run exactly.

| Capri backward rotation | Historical solves / 9 | Previous solves / 32 | Fresh by epoch 100 / 32 | By 150 | By 200 | Fresh mean capped epochs | Fresh mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared RHT | 9 | 30 | 7 | 18 | 32 | 142.44 | 1.275 |
| Identity | 9 | 31 | 11 | 21 | 30 | 125.06 | 1.118 |

Rotation solved both fresh seeds missed by identity (exact paired p = 0.50).
On the previous 32 seeds, one seed solved only with RHT and two only with
identity (p = 1.00). Identity averaged fewer capped epochs in both cohorts.
The two modes have the same expected dot. Their rounding variance and their
training trajectories can differ.

For a second confirmation we selected a schedule separately for each mode.
On the original nine seeds we tried WSD at LR 0.025, 0.035 and 0.05,
and a 20-update warmup followed by cosine decay at 0.05. Weight decay and
the 200-epoch budget stayed fixed. Selection maximized full-table solves,
then minimized the sum of capped epochs. All four selected recipes solved
9/9. RHT selected WSD at 0.025 (106.67 mean epochs). Identity, Mosaic
and Quartet selected WSD at 0.035 (116.89, 110.11 and 111.11 respectively).
We froze these choices before testing on seeds 63000–63031 and rotated
execution order across the four arms.

| Frozen recipe | Peak LR | By epoch 100 / 32 | By 150 | By 200 | Mean capped epochs | Mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched-precision Quartet II | 0.035 | 14 | 28 | 30 | 111.50 | 0.953 |
| Mosaic NVFP4 | 0.035 | 12 | 25 | 32 | 114.09 | 0.982 |
| Capri, shared RHT | 0.025 | 10 | 21 | 29 | 127.84 | 1.102 |
| Capri, identity | 0.035 | 8 | 25 | 30 | 127.25 | 1.088 |

On this confirmation cohort, the observed frontier for solve count and
mean runtime contained Quartet and Mosaic. Mosaic solved three seeds that
the selected Capri RHT recipe missed (exact paired p = 0.25). RHT and
identity solved 27 in common, two only with RHT and three only with
identity (p = 1.00). The mathematical guarantee alone did not predict
which recipe would reach a perfect classifier sooner.

To isolate rotation from the rate choice, we added the two missing cells
on the same 32 confirmation seeds. The table reports capped epochs,
including failures.

| Peak LR | RHT solves / 32 | RHT mean epochs | Identity solves / 32 | Identity mean epochs | RHT only / identity only |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.025 | 29 | 127.84 | 28 | 124.78 | 2 / 1 |
| 0.035 | 32 | 116.06 | 30 | 127.25 | 2 / 0 |

At fixed LR 0.035, RHT solved **64/64** across the two new cohorts.
Identity solved 60/64, Mosaic 62/64 and Quartet 60/64. The paired
RHT–identity comparison has four discordant seeds, all favoring RHT
(two-sided exact p = 0.125). The RHT time on the second cohort was
1.044 seconds per run, versus 1.088 for identity; these two timing cells
came from separate interleaved sweeps. The nine-seed search favored 0.025
for RHT, while the original 0.035 produced more solves on confirmation.
The previous cohort's 30/32 RHT result at 0.035 still matters when
judging how often the recipe will solve a new seed.

The commands below reproduce the experiment with the build dependencies above.

```sh
cargo build --release --locked
cargo test --release --locked engine::quartet::tests -- --ignored --nocapture --test-threads=1
bash micro-v1-sweep.sh mosaic runs/mosaic-mod97
bash micro-v1-sweep.sh mosaic_rotation runs/mosaic-mod97/rotation
bash micro-v1-sweep.sh mosaic_tune runs/mosaic-mod97/optimizer
bash micro-v1-sweep.sh mosaic_cross runs/mosaic-mod97/optimizer/cross
rustc --edition=2024 -O tools/mosaic_results.rs -o runs/mosaic-mod97/mosaic-results
runs/mosaic-mod97/mosaic-results summary runs/mosaic-mod97 fresh
runs/mosaic-mod97/mosaic-results summary runs/mosaic-mod97/rotation rotation-fresh
runs/mosaic-mod97/mosaic-results summary runs/mosaic-mod97/optimizer/confirm confirm
runs/mosaic-mod97/mosaic-results cross runs/mosaic-mod97/optimizer/confirm runs/mosaic-mod97/optimizer/cross
```

A v1 run accepts `--recipe=capri-nvfp4-v1 --backward-rotation=rht` (the
default) or `--recipe=capri-nvfp4-v1 --backward-rotation=identity`. Identity
skips both the signs and the butterflies. The experiment keeps 128-wide
padding and the same kernel layout for both modes. From the repository root
run `LAKE_ARTIFACT_CACHE=false lake build Transformer.MosaicNVFP4`. The
local copy of the paper is `papers/arXiv-2610.24343/paper.pdf`, SHA-256
`602f2a7300dd510f97535653117b310638c081ab2f4fcbd7227c289d6784ccfe`.

#### Can Capri NVFP4 v1 use four-bit weights in every layer?

The Mosaic study reports divergence past 300 billion tokens when all
layers of Nemotron-H 8B used NVFP4. Its main recipe keeps the last 15% of
layers in BF16. Here the precision boundary can be tested on a four-block
modular-division model. The tied vocabulary table appears twice, once
when looking up the two inputs and again as the output classifier.
[Mosaic, §4 and Figure 2](https://arxiv.org/abs/2610.24343v1)

All arms use Capri's Four Over Six forward and shared 128-point RHT with
covering scales and independent stochastic rounding on both backward
operands of each FP4 projection. The mixed control uses BF16 operands on
the last Down projection and the tied head. The all-projections arm
quantizes both, bringing the total to nine, and reads the original
normalized table for the input lookup. The all-weights arm casts that
table once per forward pass and uses the very same decoded rows for
both input lookups and for the head. Its backward pass uses the saved
head weight for Dgrad and passes lookup gradients through the cast to the
underlying normalized rows (a straight-through estimator).

Every trainable weight is used in NVFP4 form in the all-weights forward
pass. Master weights, AdamW moments, normalization and matrix accumulation
use FP32. As above, the trainer used on Blackwell decodes before multiplication.
The Lean conditional-mean guarantee applies at each backward matrix product.
It does not remove forward rounding errors or establish convergence.

The three arms share the split, initialization, batch order, optimizer,
and seed for rounding. Adding quantized backward products consumes more
draws in the step sequence. The two full-projection arms consume the same
number of draws. Runs alternate in a rotating order and stop when all
9,312 answers are correct at one checkpoint or the budget expires. The
200-epoch comparison uses the nine historical seeds and a fresh cohort
64000–64031. Historical mixed-control trajectories reproduced all nine
earlier held-out curves. The 400-epoch comparison restarts from the same
fresh initializations and moves the final 500-update cosine decay to the
end of the longer budget. Both schedules warm up for 20 updates with peak
rate 0.035 and weight decay 0.03.

| Coverage | Historical solves / 9 | Fresh by epoch 100 / 32 | By 150 | By 200 | Fresh mean capped epochs | Fresh mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed control | 9 | 11 | 23 | 29 | 125.34 | 1.123 |
| All nine projections | 8 | 0 | 2 | 23 | 181.22 | 1.833 |
| All nine plus tied lookup | 3 | 0 | 0 | 14 | 194.75 | 1.957 |

At 200 epochs, 16 fresh seeds solved only under mixed precision and one
only under all-weights (two-sided exact McNemar p = 0.000275). Comparing
the two nine-projection arms, 12 solved only with the original lookup and
three only with the quantized lookup. The 14 strict successes first solved
between epochs 174 and 200. Of the 18 unsuccessful strict runs, nine missed
at most ten held-out quotients at the last epoch and four missed over a
thousand. Each held-out check covers 4,656 quotients.

| 400-epoch schedule on the same fresh seeds | By epoch 200 / 32 | By 300 | By 400 | Mean capped epochs | Mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed control | 29 | 29 | 32 | 138.38 | 1.196 |
| All nine plus tied lookup | 0 | 1 | 29 | 366.69 | 3.501 |

All 32 trajectories in each arm replayed their corresponding 200-budget
curves up to epoch 150 or an earlier solve. In the longer schedule the
cosine decay began after epoch 350. Of the 29 strict successes, six
reached a perfect checkpoint by epoch 350 and 23 during decay. Mixed
precision solved all three seeds the strict arm missed (paired p = 0.25).
These runs establish feasibility with every forward weight use quantized
on modular division, with a substantial cost in time to a perfect table.

Use these commands after building the Rust trainer. The default precision
policy is the mixed control. The two wider settings are selected with
`--recipe=capri-nvfp4-v1 --nvfp4-coverage=all-projections` or
`--recipe=capri-nvfp4-v1 --nvfp4-coverage=all-weights`.

```sh
bash micro-v1-sweep.sh capri_coverage runs/capri-all-nvfp4
bash micro-v1-sweep.sh capri_coverage_long runs/capri-all-nvfp4/long
rustc --edition=2024 -O tools/mosaic_results.rs -o runs/capri-all-nvfp4/mosaic-results
runs/capri-all-nvfp4/mosaic-results summary runs/capri-all-nvfp4 coverage-historical
runs/capri-all-nvfp4/mosaic-results summary runs/capri-all-nvfp4 coverage-fresh
runs/capri-all-nvfp4/mosaic-results summary runs/capri-all-nvfp4/long coverage-long
```

#### Porting Capri to MXFP4 and symmetric block INT4

Does the same backward estimator work with coarser scales or a uniform
four-bit grid? Both ports use 32 consecutive entries along the contraction,
one positive E8M0 power-of-two scale per block and no tensor scale.
Capri MXFP4 uses the OCP E2M1 magnitudes 0, ½, 1, 1½, 2, 3, 4, 6.
Capri INT4 uses signed two's-complement codes −7 through 7 with −8 unused.
This is a custom symmetric block-INT4 encoding. Giving both ports the same
scale format and group size isolates the change of element grid.
[OCP MX v1.0, §§5.1–5.4](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

Let `m` be the block peak and `C` the largest code magnitude (6 or 7).
Forward tries two E8M0 scales, the powers of two nearest to `m/4` and
`m/C`, with upward scale ties and nearest-even element ties. Each candidate
may saturate. The lower squared reconstruction error wins, with ties going
to cap four. Backward uses the least legal scale `s` with `Cs ≥ m` after
the shared signed 128-point Hadamard transform. E8M0 exponents run from
−127 through 127. A zero block decodes exactly. A sufficiently small
nonzero block uses the minimum scale and rounds between zero and its first
positive or negative code.

The GPU obtains the covering scale from the peak's exponent. For nonzero
`m`, take `b = max(2⁻¹²⁷, 2^(floor(log₂ m) − 2))`. Away from the minimum
scale, `4 ≤ m/b < 8`. Since both caps lie strictly between 4 and 8,
`b/2` cannot cover the block and `2b` always can. The least scale is
therefore `b` if `m ≤ Cb`, otherwise `2b`. At the minimum, no smaller
scale exists. Forward uses the same exponent and compares to the midpoints
between adjacent powers to obtain its two nearest-scale candidates.

For any two adjacent decoded values `l < x < h`, choose `h` with
probability `(x−l)/(h−l)`. The mean is `l + (h−l)(x−l)/(h−l) = x`.
Conditioning on the operands and shared rotation, independent draws on
opposite sides make each expected product the product of the inputs.
Summing recovers the rotated dot, and orthogonality recovers the original
dot. Lean checks scale coverage and the complete expectation for a
128-lane tile grouped by 32 when each rotated block peak fits the E8M0
range. The targets are the saved decoded weight in Dgrad and the raw
activation in Wgrad. The GPU uses separately keyed 24-bit pseudorandom
draws, decoded FP32 operands and FP32 accumulation. For out-of-FP32 decoded
values this implementation saturates at the largest finite FP32 magnitude.
The theorem is for exact arithmetic with uniform coins.
[Checked scale and backward proofs](../../src/Transformer/CapriFourBit.lean)

On the 128-entry witness with target dot 0.1, 2,048 GPU seeds gave the
following means. Each uncertainty is one Monte Carlo standard error.

| Backward operands | Dgrad | Wgrad |
| --- | ---: | ---: |
| MXFP4 with shared rotation | 0.100247 ± 0.000384 | 0.099904 ± 0.000389 |
| INT4 with shared rotation | 0.100100 ± 0.000212 | 0.100135 ± 0.000207 |
| MXFP4 with identity | 0.100586 ± 0.001095 | 0.097595 ± 0.001143 |
| INT4 with identity | 0.098999 ± 0.002702 | 0.096924 ± 0.002692 |

The paired test uses fresh seeds 65000–65031, the same 19,488-parameter
W32/D4/H64 SiLU model and the 200-epoch schedule above. Each seed runs all
six arms in cyclic order. The mixed arms quantize seven residual projections.
The all-weights arms quantize eight residual projections, the output head and
both lookups from its tied table. All three formats use the shared rotation.
One solve requires all 9,312 training and held-out equations correct at the
same checkpoint. The learning rate and decay were frozen at the NVFP4
settings. Times include evaluation and early stopping on the Blackwell GPU.

| Format | Mixed solves / 32 | Mixed mean capped epochs | Mixed mean seconds | All-weights solves / 32 | All-weights mean capped epochs | All-weights mean seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 30 | 111.25 | 0.988 | 17 | 193.00 | 1.919 |
| MXFP4 | 24 | 150.31 | 1.144 | 2 | 199.97 | 1.660 |
| Symmetric INT4 | 25 | 164.31 | 1.243 | 0 | 200.00 | 1.642 |

Under mixed precision, seven seeds solved only with NVFP4 versus one only
with MXFP4 (two-sided exact McNemar p = 0.0703). NVFP4 versus INT4 gave
six versus one (p = 0.125). With all weights quantized the corresponding
counts were 15 versus zero (p = 0.000061) and 17 versus zero (p = 0.000015).
Both ports ran through the all-weights budget faster on average. At the
200-epoch cap the median number of missed held-out quotients among failed
runs was 11 for NVFP4, 56 for MXFP4 and 106.5 for INT4, out of 4,656.

For a longer-budget check, we restarted the all-weights runs on the first
nine paired seeds (65000–65008) and moved the final 500-update learning-rate
decay from after epoch 150 to after epoch 350. All 27 curves replay their
short-schedule held-out counts through epoch 150.

| All weights, same nine seeds | Solves at 200 on short schedule | Solves at 400 on long schedule | Long mean capped epochs | Long mean seconds |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | 5/9 | 9/9 | 345.33 | 3.277 |
| MXFP4 | 0/9 | 5/9 | 398.56 | 3.180 |
| Symmetric INT4 | 0/9 | 0/9 | 400.00 | 3.198 |

The five MXFP4 solves occurred between epochs 394 and 399. At epoch 400,
the nine INT4 checkpoints missed 1–19 held-out quotients, with a median of
six. Two were one answer short. All-weights MXFP4 therefore reached perfect
accuracy on this task. All-weights INT4 came close under the two tested
schedules. The shared backward-mean theorem alone predicts neither outcome.

Run from the experiment directory after building the release binary.
The default rotation is `rht`; `--backward-rotation=identity` selects the
ablation. Each port also accepts `--four-bit-coverage=all-projections`
and `--four-bit-coverage=all-weights`.

```sh
bash micro-v1-sweep.sh four_bit_ports runs/capri-fourbit-ports
bash micro-v1-sweep.sh four_bit_ports_long runs/capri-fourbit-ports/long
rustc --edition=2024 -O tools/mosaic_results.rs -o runs/capri-fourbit-ports/mosaic-results
runs/capri-fourbit-ports/mosaic-results summary runs/capri-fourbit-ports ports-mixed
runs/capri-fourbit-ports/mosaic-results summary runs/capri-fourbit-ports ports-all-weights
runs/capri-fourbit-ports/mosaic-results summary runs/capri-fourbit-ports/long ports-long
cargo test --release --locked engine::quartet::tests -- --ignored --nocapture --test-threads=1
```

#### Four-bit training with a 1,000-epoch budget

Does extending the constant-rate phase from epoch 150 to epoch 950 let
more seeds reach a perfect division table? On seeds 65000–65031 we restarted all models
from the same split, initialization and minibatch stream as the 200-epoch
experiment. We held the architecture (W32/D4/H64, SiLU, 19,488 parameters),
AdamW, LR 0.035, weight decay 0.03, 20-update warmup and final 500-update
cosine decay fixed. There are ten updates per epoch. In this schedule the
decay starts after epoch 950. Each run stops at the first checkpoint that
solves all 4,656 training and 4,656 held-out equations or at the budget.

Each of the 32 seeds runs 16 configurations in rotating order on one Blackwell GPU.
For Capri NVFP4, MXFP4 and symmetric INT4, we crossed shared RHT
versus identity with mixed precision versus all nine projections and the
tied input lookup quantized. Mosaic, matched-precision Quartet II, NVIDIA
v2 and Four Over Six forward with NVIDIA backward use their own rules in
the seven quantized residual projections and BF16 in the last Down and head.
All reported seconds measure the decoded GPU trainer including evaluation.
Epoch counts and elapsed times include unsuccessful runs at the cap.

**487 of 512 runs reached a perfect table.** Every mixed method solved all 32
seeds before the final decay. The table counts full solves by each epoch of
the *same 1,000-epoch trajectory*. The 200- and 400-epoch experiments above
started decaying earlier and have their own endpoints.

| Weight coverage | Method and backward transform | By 200 | By 400 | By 950 | By 1,000 | Mean capped epochs | Mean seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | Quartet II (matched precision) | 30 | 32 | 32 | 32 | 122.19 | 1.0913 |
| Mixed | Mosaic | 29 | 32 | 32 | 32 | 136.38 | 1.2241 |
| Mixed | NVIDIA v2 | 26 | 32 | 32 | 32 | 145.28 | 1.3375 |
| Mixed | Four Over Six / NVIDIA | 27 | 32 | 32 | 32 | 143.84 | 1.2225 |
| Mixed | Capri NVFP4 · shared RHT | 30 | 32 | 32 | 32 | 117.38 | 1.0575 |
| Mixed | Capri NVFP4 · identity | 29 | 32 | 32 | 32 | 128.22 | 1.1472 |
| Mixed | Capri MXFP4 · shared RHT | 20 | 31 | 32 | 32 | 188.25 | 1.4444 |
| Mixed | Capri MXFP4 · identity | 20 | 29 | 32 | 32 | 195.88 | 1.5047 |
| Mixed | Capri INT4 · shared RHT | 15 | 30 | 32 | 32 | 222.75 | 1.7022 |
| Mixed | Capri INT4 · identity | 15 | 31 | 32 | 32 | 214.62 | 1.6534 |
| All weights | Capri NVFP4 · shared RHT | 1 | 13 | 29 | 32 | 520.19 | 5.2606 |
| All weights | Capri NVFP4 · identity | 0 | 13 | 31 | 32 | 465.22 | 4.6409 |
| All weights | Capri MXFP4 · shared RHT | 0 | 0 | 0 | 29 | 988.41 | 8.3078 |
| All weights | Capri MXFP4 · identity | 0 | 0 | 0 | 30 | 987.09 | 8.2603 |
| All weights | Capri INT4 · shared RHT | 0 | 0 | 0 | 24 | 994.66 | 8.3344 |
| All weights | Capri INT4 · identity | 0 | 0 | 0 | 20 | 994.28 | 8.3331 |

At mixed coverage, shared-RHT Capri NVFP4 had the lowest observed mean
time, 1.0575 s versus 1.0913 s for matched-precision Quartet II. Their
mean epochs were 117.38 and 122.19. Capri finished earlier on 17 paired
seeds and Quartet on 15. A 0.034 s mean gap on this GPU and seed cohort
provides little basis for a general speed ranking.

With every weight use quantized, Capri NVFP4 still solved 32/32 with
either backward transform. Identity had the lowest observed mean time at
this coverage (4.6409 s versus 5.2606 s with RHT). Identity finished in
fewer epochs on 18 seeds and RHT on 14. These two NVFP4 rows, each within
its own weight coverage, are the empirical speed–solve frontiers.

For all-weights MXFP4 and INT4, every full solve occurred after epoch 950.
MXFP4 reached 29/32 with RHT and 30/32 with identity. INT4 reached 24/32
and 20/32. The INT4 totals hide considerable variation across paired
seeds: ten solved only with RHT and six only with identity. The eight
unsolved shared-RHT INT4 runs ended with one to seven held-out errors
apiece. All 219 common-prefix comparisons passed (192 at the 200-epoch
budget and 27 at the 400-epoch budget). The late solves motivate an
earlier-decay experiment at the same budget to distinguish decay timing
from elapsed training.

The summary checks the seed, optimizer settings, stopping epoch and held-out
accuracy curve for all 512 trials. The paired columns compare each method
with shared-RHT Capri NVFP4 at the same coverage. Exact McNemar p-values
are exploratory and unadjusted for multiple comparisons. The frontier column
marks methods for which no method at the same coverage achieved at least as
many full solves in at most the mean elapsed time, with one strict improvement.

```sh
bash micro-v1-sweep.sh four_bit_1000 runs/capri-fourbit-ports/1000
rustc --edition=2024 -O tools/mosaic_results.rs -o runs/capri-fourbit-ports/mosaic-results
runs/capri-fourbit-ports/mosaic-results thousand runs/capri-fourbit-ports
```

With the two shorter port sweeps present, append `--check-prefixes` to the
last command. It checks every saved accuracy through the first stop or the
start of decay in the shorter run. This covers six 200-epoch arms through
epoch 150 on all 32 seeds and three 400-epoch arms through epoch 350 on
the first nine seeds.

#### Native packed NVFP4 on Blackwell and after

On seeds 65000–65031, does a Tensor Core multiply reduce the cost of solving the division table? We replayed six arms on one Blackwell GPU in rotating groups of four seeds, using the W32/D4/H64 SiLU model, the 1,000-epoch schedule above, the shared RHT, and the original 24-bit rounding draws. Every arm solved all 9,312 equations on all 32 seeds. Timing includes evaluation and stops on a full solve. Milliseconds per epoch is total elapsed time divided by total epochs.

| Recipe and coverage | Multiply | Mean epochs | Mean seconds to solve | ms/epoch | Peak process MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Capri mixed | Decoded | 117.38 | 1.037 | 8.84 | 238 |
| Capri mixed | Native | 129.38 | 0.942 | 7.28 | 230 |
| Capri all weights | Decoded | 520.19 | 5.133 | 9.87 | 238 |
| Capri all weights | Native | 504.94 | 4.235 | 8.39 | 230 |
| Mosaic mixed | Decoded | 136.38 | 1.206 | 8.84 | 238 |
| Mosaic mixed | Native | 141.50 | 1.038 | 7.33 | 230 |

Native all-weights Capri took 4.5 times as long per solve as native mixed Capri, with the same observed peak memory. The peak is from per-PID NVIDIA driver samples every 50 ms during the first four seeds of each arm. It includes the CUDA context, FP32 master weights, optimizer state and scratch buffers. All-weights coverage quantizes every weight use, including the tied lookup. Mixed coverage keeps the final Down and readout in BF16.

The native encoder stores two signed E2M1 values per byte and one E4M3 scale per 16 values. The SM120a warp instruction accumulates 16-by-8-by-64 products into FP32. The kernel applies the two FP32 tensor factors after the contraction. This ordering can change a training trajectory relative to multiplying two decoded FP32 operands. A seeded GPU regression checks each operand and all three GEMMs against the decoded path, with zero groups, distinct scales, multiple contraction tiles and partial output tiles. In a separate three-epoch native Capri mixed trace, Nsight Systems recorded 910 calls to `packed_mm` at a mean 1.16 µs each. The assembled instruction is `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`.

```sh
bash micro-v1-sweep.sh native_nvfp4 runs/native-nvfp4-sm120-32
cargo test --release native_nvfp4_matches_decoded_operands_and_products -- --ignored
```

#### Three random bits plus an optional fourth bit

Can we spend fewer random bits on a Capri backward round while preserving the sixteen possible decisions of a four-bit draw? Consider an upper-endpoint cutoff of 5. With ranks 0 through 15, the upper endpoint wins for 0 through 4. A three-bit prefix groups the ranks into pairs. Pairs (0,1) and (2,3) always choose the upper endpoint. Only (4,5) needs its last bit. An even cutoff splits no pair.

Lean proves that three-plus-one returns the eager four-bit choice for every prefix and suffix. A uniform prefix requests exactly 3 bits on average for an even cutoff and 25/8 = 3.125 bits for an odd one. This is a count of bits requested from a lazy source. On the GPU a keyed integer hash supplies eight three-bit prefixes per word and a separate counter family supplies 32 suffix bits per word. Lanes in a warp can take different branches. Fewer requested bits do not translate directly into fewer GPU instructions.

Relative to the original 24-bit strict comparison, discarding the low twenty bits rounds the upper-endpoint probability up to the next sixteenth. For example, a target of 1/32 becomes 1/16. The increase in the mean magnitude is at most 1,048,575 / 16,777,216 of one bracket width. The runtime rounds magnitudes and restores signs, so this bias points away from zero. The finite-word theorems in `Transformer.CapriFourBit.RoundingCoins` give the bound and the eager/lazy coupling. The 24-bit generator uses a different stream of pseudorandom words. The paired experiment compares the implemented policies with the same initialization, dataset and optimizer schedule.

On the Blackwell GPU, all six native Capri shared-RHT arms solved all 9,312 equations on all 32 seeds. The eager and lazy four-bit arms had identical held-out accuracy at every saved epoch and identical full-table stopping epochs on every seed at both coverages. The 24-bit row comes from the preceding native sweep.

| Weight coverage | Rounding draw | Full solves | By epoch 200 | Mean epochs | Mean seconds to solve | ms/epoch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 24-bit | 32/32 | 27 | 129.38 | 0.9422 | 7.283 |
| Mixed | Eager four-bit | 32/32 | 26 | 138.06 | 0.9769 | 7.076 |
| Mixed | Three-plus-one | 32/32 | 26 | 138.06 | 1.0047 | 7.277 |
| All weights | 24-bit | 32/32 | 1 | 504.94 | 4.2350 | 8.387 |
| All weights | Eager four-bit | 32/32 | 2 | 491.94 | 4.0722 | 8.278 |
| All weights | Three-plus-one | 32/32 | 2 | 491.94 | 4.0547 | 8.242 |

The lazy version took 2.8% longer than eager on mixed coverage and 0.4% less time on all weights. In separate three-epoch traces with identical inputs, the backward covering-scale encoder averaged 1.31 µs eager and 1.37 µs lazy across 840 launches each. The bit-saving proof establishes a property of the coin source. These timings show no consistent training speedup.

```sh
bash micro-v1-sweep.sh three_plus_one runs/native-nvfp4-three-plus-one
rustc --edition=2024 -O tools/mosaic_results.rs -o runs/native-nvfp4-three-plus-one/results
runs/native-nvfp4-three-plus-one/results coins runs/native-nvfp4-three-plus-one runs/native-nvfp4-sm120-32
```

#### Minimum native MMA and pair-conversion instructions

How much of a Capri multiply is already at an instruction lower bound?
For an M-by-N output and supplied contraction width K on SM120a, the aligned
direct kernel issues exactly

```text
ceil(M / 16) × ceil(N / 8) × ceil(K / 64)
```

warp-level block-scaled MMA instructions. A 512-by-64 output with K = 32 takes
256. The Lean proof uses a unit in a selected contraction panel. If a schedule
misses that panel for a particular output tile, the output entry is zero where
the reference entry is one. Capri enumerates each tile triple once, including
partial edge tiles. For backward products K includes zero padding for the
128-wide rotation. The lower bound applies to a dense direct schedule on that
supplied width. Reusing structure in a particular rotated input can change the
problem. The identity for arbitrary scalar entries is in exact arithmetic.

The new `--native-convert` path uses handwritten SM120a PTX for the Capri
backward encoder and the existing handwritten PTX for the multiply. Kernite
runs the rotation and the forward quantizer. Each backward lane reads two
rotated coordinates, uses the covering scale, rounds using the selected coins,
then packs the two chosen values with `cvt.rn.satfinite.e2m1x2.f32`. The
conversion itself consumes no randomness. A warp materializes 32 different
bytes at once. A 128-value panel therefore takes two warp-level E2M1 pair
conversions, the minimum if each byte must be produced by that instruction.
Scale conversions, loads, the random generator and arithmetic have separate
costs. These two bounds come from `Transformer.CapriFourBit.NativeMma`. They
assume the documented instruction semantics. [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)

CUDA 13.5 assembled the backward instruction to
`F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C`. The assembler reported 25 registers and
zero spills. The GPU regression compares the packed E2M1 bytes, E4M3 scales
and FP32 tensor factors against the Kernite encoder at 24 bits, eager four
bits, and three-plus-one. It exercises identity and shared RHT, partial panels,
zero groups and widely varying scales. The paired training comparison selects
mixed 24-bit and all-weights three-plus-one from the preceding experiment.

Both encoders solved all 32 seeds at each coverage. Every saved held-out
accuracy and every full-table stopping epoch agreed between encoders.

| Coverage and coin | Backward encoder | Mean seconds to solve | ms/epoch | Mean encoder µs in separate trace |
| --- | --- | ---: | ---: | ---: |
| Mixed, 24-bit | Kernite integer packing | 0.9369 | 7.242 | 1.290 |
| Mixed, 24-bit | Native pair conversion | 0.9134 | 7.060 | 1.317 |
| All weights, three-plus-one | Kernite integer packing | 3.9184 | 7.965 | 1.380 |
| All weights, three-plus-one | Native pair conversion | 3.8972 | 7.922 | 1.517 |

The native converter's end-to-end means were 2.5% and 0.5% lower in this
replay. In separate three-epoch Nsight traces the converter kernel itself
took longer at both coverages (840 mixed or 1,080 all-weights launches per
encoder). Thus these measurements establish the instruction bounds and byte
equivalence and leave a timing advantage for the encoder unestablished. Both
native-conversion processes peaked at 230 MiB in separate 100-epoch replays
sampled by PID at 50 ms. These measurements used explicit backend and coin
choices. Select `--rounding-coins=3+1` for the three-plus-one draw.

```sh
bash micro-v1-sweep.sh native_conversion runs/native-nvfp4-pair-conversion
rustc --edition=2024 -O tools/mosaic_results.rs -o runs/native-nvfp4-pair-conversion/results
runs/native-nvfp4-pair-conversion/results conversion runs/native-nvfp4-pair-conversion
cargo test --release native_pair_conversion_matches_kernite_packed_bytes -- --ignored
```

#### How many rounding bits does native Capri NVFP4 need?

At a cutoff of five, four-bit stochastic rounding picks the larger magnitude
for five of the sixteen possible ranks. Read the first two bits of the rank.
They tell us which group of four contains it. Ranks 0–3 always pick the larger
magnitude, and ranks 8–15 always pick the smaller one. Only the group 4–7
needs its last two bits. Skipping the fourth bit altogether gives a different
answer. The three-bit comparator picks the larger magnitude in three of eight
cases, increasing its probability from 5/16 to 6/16.

`Transformer.CapriFourBit.TwoPlusTwo` proves both statements for every
cutoff. With uniform bits and a cutoff between 0 and 16, two-plus-two requests
2 bits for a multiple of four and 2.5 bits on average otherwise. It returns
the same decision as eager four-bit and three-plus-one for each input word.
Fixed three-bit increases the probability by 1/16 at every odd cutoff and
agrees at every even cutoff. The direction refers to magnitude before the
implementation restores the sign. All three policies approximate the ideal
rounding probability on a finite grid.

The implementation tested on Blackwell shares the same counter-hash fields across
policies, so the four-bit decisions can be replayed exactly. In two-plus-two
the first hash already contains the third bit. Only the fourth bit can
require a second hash. The proof counts bits this decision rule requests from an ideal lazy source.
The measurements include actual hash instructions, warp branches and packing.

We replayed seeds 65000–65031 with the W32/D4/H64 SiLU model, shared RHT,
native pair conversion and identical 1,000-epoch schedules. Training stopped
when all 9,312 modular-division equations were correct. Every arm solved
32 of 32 seeds. The last column times the backward encoder alone in separate
three-epoch Nsight traces on seed 65000 (840 mixed or 1,080 all-weights calls).

| Weight coverage | Rounding draw | Solved by epoch 200 | Mean epochs to solve | Mean seconds to solve | ms/epoch | Mean encoder µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 3+1 | 26/32 | 138.06 | 1.0369 | 7.510 | 1.551 |
| Mixed | 2+2 | 26/32 | 138.06 | 1.0125 | 7.334 | 1.557 |
| Mixed | Fixed 3 | 25/32 | 159.25 | 1.1806 | 7.414 | 1.343 |
| All weights | 3+1 | 2/32 | 491.94 | 4.1159 | 8.367 | 1.552 |
| All weights | 2+2 | 2/32 | 491.94 | 4.0925 | 8.319 | 1.558 |
| All weights | Fixed 3 | 0/32 | 509.78 | 4.2347 | 8.307 | 1.344 |

Two-plus-two and three-plus-one had identical held-out accuracy at every
recorded epoch and identical stopping epochs on all 64 seed/coverage pairs.
Two-plus-two's measured mean time to solve was 2.4% lower on mixed coverage
and 0.6% lower on all weights. The separate encoder means differed by only
0.006 µs at each coverage, with three-plus-one slightly faster. Fixed three-bit
was about 13% faster in the encoder, yet it took more epochs to solve the
table on average and had the longest mean training time at both coverages.
Both `--recipe=capri-nvfp4-v1` and `--recipe=capri-nvfp4` use `4x8` by default for shared
RHT and identity, at all weight coverages: one hash word per eight
coordinates, four bits each (“What changes with the `4x8` default?” below).
It defaulted to 24-bit draws until 2026-12-05. On SM120 it uses the
handwritten SM120a native multiply and the eight-coordinate converter
`cover_pack8`. Other CUDA targets use decoded products with the same rounding
rule. Use `--rounding-coins=24` for the earlier 24-bit draw,
`--rounding-coins=2+2` for the compressed draw or `--decoded-nvfp4
--rounding-coins=24` with `--recipe=capri-nvfp4-v1` to replay the decoded 24-bit runs.
`--native-nvfp4` explicitly selects packed multiplication with integer packing,
and `--native-convert` explicitly selects packed multiplication with native
pair conversion. Result filenames use the effective backend and coins, so an
implicit run resumes the matching explicit run. A 24-bit run carries no coins
suffix, as before, and a default run carries `-coins-4x8`.

```sh
bash micro-v1-sweep.sh coin_alternatives runs/native-nvfp4-coin-alternatives
rustc --edition=2024 -O tools/mosaic_results.rs -o runs/native-nvfp4-coin-alternatives/results
runs/native-nvfp4-coin-alternatives/results alternatives runs/native-nvfp4-coin-alternatives
```

To repeat a three-epoch encoder trace, use a fresh output directory and set
`coins` to the desired policy. Append `--four-bit-coverage=all-weights` to the
training command for the all-weights trace.

```sh
coins=2+2
trace=$(mktemp -d)
nsys profile --trace=cuda --sample=none --cpuctxsw=none -o "$trace/profile" \
  target/release/rotate90-analytic capri-micro-v1-silu 32 4 64 "$trace" 65000 \
  wsd:2:2,3,0.035,0.03,0.03,0.9,0.98,1e-8 --narrow --full-table \
  --recipe=capri-nvfp4-v1 --native-convert "--rounding-coins=$coins"
nsys stats --report cuda_gpu_kern_sum --format csv "$trace/profile.nsys-rep" | rg cover_pack
```

#### Which NVFP4 instructions does CUDA 13.5 assemble?

We targeted `sm_120a` when compiling for the Blackwell GPU. With CUDA 13.5.37, the assembler
accepts the following operations used to convert or multiply NVFP4 data.

| Operation | SM120a assembler result |
| --- | --- |
| Two FP32 values, packed FP16 or packed BF16 to two E2M1 codes, round to nearest even | Accepted |
| Two E2M1 codes to packed FP16 or BF16 | Accepted |
| Two FP32 values to E4M3 scale bytes, round to nearest even | Accepted |
| Block-scaled E2M1 matrix multiply with UE4M3 scales and FP32 accumulation, m16n8k64 | Accepted |
| Two FP32 values to E2M1 with round toward zero | Rejected |
| Four FP32 values to E2M1 with stochastic rounding and supplied random bits | Rejected |

The same compiler accepts the four-value stochastic instruction
`cvt.rs.satfinite.e2m1x4.f32` for `sm_100a`, `sm_103a` and `sm_107a`.
These three checks used the assembler only. On SM120a, Capri makes its own
stochastic decision, then the native nearest-even pair converter packs the
already selected codes. A 24-bit draw is part of the rounding rule and costs
no extra bits in the packed weight. [NVIDIA PTX conversion instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)

```sh
PTXAS=/usr/local/cuda/bin/ptxas bash tools/probe_nvfp4_ptx.sh sm_120a
PTXAS=/usr/local/cuda/bin/ptxas bash tools/probe_nvfp4_ptx.sh sm_100a
```

#### Can the 24-bit path solve the table faster?

Each time Capri measured an operand's peak, it launched a kernel to clear one
four-byte counter. The native trainer now clears 256 counters in one launch,
uses each counter once, then clears the batch again on the same CUDA stream.
The scratch allocation grows from 8 to 1,024 bytes. Every operand still gets
a fresh zero, the same scale and the same random draw.

On the Blackwell GPU we timed six runs for each seed from 65000 through 65031,
rotating their order in groups of four seeds. All used shared RHT, native packed
NVFP4 and the same four-block SiLU model (width 32, FFN 64), with at most 1,000
epochs to solve all 9,312 equations. Mixed coverage keeps the last down projection
and readout in BF16. All-weights covers both with NVFP4 as well.

| Coverage | Peak clearing / rounding bits | Solves by epoch 200 | Solves by epoch 1,000 | Mean seconds to solve | Aggregate ms/epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| Mixed | Individual / 24 | 27 | 32 | 0.9697 | 7.495 |
| Mixed | Batched / 24 | 27 | 32 | 0.7928 | 6.128 |
| Mixed | Batched / 2+2 | 26 | 32 | 0.8534 | 6.182 |
| All weights | Individual / 24 | 1 | 32 | 4.2534 | 8.424 |
| All weights | Batched / 24 | 1 | 32 | 3.3937 | 6.721 |
| All weights | Batched / 2+2 | 2 | 32 | 3.3116 | 6.732 |

At 24 bits, every recorded accuracy and stopping epoch matched between the two
binaries. All 32 seeds ran faster at both coverages. Mean time to solve fell by
18.2% with mixed weights and 20.2% with all weights. In a three-epoch Nsight
Systems trace of seed 65000 the number of clear launches fell from 1,820 to 8
(mixed) and from 2,340 to 10 (all weights). The backward packing kernel kept
the same launch counts, 840 and 1,080 respectively.

Could a shorter draw help by itself? We kept the coordinate hash and encoder
fixed, changing only the number of high bits retained and their probability
grid. The timings are CUDA-event medians from 15 rotated trials of a graph
containing 128 encoder launches. The last two columns count individual packed
codes that differed from the 24-bit reference on 64 keys.

| Draw bits | µs/launch, 32 × 128 | µs/launch, 512 × 128 | Changed / 262,144 | Changed / 4,194,304 |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 1.4245 | 1.6107 | 0 | 0 |
| 16 | 1.4260 | 1.6148 | 3 | 37 |
| 8 | 1.4313 | 1.6162 | 513 | 8,191 |

Truncating this hash gave no observed encoder speedup at either size. The
8- and 16-bit measurements cover encoding only. Time to solve was measured
for the 24-bit and compressed 2+2 trainers above.

Build the reference at `bd3ac9a3a` in a separate checkout with the same release
build as the current trainer. From this experiment directory, run:

```sh
cargo build --release --locked --offline
export CAPRI_REFERENCE_BIN=/absolute/path/to/reference/target/release/rotate90-analytic
bash micro-v1-sweep.sh peak_slots runs/native-nvfp4-peak-slots-32
rustc --edition=2024 -O tools/mosaic_results.rs -o /tmp/capri-results
/tmp/capri-results peak-slots runs/native-nvfp4-peak-slots-32
cargo run --release --locked --offline --example nvfp4_coin_widths
```

For the launch counts, repeat the three-epoch Nsight command above with
`coins=24` and a fresh output directory for each binary and coverage. For
all weights append `--four-bit-coverage=all-weights`. Read the
`clear_peak`, `clear_peaks` and `cover_pack` entries in `cuda_gpu_kern_sum`.

#### Does editing SM120a machine code speed up the 24-bit encoder?

The 24-bit path in `cover_pack`, then the default, tests whether to branch into the
compressed policies. At policy zero the branch always falls through. Using
CUDA 13.5.37, we assembled the production PTX at `67507f59a` for `sm_120a`,
disassembled the cubin with `nvdisasm` and tried three changes on the Blackwell GPU.
Each row below ran the exact cubin that was disassembled.

| Encoder | What changed | Static instructions excluding NOP | Registers | 32 × 128, µs | 512 × 128, µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Reference | Runtime rounding-policy selection | 436 | 25 | 1.3920 | 1.5880 |
| Direct SASS edit | Replace the conditional branch at 0x1690 with one NOP | 435 | 25 | 1.3903 | 1.5875 |
| Fixed 24 | Give the assembler a constant 24-bit policy | 381 | 24 | 1.3580 | 1.5500 |
| Fixed 24 + reciprocal | Also replace the E4M3 grid-step division with multiplication by its exact reciprocal | 374 | 25 | 1.3420 | 1.5340 |

The count includes the kernel and all of its compiled helper routines. Only
part of that code runs on any given input. The direct edit copies one 16-byte
NOP from the same binary after checking the text section's SHA-256. The other
two rows were assembled from PTX. All four still issue the native E2M1 pair
conversion after the software stochastic decision.

Why is the division a candidate? For finite normalized scale input bounded by
448, the E4M3 step is a power of two from 2⁻⁹ through 2⁵. Its reciprocal is
also exactly representable in FP32. If the step's biased FP32 exponent is E,
the reciprocal's exponent is 254 − E. Constructing those bits and multiplying
with round-to-nearest gives the same single-rounded quotient. The encoder
uses its original upward-rounded divisions for the covering scale.

The table gives median GPU time per launch for the ordinary fixture. Each
trial replayed 128 different keys from a CUDA graph. We rotated the four arms
across four warmups and 32 timed trials. A second fixture mixed zero panels,
subnormals, neighboring FP32 values and widely separated group magnitudes.
On that fixture the reference and fixed-24 reciprocal encoders took 2.0859
and 1.9334 µs (32 rows), and 2.3681 and 2.2050 µs (512 rows). Across the two
shapes, both fixtures and 66 verification keys, each candidate matched all
9,191,424 FP4 codes, all E4M3 scale bytes and every FP32 tensor scale bit.
The direct edit's timing difference was within the central spread of its
repeated measurements.

We also loaded the same binaries into the four-block SiLU trainer, rotated
their order across seeds 65000–65007 and ran both weight coverages. Every arm
solved each seed within 1,000 epochs. The four accuracy curves and stopping
epochs matched exactly within each seed and coverage.

| Mean seconds to solve | Reference | Direct SASS edit | Fixed 24 | Fixed 24 + reciprocal |
| --- | ---: | ---: | ---: | ---: |
| Mixed weights | 0.5775 | 0.5887 | 0.5925 | 0.5887 |
| All weights | 3.3137 | 3.3413 | 3.3725 | 3.3275 |

The isolated encoder improved by 3.4–3.6% on ordinary inputs with the last
variant. The training replay showed no reduction in mean time to solve.

From the experiment directory, with `GROKKING_SOURCE` set as in the training
instructions:

```sh
out=runs/sass-word24
bash tools/nvfp4_sass/assemble.sh "$out"
cargo run --release --locked --offline --manifest-path tools/nvfp4_sass/Cargo.toml -- "$out"
bash tools/nvfp4_sass/training.sh "$out"
rustc --edition=2024 -O tools/mosaic_results.rs -o "$out/results"
"$out/results" sass "$out/train"
```

The training script stages the pinned trainer and an experiment-only Kernite
loader in the output directory. This loader passes each cubin to the CUDA
driver for `cover_pack` and uses the original PTX loader for every other
kernel. Use a fresh output directory for fresh timing samples. The direct
edit is specific to this compiled layout and to policy zero. [NVIDIA CUDA
Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)

#### What changes when the SASS draw uses fewer bits?

For a keyed 32-bit hash word, the 24-bit encoder shifts away eight low bits
and multiplies the resulting integer by 2⁻²⁴. In the specialized cubin above
the shift and multiply each contain one immediate constant. We edited those
constants directly to keep 16, 8, 4, 3, 2 or 1 high bits and divide by the
corresponding power of two. This keeps the hash, instruction count, registers,
control words and packed FP4 format identical. A one-bit draw has just two
possible ranks. With the strict comparison, a target upper-endpoint probability
of 1/8 becomes 1/2.

We also assembled fixed-policy cubins for Capri's grouped draws. The prefix
hash supplies three bits per coordinate within each group of eight. Eager
four-bit always reads a fourth bit from a second hash. The 3+1 and 2+2
policies can skip that hash when the prefix determines the result. All three
implement the same rank decisions for each key. The fixed grouped three-bit
policy skips the suffix entirely. These grouped policies use different hash
counters from the per-coordinate draws above.

| Draw | 32 × 128, µs | 512 × 128, µs | Changed vs 24 bits / 4,325,376 codes at 512 rows |
| --- | ---: | ---: | ---: |
| Per coordinate, 24 bits | 1.3425 | 1.5345 | 0 |
| 16 bits | 1.3422 | 1.5347 | 38 |
| 8 bits | 1.3422 | 1.5350 | 8,462 |
| 4 bits | 1.3422 | 1.5355 | 134,837 |
| 3 bits | 1.3420 | 1.5345 | 271,005 |
| 2 bits | 1.3420 | 1.5345 | 548,081 |
| 1 bit | 1.3425 | 1.5343 | 1,067,376 |
| Grouped eager 4 | 1.4560 | 1.6942 | 1,462,198 |
| Grouped 3+1 | 1.5495 | 1.7843 | 1,462,198 |
| Grouped 2+2 | 1.5525 | 1.8044 | 1,462,198 |
| Grouped fixed 3 | 1.3611 | 1.5679 | 1,469,305 |

Times are medians on the ordinary fixture, with 88 measured graph replays
per arm in rotating order. For the direct edits, we checked the packed bytes
against a separately assembled reference using the original covering-scale
division and the same rank width. For grouped policies we used the production
encoder with the corresponding policy argument. Each candidate matched its
reference over 9,191,424 codes across both fixtures and sizes. All scale
bytes and tensor-scale bits also matched the 24-bit control. The count in the
last column compares two seeded runs and includes the effect of different
hash counters for the grouped encoders.

Across eight paired seeds (65000–65007), every mixed run solved the full
division table. At all-weights coverage one bit missed four seeds. Mean times
include each run through its first full solution or the 1,000-epoch cap.

| Draw | Mixed solves | Mixed seconds | All-weights solves | All-weights seconds |
| --- | ---: | ---: | ---: | ---: |
| Per coordinate, 24 bits | 8/8 | 0.6325 | 8/8 | 3.6212 |
| 16 bits | 8/8 | 0.7675 | 8/8 | 4.2000 |
| 8 bits | 8/8 | 0.8200 | 8/8 | 2.6463 |
| 4 bits | 8/8 | 0.8500 | 8/8 | 3.4150 |
| 3 bits | 8/8 | 0.7313 | 8/8 | 3.1063 |
| 2 bits | 8/8 | 0.6775 | 8/8 | 3.2812 |
| 1 bit | 8/8 | 0.6675 | 4/8 | 5.3637 |
| Grouped eager 4 | 8/8 | 0.8600 | 8/8 | 3.3112 |
| Grouped 3+1 | 8/8 | 0.8550 | 8/8 | 3.3062 |
| Grouped 2+2 | 8/8 | 0.8475 | 8/8 | 3.3100 |
| Grouped fixed 3 | 8/8 | 1.0175 | 8/8 | 3.3750 |

The three equivalent grouped four-bit policies matched every recorded
accuracy and stopping epoch. Direct eight-bit averaged 383 epochs with all
weights, versus 531 for 24 bits. The eight-bit encoder had the same measured
cost per launch and the slightly higher aggregate training cost per epoch
(6.909 vs 6.820 ms). One extra eight-bit observation outside the eight
paired seeds was retained separately and excluded from this comparison.

To check whether the eight-bit result held up, we selected it from that sweep
and compared only 8 and 24 bits on the remaining 24 seeds (65008–65031) with
all weights quantized. Both solved 24/24. Eight bits took 556.50 epochs and
3.7650 s on average, versus 496.25 epochs and 3.3796 s for 24 bits. Eight
bits finished in fewer epochs on nine seeds and more on fifteen. Across all
32 paired seeds both solved 32/32, averaging 3.4853 s at eight bits and
3.4400 s at 24 bits. The selection cohort's eight-bit advantage reversed on
the confirmation cohort. The trainer continued to default to 24-bit draws.

Can a short draw save actual hash instructions? Both coordinates in a packed
byte share the same prefix-hash counter, since ⌊2j/8⌋ = ⌊(2j+1)/8⌋. They
also share their suffix-hash counter within a group of 32. Hoisting the hashes
out of the per-coordinate function preserves the selected bits for each
coordinate. In the disassembly, the eager four-bit variant calls the hash
twice per nonzero pair and the grouped three-bit variant calls it once,
down from four and two respectively.

| Grouped draw | 512 × 128 µs, original → reuse | Mixed seconds, original → reuse | All-weights seconds, original → reuse |
| --- | ---: | ---: | ---: |
| Eager 4 | 1.6963 → 1.5856 | 0.7700 → 0.7625 | 2.3250 → 2.3950 |
| Fixed 3 | 1.5713 → 1.5065 | 1.2975 → 1.2875 | 2.6300 → 2.5200 |

These encoder timings come from a separate rotated comparison, in which the
24-bit encoder took 1.5359 µs. The solve timings are a four-seed replay
(65000–65003) with matched accuracy curves for each original/reuse pair at
both coverages. This preserves the grouped draw's training behavior even
when that draw takes more epochs than the 24-bit policy.

```sh
# First run assemble.sh as above.
bash tools/nvfp4_sass/short-draws.sh "$out"
cargo run --release --locked --offline --manifest-path tools/nvfp4_sass/Cargo.toml -- "$out" short
cargo run --release --locked --offline --manifest-path tools/nvfp4_sass/Cargo.toml -- "$out" pairs
bash tools/nvfp4_sass/training.sh "$out" short
"$out/results" sass-short "$out/train-short"
bash tools/nvfp4_sass/training.sh "$out" pairs
"$out/results" sass-pairs "$out/train-pairs"
bash tools/nvfp4_sass/training.sh "$out" confirm
"$out/results" sass-confirm "$out/train-confirm"
```

#### Can a shorter draw remove a hash?

The width edits above changed two immediate constants and nothing else, so
the GPU had the same work at every width. Where could a short draw save time?
In the 24-bit encoder, each thread with a nonzero group evaluates the keyed
hash twice, once for each coordinate of its packed byte, and keeps 24 of the
32 bits each time. At 16 bits per coordinate, one word holds both draws.

The `pair16` encoder hashes the byte index once. The even coordinate takes the
high 16 bits and the odd coordinate the low 16. To bound what any width could
save, the `free` encoder removes the hash: every coordinate uses the launch
key as its word. That is not stochastic rounding, since every coordinate gets
the same draw. It only times an encoder whose draw costs nothing. Both start
from the fixed-24 reciprocal PTX (`pow2`, 374 instructions) and change only
the draw.

| Encoder | Hash calls per byte | Static instructions excluding NOP | Registers |
| --- | ---: | ---: | ---: |
| 24 bits (`pow2`) | 2 | 374 | 25 |
| 16-bit pair (`pair16`) | 1 | 366 | 25 |
| No hash (`free`, timing floor) | 0 | 350 | 24 |

| Rows × 128 | 24 bits, µs | 16-bit pair, µs | No hash, µs | Pair vs 24 | No hash vs 24 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.3420 | 1.3100 | 1.2620 | −2.4% | −6.0% |
| 512 | 1.5340 | 1.4860 | 1.4429 | −3.1% | −5.9% |
| 8,192 | 8.2516 | 7.8190 | 7.5153 | −5.2% | −8.9% |
| 65,536 | 58.294 | 54.995 | 52.663 | −5.7% | −9.7% |

The table gives medians on the ordinary fixture from 96 rotated replays per
arm, each of a CUDA graph with 128 launches. On the edge fixture at 512 rows
the three encoders took 2.2060, 2.1576 and 2.1102 µs. The two larger shapes
amortize the launch and show the hash's share of the arithmetic. Each
candidate matched its own oracle on all 1,254,899,712 codes from 66 keys, both
fixtures and four shapes. The oracles start from the reference PTX with the
original scale division and runtime dispatch. They draw inside the
per-coordinate function: `pair16`'s oracle hashes the coordinate index
divided by two and selects its half. All scale bytes and tensor-scale bits
matched the 24-bit control. The 16-bit pair hashes different counters from the
24-bit encoder. At 512 rows on the ordinary fixture it changed 1,459,138 of
4,325,376 codes, so it is a different random stream, not a perturbation of
the 24-bit one.

Could a draw narrower than 16 bits remove more? Not with one byte per thread.
`Transformer.CapriFourBit.pair_hash_words` proves that reaching every pair of
k-bit ranks takes one 32-bit word for each k from 1 to 16, and two for each k
from 17 to 32. A warp issues each hash instruction for its 32 lanes at once.
`warp_hash_sequences` gives the same thresholds for one or two issued hash
sequences per warp, even if lanes exchange words by shuffles. The 16-bit pair
already reaches the minimum. `pairDraw_high_count` proves that its two
decisions are independent and have exact 16-bit probabilities when the word
is uniform. The width edits above confirm the other half: with the hash count
fixed, widths from 1 to 24 bits cost the same. A narrower draw could save more
only if one thread encoded more than two coordinates. That layout also changes
the loads, stores and occupancy, so we did not test it. At this layout, the gap
between the 16-bit pair and the no-hash floor is 0.043 µs per 512-row launch.

What would the pair save in training? The three-epoch Nsight traces above
count 280 encoder launches per epoch with mixed weights and 360 with all
weights. At 0.048 µs per launch the pair would save about 13 and 17 µs per
epoch: 0.22% of 6.128 ms and 0.26% of 6.721 ms. Even a free draw would save
about 0.4–0.5%. This estimate assumes that every launch costs as much as a
512-row launch and lies on the critical path. The Nsight mean of 1.55 µs per
launch is close to the 512-row time. We did not replay training: two arms with
the same encoder cost earlier differed by 1.3% per epoch (6.909 vs 6.820 ms),
and time to solve depends mostly on how many epochs the random stream needs.
The trainer kept its 24-bit default. A shorter draw is faster only when it
removes a hash evaluation. At one byte per thread, that happens at 16 bits and
at no narrower width.

```sh
out=runs/sass-hash-floor
bash tools/nvfp4_sass/assemble.sh "$out"
bash tools/nvfp4_sass/hash-floor.sh "$out"
cargo run --release --locked --offline --manifest-path tools/nvfp4_sass/Cargo.toml -- "$out" hashes
```

#### Does a four-bit draw pay with four coordinates per thread?

With two coordinates per thread, 16 bits already reach one hash call. A
narrower draw can only remove more hash calls if a thread encodes more
coordinates. We therefore wrote a second layout for `cover_pack`. Each row of
128 coordinates gets 32 threads instead of 64. A thread loads four FP32
values with one 16-byte load and stores two packed bytes with one 2-byte
store. Four lanes now share a scale, so the peak reduction needs two shuffles
instead of three. The scale code and per-coordinate rounding function are
those of `pow2`. With four coordinates, `hash_bits_needed` and
`hash_bits_suffice` (t = 4) say that one 32-bit word suffices exactly when
k ≤ 8. Four-bit and eight-bit draws therefore need the same one hash call.

| Four-coordinate encoder | Hash calls per thread | Static instructions excluding NOP | Registers |
| --- | ---: | ---: | ---: |
| `quad24`: counters i…i+3, the same draws as `pow2` | 4 | 398 | 29 |
| `quad16`: one word per byte, the same draws as `pair16` | 2 | 390 | 25 |
| `quad8`: one byte of one word per coordinate | 1 | 390 | 27 |
| `quad4`: one nibble per coordinate, 16 bits unused | 1 | 390 | 25 |
| `quadfree`: launch key, timing floor only | 0 | 366 | 28 |

We timed all five in one rotation with the three two-coordinate encoders
from the previous section.

| Rows × 128 | 2 coords, 24 bits | 2 coords, 16 bits | 4 coords, 24 bits | 4 coords, 16 bits | 4 coords, 8 bits | 4 coords, 4 bits | 4 coords, no hash |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.3419 | 1.3092 | 1.5665 | 1.5038 | 1.4699 | 1.4727 | 1.4230 |
| 512 | 1.5340 | 1.4860 | 1.6945 | 1.6302 | 1.5983 | 1.6000 | 1.5511 |
| 2,048 | 2.8805 | 2.7646 | 3.3736 | 3.2370 | 3.1617 | 3.1743 | 3.0517 |
| 8,192 | 8.2615 | 7.8290 | 8.2727 | 7.9654 | 7.8536 | 7.9166 | 7.4319 |
| 65,536 | 58.308 | 55.008 | 54.645 | 51.165 | 49.363 | 49.649 | 46.858 |
| 512, edge fixture | 2.2060 | 2.1582 | 2.8820 | 2.8145 | 2.7841 | 2.7902 | 2.7348 |
| 65,536, edge fixture | 80.458 | 77.620 | 95.147 | 91.874 | 90.106 | 90.375 | 87.732 |

All times are medians in µs per launch, measured as in the previous section.
The 2,048-row shape is the largest operand that this model's encoder scratch
holds: `BATCH` = 512 rows times four 128-wide panels.
Every arm matched its oracle on all 1,289,502,720 codes. The oracles all use the
two-coordinate layout, which also checks the new indexing. `quad24`
reproduced every code of the 24-bit reference, and `quad16` every code of
`pair16`. The oracles for `quad8` and `quad4` hash the coordinate index
divided by four and take that coordinate's 8 or 4 bits.

Four bits were no faster than eight. At 512 rows they took 1.6000 and
1.5983 µs, and at 65,536 rows 49.649 and 49.363 µs. Both use one hash call,
and the four-bit variant spends one more mask per coordinate in its PTX.

The layout decides the outcome. With the draws held fixed at 24 bits, four
coordinates per thread took 10.5% longer at 512 rows (1.6945 vs 1.5340 µs),
17.1% longer at 2,048 rows and 6.3% less time at 65,536 rows. Within the new
layout, dropping from four hash calls to one saved 5.7% at 512 rows. That did
not recover the layout's cost. Compared with the production 24-bit encoder,
the four-bit encoder was 9.7% slower at 32 rows, 4.3% slower at 512 rows and
10.2% slower at 2,048 rows. Against the 16-bit pair it was 7.7% and 14.8%
slower at 512 and 2,048 rows. Only for ordinary inputs at 8,192 rows and above
did it gain on the 24-bit encoder: 4.2% faster at 8,192 rows and 14.9% faster
at 65,536. Against the 16-bit pair that is 1.1% slower and 9.7% faster. On the
edge fixture, the four-coordinate layout was slower at every tested size,
12.3% slower at 65,536 rows with four-bit draws.

We have not profiled why. A plausible reading is that small launches are
limited by latency. Halving the threads and making each run four rounding
calls in sequence lengthens every warp's critical path when there are too few
warps to hide it. Large ordinary launches are limited by throughput instead.
There, sharing one load, peak reduction and scale over four coordinates
removes work. The edge fixture sends some divisions down their slow path, and
a thread with four coordinates may wait on more of them.

The crossover lies between 2,048 and 8,192 rows, and training with this
model stays below it. Its encoder scratch holds at most 2,048 rows, the
launches in training cover at most 512 (next section), and the Nsight
mean of 1.55 µs per launch is close to the 512-row time. Up to 2,048 rows,
every four-coordinate encoder was slower than the production 24-bit encoder,
including the one with no draw at all. A four-bit draw also changes the rounding
rule. Its upper-endpoint probability moves in steps of 1/16.
`RoundingCoins.fixed_mean_error` bounds its excess mean over the 24-bit draw
by (2²⁰ − 1)/2²⁴ of the bracket, just under 1/16. A cutoff of one 24-bit rank
reaches that value. The earlier per-coordinate four-bit runs solved 8/8
seeds at both coverages. On those eight seeds, their mean time to solve was
longer than at 24 bits with mixed weights (0.8500 vs 0.6325 s) and shorter
with all weights (3.4150 vs 3.6212 s). Eight bits also looked faster on that
cohort, and the confirmation run above reversed it. The trainer kept its
24-bit draw and two-coordinate layout. The next section measures eight
coordinates per thread, the layout of the later `4x8` default.

```sh
out=runs/sass-quad
bash tools/nvfp4_sass/assemble.sh "$out"
bash tools/nvfp4_sass/hash-floor.sh "$out"
bash tools/nvfp4_sass/quad-draws.sh "$out"
cargo run --release --locked --offline --manifest-path tools/nvfp4_sass/Cargo.toml -- "$out" quads
```

#### Does a four-bit draw pay with eight coordinates per thread?

With four coordinates per thread, a four-bit draw left 16 bits of its hash
word unused, so it could not beat eight bits. Eight coordinates use the whole
word. By `hash_bits_needed` and `hash_bits_suffice` with t = 8, one 32-bit
word reaches every combination of eight k-bit ranks exactly when k ≤ 4. A
thread then needs one hash call for four-bit draws, two for eight-bit, four for
16-bit and at least six for 24-bit draws. `oct24` hashes once per coordinate.

`tools/nvfp4_sass/oct-draws.sh` gives each 128-wide row 16 threads, and a
32-thread block covers two rows. A thread loads eight FP32 values with two
16-byte loads and stores four packed bytes with one 4-byte store. Two lanes
share a scale, so a single shuffle completes the peak. The scale code and
per-coordinate rounding function are those of `pow2`.

| Eight-coordinate encoder | Hash calls per thread | Static instructions excluding NOP | Registers |
| --- | ---: | ---: | ---: |
| `oct24`: counters i…i+7, the same draws as `pow2` | 8 | 454 | 35 |
| `oct16`: one word per byte, the same draws as `pair16` | 4 | 430 | 35 |
| `oct8`: one byte per coordinate, the same draws as `quad8` | 2 | 430 | 35 |
| `oct4`: one nibble per coordinate, all 32 bits used | 1 | 430 | 35 |
| `octfree`: launch key, timing floor only | 0 | 398 | 33 |

We timed all five in one rotation with `pow2`, `pair16`, `quad8` and `quad4`.
The table omits `quad8`, which stayed within 1% of `quad4` at every size.

| Rows × 128 | 2 coords, 24 bits | 2 coords, 16 bits | 4 coords, 4 bits | 8 coords, 24 bits | 8 coords, 16 bits | 8 coords, 8 bits | 8 coords, 4 bits | 8 coords, no hash |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.3422 | 1.3103 | 1.4727 | 2.0463 | 1.9025 | 1.8246 | 1.7984 | 1.7425 |
| 512 | 1.5340 | 1.4860 | 1.5985 | 2.1582 | 2.0169 | 1.9409 | 1.9180 | 1.8540 |
| 2,048 | 2.8777 | 2.7503 | 3.1662 | 2.6293 | 2.4659 | 2.3825 | 2.3506 | 2.2700 |
| 8,192 | 8.1807 | 7.7574 | 7.8220 | 6.4789 | 5.9711 | 5.7488 | 5.6525 | 5.3892 |
| 65,536 | 58.3248 | 55.0204 | 49.6435 | 42.1849 | 38.0114 | 36.4429 | 35.4975 | 33.1420 |
| 512, edge fixture | 2.2060 | 2.1580 | 2.7975 | 4.3820 | 4.2294 | 4.1596 | 4.1329 | 4.0463 |
| 65,536, edge fixture | 80.4591 | 77.6049 | 90.3750 | 94.3372 | 90.0955 | 88.2513 | 87.4104 | 84.3873 |

All times are medians in µs per launch, measured as in the previous sections.
Every arm matched its oracle on all 1,289,502,720 codes. `oct24` reproduced
every code of the 24-bit reference, `oct16` every code of `pair16` and `oct8`
every code of `quad8`. The `oct4` oracle uses the two-coordinate layout,
hashes the coordinate index divided by eight and takes that coordinate's
nibble from the top of the word.

Within this layout the hash count is visible at last. One hash call instead
of two made four bits faster than eight by 1.2% at 512 rows and 2.6% at
65,536 rows. Going from eight calls to one saved 11.1% and 15.9%.

The layout again decides the comparison with the trainer. With the 24-bit
draw held fixed, eight coordinates per thread took 52.5% longer than two at 32
rows and 40.7% longer at 512, then 8.6% less time at 2,048 rows and 27.7% less
at 65,536. Against `pow2`, the four-bit encoder was 34.0% slower at 32 rows
and 25.0% slower at 512, then 18.3% faster at 2,048, 30.9% faster at 8,192
and 39.1% faster at 65,536. The crossover moved below 2,048 rows; with four
coordinates it lay between 2,048 and 8,192. On the edge fixture every
eight-coordinate encoder was slower than `pow2` at every size. With four-bit
draws it took 87.3% longer at 512 rows and 8.6% longer at 65,536. We have not
profiled why. The latency reading of the previous section would apply with
twice as many sequential rounding calls per thread.

Which sizes does training launch? We traced three epochs of the 24-bit
default on seed 65000 with the W32/D4/H64 SiLU model, shared RHT and native
pair conversion. The trace recorded 840 `cover_pack` launches with mixed
weights and 1,080 with all weights. Every launch covered 32 to 512 chunks of
128 coordinates.

| Chunks per launch | Mixed launches | Mixed mean µs | All-weights launches | All-weights mean µs |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 141 | 1.235 | 177 | 1.231 |
| 48 | 21 | 1.216 | 27 | 1.218 |
| 64 | 111 | 1.248 | 144 | 1.251 |
| 97 | — | — | 3 | 1.248 |
| 128 | 189 | 1.255 | 243 | 1.243 |
| 256 | 189 | 1.314 | 216 | 1.314 |
| 388 | — | — | 27 | 1.407 |
| 512 | 189 | 1.488 | 243 | 1.496 |
| All | 840 | 1.316 | 1,080 | 1.317 |

The 2,048-row bound of the previous section is the encoder scratch, not a
launch size. Training therefore stays on the slow side of the crossover. At
32 and 512 rows the eight-coordinate four-bit encoder was 25–34% slower than
`pow2` on the ordinary fixture.

```sh
out=runs/sass-oct
bash tools/nvfp4_sass/assemble.sh "$out"
bash tools/nvfp4_sass/hash-floor.sh "$out"
bash tools/nvfp4_sass/quad-draws.sh "$out"
bash tools/nvfp4_sass/oct-draws.sh "$out"
cargo run --release --locked --offline --manifest-path tools/nvfp4_sass/Cargo.toml -- "$out" octs
```

For the launch sizes, run the three-epoch Nsight command above with `coins=24`
and read every launch instead of the summary:

```sh
nsys stats --report cuda_gpu_trace --format csv "$trace/profile.nsys-rep" |
  awk -F, '$NF == "cover_pack" {n[$4]++; t[$4] += $2}
    END {for (g in n) printf "%s chunks: %d launches, %.3f us\n", g, n[g], t[g] / n[g] / 1000}'
```

#### What changes with the `4x8` default?

On 2026-12-05 the eight-coordinate four-bit draw became the Capri NVFP4
default at both weight coverages, `--rounding-coins=4x8`, despite the
slower encoder at this model's launch sizes. Coordinate i takes the
(i mod 8)-th nibble, counted from the top, of the keyed hash word for counter
⌊i/8⌋, and selects its upper endpoint when rank/16 lies below its rounding
probability. The four-bit policies `4`, `3+1` and `2+2` use the same strict
sixteen-rank comparison with different hash fields. Each coordinate's
probability is the same, while individual decisions differ.

On SM120a the trainer runs `cover_pack8` from
`src/engine/quartet/native_cover.ptx`. It is `oct4` except for its last
argument, which is the chunk count instead of a policy. A 32-thread block
covers two chunks, so an odd chunk count leaves half of the last block idle.
Those lanes load nothing, join the full-warp shuffle with zero peaks and
store nothing. Training does launch such counts: the all-weights trace ran 49
blocks for its 97-chunk operands. Other GPUs use the `NIBBLE` instance of the
decoded `covering_sr`, which takes the same nibble.
`compressed_rounding_matches_the_cpu_rank_decisions` checks the decoded
kernel against a CPU implementation of the rule for 64 keys, and
`native_pair_conversion_matches_kernite_packed_bytes` checks that
`cover_pack8` writes the decoded kernel's bytes at 54 and 27 chunks.

The `production` mode of the timing harness loads both trainer encoders from
that PTX file and adds two odd shapes. Every code matched: the trainer's
`cover_pack` reproduced the 24-bit reference and `cover_pack8` reproduced
`oct4`.

| Rows × 128 | `pow2` | Trainer 24-bit `cover_pack` | Trainer `4x8` `cover_pack8` | `4x8` against 24-bit |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1.3420 | 1.3957 | 1.8069 | +29.5% |
| 97 | 1.3583 | 1.4215 | 1.8380 | +29.3% |
| 389 | 1.4769 | 1.5375 | 1.8901 | +22.9% |
| 512 | 1.5343 | 1.5980 | 1.9340 | +21.0% |
| 2,048 | 2.8790 | 3.0235 | 2.3793 | −21.3% |
| 8,192 | 8.2845 | 8.7572 | 5.7730 | −34.1% |
| 65,536 | 58.6110 | 62.1556 | 35.9855 | −42.1% |
| 512, edge fixture | 2.2112 | 2.3820 | 4.1745 | +75.3% |
| 65,536, edge fixture | 80.4930 | 89.5055 | 88.0972 | −1.6% |

The trainer's 24-bit encoder took 4–11% longer than `pow2`: it selects its
policy at run time and divides by the E4M3 grid step. `cover_pack8` has a
single policy and inherits the exact reciprocal of `pow2`, so part of its
gain on large operands comes from those two changes rather than the layout.
Three-epoch Nsight traces of training recorded the same 840 and 1,080
launches as the 24-bit census. The mean `cover_pack8` launch took 1.671 µs
with mixed weights and 1.674 µs with all weights, 27% longer than the 1.316
and 1.317 µs of `cover_pack`.

We replayed seeds 65000–65031 at both coverages with the `nibble_default`
lane, which interleaves the two draws across groups of four seeds. Every arm
solved 32 of 32 seeds. Both 24-bit arms reproduced the mean epochs recorded
for the batched trainer (129.38 and 504.94).

| Weight coverage | Rounding draw | Solved by epoch 200 | Mean epochs to solve | Mean seconds to solve | ms/epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| Mixed | 24 bits | 27/32 | 129.38 | 0.7200 | 5.565 |
| Mixed | `4x8` | 31/32 | 128.31 | 0.7247 | 5.648 |
| All weights | 24 bits | 1/32 | 504.94 | 3.0737 | 6.087 |
| All weights | `4x8` | 0/32 | 505.81 | 3.0981 | 6.125 |

Each epoch took 1.5% longer with mixed weights and 0.6% longer with all
weights. If every encoder launch lay on the critical path, the traces would
predict 0.10 ms (1.8%) and 0.13 ms (2.1%); the measured increases were 0.083
and 0.038 ms. The draw did not move the number of epochs in a consistent
direction: `4x8` finished in fewer epochs on 15 of 32 mixed seeds and 17 of
32 all-weights seeds. Mean time to solve rose by 0.7% and 0.8%.

`Transformer.CapriFourBit.OctNibbles` proves the finite-word facts behind the
draw. `oct_hash_words` says that w words reach every combination of eight
k-bit ranks exactly when k ≤ 4w. `octDraw_bijective` says that the eight
nibbles of one word cover every combination of eight four-bit ranks once.
`octDraw_high_count` counts, for any eight cutoffs, the words on which all
eight coordinates select their upper endpoints: the product of the fixed
four-bit counts. Under a uniform word the eight decisions are therefore
independent. `octDraw_marginal` gives each coordinate alone the fixed
four-bit comparator's probability, so `RoundingCoins.fixed_mean_error` bounds
its excess mean over the 24-bit draw by (2²⁰ − 1)/2²⁴ of the bracket. These
statements assume uniform words; the GPU hashes a counter with a key.

```sh
bash micro-v1-sweep.sh nibble_default runs/capri-nibble-default
rustc --edition=2024 -O tools/mosaic_results.rs -o runs/capri-nibble-default/results
runs/capri-nibble-default/results nibbles runs/capri-nibble-default
# After the commands of the previous section on the same directory:
out=runs/sass-oct
bash tools/nvfp4_sass/oct-draws.sh "$out"
cargo run --release --locked --offline --manifest-path tools/nvfp4_sass/Cargo.toml -- "$out" production
```

For the encoder traces, run the three-epoch Nsight command above with
`coins=4x8` and read its launches as in the previous section, with
`cover_pack8` in place of `cover_pack` in the filter.

#### How much can the 4×8 draw reduce backward dot-product error?

On the 32-term Down activation gradient, the default encoder returned dots
with mean normalized rounding variance 0.01110. The opt-in
`--rounding-coins=4x8-fit` reduced that to 0.00271. Both used one packed
NVFP4 matrix product per gradient. The fitted encoder also reduced variance
on the 512-term weight gradient, where there were no padded copies to exploit.

The fitted encoder changes three choices in the backward pass.

- It sets the tensor multiplier to the operand peak divided by 1,536, rounded
  up in FP32. This leaves room above E4M3 factor 256 for the group containing
  the peak. For each 16 values it tests the first covering E4M3 factor and
  the next seven, up to 448. It selects the one with the least sum of
  expected squared coordinate errors for the four-bit draw. This is a local
  objective. Dot-product variance is measured separately.
- Each octet still takes eight four-bit ranks from a keyed 32-bit word.
  Rank `r` selects the larger magnitude when `(r + 0.5)/16 < p`, where
  `p` is the position in the bracket. In exact arithmetic the upper-endpoint
  probability is the nearest multiple of 1/16 to `p`, with ties rounded
  down. A gap of size Δ therefore has absolute scalar mean error at most
  Δ/32 under a uniform rank.
- If the final 128-wide Walsh panel has zero padding, its transformed
  coordinates repeat at the next power of two covering its input length.
  The encoder reuses a base rank across copies, adding evenly spaced offsets
  modulo 16. For 32 inputs the four copies get offsets 0, 4, 8 and 12.
  Each copy retains its marginal rounding probability, while their sum
  fluctuates less. The minimum period used is eight lanes. Full panels and
  identity rotation use separate octet words throughout. Opposite operands
  keep their separate keys.

**Paired GPU measurement.** We trained the original all-weights 4×8 Capri
Micro (W32/D4/H64, SiLU) on seeds 66000–66007. At epochs 2 and 50 we took a
512-example batch and a 48-example batch from each seed's training split.
From the first block we captured the Up and Down projection operands for both
activation gradients (Dgrad) and weight gradients (Wgrad). For each of the
128 matrix products, both encoders saw identical operands, the same fixed
shared rotation, and the same 256 pairs of rounding keys. The comparison uses
the trainer's native packed multiply on the Blackwell GPU and a binary64
reference product of the input FP32 operands.

| Backward product | Terms per dot | Normalized variance, 4×8 → fitted | Variance reduction | Normalized MSE, 4×8 → fitted |
| --- | ---: | ---: | ---: | ---: |
| Down Dgrad | 32 | 0.011104 → 0.002713 | 75.6% | 0.011747 → 0.002805 |
| Up Dgrad | 64 | 0.014358 → 0.006485 | 54.8% | 0.014954 → 0.006544 |
| Wgrad, short batch | 48 | 0.015151 → 0.006837 | 54.9% | 0.015748 → 0.006899 |
| Wgrad, full batch | 512 | 0.020124 → 0.016262 | 19.2% | 0.020705 → 0.016304 |

For each product we summed the entrywise sample variances across the output
matrix and divided by its reference squared Frobenius norm. MSE uses the
same denominator. Each table row averages 32 products with equal weight.
The fitted encoder lowered both scores in all 128 comparisons. The difference
between MSE and variance estimates normalized squared bias. Its row means
fell from 0.00058–0.00064 to 0.000042–0.000093. Averaging each shape within
each model seed first, the variance reduction ranged from 18.8% to 19.8%
across seeds for the full-batch Wgrad and from 74.6% to 76.0% for Down Dgrad.
These measurements cover the sampled checkpoints, batches, and rotations.

**Training cost.** Eight paired all-weights runs, alternating encoder order
by seed after a separate warm-up seed, took 6.30 ms/epoch for the default
and 7.08 ms/epoch for the fitted encoder (+12.3%). Both ran all 100 epochs
and evaluated the same tables. This fixed-budget timing measures the cost
per epoch. The experiment leaves `4x8-fit` opt-in.

From the experiment directory with `GROKKING_SOURCE` configured as above:

```sh
out=runs/4x8-dispersion
mkdir -p "$out"
cargo test --release --locked fitted_4x8_backward_dispersion -- --ignored --nocapture > "$out/paired.log"
awk -F, '/^66[0-9]+,/ { g=$5 " " $6; n[g]++; for(i=7;i<=12;i++) sum[g,i]+=$i }
  END { for(g in n) { printf "%s (%d products)",g,n[g]; for(i=7;i<=12;i++) printf " %.8f",sum[g,i]/n[g]; print "" } }' "$out/paired.log" | sort
cargo test --release --locked engine::quartet::tests -- --include-ignored --test-threads=1
cargo build --release --locked
bash micro-v1-sweep.sh fitted_4x8 "$out/training"
```

#### How far can one word take eight backward rounding decisions?

Suppose the group scale is 3. The first two NVFP4 magnitudes decode to 0 and 1.5. To encode 0.5 with the correct mean, how often must the encoder return 1.5? Exactly one time in three. This bracket occurs with the production covering rule when the tensor peak is 2,688 and the 16-value group peak is 18. The stock four-bit comparison rounds up on 6 of 16 ranks and decodes to 0.5625 on average. The 24-bit comparison rounds up on 5,592,406 of 16,777,216 ranks and gives 0.5000000596.

A deterministic decision on one uniform 32-bit word has probability `m/2^32` for an integer `m`. There is no such `m` for one third. Sharing bits, permuting ranks and carrying an error to the next lane all preserve this counting limit. A dot with an exactly represented unit vector in the opposite operand reads out the scalar error. Adaptive covering scales face a second limit. Put 6 and `2^-100` in one group. Any scale that covers 6 is at least 1, so a sign-preserving encoder gives the tiny coordinate either zero or at least 0.5. The smallest positive mean it can realize with one word is at least `2^-33`. These examples use exactly representable FP32 inputs and concern the rounding operation with the rotation fixed.

There is still room to improve the mean and variance together. Rotate the same 32-bit word by four bits between coordinates and take the high 24 bits of each rotation. Each coordinate sees every 24-bit rank equally often. A padded 32-term Walsh panel has four identical copies of each transformed coordinate. Reuse the rank across copies and add 0, ¼, ½ and ¾ of a turn modulo one. Each copy keeps the same distribution. For example, at rounding probability ¼ exactly one of the four copies rounds up. Both operands use the production key offsets. The paired-lane kernel packs two codes per thread and shares each octet’s one hash through a warp shuffle.

| Experimental draw | What changes from stock 4×8 | Normalized variance at 32 terms | At 512 terms |
| --- | --- | ---: | ---: |
| Stock | Eight disjoint four-bit ranks | 0.011104 | 0.020124 |
| Rotate24 | Overlapping 24-bit windows of one word | 0.010998 | 0.019958 |
| Anti24 | Adjacent coordinates use complementary ranks | 0.011002 | 0.019929 |
| Strata24 / PairStrata24 | Rotate and evenly space ranks across padded copies, with scalar or paired packing | 0.003096 | 0.019958 |
| Diffuse24 | Signed prefix sums of rounding probabilities shift a common rank within each octet, with padded-copy spacing | 0.003121 | 0.019973 |
| FitTwo24 | Compare the first covering scale with a scale that places the peak near code 4, then use padded-copy spacing | 0.002957 | 0.017082 |
| Binary32 | Power-of-two covering scales, all 32 rank bits and padded-copy spacing | 0.003517 | 0.023388 |

The screen used the same 128 frozen first-block Up and Down products and 256 paired key draws per product as the fitted-scale experiment above. Each table cell averages 32 normalized product variances. Fitting two scales helped full panels, at a cost of up to 21% in the first encoder timing run. Signed diffusion preserves the coordinate marginals because its offset depends only on the input. Its effect on a dot depends on the signs and sizes of the opposite operand’s weights. Complementary errors can add when the weights have opposite signs.

**What the bias calculation measures.** For each serialized scale and staged FP32 value, the CPU reference counts the ranks that pass the GPU’s strict FP32 comparison. It verifies the packed codes against the device and takes the exact mean over that finite rank grid. With independent uniform words for opposite operands, the mean of the ideal accumulated dot is the dot of the two decoded mean vectors. Relative to the staged dot, the normalized squared rounding bias averaged 0.00058–0.00064 across the four stock shapes and 4.5–6.1 × 10⁻¹⁵ with paired 24-bit ranks. This calculation separates quantization from FP32 rotation and MMA accumulation. The actual product measurements use the trainer’s two XOR-separated keys from a common step key. Their covariance and the hardware arithmetic are present in the measured variance and MSE. Distinct XOR constants alone do not prove independence.

Power-of-two scaling makes the interval probability binary. Exact stochastic rounding at that scale still requires the probability times `2^32` to be an integer. Across 4,653,056 staged coordinate uses in the screen, 1,303 failed this test. The binary kernel rounds the probability up to the next multiple of `2^-32` in the normal operating range measured here. It also increased full-batch weight-gradient variance by 16.2%. The native regression checks both the one-third example and a tiny value on a binary scale.

**Fresh model seeds.** We selected paired packing and tested seeds 66100–66107 with the same frozen-product protocol. All 128 new products had lower measured variance and MSE. These are first-block gradients from a stock-trained model.

| Terms per dot | Stock variance | Paired 24-bit variance | Variance reduction | MSE reduction |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.011336 | 0.003148 | 72.24% | 73.71% |
| 48 | 0.015449 | 0.008373 | 45.80% | 47.85% |
| 64 | 0.014360 | 0.007890 | 45.06% | 47.29% |
| 512 | 0.021509 | 0.021325 | 0.85% | 3.53% |

**GPU cost.** On a Blackwell GPU we interleaved the encoder arms in rotating order. Each of 24 paired event measurements timed a CUDA Graph of 128 launches after warm-up. For each operand we took the median of its candidate/stock ratios. Across 32 captured operands and a 97-chunk odd-sized operand with zeros, the paired-lane kernel took 0.762–0.841 times stock’s time. An independent timing run gave 0.762–0.842. This times the encoder alone. End-to-end training with this candidate has not been measured.

The layout matters as buffers grow. The table uses synthetic resident buffers of 128 values per chunk. The padded timing exercises the index arithmetic with period 32. The octet layout replaces only the rank calculation in the stock eight-values-per-thread kernel. The packed codes, scale bytes and tensor multipliers agree with the paired implementation in the full- and partial-panel regression fixtures.

| Chunks | Paired layout / stock, full | Octet layout / stock, full | Octet layout / stock, padded |
| ---: | ---: | ---: | ---: |
| 389 | 0.797 | 0.996 | 1.0001 |
| 8,192 | 1.475 | 0.989 | 0.9985 |
| 65,536 | 1.652 | 0.989 | 1.0005 |

The paired layout gives a speed margin on these Capri Micro operands. The octet layout brings large buffers close to stock timing, with a small measured excess on the largest padded fixture. Exact unbiasedness for arbitrary inputs and a universal speed guarantee both exceed the evidence for the experimental encoders.

Run from the experiment directory with the pinned `GROKKING_SOURCE` checkout described above and an SM120a GPU. The experimental encoders are accessible through the native measurement harness. The training CLI keeps its existing policies.

```sh
out=runs/word-rounding
mkdir -p "$out"
cargo test --release --locked --offline single_word -- --ignored --nocapture --test-threads=1 > "$out/measure.log" 2>&1
rustc --edition=2024 -O tools/word_rounding_results.rs -o "$out/results"
"$out/results" "$out/measure.log"
"$out/results" "$out/measure.log" holdout
```

#### Character recovery at the seed-11 and seed-17 checkpoints

Does the first perfect classifier also reconstruct the character table to the accuracy
required by the AdamW limit conjectures? Use mask 675 at W16/D4/FFN16 with the original
`anneal:20,200` schedule, peak rate 0.2, and decay 0.01. Read the native CUDA logits at
every epoch from update 1,520 through 2,000. Then run the same optimizer and sampler
through update 20,000 with rate `100/(t+501)`, where `t=0` is its first continuation
update. Each seed keeps its own weights, split, minibatch order, moment buffers, and
completed-update clock.

| Seed | Update | Held-out correct / 4,656 | Least held-out logit gap | Training squared code error | Nuclear-excess bracket |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 1,520 | 4,656 | 0.00357 | 1,061.46 | [0, 67.20] |
| 17 | 2,000 | 4,656 | 0.20498 | 923.95 | [0, 52.66] |
| 17 | 20,000 | 4,654 | −0.58580 | 835.07 | [0, 51.49] |
| 11 | 2,000 | 1,357 | −2.82397 | 4,390.05 | [6.11, 65.58] |
| 11 | 20,000 | 3,296 | −2.67114 | 3,265.19 | [24.23, 107.25] |

Across epochs 152 through 200, the smallest training code error was 923.94 at update
1,990 for seed 17 and 4,389.97 at update 1,930 for seed 11. Every measured checkpoint
failed the unit training budget. Both seeds passed the signed zero-answer comparisons
on every measured checkpoint and failed at least one nonzero-answer comparison.
The harmonic continuation improved the measured training error by update 20,000.
Seed 17 had lost its strictly positive held-out margin at that checkpoint.

The diagnostic computes binary64 softmax probes from the binary32 native logits.
It compares the phase expectation with `χ(q)`, where `χ(0)=0` and
`χ(5)=exp(2πi/96)`. For the nuclear bracket, it uses LAPACK singular values, a
completion with the observed entries fixed and a scaled target in the missing entries,
and the best dual pairing of six disjoint observed matchings. The scaled target uses
the mean observed nonzero phase alignment. The signed nonzero-answer checks use the
two scalar inequalities in the [Lean recovery proof](../../src/Transformer/Rotate90/CapriMicro/DivisionCoordinateRecovery.lean).
For a zero answer, each comparison hull is a pyramid above the nonzero polygon,
with tip at the midpoint between zero and the competing code. Its horizontal slice
at nonzero mass `M ≥ 1/2` is the polygon scaled by `2M−1` and translated by
`(1−M)χ(wrong)`. The diagnostic measures the largest violated half-space inequality of
each hull and takes the minimum over comparisons. Positive slack passes the test.

These are floating-point measurements. The exact-real spectral checkpoint and
continuation conjectures still need seed-specific bounds. The size of the training
error gives a sharper target for the analysis than held-out accuracy alone. For
example, if the training half has `N` nonzero targets, the unit budget forces their
mean phase alignment to be at least `1 − 1/√N` by Cauchy–Schwarz. Here that is about
0.985. Seed 17 measured 0.611 at update 2,000 and 0.643 at update 20,000.
Seed 11 measured 0.033 and 0.177 at those checkpoints. At update 2,000 seed 17
also had all 4,656 training classes correct, with a minimum training gap of 0.295.

Run from `experiments/rotate90_analytic` with CUDA and OpenBLAS:

```sh
OPENBLAS_NUM_THREADS=1 cargo test --release --locked --features micro-checkpoints \
    seeded_division_checkpoints -- --ignored --nocapture
```

The local report is `runs/capri-micro-checkpoint-diagnostics/metrics.csv`. It
records both splits' accuracies and margins, the training phase alignment, both
nuclear bounds, and the worst signed slack for the zero and nonzero labels.

#### Capri-micro initialization sweep

Does the [Capri-mini initialization ranking](#capri-mini-initialization-sweep)
carry over to Capri-norm? The new runs use mask 675 with square width-32 FFNs
on the same division-modulo-97 task. For each seed, the split and minibatch
sequence match across all initializations. The trainer resets AdamW's moments
between runs. It scores all 4,656 held-out equations before training and after
each epoch of ten updates, then stops at the first perfect epoch or the cap.
The runs used Kernite 0.8.1 on an RTX 3050 Laptop GPU.

The He normal baseline has embedding coordinate variance `1/32` and FFN
coordinate variance `2/32`. Each FFN intervention applies to both square
matrices, Up and Down. The embedding-only variants use the same baseline FFN
draws. The Gaussian scale variants also reuse the draws of the group they
rescale. `embedding-he` uses variance `2/32` for both groups and is bitwise the
ordinary square Capri-micro initialization. `swapped-variances` uses `2/32`
for the embeddings and `1/32` for the FFN.

The 200-epoch screen used eight blocks and all 20 original recipes. The
300-epoch follow-up used four and eight blocks, with the four Gaussian
variance pairs and three embedding distribution controls. AdamW in both
experiments uses peak learning rate `0.05`, decay `0.01` on all weights, betas
`0.9` and `0.98`, and optimizer epsilon `1e-8`. The rate warms up over 100
updates, holds, then decays by a cosine to zero over the last tenth of the cap.

| Initializer | Seed 11 | Seed 17 | Seed 23 |
| --- | ---: | ---: | ---: |
| `he-normal` | 47 | 42 | 44 |
| `xavier-normal` | 78 | 35 | 179 |
| `he-uniform` | 45 | 41 | 145 |
| `xavier-uniform` | 83 | 63 | 42 |
| `he-truncated` | 89 | 50 | 101 |
| `orthogonal` | 51 | 84 | 46 |
| `rademacher` | 176 | 144 | 47 |
| `identity` | 2,581/4,656 | 4,655/4,656 | 969/4,656 |
| `zero` | 91/4,656 | 90/4,656 | 85/4,656 |
| `ffn-1-16` | 49 | 63 | 86 |
| `ffn-quarter` | 45 | 107 | 94 |
| `ffn-half` | 52 | 82 | 63 |
| `ffn-double` | 85 | 46 | 49 |
| `ffn-quad` | 60 | 80 | 117 |
| `embedding-quarter` | 139 | 99 | 1,110/4,656 |
| `embedding-half` | 123 | 36 | 53 |
| `embedding-double` | 118 | 70 | 92 |
| `embedding-quad` | 4,655/4,656 | 126 | 112 |
| `embedding-uniform` | 91 | 4,637/4,656 | 46 |
| `embedding-row-rms` | 41 | 85 | 48 |

Entries give the first perfect epoch, or the peak held-out count within the
budget. Of 60 runs, 54 reached 99% and 51 reached 100%. Fifteen recipes solved
all three seeds. The He normal baseline had the lowest worst-seed epoch, 47.
Across the baseline and five positive FFN rescalings, the within-seed spread
in initial mean held-out cross-entropy was 0.000266, 0.000770 and 0.000482 nats.
At seed 17, the quarter-scale FFN started only 0.000175 nats above the baseline
and took 107 epochs to solve the split, compared with 42 for the baseline.
The zero-FFN control leaves both projections at zero because both weight
gradients vanish there. The tied embeddings can still train.

| Initializer | Four blocks, seeds 11/17/23 | Eight blocks, seeds 11/17/23 |
| --- | --- | --- |
| `he-normal` | 156, 116, 122 | 47, 42, 44 |
| `xavier-normal` | 54, 91, 79 | 78, 35, 179 |
| `embedding-he` | 76, 141, 83 | 52, 95, 58 |
| `swapped-variances` | 45, 40, 50 | 49, 88, 105 |
| `embedding-uniform` | 4,654/4,656, 110, 81 | 91, 278, 46 |
| `embedding-row-rms` | 78, 40, 113 | 41, 85, 48 |
| `embedding-sign` | 107, 110, 77 | 92, 47, 37 |

All 42 follow-up runs reached 99% and 41 reached 100%. The smallest worst-seed
epoch was 50 for `swapped-variances` at depth four and 47 for `he-normal` at
depth eight. Every one of the 102 runs had finite evaluated loss. The protocol
measures first hits for one optimizer recipe and three paired seeds with a
single normalization mask.

From `experiments/rotate90_analytic`, give each sweep a fresh CSV path.
Each row includes the shape, mask, recipe, optimizer settings, initial
held-out loss, first hits, peak and the complete observed held-out count curve.

```sh
cargo build --release --locked
bin=target/release/rotate90-analytic
out=runs/capri-micro-initializations
"$bin" capri-micro-inits 32 8 "$out/w32-d8-screen.csv" \
    wsd:100:200,200,0.05,0.01,0.01,0.9,0.98,1e-8
for depth in 4 8; do
    "$bin" capri-micro-inits 32 "$depth" "$out/w32-d$depth-follow-up.csv" \
        wsd:100:300,300,0.05,0.01,0.01,0.9,0.98,1e-8 \
        he-normal xavier-normal embedding-he swapped-variances \
        embedding-uniform embedding-row-rms embedding-sign
done
```

`--seeds=SEED,...` after the trial replaces the three default seeds, so each
seed and recipe can run in its own process. At width 32 the kernels are too
small to fill the GPU: one depth-512 process kept a kernel running at all
times but drew 32 W, with one CPU core busy launching about 19,000 kernels
per update. Separate processes only time-slice the GPU, while the CUDA MPS
daemon lets their kernels overlap. On the RTX 3050 Laptop GPU, two-epoch
depth-512 probes took 6.2 s alone, and 3.0 and 2.6 s each with three and six
processes under MPS. Their held-out curves were bit-identical to the single
run. The MPS pipe directory must be short, because UNIX socket paths are
limited to 108 bytes.

```sh
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d
for seed in 11 17 23; do
    "$bin" capri-micro-inits 32 512 "$out/w32-d512-he-normal-s$seed.csv" \
        hold:10,300,0.1,0.0001,0.0001,0.9,0.98,1e-8 --seeds=$seed he-normal &
done
wait
echo quit | nvidia-cuda-mps-control
```

**Dropping the √2 on forty seeds.** `embedding-he` is the capri-micro
initializer, with table variance `2/32`. `he-normal` draws the same table
at `1/32`, the √2 dropped, and the same FFN. Both ran at depths 4 and 8 on
seeds 101–140 with the follow-up's 300-epoch trial. To measure how far a
negligible change moves a run, two copies of `embedding-he` changed the peak
learning rate by one part in a million, to `0.05000005` and `0.04999995`.
Medians count a run that never reached 100% as slower than every other.

| Depth | Arm | Reached 100% | Median first perfect epoch | Median per-seed gap to `embedding-he` |
| ---: | --- | ---: | ---: | ---: |
| 4 | `embedding-he` | 38/40 | 112 | — |
| 4 | `embedding-he`, rate × (1 + 10⁻⁶) | 39/40 | 87.5 | 22.5 |
| 4 | `embedding-he`, rate × (1 − 10⁻⁶) | 39/40 | 154 | 44.5 |
| 4 | `he-normal` | 38/40 | 124 | 41 |
| 8 | `embedding-he` | 39/40 | 80 | — |
| 8 | `embedding-he`, rate × (1 + 10⁻⁶) | 39/40 | 62 | 15.5 |
| 8 | `embedding-he`, rate × (1 − 10⁻⁶) | 39/40 | 74.5 | 25.5 |
| 8 | `he-normal` | 40/40 | 70.5 | 24.5 |

At each depth the `he-normal` median and per-seed gap lie inside the range
of the three `embedding-he` copies, so these runs detect no effect of the
√2. The held-out curve of `he-normal` first differs from that of
`embedding-he` after 0–4 epochs (median 2), and the learning-rate copies
after 1–7 (median 3 at depth 8, 4 at depth 4). On the GPU the two
initializations can agree only in distribution, not run by run.
`seeds-kept-alone` reruns `embedding-he` alone and matches the paired runs
in every column but wall time.

`xavier-normal` scales the FFN draws of `he-normal` by `1/√2`. With square
FFNs it is `embedding-he` divided by `√2` in every weight, with the same
draws. With RMSNorm epsilon zero, in real arithmetic, training it at rate
`0.05/√2`, decay `0.01·√2` and Adam epsilon `1e-8·√2` is exactly
`embedding-he` divided by `√2`
([Lean](../../src/Transformer/Rotate90/CapriMicro/WeightScaleTraining.lean)).
On seeds 11, 17 and 23 at both depths, all six such runs reached 100%,
and their curves left those of `embedding-he` after 1–7 epochs, as fast as
a copy whose rate changed by one part in a million. The decay and epsilon
below are the `√2` multiples to eight significant digits.

```sh
bin=target/release/rotate90-analytic
out=runs/capri-micro-initializations/sqrt2-rerun
seeds=$(seq -s, 101 140)
trial() { echo "wsd:100:300,300,$1,$2,$2,0.9,0.98,$3"; }
for depth in 4 8; do
    "$bin" capri-micro-inits 32 "$depth" "$out/seeds-d$depth.csv" \
        "$(trial 0.05 0.01 1e-8)" --seeds="$seeds" he-normal embedding-he
    "$bin" capri-micro-inits 32 "$depth" "$out/seeds-kept-alone-d$depth.csv" \
        "$(trial 0.05 0.01 1e-8)" --seeds="$seeds" embedding-he
    "$bin" capri-micro-inits 32 "$depth" "$out/seeds-null-d$depth.csv" \
        "$(trial 0.05000005 0.01 1e-8)" --seeds="$seeds" embedding-he
    "$bin" capri-micro-inits 32 "$depth" "$out/seeds-null2-d$depth.csv" \
        "$(trial 0.04999995 0.01 1e-8)" --seeds="$seeds" embedding-he
    "$bin" capri-micro-inits 32 "$depth" "$out/repro-d$depth.csv" \
        "$(trial 0.05 0.01 1e-8)" he-normal embedding-he
    "$bin" capri-micro-inits 32 "$depth" "$out/null-lr-d$depth.csv" \
        "$(trial 0.05000005 0.01 1e-8)" embedding-he
    "$bin" capri-micro-inits 32 "$depth" "$out/equiv-xavier-d$depth.csv" \
        "$(trial 0.035355339059327376 0.014142135 1.41421355e-8)" xavier-normal
done
```

The curve column starts with the held-out count before training, so its
entry `k` is the count after `k` epochs; the split epochs above compare
these entries.

#### Projected FFN at depth three on modular division

The task predicts `q = a * b⁻¹ mod 97` from `a` and `b`, with `b != 0`.
Each seed splits all 9,312 equations into equal train and held-out sets.
The three mask-92, W32 blocks all use the projected FFN and retain their
normalized residual. The input is `E[a] + J(E[b])` and the readout is tied
to `E`. Each stored block runs once. For each seed the widths share the
split, minibatch order and `embedding-he` table. Fast AdamW warms up
linearly to `0.1` over ten updates and then holds that rate. Scoring covers
the entire held-out set at initialization, every ten updates and at the cap.
Each run stops at the first perfect score or its cap.

The first sweep caps each run at 8,000 updates. The 32,000-update sweep
reuses perfect runs and reruns every unfinished case from its original
seed. The step, correct count and mean loss matched at every evaluation
of the shared prefix. The GPU was an RTX 3050 Laptop GPU.

In Lean, `CapriMini.Projected.fast 256 3 11 32000` specifies the extended
width-256 run with one pass. The
[training formalization](../../src/Transformer/Rotate90/CapriMini/ProjectedTraining.lean)
proves that changing the Fast cap preserves the exact-real weights,
sampler and optimizer buffers at each update. The
[evaluation formalization](../../src/Transformer/Rotate90/CapriMini/ProjectedEvaluation.lean)
defines the full held-out loss and count, scheduled first hits, the
earliest peak and stopping. The measured scores below come from BF16
forward products and FP32 optimization on the GPU.

Each score counts correct predictions out of 4,656. The 8,000-update
column uses the final evaluation of the first sweep, including early
stops. The best and final columns cover the longer sweep.

| FFN width | Seed | Correct, 8k cap | Best correct (update) | Final correct (update) |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 11 | 4,656 | 4,656 (680) | 4,656 (680) |
| 64 | 17 | 469 | 944 (590) | 459 (32,000) |
| 64 | 23 | 1,450 | 2,131 (380) | 1,463 (32,000) |
| 128 | 11 | 4,640 | 4,646 (25,310) | 3,669 (32,000) |
| 128 | 17 | 427 | 815 (520) | 441 (32,000) |
| 128 | 23 | 4,656 | 4,656 (580) | 4,656 (580) |
| 256 | 11 | 2,347 | 4,656 (28,490) | 4,656 (28,490) |
| 256 | 17 | 4,656 | 4,656 (3,700) | 4,656 (3,700) |
| 256 | 23 | 1,408 | 2,158 (2,100) | 1,497 (32,000) |

Three of nine runs reached 100% by the first cap, and four reached it
by the second. Width 256 at seed 11 improved from 50.4% at update 8,000
to 100% at update 28,490. Width 128 at seed 11 scored 99.66% at update
8,000 and peaked at 99.79% at update 25,310. It averaged 97.54% over
the last 4,000 updates, with drops as low as 66.54%. The other four
unfinished runs averaged 8.9–32.5% over that window and had all reached
their peak before update 8,000.

Each projected width reached a perfect score for at least one seed at
depth three. At depth 256 with seed 11, all three projected widths had
peaked at initialization under the same optimizer. The depth-three
results use three seeds, each controlling both the initialization and
the data split.

The plot commands write `heldout-accuracy.png` to each sweep directory.
The full-budget plot marks update 8,000.

```sh
cd experiments/rotate90_analytic
cargo build --release --locked
mkdir -p runs
out=$(mktemp -d "$PWD/runs/capri-projected-division.XXXXXXXX")
mkdir -p "$out/extended"
for seed in 11 17 23; do
    for width in 64 128 256; do
        label="ffn$width-seed$seed"
        target/release/rotate90-analytic capri-mini 3 "$seed" 8000 "$out/$label" "$width"
        if awk -F, 'NR == 2 { exit ($6 != "" ? 0 : 1) }' "$out/$label/case-092/result.csv"; then
            ln -s "../$label" "$out/extended/$label"
        else
            target/release/rotate90-analytic capri-mini 3 "$seed" 32000 "$out/extended/$label" "$width"
        fi
    done
done
gnuplot -c plot_projected_division.gp "$out" 8000
gnuplot -c plot_projected_division.gp "$out/extended" 32000
```

#### Middle-layer loop

The Lean model follows the [additive replay in Capri](../capri/README.md#middle-layer-loop).
At depths `L <= 2` it applies each stored layer once. At depths `L >= 3`
the first and last layers run once, and layers 2 through `L-1` share their
weights across `middlePasses` passes. At depth three, layer 2 is the
entire middle stack. The positive pass budget includes its first pass.
Each pass restarts at the saved first-layer output. From
the second pass onward, each middle layer receives the same additive
message from the preceding pass's final state.

```text
gain = 1 / sqrt(2 * L)
prelude = block(1, x)
previous = none
repeat middlePasses times:
    x = prelude
    for j = 2, …, L-1:
        if previous exists:
            x = x + gain * RMSNorm(previous)
        x = block(j, x)
    previous = x
x = block(L, previous)
```

At `L >= 3` this gives `2 + middlePasses * (L - 2)` block applications.
The gain uses stored depth `L` for every block write and every message.
The one-pass energy estimate above counts each stored block once.
The gradient propagates through the saved prelude, the message RMSNorm
and every use of a shared middle-layer weight.

In Lean, `CapriMini.Replay.fast 3 256 11 3000` configures the original
square FFN with three passes. `CapriMini.Projected.fast 64 256 11 3000 3`
sets inner width 64 and the same pass budget independently. A pass budget
of one gives the sequential model used by the native commands and the
reported width comparison.
[Replay topology](../../src/Transformer/Rotate90/CapriMini/Replay.lean) ·
[Square FFN training](../../src/Transformer/Rotate90/CapriMini/ReplayTraining.lean) ·
[Projected FFN training](../../src/Transformer/Rotate90/CapriMini/ProjectedTraining.lean)

#### N-Hop Lookup with a read-only table

This adapts the [synthetic N-Hop task](../../stress_tests_for_gpt.md#n-hop-lookup)
to capri-mini's 97-symbol vocabulary. A question supplies a starting key
and one freshly shuffled permutation for each of its `N` hops. The target
is the symbol reached by composing all `N` lookups. The model predicts
one of the 97 symbols with its tied classifier. Use at least three
stored layers so the middle stack has a block.

The model receives the starting key and a point-read interface. At pass
`t` it reads only entry `T[t][key]`. The first key is the supplied start.
For every later pass, the tied readout of the preceding middle state
predicts the key, with ties going to the smallest token. The exact
composition is kept in the label and the diagnostic scorer.

```text
gain = 1 / sqrt(2 * L)
prelude = block(1, E[start])
previous = none
for t = 0, …, middlePasses - 1:
    key = start if previous is none else decode(previous)
    value = read(t, key)
    x = prelude + gain * J(E[value])
    for layer = 2, …, L - 1:
        if previous exists:
            x = x + gain * RMSNorm(previous)
        x = block(layer, x)
    previous = x
prediction = decode(block(L, previous))

decode(x) = argmax(RMSNorm(x) @ E.T)
```

Choose the pass budget independently of the target hop count. At `P < N`
the score still uses the `N`-hop target. Reads after the last table
return the supplied key, so extra passes introduce no new table entries.
Report exact final-symbol accuracy by hop count on the same sampled
questions and weights across pass budgets. The ideal routing control
uses each retrieved value as the next key. The paired two-hop examples
have the same first value and different final symbols. Lean checks that
one pass produces identical logits for any such pair.

[Seeded questions, labels and score](../../src/Transformer/Rotate90/CapriMini/LookupData.lean) ·
[Square and projected model evaluators](../../src/Transformer/Rotate90/CapriMini/Lookup.lean)

##### Native W32 benchmark

`capri-nhop` runs the square mask-92 model in Rust FP64 on CPU. The
three-layer experiment repeats only layer 2. It starts from
`embedding-he` and trains on fresh questions with one to five hops
sampled uniformly, in minibatches of 64. Teacher forcing supplies the
correct key during training. The loss is final-answer cross-entropy
plus mean cross-entropy over the middle readouts. AdamW uses WSD with
peak rate `0.01`, betas `(0.9, 0.95)`, and decay `1e-4`.

Evaluation uses the model's own keys and 512 fresh questions at each
length from one through ten. The cohort is shared across model seeds
and budgets. Each checkpoint is scored at every combination of true
hop count and pass budget in that range. The oracle control applies
the same number of reads with exact key propagation.
The run writes `settings.txt`, `scores.csv`, `training.csv` and the
final little-endian parameter array `weights.f64` into a new directory.
`validation.csv` records exact accuracy with passes equal to hops
at initialization, every 200 updates and at the budget. It uses a
separate 256-question cohort at each length.

With the 2,000-update budget, W32 solved all one-hop questions and
129, 85 and 170 of 512 ten-hop questions at seeds 11, 17 and 23.
With 8,000 updates, each seed solved all 512 test questions at every
length from one through ten when passes equaled hops.

On the 8,000-update schedules, ten-hop validation accuracy was
95–123 out of 256 at update 2,000. Every seed reached 256/256 by
update 3,200 and retained that score at all later evaluations.
The shorter WSD run has its own cooldown. The curve from the longer
schedule shows the growth through and beyond update 2,000.

For the ten-hop test, the same final checkpoints scored 5/512 with
one pass, 8/512 with five passes, 5/512 with nine passes, and
512/512 with ten. Each of these counts matched the exact-key control.
The plot command writes `validation-accuracy.png` for one, five and ten
hops. Its vertical guide marks update 2,000.

```sh
mkdir -p experiments/rotate90_analytic/runs
out=$(mktemp -d "$PWD/experiments/rotate90_analytic/runs/capri-nhop.XXXXXXXX")
for budget in 2000 8000; do
    for seed in 11 17 23; do
        ./experiments/rotate90_analytic/sweep.sh capri-nhop "$seed" "$budget" "$out/cap$budget-seed$seed" 3
    done
done
gnuplot -c experiments/rotate90_analytic/plot_nhop.gp "$out"
```

##### Scale by stored or executed depth

The three-layer W32 square ReLU model has one replayed block. For stored
depth `L` and `P` middle passes it executes `M = 2 + P * (L - 2)` blocks.
Let `g_stored = 1/sqrt(2*L)` and `g_executed = 1/sqrt(2*M)`. A positive
pass count of one gives the same gain in both rules. At ten passes and
three stored layers, the executed-depth gain is half the stored-depth
gain.

| Scale depth | FFN residual writes | Retrieved row and previous-pass message |
| --- | --- | --- |
| `stored` | `g_stored` | `g_stored` |
| `executed` | `g_executed` | `g_executed` |
| `executed-writes` | `g_executed` | `g_stored` |

The final optional argument to `capri-nhop` selects the rule and defaults
to `stored`. The FFN gain applies to every application, including the
first and last layers. The injected gain multiplies both the rotated
retrieved embedding and the normalized message from the previous pass.
The forward and reverse passes use the same pair of gains. In training
`P` equals the question's hop count. In evaluation it equals the pass
budget set for the model.

Each paired run uses the same starting weights, fresh minibatches,
held-out cohorts and WSD parameters for its seed and budget. Training
samples one to five hops. The table shows exact counts on 512 fresh
ten-hop questions with ten passes. Evaluation uses the model's own keys.
Each budget has its own WSD schedule and starts from the same seed.

| Updates | Scale depth | Seed 11 | Seed 17 | Seed 23 |
| ---: | --- | ---: | ---: | ---: |
| 8,000 | stored | 512 | 512 | 512 |
| 8,000 | executed | 17 | 11 | 9 |
| 8,000 | executed-writes | 498 | 499 | 504 |
| 32,000 | stored | 512 | 512 | 512 |
| 32,000 | executed | 161 | 112 | 173 |
| 32,000 | executed-writes | 512 | 512 | 512 |
| 64,000 | executed | 272 | 224 | 277 |

At the 32,000-update budget, the stored-depth runs maintained perfect
ten-hop validation accuracy from updates 3,000–4,000. The FFN-only runs
maintained it from updates 12,600–18,000. Under the shared executed-depth
gain, all seeds scored 512/512 at five and six hops, with a drop to
112–173/512 at ten. With FFN scaling held fixed, the reduction at the two
injection sites produced the gap between the executed-depth variants.
The 64,000-update follow-up tested the shared executed-depth gain.
Its ten-hop test accuracy reached 43.75–54.10%. The mean ten-hop
validation accuracy of each seed improved by less than half a percentage
point between its last two 4,000-update windows.
The plots show ten-hop validation accuracy recorded every 200 updates.

```sh
cd experiments/rotate90_analytic
cargo build --release --locked --offline
mkdir -p runs
out=$(mktemp -d "$PWD/runs/capri-nhop-scale-depth.XXXXXXXX")
for budget in 8000 32000 64000; do
    base="$out"
    if [ "$budget" -gt 8000 ]; then base="$out/cap$budget"; fi
    mkdir -p "$base"
    for seed in 11 17 23; do
        for rule in stored executed executed-writes; do
            if [ "$budget" -eq 64000 ] && [ "$rule" != executed ]; then continue; fi
            target/release/rotate90-analytic capri-nhop "$seed" "$budget" "$base/$rule-seed$seed" 3 "$rule"
        done
    done
done
gnuplot -c plot_nhop_scale.gp "$out" 8000
gnuplot -c plot_nhop_scale.gp "$out/cap32000" 32000
gnuplot -c plot_nhop_scale.gp "$out/cap64000" 64000 executed
```

##### Capri on the same point-read task

This comparison uses the [Capri block](../capri/README.md#block) at one
token position. The sole visible key has SSMax weight one in every head.
Its position index is zero, so LeRoPE's rotation is the identity. The
[Lean reduction](../../src/Transformer/Capri/Block.lean) derives the
attention output `(x @ Wv) @ Wo` for any query and one visible row `x`.
The native `capri` arm applies that exact specialization as
`x + g * ((x @ Wv) @ Wo)` before the same square mask-92 FFN. The query,
key and position parameters have zero effect in this setting.

Both arms use FP64 on CPU, W32, three stored layers and fixed gain
`1/sqrt(6)`. The starting embeddings and FFNs, batches, held-out
questions, teacher-forcing loss and 8,000-update WSD schedule are paired
by seed. Each Capri layer adds a value matrix and an output matrix
initialized with standard deviation 0.02 from a separate seeded stream.
The Capri checkpoint appends the row-major value and output matrices
of each layer to the shared-table and FFN layout. Its active parameter
count is 12,320, compared with 6,176 for capri-mini.

At 8,000 updates both models score 512/512 on every test length from one
to ten when passes equal hops, at all three seeds. The table gives
the first measured update from which the 256 ten-hop validation answers
stay perfect through the end of the run.

| Model | Seed 11 | Seed 17 | Seed 23 |
| --- | ---: | ---: | ---: |
| capri-mini | 3,200 | 3,000 | 3,200 |
| Capri at one position | 600 | 600 | 600 |

Capri's five-pass and ten-pass accuracies on the ten-hop test are
8/512 and 512/512 at each seed, matching the exact-path control. The
convergence comparison measures the added value and output projections
under the point-read protocol. A test of position-dependent attention
needs multiple visible key positions.

```sh
cd experiments/rotate90_analytic
cargo build --release --locked --offline
mkdir -p runs
out=$(mktemp -d "$PWD/runs/capri-single-position-nhop.XXXXXXXX")
for seed in 11 17 23; do
    for block in mini capri; do
        target/release/rotate90-analytic capri-nhop "$seed" 8000 "$out/$block-seed$seed" 3 stored "$block"
    done
done
gnuplot -c plot_nhop_capri.gp "$out"
```

### capri-mini minibatch SGD

This run measures held-out recovery of modular division with a constant
learning rate and plain minibatch SGD. Each update subtracts the rate times
the mean cross-entropy gradient for the batch from the tied embeddings
and each FFN matrix. The seed-11 split uses 4,656 training equations
and 4,656 held-out equations with nonzero denominators modulo 97.
Each shuffled training epoch has nine batches of 512 and one of 48.
The run scores the full held-out split after each update and stops at the
first perfect score, at a nonfinite loss, or at the update cap.

Run from the experiment directory.

```sh
cargo run --release --locked -- capri-sgd 16 11 20000 \
    runs/capri-sgd-w32-depth16-seed11-cap20000-mask92-lr0.1 0.1
```

At depth 16 and a constant rate of 0.1, held-out accuracy went from
77/4,656 at initialization to 1,191/4,656 (25.58%) at the 20,000-update
cap. The peak was 1,198/4,656 (25.73%) at update 19,977. Held-out mean
cross-entropy fell from 5.5805 to 2.0169.

Double both dimensions to W64 and 32 layers, keeping the mask, seed,
batch order, rate, and cap. The widened stack has 137,280 weights,
with Gaussian variance `2/64` at initialization. The layer-by-layer
GPU engine rounds the forward product operands to BF16 and multiplies
them with FP32 SGEMM. Backward products use the unrounded FP32 operands.
The full held-out split is scored at initialization, every 100 updates,
and at the cap.

```sh
cargo run --release --locked -- capri-sgd 32 11 20000 \
    runs/capri-sgd-w64-depth32-seed11-cap20000-mask92-lr0.1 0.1 64
```

W64 reached 1,926/4,656 (41.37%) at the cap, up 15.79 percentage
points from W32. It scored 96/4,656 at update 12,000 and 1,348/4,656
at update 15,000. Its best measured accuracy was 1,995/4,656 (42.85%)
at update 19,800. The final held-out mean cross-entropy was 1.6594.

Extend the W64 run at the same rate with a 100,000-update cap. Start
from seed 11 to replay the original update sequence, since the
20,000-update run saved weights from its best evaluation at step 19,800.

```sh
cargo run --release --locked -- capri-sgd 32 11 100000 \
    runs/capri-sgd-w64-depth32-seed11-cap100000-mask92-lr0.1 0.1 64
```

All 201 held-out scores and losses through update 20,000 matched the
shorter run exactly. Accuracy rose to 3,295/4,656 (70.77%) at update
50,000 and 3,432/4,656 (73.71%) at update 75,000. The final update was
also the best measured one, at 3,492/4,656 (75.00%), with held-out
mean cross-entropy of 0.8467.

Repeat with a fixed learning rate of 0.05, starting from the same seed
and using the same minibatch order and scoring times.

```sh
cargo run --release --locked -- capri-sgd 32 11 100000 \
    runs/capri-sgd-w64-depth32-seed11-cap100000-mask92-lr0.05 0.05 64
```

At rate 0.05, accuracy was 2,146/4,656 (46.09%) at update 50,000
and 2,605/4,656 (55.95%) at update 100,000. The peak was 2,615/4,656
(56.16%) at update 98,300. Final held-out mean cross-entropy was
1.6587. At the same budget, rate 0.1 led by 19.05 percentage points.

### capri-mini AdamW WSD

The experiment asks how capri-mini trains with AdamW using a linear warmup, a
stable learning rate and a cosine decay to zero. AdamW uses `beta1 = 0.9`,
`beta2 = 0.95`, epsilon `1e-8`, peak learning rate `0.1` and decoupled
weight decay `0.0001` for both the embeddings and the FFN matrices.
Warmup takes the first 2% of the update budget and cosine decay the last 20%.
Phase lengths round down to whole updates, with at least one warmup update.
With the default 3,000 updates, the rate reaches 0.1 at update 60, stays
there through update 2,400, reaches 0.05 at update 2,700 and is zero at
update 3,000. Evaluation records the first perfect held-out score and
training continues through the budget unless a nonfinite loss occurs.

```sh
./experiments/rotate90_analytic/sweep.sh capri-wsd 256 11 3000
```

The default output path under this experiment is
`runs/capri-wsd-w32-depth<LAYERS>-seed<SEED>-cap<MAX_UPDATES>-mask92`.
Pass a peak learning rate and a shared weight decay after the budget to
override 0.1 and 0.0001. With explicit settings, the directory gains a
`-lr<PEAK_LR>-wd<WEIGHT_DECAY>` suffix.

At depth 256 and seed 11, both runs used mask 92, the same initialization
and a cap of 3,000 updates.

| AdamW profile | First ≥99% | First 100% | Final update | Final correct |
| --- | ---: | ---: | ---: | ---: |
| Fast | 406 | 917 | 917 | 4,656/4,656 |
| WSD | 348 | 2,639 | 3,000 | 4,656/4,656 |

WSD reached 99% in fewer updates and first reached 100% during cosine
decay. It scored 100% at every evaluation from update 2,653 to 3,000,
ending with a held-out cross-entropy of 0.000034737. The comparison changes
the learning-rate schedule and `beta2` together.

#### Peak learning rate and weight decay

Screen peak rates 0.03, 0.06, 0.1 and 0.16 against decay values 0, 0.0001,
0.003 and 0.03. Keep depth 256, seed 11, the 3,000-update budget and all
other WSD settings fixed. Reuse the reference run for (0.1, 0.0001).

```sh
for lr in 0.03 0.06 0.1 0.16; do
    for wd in 0 0.0001 0.003 0.03; do
        if [[ $lr == 0.1 && $wd == 0.0001 ]]; then
            ./experiments/rotate90_analytic/sweep.sh capri-wsd 256 11 3000
        else
            ./experiments/rotate90_analytic/sweep.sh capri-wsd 256 11 3000 "$lr" "$wd"
        fi
    done
done
```

Each cell is the first update with a perfect held-out score on seed 11.
A dagger marks runs that reached 100% and finished below it. An em dash
marks a run that never reached 100%.

| Peak LR | WD 0 | WD 0.0001 | WD 0.003 | WD 0.03 |
| ---: | ---: | ---: | ---: | ---: |
| 0.03 | 661† | 768 | 678† | 2,735 |
| 0.06 | 1,449 | 2,100† | 2,691 | 2,772 |
| 0.1 | 2,803 | 2,639 | 2,108† | 2,617 |
| 0.16 | — | 2,652 | 2,748† | 2,713 |

The earliest 99% came at update 307 with (0.1, 0.003). At peak LR 0.03,
using WD 0.0001 gave the earliest first 100% among the runs that ended
at 100%. It stayed at 100% from update 2,553. The run without decay
first reached 100% 107 updates earlier and ended with three errors.

At WD 0.0001 on seed 11, peak LR 0.015 first reached 100% at update
1,549 and ended with three errors. Peak LR 0.02 first reached 100% at
update 727 and stayed at 100% from update 2,722. Compare the latter and
three configurations from the grid against the WSD reference on seeds
17 and 23.

```sh
for lr in 0.015 0.02; do
    ./experiments/rotate90_analytic/sweep.sh capri-wsd 256 11 3000 "$lr" 0.0001
done
for seed in 17 23; do
    ./experiments/rotate90_analytic/sweep.sh capri-wsd 256 "$seed" 3000 0.02 0.0001
    ./experiments/rotate90_analytic/sweep.sh capri-wsd 256 "$seed" 3000 0.03 0
    ./experiments/rotate90_analytic/sweep.sh capri-wsd 256 "$seed" 3000 0.03 0.0001
    ./experiments/rotate90_analytic/sweep.sh capri-wsd 256 "$seed" 3000 0.06 0
    ./experiments/rotate90_analytic/sweep.sh capri-wsd 256 "$seed" 3000
done
```

| Peak LR | WD | First 100%, seed 11 | Seed 17 | Seed 23 | Ended at 100% |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.02 | 0.0001 | 727 | 2,533 | 1,056 | 3/3 |
| 0.03 | 0 | 661† | 1,268† | — | 0/3 |
| 0.03 | 0.0001 | 768 | 2,543† | 1,006† | 1/3 |
| 0.06 | 0 | 1,449 | 852† | 2,704 | 2/3 |
| 0.1 | 0.0001 | 2,639 | — | 2,770 | 2/3 |

Peak LR 0.02 and WD 0.0001 was the only configuration in the three-seed
comparison to finish at 100% on all three seeds. It first reached
99% at updates 529, 982 and 767 and stayed at 100% from updates
2,722, 2,826 and 2,663, respectively.

#### Width and depth

Append an even width from 2 to 32 to the explicit WSD optimizer settings.
At width `d` and depth `L`, the tied embeddings and independent FFN
matrices contain `97*d + L*d*d` trainable scalars. Both groups start
with Gaussian variance `2/d`. The pairwise quarter-turn, mask 92,
ReLU and multiplier `1/sqrt(2*L)` apply at each shape.

```sh
./experiments/rotate90_analytic/sweep.sh capri-wsd 8 11 3000 0.06 0.0001 16
```

The GPU uses the same W32 tensor-core tiles at narrower widths. Inactive
channels and weights stay zero, and RMSNorm divides by the active width.
Saved `best.f32` weights are compact, with the `97 × d` table followed by
the `L` row-major `d × d` matrices.

The compression search used seed 11, 3,000 updates and the same WSD and
held-out split as the optimizer sweep. The following rows are Cartesian
products of their width, depth, peak rate and decay values.

| Width | Depth | Peak LR | WD |
| --- | --- | --- | --- |
| 32 | 2, 4, 8, 16, 32, 64, 128 | 0.02, 0.04, 0.08 | 0.0001 |
| 8, 16, 24 | 4, 8, 16, 32, 64 | 0.03, 0.06, 0.1 | 0.0001 |
| 12, 14, 18, 20, 22 | 8 | 0.04, 0.06, 0.09 | 0.0001 |
| 12 | 12, 24, 48 | 0.04, 0.06, 0.09 | 0.0001 |
| 16 | 6, 10 | 0.04, 0.06, 0.08 | 0.0001 |
| 16 | 8 | 0.045, 0.05, 0.06, 0.075 | 0, 0.0001, 0.003, 0.03 |
| 24 | 8 | 0.03 | 0, 0.003, 0.03 |
| 32 | 4 | 0.08 | 0, 0.003, 0.03 |
| 32 | 2, 3 | 0.04, 0.05, 0.06 | 0.0001, 0.003, 0.03 |
| 10 | 8, 12, 16, 24 | 0.06, 0.09, 0.12 | 0.0001 |
| 12 | 8 | 0.05, 0.06, 0.075, 0.09 | 0, 0.001, 0.003, 0.01 |
| 12 | 12 | 0.09 | 0, 0.003, 0.03 |

Timing uses the per-update CUDA event clock in `curve.csv`, including
held-out evaluation and excluding build and initialization. Each run
trains one model at a time on an RTX 3050 Laptop GPU.

The union contains 165 configurations. Of these, 31 had at most 36,000
parameters and finished at 100% on seed 11. Repeat those on seeds 17 and
23 with the same settings. The four configurations that finished at
100% on all three seeds then run on fresh seeds 29, 37 and 41.
The reference is W32, depth 256, peak LR 0.02 and WD 0.0001,
timed again with the same executable.

| Width × depth | Parameters | Peak LR | WD | Final 100%, seeds 11/17/23 | Final 100%, seeds 29/37/41 | Median seconds to first 100%, seeds 11/17/23 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 × 8 | 3,600 | 0.075 | 0 | 3/3 | 0/3 | 0.456 |
| 32 × 2 | 5,152 | 0.05 | 0.003 | 3/3 | 0/3 | 0.186 |
| 32 × 8 | 11,296 | 0.08 | 0.0001 | 3/3 | 1/3 | 0.508 |
| 32 × 32 | 35,872 | 0.04 | 0.0001 | 3/3 | 2/3 | 0.481 |
| 32 × 256 | 265,248 | 0.02 | 0.0001 | 3/3 | 1/3 | 3.023 |

The 3,600- and 5,152-parameter configurations each reached 100% on the
first three seeds and stayed below 100% on the three fresh seeds.
W32 at depth 32 finished at 100% on five of six seeds. The reference
reached 100% at least once on all six and finished there on four.

To tune against the failure on seed 41, screen W32 at depths 16, 24,
32 and 48 with peak rates 0.03, 0.035, 0.04 and 0.05 and decay 0.0001
and 0.001. Also screen W28 at depths 24 and 32 with peak rates 0.04
and 0.06 and decay 0.0001. Of the 36 configurations, 26 finished
at 100%. Repeat those in seed order 17, 23, 29, 37 and 11, stopping
the confirmation at the first run that ends below 100%.

Nine configurations finished at 100% on all six seeds. Six of them
were W32 at depth 24. Within this round, the smallest shape that finished
at 100% on all six seeds and the fastest configuration by median time
to first 100% were both W32 at depth 24 with peak LR 0.05 and WD 0.001.
Its 27,680 parameters are 9.58 times fewer than the reference's. Across
the same six seeds, the median time to first 100% was 0.255 s versus
3.696 s, and the median time for the full budget was 1.103 s versus
8.556 s. All six seeds participated in this round of tuning.

```sh
for seed in 11 17 23 29 37 41; do
    ./experiments/rotate90_analytic/sweep.sh capri-wsd 24 "$seed" 3000 0.05 0.001
done
```

#### AdamW schedules for compact models

`capri-adamw WIDTH DEPTH SEED CAP DIRECTORY SCHEDULE BETA1 BETA2 EPSILON
PEAK_LR WEIGHT_DECAY [EMBEDDING_DECAY] [--training-seed SEED] [--train-rows ROWS]` uses the same mask-92 model as
`capri-wsd`. `constant` starts at the requested rate.
`warmup-constant`, `cosine` and `wsd` start with a 2% linear warmup.
`cosine` decays to zero over the rest of the budget. `wsd` holds the
rate through 80% of the budget and then decays to zero. `flat-cosine`
uses that same decay after starting at the peak rate. The optional
embedding decay replaces the shared decay for the tied embeddings.

`wsd-polish:PREFIX:RATIO` runs WSD over the prefix budget, then
continues with a constant learning rate of peak rate times the ratio.
It carries the weights and both AdamW moments into the low-rate phase.
The optional training seed selects the initialization and minibatch
shuffle. The positional seed continues to select the data split.
`--train-rows` keeps a prefix of the shuffled training half and
continues to evaluate the original held-out half. The training subset
size is a multiple of four, as required by the training kernel.

The first screen used W16 × 8, W12 × 8 and W12 × 12 on seed 29.
Each shape ran 3,000 updates with zero decay and epsilon 1e-8.
Cross `cosine`, `constant`, `warmup-constant` and `wsd` with rates
0.025, 0.05, 0.075 and 0.12 and moment pairs (0.9, 0.95),
(0.9, 0.99) and (0.95, 0.98).

The W16 × 8 follow-up screened `constant` and `flat-cosine` on seeds
29, 37 and 41 at rates 0.1, 0.12, 0.15 and 0.2 with moments
(0.9, 0.99), epsilon 1e-8 and zero decay. At rate 0.12, vary the first
moment to 0.8 or 0.95, or the second to 0.98 or 0.995. At the same
rate with `flat-cosine`, also try epsilon 1e-4 or FFN decay 0.003
or 0.01 with embedding decay zero.

The W12 follow-up used depths 8, 12 and 16 on seed 29, with 6,000
updates, moments (0.9, 0.99), schedules `wsd` and `flat-cosine`,
and rates 0.09, 0.12 and 0.18. For each, use epsilon 1e-8 with
decay zero or FFN-only decay 0.003, or epsilon 1e-4 with decay zero.
At W12 × 12 with WSD and rate 0.12, also test epsilon 5e-5 and
2e-4 with zero decay, and epsilon 1e-4 with decay 0.001 or 0.003
applied either to both groups or to FFN only.

For W16 × 8 on seed 37, extend the budget to 6,000 to test rates
0.01, 0.02, 0.04 and 0.08 with `cosine`, `constant` and
`flat-cosine`. Keep decay zero and use epsilon 1e-8, with moment
pairs (0.9, 0.99), (0.65, 0.995) and (0.95, 0.999).
Also test `flat-cosine` with epsilon 1e-3, moments (0.9, 0.99)
and rates 0.08 and 0.12.

At W16 × 8, constant rate 0.12, moments (0.9, 0.99), epsilon 1e-8
and zero decay finished at 100% on two of six seeds. The first perfect
updates were 1,908 on seed 23 and 1,104 on seed 29. On seed 37, the
highest peak across the trials was 4,121 out of 4,656, with
`flat-cosine`, rate 0.08, epsilon 1e-3 and 6,000 updates.

At W12 × 12, WSD with rate 0.12, moments (0.9, 0.99), epsilon 1e-4,
FFN decay 0.001 and embedding decay zero finished at 100% on seed
29 in 6,000 updates. It first hit 100% at update 3,349 (0.807 s).
The same settings finished below 100% on the other five seeds.

For W12 × 16, the initial `flat-cosine` run with rate 0.18, moments
(0.9, 0.99), epsilon 1e-4 and zero decay hit 100% on four of six
seeds. Rerun its two misses (11 and 23) with rates 0.15, 0.16, 0.20
and 0.22. At the original rate, vary epsilon to 5e-5 or 2e-4,
the second moment to 0.98 or 0.995, or FFN decay to 0.001 or 0.003.
Rates 0.15, 0.18 with second moment 0.98, and 0.18 with FFN decay
0.001 hit 100% on both seeds and were repeated on 17, 29, 37 and 41.

The following table compares the two rate-0.18 settings with moments
(0.9, 0.99) and epsilon 1e-4. The learning rate peaks at the first
update and decays to zero after update 4,800. Embedding decay is zero.
Each cell shows the first 100% update. A dagger marks a final score
below 100%.

| Seed | FFN WD 0 | FFN WD 0.001 |
| ---: | ---: | ---: |
| 11 | — | 1,136 |
| 17 | 1,488 | — |
| 23 | — | 1,709 |
| 29 | 4,232† | — |
| 37 | 4,165† | 4,766 |
| 41 | 1,818 | 1,709 |
| 43 | 1,692 | — |
| 47 | — | — |
| 53 | — | — |

The 3,468-parameter model hit 100% on six of six tuning seeds with
at least one of the two decay settings. With that pair fixed, it hit
100% on one of the three fresh seeds. Across the nine seeds, the
best checkpoint from either setting is perfect on seven and one of
the runs ends at 100% on six. A successful run's first perfect
checkpoint takes 0.324–1.355 s with W12 × 16.

```sh
for seed in 11 17 23 29 37 41 43 47 53; do
    for wd in 0 0.001; do
        out="experiments/rotate90_analytic/runs/capri-compact-adamw/w12-d16-s$seed-n6000/flat-cosine-lr0.18-b10.9-b20.99-eps1e-4-wd$wd-wde0"
        ./experiments/rotate90_analytic/sweep.sh capri-adamw 12 16 "$seed" 6000 "$out" \
            flat-cosine 0.9 0.99 1e-4 0.18 "$wd" 0
    done
done
```

#### W12 × 8 terminal stability

The 2,316-parameter model uses the existing He initialization, mask 92
and BF16 forward products. Evaluate all 4,656 held-out rows after
every update. Record how many consecutive perfect evaluations end
the curve as well as the first perfect update.

On split 11, repeat WSD for 3,000 updates at peak LR 0.06 and 0.09,
decay 0.0001 in both groups, beta1 0.9, beta2 0.95 and epsilon 1e-8.
Continue to step 9,000 at 1%, 3%, 5%, 10% or 20% of the peak rate.
The first 3,000 accuracy and loss records are identical to the
original curves. The additional updates lower the loss and leave
errors at the endpoint at all tested rates.

Plain WSD at rates 0.06, 0.09 and 0.12 over 6,000 and 12,000 updates
gives a perfect endpoint on split 11 at LR 0.12 and 6,000 updates.
The same settings finish at 100% on split 17. On split 29, also
test zero decay with beta2 0.99, rates 0.09, 0.12, 0.15 and 0.18,
epsilon 1e-8 or 1e-4, and 12,000 updates. Extending the LR 0.18,
epsilon 1e-8 run to 24,000 gives the first perfect endpoint on
this split.

| Split seed | Peak LR | Beta2 | Decay in both groups | Updates | First 100% | Consecutive 100% at end |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 0.12 | 0.95 | 0.0001 | 6,000 | 2,669 | 354 |
| 17 | 0.12 | 0.95 | 0.0001 | 6,000 | 1,926 | 301 |
| 29 | 0.18 | 0.99 | 0 | 24,000 | 18,456 | 488 |

After the short WSD profile, train for another 3,000 updates at
LR 0.0006. All three runs below preserve 100% throughout the
extension.

| Split seed | Training seed | First 100% | Consecutive 100% at step 9,000 |
| ---: | ---: | ---: | ---: |
| 11 | 11 | 2,669 | 3,354 |
| 17 | 17 | 1,926 | 3,301 |
| 61 | 103 | 3,898 | 3,557 |

```sh
out=experiments/rotate90_analytic/runs/capri-w12x8-stability/s11-n9000/wsd-polish-6000-0.005-lr0.12-b20.95-eps1e-8-wd0.0001-wde0.0001
./experiments/rotate90_analytic/sweep.sh capri-adamw 12 8 11 9000 "$out" \
    wsd-polish:6000:0.005 0.9 0.95 1e-8 0.12 0.0001
```

On split 17, continuation at LR 0.0018 ends with ten consecutive
perfect evaluations. On split 29, extending the long profile by
3,000 updates at LR 0.0009 or 0.0027 also gives a perfect endpoint,
with 21 and 87 consecutive perfect evaluations, respectively.

The short WSD profile is the 6,000-update, LR 0.12, decay 0.0001
row in the table. The long profile is the 24,000-update, LR 0.18,
zero-decay row. Both use beta1 0.9 and epsilon 1e-8. Run these on
split seeds 11, 17, 23, 29, 37, 41, 43, 47 and 53. Sharing training
seed 11 across the short runs gives a perfect endpoint on split 11.

The bounded retry check accepts a run only if all of its final 100
held-out evaluations are perfect. Preserve the split and try the
short profile with its linked seed, then with training seeds 11,
101 and 103. If needed, try the long profile with its linked seed
and then with training seed 101. Run the same order on the nine
previous splits and three fresh splits (59, 61 and 67).
It succeeds on splits 11 and 17 with the linked short profile,
29 with the linked long profile and 61 with the short profile
and training seed 103. Retry acceptance uses the held-out scores.

On split 53, the short profile with training seed 11 hits 100%
at update 3,766. A constant continuation at LR 0.006 or 0.018
to update 18,000 ends with one error. Extending the LR 0.018
continuation to update 36,000 reaches a perfect endpoint with
185 consecutive perfect evaluations. The full run takes 6.200 s
on the GPU clock, with held-out evaluation included.

On splits 37, 47 and 53, compare six more 12,000-update profiles.
The first five use epsilon 1e-4 and embedding decay zero. Use
cosine with (LR, beta2, FFN decay) of (0.12, 0.99, 0.001) and
(0.18, 0.95, 0.003). Use WSD with (0.12, 0.95, 0.003),
(0.18, 0.99, 0.003) and (0.18, 0.99, 0.01). Also try flat-cosine
at LR 0.24, beta2 0.98, epsilon 1e-3 and zero decay. This last
profile reaches 100% on split 53 and ends with three mistakes.
The short profile on split 53 with training seed 11 and FFN decay
0.0003 also finishes below 100% with 12,000 updates.

Across the full search, stable endpoints are available on five
of the twelve tested splits. The fixed retry order gives stable
endpoints on four, including one of its three fresh splits.

#### Numerical W12 × 8 training in Lean

The [Lean executable](lean/Main.lean) trains the 2,316-weight capri-mini
in binary64 on CPU. It uses mask 92, He initialization, the same
SplitMix64 streams for split, initialization and batches, and AdamW
with peak LR 0.12, betas (0.9, 0.95), epsilon 1e-8, and decoupled
decay 0.0001 for both groups. Its reverse pass accumulates the
gradient of the shared embedding from the two operands and the
readout. The ReLU derivative at zero is zero.

From the repository root, run:

```sh
cd experiments/rotate90_analytic/lean
LAKE_ARTIFACT_CACHE=false lake build
LAKE_ARTIFACT_CACHE=false lake exe capri-train --check
LAKE_ARTIFACT_CACHE=false lake exe capri-train ../runs/capri-mini-lean-w12x8-seed11-cap6000 11 6000 100
```

The check compares split and sampler rows against the Rust data
source and compares the reverse pass against central differences.
The last three run arguments are the common split and training
seed, the WSD budget, and the scoring interval. The output contains
the periodic curve, the final scores and margins on both halves,
and the terminal weights in little-endian binary64, with the tied
table first and layer matrices in row-major order. The output
directory must be new.

Run the same 6,000-update schedule on seeds 11, 17, 29 and 61
with a held-out evaluation every 100 steps.

| Seed | First checked 100% | Final training correct | Final held-out correct | Held-out minimum logit gap |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 5,100 | 4,656 | 4,656 | 1.053990 |
| 17 | 5,300 | 4,656 | 4,654 | −2.230035 |
| 29 | | 1,924 | 1,243 | −1.989853 |
| 61 | | 1,939 | 1,235 | −1.459027 |

Seed 11 is correct on all 9,312 equations at the zero-rate endpoint,
with mean held-out cross-entropy 0.006268. Every sampled held-out
score from step 5,600 through 6,000 is perfect. The smallest logit
gap is for `25 / 83 = 19 (mod 97)`. The run takes 99.3 seconds on
CPU including evaluations. Seed 17 reaches perfect held-out
accuracy at a checked update and ends with two errors.

The executable is a numerical companion to the [real-arithmetic
trajectory](../../src/Transformer/Rotate90/CapriMini/Training.lean).
The [WSD limit theorem](../../src/Transformer/Grokking/FiniteRecovery/CapriMiniConvergence.lean)
reduces convergence of the seed-11 run to full-table correctness at update
6,000. It proves totality of the sampler and constancy of the weights
after the budget.

From the repository root, check the saved checkpoint with outward
dyadic arithmetic:

```sh
LAKE_ARTIFACT_CACHE=false lake build Transformer.Grokking.FiniteRecovery.CapriMiniCertificate
LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriMiniCheckpoint.lean \
  experiments/rotate90_analytic/runs/capri-mini-lean-w12x8-seed11-cap6000/terminal.f64
```

The checker decodes the binary64 weights as dyadic rationals and
evaluates the forward pass with 40 fractional bits. On seed 11
all 9,312 rows pass a lower logit-gap bound of one. Pass two
additional arguments, `START STOP`, to check a half-open range of
numerator-major table slots. After the range, an optional
`GAP_NUM GAP_DEN` selects a positive rational lower bound.
Append `RADIUS_BITS` after the gap to expand each coordinate by
2 to the negative `RADIUS_BITS` power on both sides.
The checker accepts one to four interleaved binary64 words per
coordinate and encloses their exact dyadic sum. It can evaluate logit
gaps directly using a single hidden coordinate in both terms. It
tries the layer-by-layer enclosure before composing signed differences.

The saved seed-11 binary64 checkpoint at update 6,000 also passes
a lower logit-gap bound of 1/2 on all 9,312 rows when each coordinate
is widened by 2⁻¹⁶ in both directions:

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniCheckpoint.lean \
  experiments/rotate90_analytic/runs/capri-mini-lean-w12x8-seed11-cap6000/terminal.f64 0 9312 1 2 16
```

The [soundness
theorem](../../src/Transformer/Grokking/FiniteRecovery/CapriMiniCertificate.lean)
shows that a passing box solves the real task for every weight vector
inside it. An enclosure of the real AdamW iterate at update 6,000
remains the missing premise for transferring this result to the seeded
training trajectory.

The checkpoint tool can generate a kernel proof of a single row using
the direct forward bounds. The proof checks each residual block, the
final normalization, and each competing logit separately. This example
selects row 2,482, which is `25 / 83 = 19 (mod 97)`, with the same
radius and gap as the full-table interval run.

```sh
out=experiments/rotate90_analytic/runs/capri-mini-lean-w12x8-seed11-cap6000
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniCheckpoint.lean \
  --emit-row-proof "$out/terminal.f64" 2482 2483 1 2 16 > "$out/row-2482.lean"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 "$out/row-2482.lean"
```

For this row the staged kernel check completed in 41 seconds at
3.1 GiB peak resident memory. Its proof uses only `propext`,
`Classical.choice`, and `Quot.sound`.

The [AdamW enclosure](../../src/Transformer/Rotate90/CapriMini/AdamWBounds.lean)
evaluates the first adaptive direction at the two gradient endpoints
and factors the shared gradient in subsequent updates. The
[bound for the actual gradient stream](../../src/Transformer/Grokking/FiniteRecovery/CapriMiniDirection.lean)
limits each corrected direction to magnitude 7/6. The
[centered RMSNorm formulas](../../src/Transformer/Rotate90/CapriMini/RMSBounds.lean)
and [softmax bounds](../../src/Transformer/Rotate90/CapriMini/SoftmaxBounds.lean)
retain common terms in the interval calculations.

The [initial-state enclosure](../../src/Transformer/Rotate90/CapriMini/InitialStateBounds.lean)
covers each coordinate of the exact seeded initialization at any
precision with at least 24 fractional bits. It uses a checked logarithm
for the Box–Muller radius and half-angle formulas for the 24-bit
dyadic angle. At 1,024 bits and above the logarithm checker repeatedly
takes square roots before evaluating a shorter Taylor series. It uses
extra precision during the root extraction and reconstruction. On the
first eight seed-11 draws at 32,768 bits, this reduced the logarithm
check from 41 seconds to 4.0 seconds and the maximum width from 196,617
to six grid units. The initializer computes the radius and angle once
per adjacent pair of weights and reuses the unit rotations and standard
deviation across pairs. It keeps 32 extra fractional bits until the final
rounding onto the replay grid. At 96 bits, the widest of the 2,316
seed-11 intervals fell from 3,598,872 grid units in `5fd8e5c5` to one.
All 2,316 intervals also fit within one grid unit at 768 bits.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniLogBench.lean 32768 8
```

The softmax enclosure evaluates exp with a checked tail
bound and retains the dependence between the numerator and its term
in the denominator. A common logit shift preserves these probabilities.
The exponential checker increases the number of halvings until both
endpoints fit the Taylor interval. A zero lower exponential bound still
gives a tight probability upper bound when the competitor sum has a
positive lower bound. Lean verifies that logits 0 and −350 at 96 bits
give the second class a probability upper bound of at most two grid units.
[Softmax bounds](../../src/Transformer/Rotate90/CapriMini/SoftmaxBounds.lean)

At 4,096 bits and above, the square-root checker starts Newton
iteration with a root of the leading digits and uses the lower
endpoint's root to estimate the upper one. The integer checks certify
the original floor roots, including when the estimate needs a fallback.
For 1,024 pairs at 32,768 bits, the benchmark took 1.00 second with
checked guesses and 6.33 seconds with ordinary integer roots.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniSqrtBench.lean
```

At 1,024 or more fractional bits the exponential checker uses additional
halvings to reduce the Taylor remainder. A finer working grid limits
rounding error in the subsequent squarings. Across 97 logits from 0 to −336,
the 32,768-bit prototype took 19.3 seconds compared with 126.6 seconds
for the ordinary Taylor evaluation. The maximum width fell from 95
to two grid units.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniExpBench.lean
```

At 1,024 or more fractional bits the gradient replay computes the
reference row's exponentials once. When the difference between an
actual and reference logit is small enough, a linear Taylor
enclosure bounds the exponential of that difference. Multiplying by
the reference enclosure gives the actual exponential. Other logits
use the ordinary range-reduced evaluator. The shared-reference
benchmark at 32,768 bits reduced the second exponential row from
5.4 seconds to 19 milliseconds, with three more grid units of
maximum interval width.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniExpBench.lean --shared-reference
```

The [root-variance recurrence](../../src/Transformer/Rotate90/CapriMini/VarianceBounds.lean)
agrees with the square root of the actual AdamW second buffer.

Evaluate the seed-11 initialization and all 512 rows of its first minibatch:

```sh
LAKE_ARTIFACT_CACHE=false lake build CapriMiniReplayCheckpoint
LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriMiniIntervals.lean 768 --first-batch
```

Before the initializer used extra fractional bits, the largest width among
the 2,316 seed-11 initial weight intervals at 768 bits was
4,332,611 grid units of 2⁻⁷⁶⁸. The largest probability interval in
the synthetic softmax example is 44 grid units. Across the 512 training
rows it is 72,876,486,945 grid units, less than 2⁻⁷³¹. The
[probability enclosure](../../src/Transformer/Rotate90/CapriMini/CertifiedSoftmax.lean)
composes the initialization and forward checker and uses the actual
first minibatch order from the seeded sampler.

Evaluate the gradient and the weights after the first AdamW update:

```sh
LAKE_ARTIFACT_CACHE=false lake build Transformer.Grokking.FiniteRecovery.CapriMiniFirstStep
LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriMiniIntervals.lean 192 --first-step
```

The largest of the 2,316 gradient widths is 12,034,638,917,202 grid
units of 2⁻¹⁹². The largest updated weight width is 2,827,742,809,073
grid units, less than 2⁻¹⁵⁰. The
[first-step soundness theorem](../../src/Transformer/Grokking/FiniteRecovery/CapriMiniFirstStep.lean)
identifies the computed intervals with the gradient and parameter
values in the exact seed-11 trajectory. The tied-table adjoint adds
the readout and both operand contributions, including when both
operands use the same row.

Replay the first four updates while retaining the sampled minibatches
and both AdamW buffers:

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake build Transformer.Grokking.FiniteRecovery.CapriMiniReplay Transformer.Grokking.FiniteRecovery.CapriMiniFirstStep
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniIntervals.lean 192 --replay 4
```

Pass a worker count after the update count to evaluate the row chunks
concurrently. The [chunked sum theorem](../../src/Transformer/Rotate90/CapriMini/ChunkedGradientBounds.lean)
shows that adding the dyadic subtotals before dividing by the batch
length gives exactly the same gradient intervals.

Within each chunk the replay adds the complete 2,316-coordinate row
gradient to a packed accumulator and releases the row frames. The
[packed sum theorem](../../src/Transformer/Rotate90/CapriMini/PackedGradientBounds.lean)
proves that the streamed and original sums agree at every coordinate,
including on a partial batch.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j6 -s 32768 --run scripts/CapriMiniIntervals.lean 96 --replay 1 6
```

The [replay theorem](../../src/Transformer/Grokking/FiniteRecovery/CapriMiniReplay.lean)
relates any successful prefix to the corresponding exact-real state.
It uses the actual epoch reshuffles and partial batches and retains
both uncorrected moments with rational bias-denominator bounds.
The same module proves `replayGradientStep_sound`, which verifies the
AdamW update from a separately checked enclosure of the scheduled batch
gradient. The gradient and optimizer checks can therefore use
separate kernel reductions.
The optimizer check can also use one reduction per parameter and its
two moment intervals before assembling the next replay state.
The rate is min(120, update)/1000 through update 4,800. The cooldown
bounds the cosine using neighboring dyadic angles and outward rounding.

The [shared RMS enclosure](../../src/Transformer/Rotate90/CapriMini/SharedNormalizationBounds.lean)
uses the raw dense product and the input mean square to bound the
normalized FFN branch. It intersects the resulting activation and
inverse RMS intervals with the direct bounds. The logit and gradient
calculations use the same block-frame checker.
The shared-scale checker at `7361b567` ran `96 --replay 4` in 439 seconds
on CPU with a maximum weight width of 1.01·10⁻¹⁰ at update 4.
The [centered RMS enclosure](../../src/Transformer/Rotate90/CapriMini/RMSCenteredBounds.lean)
also evaluates the normalized vector around its dyadic midpoint. Each
channel perturbation shares one coefficient with its contribution to
the normalization denominator. At 96 fractional bits, `96 --replay 2`
took 232 seconds and reduced the update-2 maximum weight width from
5,766,100,986,917 to 1,378,204,223,163 units of 2⁻⁹⁶.
The [target-centered readout](../../src/Transformer/Rotate90/CapriMini/ReadoutCenteredBounds.lean)
uses the softmax normalization to express the input cotangent as a
weighted sum of embedding differences. Intersecting the two readout
enclosures further reduced the same update-2 width to 1,369,856,941,762
units in 231 seconds.

The shared branch also centers the raw dense vector and the offset in
its RMS radicand. The real offset is ε times the input norm radicand.
Keeping its perturbation in the denominator correction lets the
checker tighten the raw branch activation before applying ReLU. At
96 fractional bits, `96 --replay 2` took 241 seconds and reached an
update-2 maximum weight width of 887,787,594,846 units of 2⁻⁹⁶,
1.54 times tighter than the preceding checker.

The [forward difference enclosure](../../src/Transformer/Rotate90/CapriMini/ForwardDifferenceBounds.lean)
propagates a reference activation through the center matrices. At each
block the signed secant matrix transports the tied input perturbation
and each preceding weight perturbation. The checker composes those
matrices before applying them to the source intervals. The logit and
adjoint calculations both use the resulting activation bounds. At
`9a839ef4`, `96 --replay 1` took 615 seconds and enclosed the first
update with a maximum weight width of 178,830,651 units of 2⁻⁹⁶.
Each training row uses one forward traversal. The final RMS frame
supplies the softmax, its readout cotangent, and the tied embedding
write during the reverse pass. At `37c2e6e5`, the same run took 378
seconds and produced the same update-1 maximum width.
With the paired dot product in `d53e60ff`, `96 --replay 2` reached the
same update-1 width in 260 seconds. It reached an update-2 width of
3,536,220,385 units of 2⁻⁹⁶ in 516 seconds.

The [terminal cotangent enclosure](../../src/Transformer/Rotate90/CapriMini/TerminalGradientRefinement.lean)
uses a common logit shift at the actual and reference activations.
A shared exponential slope contributes to both the numerator and the
denominator change in softmax. The checker combines the signed readout
and final RMSNorm matrices before applying each forward perturbation.
It also combines the two direct terms of each tied embedding offset
before applying that offset. At `cfba6f0e`, `96 --replay 2` enclosed
update 2 with a maximum weight width of 2,544,243,642 units of 2⁻⁹⁶
in 1,484 seconds.

The [residual cotangent enclosure](../../src/Transformer/Rotate90/CapriMini/BlockCotangentBounds.lean)
uses the same reference activation and reference matrix as the forward
pass. When the actual and reference ReLU masks agree, it combines the
two RMSNorm projections before applying the incoming cotangent, the
forward activation perturbations, and the matrix offsets. Each matrix
gradient entry also combines the two effects of each forward source
before multiplying by that source. The two transported matrices for each
source are computed once per block and reused across the matrix gradient.
The checker intersects these estimates with the direct intervals. When a forward step resets its
reference, earlier blocks continue with their direct cotangent bounds.
At `c60cb102`, the six-worker 96-bit replay enclosed update 1 with a
maximum weight width of 129,842,435 units of 2⁻⁹⁶ in 520 seconds.
At update 2 the maximum width was 610,181,501 units in 974 seconds.
It reached update 3 at 3,716,042,037 units in 1,430 seconds.

The reverse pass carries the signed dependence of the cotangent on the
activation back through each forward block. It combines this dependence
with the block's own activation dependence before applying either to an
input perturbation. It does the same for the preactivation cotangent used
in the matrix gradient. If the gate check fails, the next block can still
use the direct enclosure of the cotangent difference.
[Signed activation effect](../../src/Transformer/Rotate90/CapriMini/ActivationEffectBounds.lean)

The [centered AdamW step](../../src/Transformer/Rotate90/CapriMini/AdamWCenteredBounds.lean)
reuses the previous moments when evaluating the direction at a fixed
gradient near the middle of the interval. It factors the current
gradient perturbation and intersects the resulting parameter bounds
with the direct interval. With this change alone, the maximum width
at update 4 on a 192-bit grid was 9.43·10⁻³⁰. The direct scalar update
in `e84035d6` gave 4.65·10⁻²⁵ on the same grid.

The [block adjoint enclosure](../../src/Transformer/Rotate90/CapriMini/BlockAdjointCoefficientBounds.lean)
combines the skip and FFN coefficients and applies both RMSNorm
projections before multiplying by the upstream cotangent. It
stores the skip and FFN coefficients once per block and intersects
the resulting input bounds with the direct adjoint bounds.
The [stack adjoint enclosure](../../src/Transformer/Rotate90/CapriMini/StackAdjointBounds.lean)
also multiplies the signed matrices from each block to the readout.
It carries their shared inverse RMS factor separately and applies the
product to the terminal cotangent once. Dot products round after
accumulating all products on the squared dyadic grid. One sum accumulates
both endpoints. For ordered intervals with a fixed sign on either
operand, two corner products give the same extrema as all four.
The rounding step uses signed right shifts that Lean proves equivalent
to outward integer division.

At 4,096 fractional bits and above, the signed difference calculation
rounds transport coefficients outward to a 96-bit grid. Reference
values and the source differences stay on the full grid. Each dot
product between the grids rounds back onto the source grid. Lean
proves the resulting enclosures for the forward and reverse passes.
On the first three seed-11 minibatch rows at 4,096 bits, the total row
evaluation time fell from 29.0 seconds to 21.6 seconds compared with
`8d5c9c42`. Each row retained its measured maximum width in both the
table and the residual matrices.
[Mixed-precision dot products](../../src/Transformer/Rotate90/CapriMini/MixedDotProductBounds.lean)

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniDifferenceBench.lean
```

The [signed block adjoint](../../src/Transformer/Rotate90/CapriMini/BlockAdjointSecantBounds.lean)
combines the forward and reverse contributions from the current matrix
offset before bounding them. At 4,096 fractional bits, the same three
rows had 10–13% narrower maximum table-gradient intervals and 12–13%
narrower maximum block-gradient intervals than in `c36d321f`.

The [reverse matrix offsets](../../src/Transformer/Rotate90/CapriMini/BlockWeightOffsetBounds.lean)
carry the two signed maps for each downstream matrix through the
earlier blocks. Applied to the same three rows, this reduced the
maximum table intervals by a further 14–15% and the maximum block
intervals by 12–19% compared with `80d769c1`.
Storing the signed maps on a 28-bit grid and caching each full-grid
matrix offset reduced the measured row calculations from 43.4 to
37.0 seconds in total in the same comparison. The six measured maximum
widths increased by at most 63 units of 2⁻⁴⁰⁹⁶ compared with `0aecf105`.

The [tied readout offset](../../src/Transformer/Rotate90/CapriMini/ReadoutWeightOffsetBounds.lean)
composes the residual block adjoints with the same signed projection
before applying the offsets in the embedding table. On the same three
rows at 4,096 bits, this narrowed the maximum table-gradient intervals
by 57–81% and the maximum block-gradient intervals by 79–85% compared
with `532a761a`. The three row calculations took 45.1 seconds in total
with this change, up from 37.0 seconds.

The readout and block weight-offset enclosures keep the products of
their signed coefficients on the squared coefficient grid. They round
once after summing over the table rows or matrix entries. With 192 replay
bits and 16 gradient guard bits, the first scheduled rows at updates 0
and 1 had 1,171 and 1,176 narrower gradient intervals, respectively. All
2,316 intervals in each row were contained in their previous bounds.

The replay evaluates and averages the gradients on a grid with 16 extra
fractional bits. At 96 replay bits with the guarded initializer, the three
sampled rows' maximum table-gradient widths fell from 353,682–882,245
grid units to 496–817 after rounding for comparison. Their maximum
block-gradient widths fell from 109,220–135,600 grid units to 72–101.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniDifferenceBench.lean --guard
```

At the first update the replay encloses the direction as
`g / (|g| + epsilon)` and retains both uncorrected moments. On the
guarded 96-bit gradient from the first six seed-11 minibatch rows, this
reduced the maximum parameter width from 6,057,321,619 to 2,054 grid
units. It narrowed 2,186 parameter intervals and kept identical endpoints
for both moment buffers.

The optimizer consumes the minibatch gradient on its finer grid. It
keeps the parameters, both moment buffers and the AdamW history at
64 extra fractional bits between updates. The next minibatch uses a
weight enclosure rounded outward to the replay grid.
For the same six-row gradient at 96 bits, retaining the finer grid
reduced the widest first-update interval from 2,054 to 31 grid units.
In a two-update diagnostic using negative half of that gradient for
the second update, the maximum width fell from 41,802,617,458 grid
units to 3,522.

At 16,384 fractional bits and above, narrow intervals can also reuse
one corner product and compute the other from the endpoint differences.
The integer identity gives the same endpoints before rounding. In a
benchmark with 4,096 pairs of narrow intervals at 32,768 bits, this
reduced the product calculation from 1.28 seconds to 0.82 seconds.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 --run scripts/CapriMiniProductBench.lean
```

The block-by-block checker in `73fd79da` completed `96 --replay 4`
with a maximum weight width of 2.64·10⁻⁵ at update 4 in 287 seconds.
With the same arguments, the composed checker finished with a width
of 1.61·10⁻⁸ in 454 seconds of replay on CPU.

The command accepts up to 6,000 updates. The final update has rate
zero, so Lean proves that the exact weights at update 6,000 equal
those at update 5,999. The script uses the update-5,999 bounds to
check a positive logit gap on each of the 9,312 equations. The
[convergence theorem](../../src/Transformer/Grokking/FiniteRecovery/CapriMiniReplay.lean)
uses both the successful replay and the successful table check. The
full run still requires narrower enclosures through the training steps.

The native executable uses the same interval evaluator. On the
three-worker 96-bit run, the first update took 462 seconds and returned
a maximum weight width of 121,901,873 units of 2⁻⁹⁶, matching the
interpreted run.

```sh
systemd-run --user --scope --quiet -p MemoryMax=10000000000 -p MemorySwapMax=0 \
  env LAKE_ARTIFACT_CACHE=false LEAN_NUM_THREADS=3 lake build capri-intervals
systemd-run --user --scope --quiet -p MemoryMax=10000000000 -p MemorySwapMax=0 \
  env LEAN_NUM_THREADS=3 .lake/build/bin/capri-intervals 96 --replay 1 3
```

The history replay uses the same batches and WSD coefficients. It
propagates each gradient error jointly through the weight and both
AdamW moments, keeps the most recent terms, and encloses the older
terms by intervals. Lean proves the replay invariant and checks a
two-step scalar warmup example where carrying the history narrows
the weight enclosure. With 96 fractional bits and the persistent
optimizer grid, the first two seed-11 minibatches had maximum parameter
widths of 15 and 261 units of the weight grid, respectively.

```sh
systemd-run --user --scope --quiet -p MemoryMax=10000000000 -p MemorySwapMax=0 \
  env LEAN_NUM_THREADS=3 .lake/build/bin/capri-intervals 96 --replay-history 2 3
```

History replay can save the sampler, parameters, moment buffers and
signed AdamW history at the requested update. The target update remains
absolute when resuming. Each save publishes a new file after the
complete state has been written.

```sh
checkpoint_dir=experiments/rotate90_analytic/runs/capri-mini-lean-w12x8-seed11-cap6000/segments-192
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake build capri-intervals
LEAN_NUM_THREADS=3 prlimit --as=10000000000 -- .lake/build/bin/capri-intervals 192 \
  --replay-history 1 3 --save "$checkpoint_dir/update-1.jsonl"
LEAN_NUM_THREADS=3 prlimit --as=10000000000 -- .lake/build/bin/capri-intervals 192 \
  --replay-history 2 3 --resume "$checkpoint_dir/update-1.jsonl" --save "$checkpoint_dir/update-2.jsonl"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean --run \
  scripts/CapriMiniEmitReplayCheckpoint.lean 192 "$checkpoint_dir/update-1.jsonl" \
  > "$checkpoint_dir/Update1.lean"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean --run \
  scripts/CapriMiniDifferenceBench.lean --checkpoint 192 50 "$checkpoint_dir/update-1.jsonl"
```

The emitter writes Lean definitions of the saved state. The initial
sampler and coordinate checks combine with `replayHistoryStart_of_checks`.
After a checked direct optimizer step, `replayHistoryGradientStep_of_coordinates`
combines the coordinate checks for the signed history update.

For the kernel certificate, a proof of each segment's computation
extends the preceding state enclosure via `replayHistorySegment_sound`.
The canonical start has a closed enclosure proof `seed11InitialHistory_encloses`
at concrete supported precisions.
At update 5,999 the resulting enclosure and the checked terminal table
give convergence of the exact WSD run.
[Segment and endpoint proofs](../../src/Transformer/Grokking/FiniteRecovery/CapriMiniReplaySegment.lean)

The first minibatch certificate checks the seed-11 split and training
shuffles in windows of 128 draws. Lean extracts the minibatch positions
from the verified swaps and proves equality with `firstBatch`. Lean
checked all 13,966 draws in 22.46 seconds at 3.2 GiB peak resident memory
and reported only the standard axioms.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake build Transformer.Rotate90.CapriMini.InitialBatchTrace
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean --run \
  scripts/CapriMiniEmitShuffleTrace.lean --seed11 128 > "$checkpoint_dir/Seed11FirstBatch.lean"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 "$checkpoint_dir/Seed11FirstBatch.lean"
```

The forward trace checks each normalization frame and signed transport
for a scheduled training row. Its enclosure theorem uses the recorded
weight intervals as hypotheses about the real weights. At update zero,
`--initial-block` checks the input and first matrix against the actual
initializer and proves the first block enclosure without hypotheses.
For the first training row at 192 replay bits, the full forward trace
checked in 164 seconds at 5.8 GiB peak resident memory. The closed first
block proof checked in 153 seconds at 3.9 GiB.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake build capri-intervals
prlimit --as=10000000000 -- .lake/build/bin/capri-intervals 192 \
  --replay-history 0 --save "$checkpoint_dir/update-0.jsonl"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean --run \
  scripts/CapriMiniEmitForwardTrace.lean 192 "$checkpoint_dir/update-0.jsonl" 0 \
  > "$checkpoint_dir/ForwardRow750.lean"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 "$checkpoint_dir/ForwardRow750.lean"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean --run \
  scripts/CapriMiniEmitForwardTrace.lean --initial-block 192 "$checkpoint_dir/update-0.jsonl" 0 \
  > "$checkpoint_dir/InitialBlockRow750.lean"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 "$checkpoint_dir/InitialBlockRow750.lean"
```

The terminal trace imports the compiled forward trace. Its kernel
checks cover each of the 97 actual and reference exponentials and the
softmax slopes. The resulting cotangent expression supplies the boundary
data for the reverse pass. The emitter follows the replay's choice of
ordinary or shared exponentials at the given precision.
On row 750, the terminal checks took 25 seconds at 208 fractional bits
and 40 seconds at 1,024 fractional bits, with 3.2 GiB peak resident memory
in both runs. The higher-precision run checked the terminal equations
against the recorded forward data.

```sh
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean -j1 -s 32768 \
  --root="$checkpoint_dir" -o "$checkpoint_dir/ForwardRow750.olean" "$checkpoint_dir/ForwardRow750.lean"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env lean --run \
  scripts/CapriMiniEmitTerminalTrace.lean 192 "$checkpoint_dir/update-0.jsonl" 0 50 ForwardRow750 \
  > "$checkpoint_dir/TerminalRow750.lean"
LAKE_ARTIFACT_CACHE=false prlimit --as=10000000000 -- lake env bash -c \
  'LEAN_PATH="$1:$LEAN_PATH" lean -j1 -s 32768 "$1/TerminalRow750.lean"' bash "$checkpoint_dir"
```

The signed terminal effect trace imports the terminal exponential proof.
It checks the reference probabilities, weighted readout mean, each of
the 97 readout columns, and the RMS correction. The resulting equality
gives the signed map and readout weight offsets for the reverse pass.
For row 750, Lean checked and compiled the effect in 39 seconds at 208
fractional bits and 38 seconds at 1,024 fractional bits, with about
4.3 GiB peak resident memory in both runs.

```sh
systemd-run --user --scope --quiet -p MemoryMax=10000000000 -p MemorySwapMax=0 \
  env LAKE_ARTIFACT_CACHE=false lake env bash -eu -c \
  'export LEAN_PATH="$1:$LEAN_PATH"; lean -j1 -s 32768 --root="$1" \
     -o "$1/TerminalRow750.olean" "$1/TerminalRow750.lean"' bash "$checkpoint_dir"
systemd-run --user --scope --quiet -p MemoryMax=10000000000 -p MemorySwapMax=0 \
  env LAKE_ARTIFACT_CACHE=false lake env lean -j1 --run \
  scripts/CapriMiniEmitTerminalEffect.lean 192 "$checkpoint_dir/update-0.jsonl" 0 50 TerminalRow750 \
  > "$checkpoint_dir/TerminalEffectRow750.lean"
systemd-run --user --scope --quiet -p MemoryMax=10000000000 -p MemorySwapMax=0 \
  env LAKE_ARTIFACT_CACHE=false lake env bash -eu -c \
  'export LEAN_PATH="$1:$LEAN_PATH"; lean -j1 -s 32768 --root="$1" \
     -o "$1/TerminalEffectRow750.olean" "$1/TerminalEffectRow750.lean"' bash "$checkpoint_dir"
```

The terminal cotangent trace checks the contribution of each signed
forward term and the projected readout offsets before combining them.
Its output gives literal input and loss bounds and the signed reference
for the reverse start. The equality is with the same terminal function
used by the replay. For row 750, the generated certificates compiled at
208 and 1,024 fractional bits with 3.8 GiB peak resident memory in both
checks.

```sh
systemd-run --user --scope --quiet -p MemoryMax=10000000000 -p MemorySwapMax=0 \
  env LAKE_ARTIFACT_CACHE=false lake env lean -j1 --run \
  scripts/CapriMiniEmitTerminalCotangent.lean 192 "$checkpoint_dir/update-0.jsonl" 0 50 TerminalEffectRow750 \
  > "$checkpoint_dir/TerminalCotangentRow750.lean"
systemd-run --user --scope --quiet -p MemoryMax=10000000000 -p MemorySwapMax=0 \
  env LAKE_ARTIFACT_CACHE=false lake env bash -eu -c \
  'export LEAN_PATH="$1:$LEAN_PATH"; lean -j1 -s 32768 --root="$1" \
     -o "$1/TerminalCotangentRow750.olean" "$1/TerminalCotangentRow750.lean"' bash "$checkpoint_dir"
```

#### Training-set size at W12 × 8

The division table contains 9,312 examples. Keep the 4,656 held-out
rows from each original split and train on the first `N` rows
of its shuffled training half. Smaller subsets are nested. Each
epoch shuffles only those `N` examples and uses the last partial
minibatch.

Use the successful split and training seed pairs (11, 11), (17, 17)
and (61, 103). Keep the 6,000-update WSD prefix at peak rate 0.12
and add 3,000 updates at rate 0.0006. AdamW uses beta1 0.9,
beta2 0.95, epsilon 1e-8, and decay 0.0001 for both groups.
The full-size replay on split 11 reproduces the original curve
and best weights.

| Training examples | Final correct, split 11 | Split 17 | Split 61 |
| ---: | ---: | ---: | ---: |
| 580 | 44 | 72 | 58 |
| 1,164 | 84 | 94 | 104 |
| 1,744 | 108 | 91 | 102 |
| 2,328 | 796 | 932 | 2,947 |
| 2,912 | 4,652 | 1,083 | 136 |
| 3,492 | 2,253 | 518 | 4,480 |
| 4,096 | 2,815 | 1,215 | 1,203 |
| 4,416 | 2,718 | 2,464 | 3,131 |
| 4,656 | 4,656 | 4,656 | 4,656 |

Final accuracy can rise or fall as the subset grows under a common
training schedule. The strongest reduced run reaches 4,652 of
4,656 on split 11 with 2,912 examples.

```sh
out=experiments/rotate90_analytic/runs/capri-data-budget/w12x8-s11-t11-n2912-cap9000/wsd-polish-6000-0.005-lr0.12-wd0.0001-b20.95-eps1e-8
./experiments/rotate90_analytic/sweep.sh capri-adamw 12 8 11 9000 "$out" \
    wsd-polish:6000:0.005 0.9 0.95 1e-8 0.12 0.0001 --train-rows 2912 --training-seed 11
```

Refine the promising subsets on split 11 with 2,912 examples and
split 61 with 3,492. Keep the 6,000-update prefix and continue to
18,000 at 2.5%, 7.5% or 15% of peak LR. Also try a 12,000-update
WSD schedule with rates 0.09, 0.12 and 0.16. Keep the initial
optimizer parameters for these runs. Test 2,560, 2,720, 2,848,
3,008 and 3,072 examples with the original schedule on split 11.
On all three splits, also test 4,480, 4,608, 4,640 and 4,652 examples.

At 2,912 examples on split 11, test 24,000 updates with WSD and
peak LR 0.12, and 12,000 WSD updates with training seeds 101, 103
and 107 at the same peak. At 3,492 on split 61, try 24,000 WSD
updates at peak LR 0.16. At 2,328 on split 11, compare 18,000 WSD
updates with the short profile's AdamW settings, with peak LR
0.08, decay 0.001, beta2 0.99 and epsilon 1e-4, and with training
seed 103, peak LR 0.09, decay 0.0001, beta2 0.99 and epsilon 1e-4.
The first configuration reaches 4,622 out of 4,656 at the endpoint
and peaks at 4,644. Continuing it to step 36,000 at LR 0.006
ends at 4,616.

The smallest tested dataset to end above 99% is 2,328 examples,
one quarter of the table, on split 11. The highest final accuracy
below the full training size is 99.91% with 2,912 examples.
Across 62 reduced-data runs, the smallest verified size for 100%
remains 4,656. For the common schedule, even removing four
examples changes the optimization trajectory.

```sh
out=experiments/rotate90_analytic/runs/capri-data-budget/w12x8-s11-t11-n2328-cap18000/wsd-lr0.12-wd0.0001-b20.95-eps1e-8
./experiments/rotate90_analytic/sweep.sh capri-adamw 12 8 11 18000 "$out" \
    wsd 0.9 0.95 1e-8 0.12 0.0001 --train-rows 2328 --training-seed 11
```

### capri-mini activation sweep

The sweep fixes depth 256, width 32, mask 92, the multiplier `1/sqrt(512)`,
the original tied embedding variance `1/32` and W32 Fast AdamW. The reference
uses seed 11 and a cap of 1,000 updates on the fixed mod-97 split. Identity is a linear
control. Leaky ReLU has slope 0.01 on the negative side, and GELU uses
the tanh approximation.

```sh
./experiments/rotate90_analytic/sweep.sh capri-activations 11 1000
./experiments/rotate90_analytic/sweep.sh capri-activations 11 1000 relu silu swiglu situ situ-glu
```

Pointwise functions replace ReLU on the normalized projection.
They use the same 1,024 weights per block and share the initialization,
BF16 forward products, FP32 backward products and evaluation after each
update. The gated arms use three dense projections and 11 hidden channels
for 1,056 weights per block. From the normalized residual state, they
project to a gate and an up vector, apply RMSNorm to both vectors, multiply
the activated gate by the up vector, and project the result back to W32.
They use FP32 and evaluate the held-out half every ten updates and at the
cap. All gate matrices use the capri-mini initialization standard deviation
`sqrt(2/32)`. The first observed perfect gate score has ten-update resolution.

The SiTU gate is `4*tanh(g/4)*sigmoid(g)`. SiTU-GLU also replaces the up
vector `u` with `25*tanh(u/25)`. These soft caps are from [Kimi K3, §2.3.2](https://arxiv.org/html/2607.24653v2#S2.SS3.SSS2).
The sweep prints the run directory, then records a `summary.csv` with
the first 99% and perfect evaluations, peak held-out count and terminal status.

ReLU and ReLU6 reached 4,656/4,656 at update 394 with identical scores
and weights. Each W32 preactivation coordinate after RMSNorm has magnitude
at most `sqrt(32) < 6`, leaving the ReLU6 ceiling inactive. SiLU reached
the same score at update 603 and Leaky ReLU at 637. GELU peaked at
4,655/4,656 at update 375. SiTU peaked at 1,677/4,656 at update 987,
and Mish at 1,663/4,656 at update 999.

All seven gated arms completed 1,000 updates. The highest held-out count
among them was GEGLU's 119 at update 40. SwiGLU peaked at 102 at update
220 and ended at 44 held-out and 52 training answers. SiTU-GLU peaked
at 95 at update 10 and ended at 43 held-out and 53 training answers.
Uniform guessing over 97 classes averages 48 correct out of 4,656.

### capri-mini initialization sweep

The sweep holds the ReLU model at depth 256 with mask 92, the same
`1/sqrt(512)` multiplier, BF16 forward products, FP32 backward products
and W32 Fast AdamW. Within each seed, all runs use the same split and
minibatch order. Each evaluates all 4,656 held-out examples on every
update. The baseline has Gaussian embeddings with standard deviation
`1/sqrt(32)` and He normal FFN matrices with standard deviation
`sqrt(2/32)`.

| Variants | Initial weights |
| --- | --- |
| He normal, He uniform, He truncated | FFN standard deviation `sqrt(2/32)`. The truncated normal rejects samples outside two standard deviations and rescales to the target variance. |
| Xavier normal, Xavier uniform | FFN standard deviation `1/sqrt(32)` for the square matrices. |
| Orthogonal, Rademacher, identity, zero | Independent orthogonal blocks with gain `sqrt(2)`, signs of the original draws at the He magnitude, `sqrt(2)*I`, and all zeros, respectively. |
| FFN scales | Multiply the original Gaussian FFN draws by `1/16`, `1/4`, `1/2`, `2` or `4`. |
| Embedding scales and distributions | Multiply the original embedding draws by `1/4`, `1/2`, `2` or `4`, draw uniform with the original variance, or set each row's initial RMS to `1/sqrt(32)`. |

Each intervention changes one tensor group. The other group is identical
to its baseline draw. Uniform initializations use the interval
`[-sqrt(3)*sigma, sqrt(3)*sigma]`. The zero FFN is a control because
ReLU takes derivative zero at the origin.

```sh
./experiments/rotate90_analytic/sweep.sh capri-inits 2000
./experiments/rotate90_analytic/sweep.sh capri-inits 2000 he-normal xavier-normal orthogonal
```

The command runs seeds 11, 17 and 23 and prints the output directory.
The generated `summary.csv` records first hits at 99% and 100%, peak
accuracy and the last step per seed.

Four initializations reached a perfect held-out score at all three seeds.
Among them, He normal had the lowest worst-seed update count.

| Initialization | Seed 11 | Seed 17 | Seed 23 | Worst seed |
| --- | ---: | ---: | ---: | ---: |
| He normal | 394 | 1,017 | 390 | 1,017 |
| Xavier normal | 750 | 1,121 | 1,204 | 1,204 |
| FFN scale 4 | 1,683 | 435 | 960 | 1,683 |
| Uniform embeddings | 1,691 | 1,930 | 831 | 1,930 |

The fastest individual runs were Xavier uniform at seed 11 (352),
quarter-scale embeddings at seed 17 (386), and double-scale FFN at
seed 23 (338). Each hit the budget on at least one other seed.

At seed 11, the baseline and all five FFN rescalings started with 59
correct answers and a spread in held-out loss of less than 0.00002.
Pre-ReLU RMSNorm largely cancels the initial rescaling. The optimizer
takes steps in the original weight coordinates.

#### Gaussian variances at depths 256 and 512

The four Gaussian configurations cross the coordinate variances `1/32`
and `2/32` for the tied embedding and FFN matrices. Each seed uses the
same Gaussian draws, rescaled by `sqrt(2)` for the embedding increase
and `1/sqrt(2)` for the FFN decrease. The baseline gives the embedding
rows expected squared length one. Their scale enters the tied logits
directly. The FFN instead has RMSNorm immediately before ReLU.

| Configuration | Embedding variance | FFN variance |
| --- | --- | --- |
| `he-normal` | `1/32` | `2/32` |
| `xavier-normal` | `1/32` | `1/32` |
| `embedding-he` | `2/32` | `2/32` |
| `swapped-variances` | `2/32` | `1/32` |

At depth 512 the embedding controls also compare uniform draws,
Gaussian rows rescaled to a common norm, and Rademacher signs
`±1/sqrt(32)`. All three target coordinate variance `1/32` and
use the baseline He normal FFN. Mask 92, ReLU, optimizer and
the multiplier `1/sqrt(2*L)` are shared at each depth.

```sh
./experiments/rotate90_analytic/sweep.sh capri-inits 3000 \
    he-normal xavier-normal embedding-he swapped-variances
CAPRI_INIT_DEPTH=512 ./experiments/rotate90_analytic/sweep.sh capri-inits 3000 \
    he-normal xavier-normal embedding-he swapped-variances \
    embedding-uniform embedding-row-rms embedding-sign
```

At depth 256 and seed 11, raising the embedding variance changed the
initial held-out loss from about 5.007 to 5.432. At either embedding
variance, changing the FFN variance moved that initial loss by less
than 0.00006.

At depth 256, raising the embedding variance with He normal FFN
changed the worst first-perfect step from 1,017 to 917 and the median
from 394 to 768. At depth 512, the same change raised the success count
from one seed to three, with first perfect scores at 2,174, 880 and
469. With the lower FFN variance, raising the embedding variance at
depth 512 reduced the success count from two seeds to one.

At depth 512, setting all Gaussian embedding rows to the same norm
also succeeded on each seed, at updates 587, 718 and 2,690.
Its median was lower than that of Gaussian variance `2/32` for both
tensors (718 versus 880), and its worst-seed count was higher (2,690
versus 2,174). Uniform embeddings reached 100% on seed 23 at update
432, with a peak of 4,655 on seed 17. Rademacher embeddings reached
100% on seed 23 at update 1,213, also peaking at 4,655 on seed 17.

### Rotate90 W32 with Argand FFN

This variant ports the three complex projections and plain elementwise
product from [Argand's FFN](../argand/ARGAND.md#complex_ffn). Group each
adjacent pair in the width-32 state into one complex number. The FFN uses
11 complex hidden channels, for 1,056 independent real weights per block
against 1,024 for the ReLU FFN. The compact checkpoint stores the real and
imaginary weight parts together, in gate, up and down order per block.

```text
x = E[a] + J(E[b])
for j = 1, …, L:
    n = RMSNorm(x)
    g = RMSNorm(n Wg[j])
    u = RMSNorm(n Wu[j])
    x = n + ((g ⊙ u) Wf[j]) / sqrt(2*L)
h = RMSNorm(x) if mask == 92 else x
logits_re[q] = dot(Re(h), Re(E[q]))
logits_im[q] = dot(Im(h), Im(E[q]))
z[q] = (logits_re[q] + logits_im[q]) / 2
```

Here `⊙` multiplies complex numbers. The FFN input and skip use the same
normalized state. Mask 28's pre-ReLU site becomes RMSNorm on both factors
before their product. Mask 92 adds one RMSNorm on the last hidden state
before the readout. Each RMSNorm averages over real coordinates and
uses epsilon `1e-5`. The tied table keeps the Rotate90 initialization.
The readout takes the mean of the real and imaginary dot products,
as in [Argand's pseudocode](../argand/ARGAND.md#forward-pass-and-loss).
The new matrices use the Argand initialization with standard deviation
`0.02` per real coordinate. The proof of the ReLU write budget uses the
contraction of ReLU. The product and output projection can amplify the write.

```sh
./experiments/rotate90_analytic/sweep.sh rotate90-argand 16 11 1000
```

The arguments are layers, seed, maximum updates and mask, with defaults
16, 11, 20,000 and 28. Append `92` after the budget to select the final
hidden norm. This variant uses the single-model FP32 CUDA engine and the
W32 Fast AdamW settings. It scores the full held-out half at
initialization, every ten updates and at the cap. It writes `curve.csv`
and saves terminal weights in `curve.f32` at the cap or a perfect score.
Use a fresh `SWEEP_DIR` for each repeat.

The two-layer CUDA check for both masks matched the scalar FP64 logits
and directional derivatives for the tied embeddings and all six projection
matrices. The mask-28 seed-11 smoke run at depth 16 ended at 51/4,656 held-out
answers and 56/4,656 training answers after 1,000 updates with W32 Fast AdamW. The
depth-256 smoke run completed 20 updates with finite loss and ended at
54/4,656 held-out answers. These short runs verify execution and checkpoint
layout. The depth-16 run remained near chance on both halves.

With seed 11 and 1,000 updates at depth 16, the ReLU variant got
1,219/4,656 held-out answers with loss 2.067. The Argand FFN got
51/4,656 with loss 5.200.

```sh
./experiments/rotate90_analytic/sweep.sh rotate90-argand 256 11 442
```

At depth 256, ReLU got all 4,656 held-out answers at update 442. In two
runs with that cap, the Argand FFN gave 52/4,656 with loss 4.6449 at
update 150, then stopped on a nonfinite evaluation at update 160.
The runs used the shared mask-28 scale and W32 Fast AdamW. ReLU used
BF16 forward products and the Argand FFN used FP32.

```sh
./experiments/rotate90_analytic/sweep.sh rotate90-argand 16 11 1000 92
./experiments/rotate90_analytic/sweep.sh rotate90-argand 256 11 442 92
```

With mask 92, the depth-16 run ended at 52/4,656 held-out and
41/4,656 training answers at update 1,000. Held-out loss was 5.0235.
At depth 256 the last finite evaluation was 55/4,656 with loss 4.9558
at update 130. The evaluation at update 140 returned a nonfinite loss.
Adding the final hidden norm left depth-16 accuracy near chance and
moved the first nonfinite evaluation from update 160 to 140 at depth
256 in these seed-11 runs.

### RMSNorm sweep at a selected depth

With no arguments, `sweep.sh` starts or resumes the **512-mask sweep at depth
16**, on seed 11 with up to 20,000 AdamW updates per mask. Pass the layer count
and optionally the budget to select another depth.

```sh
./experiments/rotate90_analytic/sweep.sh
./experiments/rotate90_analytic/sweep.sh depth 64 3000
./experiments/rotate90_analytic/sweep.sh depth-status 64 3000
./experiments/rotate90_analytic/sweep.sh depth-watch 64 3000
```

Use the same depth and budget to reopen the report. The default output is
`runs/w32-depth<LAYERS>-rms-bf16-seed11-cap<MAX_UPDATES>` in this experiment.
`SWEEP_DIR` overrides the full output path. The runner checks the saved
protocol (depth, seed, budget, optimizer and precision) before resuming. It keeps
finished cases; a mask that was training when the run was interrupted starts over.

The stack shares one mask across all layers. Using the bit numbers and
`N_i` definitions of the one-block sweep, its equations are

```text
x = N_0(E[a]) + J(N_1(E[b]))
for j = 1, …, L:
    f = ReLU(N_4(N_2(x) A[j]))
    x = N_3(x) + (1 / sqrt(2L)) * N_5(f)
h = N_6(x)
z[q] = dot(h, N_7(E[q]))
scores = N_8(z)
```

Bits 2 to 5 act in every block. Bit 6 acts once on the final hidden state.
Mask 68 is the fixed pre-norm stack below. All masks at a depth share their
initial weights, split, minibatch order and W32 Fast optimizer. The sweep scores
all 4,656 held-out equations at initialization and after every update, stopping
at the first perfect score, the budget or a nonfinite loss. The report ranks masks
by peak accuracy. Both the report and CSV record the first updates at 99% and
100%. The CSV identifies the first nonfinite update, if any. Each case retains its
curve and the weights at its first best finite evaluation. The elapsed seconds of
a curve are of the mask's own time in the queue, from the start of its first chunk
of 100 updates.

**Precision.** The products of the forward pass (matrix and readout) take their
factors rounded to BF16, as tensor-core `mma` instructions of shape m16n8k16, and
accumulate in FP32. The norms, the residual sums, the scores and the loss are in FP32.
The backward pass is in FP32 and uses the factors unrounded, so each gradient is the
straight-through gradient of the rounded products, with FP32 master weights in AdamW.
The directory of an earlier FP32 sweep
(`runs/w32-depth<LAYERS>-rms-seed11-cap<MAX_UPDATES>`) keeps its own protocol
file, and the new sweep refuses to resume it.

**How the sweep runs.** `src/stacks` trains many masks at once, each in a slot
of its own: 128 of them if they fit the GPU's memory (2.4 GB of it). Depth 256 has
96, since the activations for the backward pass take 16.8 MB per mask. A mask that
stops gives its slot to the next mask of the queue, so the GPU has work in every slot
until the queue is empty. Every slot goes through the same kernels at every update:
`train` (forward and backward of a batch, in blocks of half a batch per mask), AdamW
(`update_words`, `update_matrices`), `refresh` (the weights in BF16 and the tables),
`score` (the held-out equations) and `finish` (the log, the best weights and the stop
mark). The host launches 100 updates at a time and then reads the log. A mask's
curve does not depend on the masks in the other slots or on when it starts
(`stacks::tests::gpu_masks_do_not_depend_on_their_slots`).

The tests compare the kernels with an FP64 reference (`src/stacks/plain.rs`), which
rounds the factors as the kernels do: losses and hits of 4,656 equations of 20
masks, the gradients of matrices, keys and operands for batches of 512, 488,
256 and 48 rows, and one AdamW update of every weight. The depth queue's
own tests check that completed cases are kept, that a mask that answers everything
stops early, that a nonfinite loss stops a mask with the weights of its best step, and
that the best weights score like the FP32 engine (within 2% of the held-out
equations, since the precision differs).

```sh
cargo test --release --locked stacks -- --ignored --test-threads=1
cargo test --release --locked depth_queue -- --ignored --test-threads=1
```

**Speed.** One run of each, on the RTX 3050 laptop, with its clock unpinned. The wall
time is of the whole process: startup (2 to 3 s), the batch tables, every update's score
and the reports. The kernels alone take less per mask and update, since startup is spread
over few updates and the last wave has fewer masks than slots.

| Depth | Updates | Time for 512 masks | Per mask and update |
| ---: | ---: | ---: | ---: |
| 1 | 1,200 | 7.9 s | 12.8 µs |
| 16 | 200 | 5.1 s | 49 µs |
| 16 | 600 | 14.7 s | 48 µs |
| 64 | 100 | 8.6 s | 167 µs |
| 256 | 50 | 17.1 s | 667 µs |
| 256 | 100 | 32.9 s | 642 µs |

The single-model engine that ran the sweep before took 3 ms per update of one mask at
depth 16 and 38 ms at depth 256 (the first five masks of a run of 100 updates, updates
11 to 100). A column of 96 masks at depth 256 takes 52 ms in kernels (546 µs per mask
and update).
At 20,000 updates per mask, 512 masks are extrapolated to 8 minutes at depth 16 and
1.6 hours at depth 256, at the measured rates and if no mask stops early, against 8.5
and 108 hours for the single-model engine (none of these was run). Masks do stop early:
in a 150 s excerpt of the depth-16 sweep at that cap, 235 of 512 masks had finished
(86 at the cap, 149 at 100%), after 9,870 updates on average (median 4,996), and in a
150 s excerpt at depth 256, 27 masks had finished, all at 100%, after 394 to 2,478 updates
(median 904), while 94 masks were training at up to 2,500 updates.

The precision changes the trajectories. Masks 0 to 4 at depth 16 agree with the FP32
engine to a relative difference of about 1e-4 in the loss for the first updates, then
diverge, and their peaks at 600 updates were 4,535, 4,421, 4,321, 4,583 and 4,630 (BF16)
against 3,577, 4,550, 4,084, 4,537 and 4,386 (FP32). At depth 256 the first 11 steps of
88 masks agree to a median relative loss difference of 1.2e-4 (90% of points within
1.6e-3, the largest 5.6e-2), and to 10 held-out equations at most.

**What limits depth 256.** The numbers are of one profiled run of 12 updates (96 slots,
clock unpinned). Per column of 96 masks: `train` 29.7 ms (57%), `score` 16.5 ms (32%),
`update_matrices` 3.9 ms, the refresh (`tiles`, `weights`, `tables`) 2.0 ms, `finish`
0.2 ms.

- `score` is at the tensor cores' limit. A column has 58.2 million `mma` instructions,
  and a microbenchmark of that instruction (BF16 factors, FP32 accumulation, m16n8k16)
  reads 7.8 SM cycles each: 16 ms at about 1.75 GHz, against the 16.5 ms measured. Half
  of its warp samples wait for the tensor pipe.
- `train` is bound by the FP32 backward pass: 54% of its samples are in the loop that
  multiplies the gradient by a layer's matrix and accumulates the matrix's gradient, 17%
  in the forward pass, and 6% in waiting for a layer's saved rows. A thread of the kernel
  uses 255 registers and a block (eight warps) 64 KB of shared memory, so an SM holds one
  block and the 8 warps hide little latency: they issue 1.9 instructions per cycle of the
  SM's four. Hints to prefetch the next layer's rows, fragments and matrix made `train` 1%
  to 6% slower.
- The kernels that update and refresh the weights move about 11 MB per mask and column;
  merging them into one is estimated to save about 2% of a column, and was not done.

Two blocks per SM would need at most 128 registers per thread and 48 KB of shared memory
per block. That layout was not tried. Capping the kernel at 128 registers with `maxnreg` made
`train` 1.9 times slower at depth 16, because it spills.


### Residual multiplier at fixed stack depth

How much of the change in mask 28 between 16 and 256 layers comes from
the FFN multiplier? Mask 28 normalizes the input to the FFN, the skip path
and the pre-ReLU activations. Mask 92 adds RMSNorm on the final hidden state.
At each depth both masks use the same seed-11 initialization, split and
minibatches as the full depth sweep. The CUDA engine uses the same BF16
products in the forward pass and the same FP32 backward pass. Every update
scores all 4,656 held-out rows, with a cap of 20,000 updates.

The selected depth sweep takes a separate scale depth `S`. The actual
stack still has `L` layers, and each branch is added with multiplier
`1/sqrt(2*S)`. The default sweep has `S = L`. To compare power laws
`alpha(L) = (1/sqrt(32)) * (16/L)^p`, use
`S = 16 * (L/16)^(2*p)`. This holds the multiplier at depth 16 fixed
across the exponents and gives exact integer scale depths for the trials
below.

The table gives updates to the first perfect score. For cases that reached
the cap, it gives the peak correct count out of 4,656.

| Layers | Scale depth | Multiplier | Mask 28 | Mask 92 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 0.17678 | 18,004 | 768 |
| 16 | 64 | 0.08839 | 4,715 | 1,509 |
| 16 | 256 | 0.04419 | 8,077 | 7,099 |
| 64 | 32 | 0.12500 | 2,933 | 801 |
| 64 | 64 | 0.08839 | 385 | 607 |
| 64 | 128 | 0.06250 | 1,035 | 1,228 |
| 64 | 256 | 0.04419 | 2,682 | 3,672 correct |
| 256 | 16 | 0.17678 | 60 correct | 60 correct |
| 256 | 64 | 0.08839 | 4,655 correct | 1,127 |
| 256 | 256 | 0.04419 | 442 | 394 |
| 256 | 1024 | 0.02210 | 1,189 | 489 |
| 256 | 4096 | 0.01105 | 3,470 | 12,204 |

The default-scale controls at depths 16 and 256 reproduce every held-out
accuracy and loss observation and each best-weight file from the full sweep.
At depth 16, halving the default multiplier from 0.17678 to 0.08839 takes
mask 28 from 18,004 updates to 4,715 and mask 92 from 768 to 1,509.
Quartering the multiplier to 0.04419 narrows the gap further, while taking
both masks more updates than at 0.08839. In the reverse direction, both
masks at depth 256 peak at 60 correct at initialization with the 16-layer
multiplier and reach all 4,656 with the default 256-layer multiplier.

With the depth-16 multiplier as the anchor, exponent 1/2 was faster
than 1/4, 3/4 or 1 for both masks at both 64 and 256 layers. The fastest
tested scale for mask 92 is the default at each depth. For mask 28, the
fastest tested values at 16, 64 and 256 layers fit the capped scale
`1/sqrt(2*max(L,64))`. The cap is an empirical choice from three depths
and one seed.

The real-arithmetic [Lean bound](../../src/Transformer/Rotate90/Scale/Trace.lean)
gives `L * alpha^2` as an upper bound on the sum of squared RMS deviations
from the normalized skip at each layer. Pre-ReLU RMSNorm bounds each
unscaled branch RMS by one. The standard scale keeps the bound at one half
for every positive depth. Transferring the 16-layer coefficient directly
to depth 256 raises the bound to eight.

The [sharp mask-28 theorem](../../src/Transformer/Rotate90/Scale/Sharp.lean)
gives the converse over all weights and inputs at every positive channel
count. Positive constant-channel preactivations can bring the sum of
squared local writes arbitrarily close to `L * alpha^2` even with positive
epsilon. Thus the largest common nonnegative multiplier certifying the
one-half budget is `1/sqrt(2*L)`. Scaling each activated branch by its
own RMS denominator instead adds the post-ReLU RMSNorm site of mask 60.

At depth 256 and seed 11, the paired replay of masks 28 and 60 reproduces
the accuracy and loss curves and the best-weight files of the full sweep.
Mask 28 gets all 4,656 held-out rows right at update 442. Mask 60 peaks
at 2,019 correct at update 1,728 and finishes with 719 correct at update
20,000. Both use the same depth multiplier. The extra normalization
changes the branch and its training gradient.

From the experiment directory, the paired replay is:

```sh
cargo build --release --locked
mkdir -p runs
out=$(mktemp -d runs/adaptive-branch-replay.XXXXXXXX)
target/release/rotate90-analytic sweep-depth-masks 256 11 20000 "$out" 256 28 60
```

The accumulated FFN output also depends on the correlations between its
branch outputs. Propagate each branch through the later skip multipliers
and, for mask 92, the final RMSNorm multiplier. Write `E_L` for the mean
square of the sum of those propagated, unscaled branches. In the
[Lean calibration](../../src/Transformer/Rotate90/Scale/Energy.lean),
`sqrt(E_256 / (512 * E_L))` matches the output energy budget of the
256-layer reference for fixed measured contributions and positive target
energy. It agrees with the standard scale exactly when
`E_L / L = E_256 / 256`. If the measured energy is affine in depth,
`E_L = a * (L + offset)`, the rule has the smooth form
`sqrt((256 + offset) / (512 * (L + offset)))`. These statements concern
signal energy on the calibration traces. The optimizer can change the
traces as it trains, and first-hit times are measured separately above.

To reproduce the comparisons:

```sh
cd experiments/rotate90_analytic
cargo build --release --locked
mkdir -p runs
out=$(mktemp -d runs/residual-scale-control.XXXXXXXX)
for trial in 16:16 16:64 16:256 64:32 64:64 64:128 64:256 \
             256:16 256:64 256:256 256:1024 256:4096; do
    depth=${trial%:*}
    scale_depth=${trial#*:}
    target/release/rotate90-analytic sweep-depth-masks "$depth" 11 20000 \
        "$out/depth-$depth-scale-$scale_depth" "$scale_depth" 28 92
done
```

### One RMS mask across depths and seeds

Which fixed RMS placement minimizes the worst number of updates to a
perfect held-out score across depths 16, 64 and 256 and seeds 11, 17 and
23? Use the standard multiplier `1/sqrt(2*L)` and the depth sweep's
BF16 forward pass, FP32 backward pass and Fast AdamW throughout.

First compare masks 18, 28, 88 and 92 through 5,000 updates. The entries
are steps to 100% in seed order 11 / 17 / 23. Parentheses give the peak
correct count out of 4,656 at the cap.

| Layers | Mask 18 | Mask 28 | Mask 88 | Mask 92 |
| ---: | --- | --- | --- | --- |
| 16 | 867 / 1,807 / 1,680 | (3,761) / 852 / 1,080 | 1,119 / 2,141 / 739 | 768 / 1,693 / 1,976 |
| 64 | 514 / 508 / 861 | 385 / 677 / 2,358 | 537 / (3,657) / 347 | 607 / 959 / 397 |
| 256 | 680 / (4,655) / 566 | 442 / 948 / 2,601 | 2,802 / (4,655) / 1,982 | 394 / 1,017 / 390 |

Mask 28's capped 16-layer seed-11 curve matches its 20,000-update run,
which first hits 100% at 18,004. Mask 92 sets a worst-case bound of 1,976
updates across the nine cells. Of all 512 masks, 105 reached 100% in both
seed-11 endpoint sweeps. At 64 layers, 67 of those 105 reach 100% by 5,000
updates. Fourteen masks, including 92, meet the 1,976 bound at all three
depths on seed 11. On seeds 17 and 23 each of the 13 challengers has at
least one cell beyond 1,976. Mask 92 therefore has the smallest worst
first-hit time over the full mask family on this grid.

Restricting the choice to 64 and 256 layers gives mask 92 a bound of
1,017. Twenty-seven masks meet it at 256 layers on seed 11. Eight were
outside the three-depth screen, so evaluate them at 64 layers as well.
Twelve masks meet 1,017 at both depths on seed 11. Mask 92 alone meets it
in every cell on seeds 17 and 23. These comparisons use width 32 and the
ReLU FFN.

From the experiment directory, use the two full endpoint sweeps as inputs
and replay the retained candidates with the same scale depth as stack depth.

```sh
for depth in 16 256; do ./sweep.sh depth "$depth" 20000; done
out=$(mktemp -d runs/depth-mask-robustness.XXXXXXXX)
bin=target/release/rotate90-analytic
for depth in 16 64 256; do
    for seed in 11 17 23; do
        "$bin" sweep-depth-masks "$depth" "$seed" 5000 \
            "$out/base-$depth-$seed" "$depth" 18 28 88 92
    done
done
mapfile -t candidates < <(awk -F, 'FNR==1 {next}
    NR==FNR {if ($16!="") passed[$1]=1; next}
    $16!="" && ($1 in passed) {print $1}' \
    runs/w32-depth16-rms-bf16-seed11-cap20000/summary.csv \
    runs/w32-depth256-rms-bf16-seed11-cap20000/summary.csv)
"$bin" sweep-depth-masks 64 11 5000 "$out/candidates-64-11" 64 "${candidates[@]}"
for depth in 16 64 256; do
    for seed in 17 23; do
        "$bin" sweep-depth-masks "$depth" "$seed" 1976 \
            "$out/three-depths-$depth-$seed" "$depth" 17 21 22 26 30 70 80 89 93 94 95 198
    done
done
"$bin" sweep-depth-masks 64 11 1017 "$out/extra-64-11" 64 280 284 287 348 351 408 412 472
for depth in 64 256; do
    for seed in 17 23; do
        "$bin" sweep-depth-masks "$depth" "$seed" 1017 \
            "$out/two-depths-$depth-$seed" "$depth" 18 20 21 22 24 28 31 89 95 348 351
    done
done
```

### Residual energy calibration at shallow depths

Does the depth-256 calibration transfer to two, four and eight blocks at
width 32? Use seeds 11, 17 and 23 and both masks 28 and 92. For each seed
and mask, measure the unscaled output response at initialization with
the standard scale at depth 256. At the target depth measure it once with
the target's standard scale. Both measurements use the same first 128
training rows and the FP64 reference with BF16 forward factors. Include
the final RMSNorm gain in mask 92's response.

Use `sqrt(E_256/(512*E_L))` as the fixed calibrated gain and compare it
with `1/sqrt(2*L)` from the same initialization. Round gains to FP32
for the GPU. Measure the response again with the calibrated gain before
the first update to see how the skip gains and branch outputs change the
realized budget. Each training trajectory stops at its first perfect
held-out score or 20,000 updates, using the same optimizer and minibatches
within each seed.

Calibration raised the multiplier in all 18 pairs. The resulting
initial budgets moved closer to their depth-256 targets in every pair.
They reached 61.7–91.4% of their targets across all depths, compared
with 26.3–58.8% at the standard scale. Changing the multiplier reduced
the energy of the unscaled response relative to its pilot value in
every case. The frozen-response formula predicts exact matching on the
pilot, and measuring the response again exposes the change in the
actual trajectory at initialization.

The table gives updates to 100% for seeds 11 / 17 / 23. Parentheses give
peak held-out correct counts from runs that used all 20,000 updates.

| Depth | Mask | Standard | Calibrated |
| ---: | ---: | --- | --- |
| 2 | 28 | 4,389 / 7,063 / 7,126 | (4,654) / 1,272 / 2,588 |
| 2 | 92 | (4,654) / 2,190 / 8,295 | 1,124 / 2,600 / 904 |
| 4 | 28 | 801 / 3,691 / 2,567 | 1,408 / 4,880 / 1,009 |
| 4 | 92 | 2,094 / 5,921 / 2,357 | 2,341 / 3,665 / (4,634) |
| 8 | 28 | 1,264 / 2,373 / 466 | 4,896 / 2,679 / 1,014 |
| 8 | 92 | 4,232 / 2,405 / 2,026 | 2,563 / 1,395 / (4,575) |

The standard gain reaches 100% in 17 of 18 runs, and the calibrated gain
in 15. The calibrated gain reaches 100% first in eight pairs, and the
standard gain in ten. Closer matching of the initial response energy
accompanies both speedups and slowdowns. The unconditional local-write
bound uses only depth since RMS averages over width. The output energy
is a property of the actual propagated branches, and all of these
training comparisons use width 32.

```sh
cd experiments/rotate90_analytic
mkdir -p runs
export ROTATE90_ENERGY_CALIBRATION_DIR="$(mktemp -d "$PWD/runs/shallow-energy-calibration.XXXXXXXX")"
cargo test --release --locked propagated_response_recovers_the_residual_readout
cargo test --release --locked gpu_calibrate_shallow_residual_energy -- --ignored --nocapture --test-threads=1
```

### Depth-only multipliers for shallow mask 28

Keep the three mask-28 normalizations and vary only the fixed FFN multiplier.
The smooth shifted rule uses the previous depth-256 and depth-16 numbers.
Setting `alpha(L) = sqrt((256 + c)/(512*(L + c)))` keeps the depth-256
coefficient. Requiring `alpha(16) = 1/sqrt(128)` gives `c = 64`, hence
`alpha(L) = sqrt(5/(8*(L + 64)))`. It satisfies the uniform one-half
local write budget for every depth through 256. The depth-16 anchor is an
empirical choice from the earlier seed-11 comparison.

Compare that rule with the standard `1/sqrt(2*L)` and the one-quarter
budget `1/(2*sqrt(L))` at 2, 4, 8 and 16 layers, width 32. Each multiplier
is fixed throughout training. For seeds 11, 17 and 23, all three rules use
the same initialization, split and minibatches and stop at the first
perfect held-out score or at 20,000 updates.

The entries give updates to the first 100% for seeds 11 / 17 / 23.
Parentheses give peak correct counts out of 4,656 at the cap.

| Depth | Standard | One-quarter budget | Shifted |
| ---: | --- | --- | --- |
| 2 | 4,389 / 7,063 / 7,126 | (4,655) / 16,578 / (4,519) | (238) / (201) / (189) |
| 4 | 801 / 3,691 / 2,567 | 4,289 / 1,365 / 3,380 | (3,171) / (2,930) / (2,637) |
| 8 | 1,264 / 2,373 / 466 | 973 / 6,005 / 737 | 7,349 / (2,011) / 2,104 |
| 16 | 18,004 / 852 / 1,080 | 14,470 / 1,195 / 3,723 | 4,715 / 2,918 / 2,624 |

The standard rule reaches 100% in all 12 cases and is fastest in nine.
The one-quarter rule reaches 100% in ten and is fastest in two. The
shifted rule reaches 100% in five, and its only win is the depth-16,
seed-11 case used to set the offset. The depth-16 win reverses on both
other seeds. The standard rule transfers the same uniform squared-write
budget from depth 256 and has the best success count in this screen.
Eleven runs with archived matches reproduce the accuracy and loss curves
and the best weights exactly.

```sh
cd experiments/rotate90_analytic
mkdir -p runs
export ROTATE90_MASK28_TRANSFER_DIR="$(mktemp -d "$PWD/runs/mask28-transfer.XXXXXXXX")"
cargo test --release --locked gpu_compare_mask28_shallow_scales -- --ignored --nocapture --test-threads=1
```

### Scale gradient during training

Does adding final RMSNorm change the gradient of the loss with respect to
the common FFN scale, at the same weights? In the four seed-11 controls
at depths 16 and 256 and scales 0.17678 and 0.04419, the GPU trains both
masks with the original fixed multiplier and stop rule. Save the shared
initialization, each run's final finite weights, and the live weights at
updates 100, 300, 700, 3,000, 6,000, 10,000 and 15,000 where reached.
At each checkpoint score both masks on the same weights. The probes use
the first 128 rows of each shuffled split, fixed through the run.

At layer `l` the contribution to `d(loss)/d(alpha)` is the dot product of
the backpropagated gradient at the block output and its unscaled FFN
output. The total sums these over all layers. The FP64 reference rounds
the forward products' factors to BF16 and uses the trainer's unrounded
straight-through adjoints. A central-difference check validates both
readouts with unrounded FP64 forwards. The CSV also reports the log-scale
derivative, equal to the scale times its derivative, for comparison
between scales. Positive values favor a smaller multiplier to first
order at those weights and on that panel.

The eight replays reproduce the full accuracy and loss curves and
best-weight checkpoints of the fixed-scale controls. Across 50
checkpoints and two panels per checkpoint, switching final RMSNorm
at fixed weights reverses the sign in 8 of 100 comparisons. Seven of
the reversals occur in the stalled depth-256 runs with scale 0.17678.

The table gives the held-out panel derivative. Each pair of numbers
uses the same weights and changes only the final readout norm.

| Depth | Scale | Weights from mask | Update | Evaluate 28 | Evaluate 92 |
| ---: | ---: | :--- | ---: | ---: | ---: |
| 16 | 0.17678 | Shared initialization | 0 | −0.391 | −0.946 |
| 16 | 0.17678 | 28 | 700 | −8.825 | −8.591 |
| 16 | 0.17678 | 92 | 700 | −2.316 | −2.491 |
| 256 | 0.04419 | 28 | 300 | +20.402 | +20.339 |
| 256 | 0.04419 | 92 | 300 | −23.917 | −23.895 |
| 256 | 0.17678 | Shared initialization | 0 | +0.668 | +0.194 |

At the standard 256-layer scale, the train panel at step 300 also gives
opposite signs on the two trained trajectories, with either readout
on each checkpoint. At the larger 256-layer scale, the two initial
gradients favor lowering the multiplier on both panels, and the
largest absolute gradient at the 20,000-update endpoints is
1.59e-6 across the two panels and readouts. Those runs peak at
60 correct out of 4,656. These observations concern local loss
sensitivity at fixed weights. Selecting a fixed coefficient by its
initial gradient would require evidence about how the rest of the
optimizer trajectory responds.

```sh
cd experiments/rotate90_analytic
mkdir -p runs
export ROTATE90_SCALE_PROBE_DIR="$(mktemp -d "$PWD/runs/residual-scale-gradient.XXXXXXXX")"
cargo test --release --locked common_scale_adjoint_matches_central_differences
cargo test --release --locked gpu_measure_common_scale_gradient -- --ignored --nocapture --test-threads=1
```

### Timing the fixed W32 stack

The timing run measures how long a 16-layer W32 ReLU model takes to learn
division modulo 97. It runs seeds 11, 17 and 23 sequentially. Each seed
gets its own train/held-out split, initialization and minibatch order. A run
stops at its first perfect held-out score or at 20,000 AdamW updates.

```text
x = E[a] + J(E[b])
for j = 1, …, L:
    r = RMSNorm(x)
    x = x + (1 / sqrt(2L)) * ReLU(r A[j])
h = RMSNorm(x)
logits = h Eᵀ
prediction = least class index attaining max(logits)
```

RMSNorm divides a row by `sqrt(mean(x²) + 1e-5)`. Each layer has its own
32 × 32 matrix. The tied embedding and 16 matrices have 19,488 trainable
parameters. The fixed write scale is `1/√32 ≈ 0.176777` in every layer.
The W32 Fast optimizer uses learning rate 0.1 with ten warmup updates and
weight decay 0.0001 on every parameter.

```sh
./experiments/rotate90_analytic/sweep.sh timing
# Equivalent explicit configuration
./experiments/rotate90_analytic/sweep.sh timing 16 20000
```

The script prints the fresh output directory under `experiments/rotate90_analytic/runs/`
(or `SWEEP_DIR`). Its `summary.csv` records the first steps and elapsed seconds
at 99% and 100% for each completed seed. An empty threshold field means that
the run finished below that threshold at every evaluation. The `seed-11/`,
`seed-17/` and `seed-23/` subdirectories hold `curve.csv`, `run.log` and the
final `curve.f32` weights (little-endian FP32, E followed by all A matrices).
Each training time includes evaluation on all 4,656 held-out equations after
every update. Timing starts after kernel warmup and the initial score.
Each log also gives the mean GPU forward time over 200 repetitions for
batches of 1 and 512, from device-resident token IDs through least-index argmax.

In a preliminary seed-11 run capped at 10,000 updates, the plain model first
reached 99% at update 4,900 (16.61 s) and 100% at update 8,872 (30.14 s)
on a GeForce RTX 3050 Laptop GPU. Both are timings of the single-model
engine, before the stack engine below. At that checkpoint it also classified
all 4,656 training equations correctly. Its forward pass took 0.129 ms for one
equation and 0.177 ms for a batch of 512.

#### The stack engine and other depths

`sweep.sh timing 64`, `timing 128` and `timing 256` train deeper stacks with the same
protocol and the same files. A run goes through the stack engine in `src/deep`, which
takes four kernel launches per update: `train` (forward and backward of the 512 equations
of the batch), `update` (AdamW on every weight), `score` (all 4,656 held-out equations) and
`finish` (the sum of the losses and the right answers, which the host reads once per
100 updates). Updates that are queued after the one that finished a run do nothing. Up to
64 layers the training of an update runs beside the scoring of the update before it, on
two CUDA streams. Deeper stacks run the kernels one after the other. The results do not
depend on it.

Measured on a GeForce RTX 3050 Laptop GPU on 2026-11-29 as the time of updates 101–200 of
runs of 200 updates on seed 11 (the column `elapsed_seconds`). No run was trained to the end.
The depth runs used the single-model engine of `src/engine.rs` before. It and the stack engine
ran alternately on the same GPU, whose clock was not fixed: nvidia-smi reported between
1500 and 1990 MHz over the runs.

| Layers | Single-model engine, ms per update | Stack engine, ms per update | Ratio |
| ---: | ---: | ---: | ---: |
| 16 | 3.33 | 0.171 | 19.4 |
| 64 | 11.5 | 0.414 | 27.8 |
| 128 | 22.3 | 0.757 | 29.4 |
| 256 | 44.3 | 1.449 | 30.6 |

At these rates 20,000 updates take about 3.4, 8.3, 15 and 29 seconds, plus the start, the
final checks and whatever an early stop saves. These are extrapolations from the short
windows above. No run of that length was made.

The streams save about a tenth of an update up to 16 layers and less for deeper stacks.
Each entry is the median of six alternating runs of the build before them and the build
with them (four for 96 and deeper). Above 64 layers both builds run the kernels one after
the other, so a change there is noise.

| Layers | Without streams, ms per update | With streams, ms per update | Change |
| ---: | ---: | ---: | ---: |
| 1 | 0.1071 | 0.0944 | −11.9% |
| 8 | 0.1574 | 0.1407 | −10.6% |
| 16 | 0.1848 | 0.1662 | −10.1% |
| 32 | 0.2660 | 0.2469 | −7.2% |
| 48 | 0.3445 | 0.3286 | −4.6% |
| 64 | 0.4255 | 0.4171 | −2.0% |
| 96 | 0.5910 | 0.5887 | −0.4% |
| 128 | 0.7555 | 0.7569 | +0.2% |
| 256 | 1.4429 | 1.4458 | +0.2% |

The message of commit 8047a5c4 quotes earlier numbers that were not alternated. At 32 layers
it left out one of its two runs (0.3231 ms per update) that disagreed with the other. This
table replaces those numbers. At 64 layers the slowest of the six runs with streams
(0.4230 ms) was faster than the fastest without (0.4233 ms); that margin is small.

What was checked to keep the results the same:

- The kernels are written in the order of the single-model engine's sums, products and rounding
  steps (`src/deep/program.rs`). `gpu_stack_scores_match_the_single_model_engine`,
  `gpu_stack_gradients_match_the_single_model_engine` and
  `gpu_stack_updates_match_the_single_model_engine` compare the bits of both engines, the
  scores up to 64 layers, the gradients up to 64 and the updates at 1, 2, 16 and 64.
- `gpu_overlapped_runs_are_the_sequential_ones` compares a run with streams with one without:
  the curve without its seconds, the weight file and, for a run that diverges, the error.
- The results are also compared with plain Rust in FP64, which shares no code with the kernels
  (`src/deep/plain.rs` and `src/check/stack.rs`), within rounding:
  `gpu_stack_scores_match_plain_rust_f64` (1 to 256 layers), `gpu_stack_rows_match_plain_rust_f64`,
  `gpu_stack_gradients_match_plain_rust_f64` and `gpu_stack_updates_match_plain_rust_f64`.
- Against the build before the streams, the curves and the weights of bounded runs of seed 11
  were the same bytes: 130 updates at depths 1, 2, 4, 16, 33 and 64, and 60 at 96, 128 and 256.

What was tried and not kept, with the same bits as the kernel in use:

- Streams at every depth gave no gain above 64 layers: 0.7587 ms per update at 128 layers,
  against 0.7575 and 0.7554 without them, and 1.4818 and 1.4731 at 256, against 1.4443 and
  1.4442. Two runs each, not alternated. `train` and `score` each fill the GPU then, so that
  running both at once only makes them wait for each other. That is my reading of the timings.
- `score` with tiles of four rows by four channels: 29.7, 95.4, 313.6, 604.3 and 1185.5 µs at
  1, 16, 64, 128 and 256 layers, against 25.7, 79.2, 254.3, 488.6 and 954.0 µs of the kernel in
  use. Single timings, not alternated.
- `score` with tiles of four rows by eight channels, a layer's matrix in shared memory and
  four warps per block: 26.9, 79.6, 253.7, 480.3 and 740.9 µs, against 24.6, 79.9, 259.6, 499.7
  and 775.2 µs. Those are medians of 24 alternating runs per depth in one process: 9% longer at
  1 layer, the same at 16, and 2.3%, 3.9% and 4.4% less at 64, 128 and 256. The gain was too
  small for the added code.
- Not tried: CUDA graphs, and a `score` with warps of a size that shares evenly among the
  GPU's 64 sub-cores. `score` has 146 warps of 32 rows. By the launch sizes the busiest
  sub-core has 3 of them and the average 2.3, so a kernel with the same work per warp that
  shared them evenly could take at best about three quarters of the time. That is arithmetic,
  not a measurement.

Commands, from the experiment directory after a release build:

```sh
# The time of updates 101-200 of a run of 200 updates, from the fifth column in seconds.
target/release/rotate90-analytic stack 64 11 200 /tmp/stack64.csv
awk -F, '$1==100{a=$5} $1==200{print ($5-a)*10, "ms per update"}' /tmp/stack64.csv
# The bit-for-bit and FP64 comparisons above; needs an idle CUDA device.
cargo test --release --locked deep:: -- --ignored --test-threads=1
```

### GPU profile of mask 64 with zero embedding decay

On a GeForce RTX 3050 Laptop GPU (16 SMs), scoring all 4,656 held-out
equations after each update accounted for **75% of elapsed time** on the
seed-11 mask-64 control with `wd(E)=0` and `wd(A)=0.0001`. Five pairs of
unprofiled 400-update runs used identical minibatches. The median time per
update was 0.803 ms with scoring after every update and 0.205 ms with scoring
only at update 400 after initialization. The median paired difference was
0.599 ms per additional evaluation, including its CSV write. All ten final checkpoints were
byte-identical and scored 3,863/4,656. The profiled optimizer launched
separate updates for E and A. The current sweep updates both in one kernel.
The standalone control writes its checkpoint at the end. These timings
exclude queue reports and peak-weight snapshots.

Nsight Systems 2026.5.2 recorded the following per-update means over updates
21–120 with the standard scoring schedule. GPU times sum the durations of the
kernels in each phase. The wall times above come from separate, untraced runs.

| Phase | Kernel launches | GPU kernel time | Host → device copies | Device → host copies |
| --- | ---: | ---: | ---: | ---: |
| Train on 512 equations, including AdamW | 21 | 239 µs | 2 | 0 |
| Score the 4,656 held-out equations | 80 | 304 µs | 20 | 20 |

FP32 matrix multiplication (`sgemm`) consumed 63.2% of GPU kernel time,
followed by the embedding gradient (8.2%), cross-entropy (7.9%) and
transposes (6.5%). RMSNorm used 3.7% and AdamW used 0.6%. Nsight Compute
2026.4.0 showed that a 128×128 output tile gives just four 256-thread blocks
for each full-batch forward multiplication and one block for each weight
gradient. The two single-block kernels achieved 4.7% of peak SM throughput.

The sweep of the 512 masks and the stack engine (see above) now score that way: the
held-out rows stay on the GPU, and the hits and losses are summed there. This profile
predates it and describes the single-model engine, so that its 75% is not their share.
A smaller output tile for W32 is a separate candidate for both forward and backward
multiplication and has not been tried on the single-model engine.

Run these commands from the experiment directory after a release build with
the CUDA Toolkit on `PATH`.

```sh
mkdir -p runs
out=$(mktemp -d runs/nsight-w32.XXXXXXXX)
bin=target/release/rotate90-analytic
arm=abmod32-raw-norm-sum
nsys profile --trace=cuda --sample=none --cpuctxsw=none --stats=false -o "$out/mask64" \
    "$bin" "$arm" 11 121 1 "$out/mask64.csv" 0.1 0.0001 0
nsys export --type=sqlite -o "$out/mask64.sqlite" "$out/mask64.nsys-rep"
sqlite3 -bail -header -column "$out/mask64.sqlite" < profile_mask64.sql
ncu --clock-control none --cache-control none --kernel-name 'regex:^(sgemm|embed_bwd)$' \
    --launch-count 7 --section LaunchStats --section Occupancy --section SpeedOfLight \
    -o "$out/kernel-counters" "$bin" "$arm" 11 3 1 "$out/counters.csv" 0.1 0.0001 0
for pair in 1 2 3 4 5; do
    if [ "$((pair % 2))" -eq 1 ]; then intervals='1 400'; else intervals='400 1'; fi
    for interval in $intervals; do
        "$bin" "$arm" 11 400 "$interval" "$out/timing-$pair-$interval.csv" 0.1 0.0001 0
        tail -n 1 "$out/timing-$pair-$interval.csv"
    done
    cmp "$out/timing-$pair-1.f32" "$out/timing-$pair-400.f32"
done
```

### Observations for the original dense SiLU model

The archived FP32 runs used `v = E[a] + J(E[b])` and
`z = N(v + SiLU(N(v) A)) Eᵀ`. The table records first hits for that forward.

| Seed | Correct at initialization | First observed update at 100% | First observed update at 99% or above | Correct at the first 99% crossing |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 47 | 340 | 280 | 4,618 |
| 17 | 39 | 310 | 260 | 4,622 |
| 23 | 66 | 340 | 270 | 4,624 |

All counts refer to the held-out half. The experiment scores the model at
initialization and every ten updates. The table gives the first recorded hit
for each threshold. [Recorded curves](curves.csv)

## Constructive product witness

The separate expressivity script (`fb8d3dc51:experiments/rotate90_analytic/expressivity.py`) constructs a checkpoint
of the unchanged width-128, H=43 SwiGLU model using a faithful multiplicative
character, a constant feature and an explicit zero-residue feature. Nine
products, realized by 18 individual channels in opposed pairs, cancel
the unwanted skip coordinates and form the quotient character. All 43
gates remain in the actual model, with 25 set to zero. Both RMSNorms, the
residual and all three tied uses of E are retained.

All 9,312 equations classify correctly in CPU float64, CPU float32 and
CUDA float32, including the 96 zero-numerator rows. Every parameter has
absolute value at most one. The minimum correct-class margin is about
0.02409; CE is about 2.42165, so correct classification is not zero loss.
Float64's maximum raw state and logit errors against the intended E[q]
are 1.89e-15 and 2.31e-14; the FP32 checks remain below 6e-7 and 5e-6.
[division_witness.json](division_witness.json) retains every check and hash.

`Neural.Products` proves the exact SiLU difference, paired-gate product,
and their compilation into the actual full residual state and tied logits.
The complete character checkpoint is numerically checked here; a Lean proof
of that entire finite-table checkpoint is still a separate obligation.
This certificate establishes existence of a bounded low-width solution,
not attraction from the random initialization, and is not used to initialize
any learning run. Its single character differs from the multi-character
geometry of the trained networks measured above. The
[statement review](../../review/rotate90_products.md) gives the formulas.

```sh
uv run --locked python ../experiments/rotate90_analytic/expressivity.py
```

### How evenly does the short batch visit the training half?

The seed-17 sampler makes nine batches of 512 and one of 48 per epoch.
Starting after the 2,000 scheduled updates, count the occurrences
`c_a` of each of the 4,656 training positions in the short batches.
For `E` complete epochs, the normalized frequency discrepancy is
`D = √(4656 Σ_a (c_a / (48 E) − 1/4656)²)`.
The diagnostic advances the source sampler, with both the shuffle
state and order retained. It uses no model, weights or gradients.

| Continuation epochs | Positions still absent | Largest count | Sum of squared counts | `D` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,608 | 1 | 48 | 9.797959 |
| 10 | 4,202 | 3 | 538 | 3.141987 |
| 97 | 1,688 | 6 | 9,356 | 1.004714 |
| 970 | 0 | 24 | 512,602 | 0.317725 |

The count imbalance supplies one term in the frozen AdamW velocity
bound. For a coordinate with standard deviation `σ` of its row
gradients on the training half, the short-batch contribution to
the mean first moment is bounded in magnitude by `(29/320) D σ`.
The value of the sampler coefficient is approximately `0.09105`
at 97 epochs and `0.02879` at 970 epochs. The actual gradient deviation
and the variation in AdamW normalization are separate quantities.
The counts in the table come from the Rust sampler diagnostic.
[Lean discrepancy theorem](../../src/Transformer/Rotate90/CapriMicro/DivisionShortBatchDiscrepancy.lean)
[Lean velocity bound](../../src/Transformer/Rotate90/CapriMicro/DivisionFrozenEpochAverage.lean)

The largest count also bounds the average squared deviation of batch
gradients from the overall training gradient. If the largest count is
`c_max`, set `κ = 97 c_max / E`, the ratio to the uniform count. The
bound is `((291 + 29 κ)/320) σ²`. At 970 epochs the largest count is
24 and the uniform count is 10, which gives the factor `1.126875`.
The bound follows from Cauchy–Schwarz within each actual batch and the
fact that each epoch visits every row once.
[Lean batch variance bound](../../src/Transformer/Rotate90/CapriMicro/DivisionFrozenBatchVariance.lean)

From the repository root, use the same immutable random source as
the experiment's Cargo build:

```sh
sampler_dir=$(mktemp -d)
git -C "${GROKKING_SOURCE:-$HOME/rust_projects/grokking}" show \
  a9a2231893f3dc64683bf6e2d8574960b4739d60:experiments/rotate90_complex/src/domain/data.rs \
  > "$sampler_dir/random.rs"
printf '#[allow(dead_code)] #[path = "%s"] mod random;\n' "$sampler_dir/random.rs" > "$sampler_dir/import.rs"
ROTATE90_SAMPLER_MODULE="$sampler_dir/import.rs" rustc --edition=2024 -O \
  experiments/rotate90_analytic/tools/short_batch_occupancy.rs -o "$sampler_dir/occupancy"
"$sampler_dir/occupancy"
```

### When does the sampler word return?

How early can a pair of scheduled minibatch windows belong to the
periodic tail used in the AdamW proof? The sampler word advances by an
odd increment modulo `2^64`. Its mixer is invertible, so the only raw
draws that require inspection are the preimages of the 4,558 outputs
below the largest rejection threshold. All intervening draws are
accepted. Count those draws in one addition and use the number of
accepted draws modulo 4,655 to recover the next Fisher–Yates bound.

At a wrap of the raw word stream, the accepted-draw residue determines
the entire next wrap. Find the first repeated residue, then locate the
first matching state inside the last transient wrap. The cutoff is the
first completed epoch whose word lies on the resulting cycle. At a
rejection the residue can stay at zero while the sampler waits for its
first accepted draw of the epoch. A rejected draw cannot serve as the
completed epoch boundary.

| Seed | Word after the original 2,000 updates | First periodic continuation epoch boundary | Continuation updates | Epochs in word period |
| ---: | --- | ---: | ---: | ---: |
| 17 | `0x071f95a4d048e62a` | 25,314,164,562,867,622 | 253,141,645,628,676,220 | 182,287,911,362,113,711 |
| 11 | `0x071f95a4d048e620` | 96,515,789,533,557 | 965,157,895,335,570 | 182,287,911,362,113,711 |

The Rust diagnostic finds a word period of 46 raw wraps for both seeds.
The cutoff is far beyond the early continuation for either seed. The
carried training order still has to return under the permutation
induced by a word period. Computing this permutation or any projected
first moment at the cutoff remains open. Lean's executable sampler
agrees on the two starting words. The compressed cycle calculation is
checked against direct stepping on 625 small streams in Rust.

### Do late batches span the individual training rows?

Use the first 518 epochs from the reported cutoff word for each
seed. Each batch gives a row with one entry per training position.
The entry counts how often that position occurs. Every batch has
length 512 or 48, so direct reduction modulo two puts all rows in
an even-parity subspace. Replace the last column by the sum of all
columns divided by 16 before reducing. This is an invertible change
of columns over the rationals, and the new column is still integral.
Its entries reduce to zero for length 512 and one for length 48.

| Seed | Cutoff word | Epochs sampled | Batches used | Rank over `ZMod 2` |
| ---: | --- | ---: | ---: | ---: |
| 17 | `0xc2ad6be02da53e63` | 518 | 5,172 | 4,656 |
| 11 | `0xf2dbf6f8128b806e` | 518 | 5,174 | 4,656 |

Starting these shuffles with the identity order suffices for this
rank calculation. Any carried order permutes the columns of the
original incidence matrix. The full rank over the rationals
therefore holds for every carried order at the given word. This
calculation uses sampler data alone. The compressed cutoff and the
two rank values are computed in Rust. Lean proves that a nonzero
scaled incidence minor on periodic phases places every singleton
training gradient in the real span of the scheduled gradients.
[Lean incidence-to-gradient span](../../src/Transformer/Rotate90/CapriMicro/DivisionBatchIncidence.lean)

From the repository root, fetch the same immutable Rust random source
used by the short-batch diagnostic.

```sh
sampler_dir=$(mktemp -d)
git -C "${GROKKING_SOURCE:-$HOME/rust_projects/grokking}" show \
  a9a2231893f3dc64683bf6e2d8574960b4739d60:experiments/rotate90_complex/src/domain/data.rs \
  > "$sampler_dir/random.rs"
printf '#[allow(dead_code)] #[path = "%s"] mod random;\n' "$sampler_dir/random.rs" > "$sampler_dir/import.rs"
ROTATE90_SAMPLER_MODULE="$sampler_dir/import.rs" rustc --edition=2024 -O --test \
  experiments/rotate90_analytic/tools/sampler_word_cycle.rs -o "$sampler_dir/test"
"$sampler_dir/test"
ROTATE90_SAMPLER_MODULE="$sampler_dir/import.rs" rustc --edition=2024 -O \
  experiments/rotate90_analytic/tools/sampler_word_cycle.rs -o "$sampler_dir/word-cycle"
"$sampler_dir/word-cycle"
"$sampler_dir/word-cycle" --rank
LAKE_ARTIFACT_CACHE=false lake env lean experiments/rotate90_analytic/tools/SamplerWordStart.lean
```
