# Capri-Micro v2

## Question

Which is the smallest Capri-Micro v2 that learns division modulo 97, how fast, and does it then
stay correct while AdamW keeps its rate? v2 is meant to be easier to analyse than v1: one RMSNorm
in each block, every number in FP32, and a learning rate with no schedule.

## The model

Capri-Micro v2 is mask 643 of the normalization search with SiLU: mask 675 of Capri-Norm without
the RMSNorm after the activation (see “Does Capri-Centi need an RMSNorm after SiLU?” in the Field
Notes). With `r_q = RMSNorm(E_q)` the normalized row of token `q` and `J` the quarter-turn of each
pair of channels, `(u, v) ↦ (−v, u)`,

```text
x₀ = r_a + J r_b
x ← x + g · RMSNorm(Down · SiLU(Up · x))      in each of D blocks, g = 1/√(2D)
z_q = ⟨x, r_q⟩
```

Mask 647 adds bit 4 of the search, the RMSNorm of each block's input:
`x ← x + g · RMSNorm(Down · SiLU(Up · RMSNorm(x)))`. Every command takes `--mask 647`; `train`
names its files and checkpoints `m647-w…`. Without the option the mask is 643.

Every RMSNorm has `ε = 10⁻⁵`. Width `W`, depth `D` and FFN width `H` give `97 W + 2 D W H` weights.
The weights start as Capri Initialization v1: the table and each `Up` of variance `1/W`, each
`Down` of variance `1/H`.

Training follows the Capri-Micro protocol of `experiments/rotate90_analytic`: the split of the
seed, minibatches of 512 (ten updates an epoch), the mean cross-entropy, and AdamW with
`β = (0.9, 0.98)`, `ε = 10⁻⁸` unless a trial sets it, one decoupled decay for every weight and a
rate that is constant from the first update. After each epoch the trainer scores both halves of the table, 4,656
equations each. A run is *full* at an epoch where it answers all 9,312 equations, its first
highest logit at the quotient.

## Method

`src/gpu.rs` holds the kernels, in Kernite 0.10. Each one is safe: kernite proves that every
thread writes only its own element and reads nothing the kernel writes, and each launch checks
the lengths the proof leaves to it. The crate forbids `unsafe` code. A matrix kernel runs a thread
for each element of its output and loops over the inner dimension, in FP32 with `fma.rn`; SiLU and
the softmax use `ex2.approx` as the original trainer does. `src/engine.rs` runs the forward pass,
its gradient and AdamW; `src/data.rs` draws the split, the minibatches and the weights draw for
draw as `rotate90_analytic` does.

Checks (`cargo test --release -- --include-ignored`, the GPU tests are ignored by default):

- at W16/D4/H16 and W24/D2/H32, under masks 643 and 647, the GPU logits match a binary64
  forward pass to a relative `10⁻⁴`, and the gradient matches central differences of the
  binary64 loss to a relative `10⁻³` in the table and in each matrix;
- the first AdamW update moves each weight by the rate against its gradient's sign, after the
  decay;
- over 40 AMSGrad updates at W16/D1/H16 the maxima are the running largest `v` bit for bit, each
  weight lands within 10⁻⁶ of a binary64 update made from the same gradient, and a run resumed from
  its checkpoint of update 20 repeats the rest bit for bit;
- the split holds each equation once, and an epoch covers the training half;
- a checkpoint reads back bit for bit.

```sh
cargo build --release
target/release/capri-micro-v2 train 16 4 16 runs/OUT 11,17,23 EPOCHS LR:WD[:EPS]...
```

A trial `0.01:0:1e-4` trains at rate 0.01, decay 0 and Adam's `ε = 10⁻⁴`; `0.01:0` keeps
`ε = 10⁻⁸`. `train` appends one row per epoch to `OUT/w16-d4-h16-curves.csv` (both halves' counts and mean
losses) and one row per run to `OUT/w16-d4-h16-summary.csv`: the first full epoch, the epochs
after it that miss some equation, the last such epoch, the epochs trained and the final counts.
With `--hold N`, a run stops once both halves have been answered for N consecutive epochs.

A fourth field `amsgrad`, as in `0.001:0.01:1e-8:amsgrad`, trains with AMSGrad (Reddi, Kale and
Kumar, “On the convergence of Adam and beyond”) and the same decoupled decay. Each weight then
divides by `√(max v) / √(1 − β₂ᵗ) + ε`, with `max v` the largest `v` it has had, taken before the
bias correction as PyTorch does. Its checkpoints hold `max v` after `v`, and every command that
reads `√v̂` takes it from there.

`--bound C` takes bounded-silu, `c tanh(x/c) σ(x)`, Capri-Milli v3's activation, in place of SiLU; every
command takes it, and `train` names its files `bounded-C-w…`. `--cells N` trains on the first `N` cells of
the training half and scores the same held-out half.

With `--save K` after the trials, `train` also writes the weights, Adam's two moments and the step
count after every K-th epoch, epoch 0 included, to `OUT/ckpt/w32-d4-h32-s11-0.1_0_3e-4/e00025.bin`
and so on (six digits for runs of 100000 epochs or more), and the state at a `--hold` stop.
`metrics W D H DIR SEED LR:WD:EPS` reads them back and writes `DIR/metrics.csv`
(`src/probe.rs`), the metrics of `task.md`:

- the loss, hits and smallest margin `z_label − max_{q ≠ label} z_q` of each half, and the bound
  `W (2 + √(D/2))` on any logit;
- the share of weights whose `√v̂` is below ε, where Adam takes a gradient step;
- `lr · λ_max(P^{−1/2} H P^{−1/2})` with `P = diag(√v̂ + ε)`, and `λ_max(H)`, `H` the Hessian of
  the mean training loss, by 30 rounds of power iteration on central differences of the GPU
  gradient with `‖h w‖ = 10⁻⁵ ‖θ‖`. Steps of `10⁻⁴`, `10⁻⁵` and `10⁻⁶` agree to 0.5% from epoch 25 to
  6000, and 100 rounds agree with 30. A step of `10⁻³` agrees early, but where the loss is below
  `10⁻⁴` it overestimates `λ`: twice at epoch 1000 of the holding run and 60 times at epoch 6000;
- the norms of the table, the `Up` and the `Down` matrices, and the size of the momentum step
  `lr · m̂/(√v̂ + ε)` against them (the table's row by row, averaged);
- the three held-out equations of least margin;
- the same preconditioned sharpness for the loss of each minibatch of the next epoch, replayed
  from the seed: the largest over the nine batches of 512, and the short last batch of 48;
- for the ℓ∞ ball of AdamW (arXiv:2404.04454) the largest weight `‖θ‖_∞`, and of the full-batch
  training gradient `g` the norm `‖g‖₁` and `⟨g, θ⟩`: the Frank–Wolfe gap of `min L` over
  `‖θ‖_∞ ≤ 1/λ` is `⟨g, θ⟩ + ‖g‖₁/λ`.

`edge DIR` writes `DIR/edge.csv` (`src/edge.rs`): the spectral edge of arXiv:2604.06256 §2.3 on
the checkpoints. For each window of 20 consecutive changes `δθ_i` of all weights between
checkpoints it gives the trace of the Gram matrix `⟨δθ_i, δθ_j⟩`, its four largest eigenvalues
and `g₂₃ = σ₂ − σ₃` as shares of the trace, and `k* ≤ 5` of the largest `σ_k/σ_{k+1}`. The source
takes single updates of the attention weights; with checkpoints every epoch a change here spans
the ten updates of an epoch.

`spectra W D H DIR SEED LR:WD:EPS` writes `DIR/spectra.csv` (`src/spectrum.rs`). It reads the
model's table through a readout φ of the quotient: `K̂(a, b) = Σ_q p_q(a, b) φ(q)`, with `p` the
softmax, on the 97 × 96 cells with `b ≠ 0`. The readouts are the multiplicative characters `χ_1`,
`χ_48` and `χ_32` (`χ_k(x) = e^{2πi k log₅ x / 96}`) and the additive `ψ_1`. Through `χ` the task's
kernel `φ(a b⁻¹)` has rank one; through `ψ` it is flat. For each readout the file gives
`r_eff(K̂) = (‖K̂‖_S1/‖K̂‖_S2)²` and the cosine of `K̂` with the task's kernel, on each half. It
also gives the share of the normalized table's power in its 8 strongest multiplicative
frequencies (over `q = 5^j`) and in its 8 strongest additive ones, and the 4 strongest
multiplicative frequencies `k ≤ 48`. It names the three units `q` whose rows the mean and the 8
strongest multiplicative frequencies reconstruct worst, with `‖r_q − r̂_q‖/‖r_q‖`. A test checks the
two extremes: `r_eff = 96` exactly through `ψ_1` and `1` through `χ_1`. Through `χ_1` it also fits
`K̂` with its best rank-one matrix `σ₁ u v*` (200 rounds of power iteration) and gives the largest
distance `|K̂ − σ₁ u v*|` over the training cells and over the held-out cells, the held-out cell
where it is largest, and, against the labels, the largest `|σ₁ u v* − K|` over held-out cells with
`a ≠ 0`. The fit uses no label. A test moves one cell of the task's kernel and finds it.

`characters W D H OUT.csv FILE.bin...` (`src/characters.rs`, S9 of `task.md`) reads the hidden
signals of each checkpoint through products of characters. The signals are:
- each pre-activation `Up_l · x`;
- its SiLU;
- each channel of the normalized write `RMSNorm(Down_l · SiLU(Up_l · x))`.

On the units `a, b ≠ 0`, ordered by `(log₅ a, log₅ b)`, the Fourier transform over `ℤ/96 × ℤ/96`
gives a signal's power on each product `χ_{k₁}(a) χ_{k₂}(b)`. Without the constant, the power
falls in five classes:
- `a` alone (`k₂ = 0`);
- `b` alone (`k₁ = 0`);
- the quotient (`k₁ + k₂ ≡ 0`, a function of `a / b`);
- the product (`k₁ = k₂`, a function of `a b`);
- the rest.

The file also gives the share of the 8 strongest products, and the same share through the additive
characters `ψ_{r₁}(a) ψ_{r₂}(b)` on all `97 × 97` cells as a control. It gives one row per signal
and one per block and kind of signal. Two tests check it:
- `χ(a/b)`, computed with the modular inverse, lands in the quotient; `χ(ab)` lands in the
  product; `3 + χ(a)` lands in `a` with the right powers; `ψ(a − b)` spreads over the
  multiplicative products;
- block 0's pre-activations are exactly `f(a) + g(b)`, and block 1's are not.

`neurons W D H OUT.csv FILE.bin...` (`src/neurons.rs`, S14 of `task.md`) reads each unit of block 0
as a max-margin neuron of Morwani et al. (arXiv 2311.07568, §4). Unit `k` reads `u(a) + v(b)` with
`u(a) = Up_k · r_a` and `v(b) = Up_k · J r_b`, and its write reaches logit `q` through
`w(q) = Down_k · r_q`, exactly at depth 1. For each of `u`, `v` and `w`, indexed by the discrete
log, the command gives the dominant character `χ_k` (`k` and `96 − k` folded), its share of the
power without the constant, and the alignment `cos(φ_u − φ_v − φ_w)` at the dominant `k` of `u`.
The alignment is the sign with which the quadratic part of SiLU helps the label. Tests check
that synthetic single-frequency units are read with their frequency and alignment, and that the
signals rebuild the pre-activations and the depth-1 logits exactly.

`explain W 1 H OUT.csv SEED FILE.bin...` (`src/explain.rs`, S15 of `task.md`) changes a one-block network
and counts its right answers. At depth 1 the logits are exactly

```text
z_q(a, b) = ⟨r_a, r_q⟩ + ⟨J r_b, r_q⟩ + (g / s) Σ_k f(u_k(a) + v_k(b)) w_k(q),
```

with `f` the activation and `s` the RMS of the cell's raw write. The changes are:
- the rows `r`, split over the discrete log into a constant and 48 frequencies, keep only some of
  them, or have some turned by `x → x · 5^shift`, in the numerator, the divisor, the candidate or all
  three. *Main* are the frequencies with at least 5% of the units' strength, `rms u · rms v · rms w`,
  read from the weights alone, without a look at any answer;
- each unit's `u`, `v` and `w` keep only the constant and one frequency, or some units are dropped;
- `f` keeps only its odd part `t(h)/2` or its even part `t(h) tanh(h/2) / 2`, which add up to it
  (`t(h) = h` in SiLU, `c tanh(h/c)` in bounded-silu), or is replaced by `h/2 + h²/4`;
- the path past the block, the block, or one of the parts of `decompose` is left out.

For each it gives the share of right answers, that of answers at the place the turn should move them to,
the least and the median margin and the loss, on the training half and on the held-out half, over the
9,216 cells with `a ≠ 0` and against all 97 candidates. The last file gets every test, the others a short
list. It also compares the clock's amplitudes with those that each unit's three waves should make. The
tests check that the tables give the model's logits, that a turn of all frequencies is another number,
that a clock made by hand divides and has the margin its formula says, and that the two parts of the
activation add up to it.

`figures W D H DIR OUT.json` (`src/figures.rs`) writes the data of the Field Notes article
“Capri-Micro divides with Dirichlet clocks” from a `--hold` cohort in `DIR`: for each seed of
`DIR/wW-dD-hH-summary.csv`, its hold summary; at its stop checkpoint, the clock's amplitudes and
phases, the weakest held-out cell split into parts, the smallest margins, the label lifts and the
summary of the units; its held-out loss every tenth epoch, with `DIR/cont-sSEED/curve.csv` appended
when there is one, the epochs with a wrong answer and the most cells wrong in each run of them,
and when the loss first falls below
`log 2 / 4656` and when it stays there. At epoch 0 and at the stop it reads row 0 and candidate 0,
which the clock leaves out (`src/row_zero.rs`), splitting each score into the a term
`⟨r_a, r_q⟩`, the b term `⟨J r_b, r_q⟩` and the block term: row 0's smallest margin and the mean
lead of candidate 0 over each cell's strongest rival in each term; the identity vote
`s(a) − mean_{q≠0} s(q)` over the cells with `a ≠ 0`, `b ≠ 1`; the common axis of the nonzero
rows (`|mean|² / 128`, their mean cosine, `cos(r_0, mean)`); `r_0`'s share of power in the span of
the rows' waves at the frequencies with at least 5% of their power without the constant, beside
`dimension / 128` for a random direction; and on the other rows, the smallest `z_answer − z_0` and
the cells where 0 is the strongest rival. `cargo test --release row_zero -- --ignored` checks
on seed 11's stop checkpoint that the three terms keep the margin 0.5681 of the cell (68, 52).
For the first seed it adds four units' `u`, `v`, `w` at
epochs 0, 250, 2750 and the stop, and its held-out cells. The article's copy is regenerated with

```sh
target/release/capri-micro-v2 figures 128 1 128 runs/hold ../rotate90_analytic/blog/src/dirichlet-runs.json
```

`decompose W D H SEED OUT FILE.bin...` (`src/decompose.rs`, S10 of `task.md`) follows the logits
through characters. On the units `a, b, q ≠ 0`, it takes the logits less each cell's mean over
`q` and splits them into five orthogonal parts:
- the task part, a function of `a / (b q)` alone, that is `Σ_k c_k χ_k(a) χ̄_k(b) χ̄_k(q)`. It
  gives every cell the same margin, the *task margin*;
- the bias, a function of `q`;
- the `a` part, a function of `(a, q)` less the bias;
- the `b` part, a function of `(b, q)` less the bias;
- the rest, which differs from cell to cell.

For each checkpoint `OUT.csv` gives:
- the parts' shares of the power and the task margin with its rival offset;
- the least margins and the rest's size on each half;
- the same split for the training gradient in the logits, and for the change since the previous
  file;
- the change in the margin of the weakest held-out cell, divided exactly between the parts.

`OUT-frequencies.csv` gives the task part's amplitude `2|c_k|` and phase for each character. Two
tests check that each kind of term lands in its part, that the parts are orthogonal, and that a
known change to one cell is divided between the parts in the amounts computed by hand.

`rest W D H OUT.csv FILE.bin... [--cell A B RIVAL]` (`src/rest.rs`, S11 of `task.md`) traces the
rest of the logits to its sources. The logits are exactly `⟨x₀, r_q⟩ + g Σ_l ⟨v_l / s_l, r_q⟩`, with
`v_l` the raw write of block `l` and `s_l` its RMS, so the rest splits exactly between:
- `x₀`, which has none;
- in each block, the write at a fixed scale, split by the class of each channel's products
  `χ_k1(a) χ_k2(b)`: those with `k₁ = 0` or `k₂ = 0`, the quotient, the product and the other
  pairs;
- the modulation `v_l (1/s_l − 1/s̄_l)` by the normalization.

Separately, it also splits between the readout's character part and its residual. The rest itself
splits into four parts:
- the clock `χ_k(a/(bq))` modulated by the column `b`, a function of `(b, a/q)`;
- the clock modulated by the row, a function of `(a, bq)`;
- the clock modulated by the label, a function of `(q, a/b)`: cross-talk;
- a broadband remainder.

For each source the command gives:
- its share of the rest, of the column part and of the remainder;
- its part of the margin of a chosen cell.

It also gives each column's clock margin and the rest's strongest products. Three tests check
that:
- the sources add up to the rest of `model::logits`;
- each modulated clock lands in its part, and the parts are orthogonal;
- the 3D transform finds a product of characters.

Twelve commands look at the dynamics (S7 of `task.md`; `src/drift.rs`, `src/flow.rs`,
`src/average.rs`, `src/lazy.rs`, `src/velocity.rs`):

- `drift W D H DIR SEED LR:WD:EPS` writes `DIR/drift.csv`. For each pair of consecutive
  checkpoints it gives the held-out cell of least margin. It also extrapolates the first
  checkpoint's AdamW step over the epochs between them and compares the predicted margin changes
  of the held-out cells with the actual ones.
- `rivals W D H DIR SEED LR:WD:EPS` writes `DIR/rivals.csv`. It takes the 8 held-out cells of
  least margin at the last checkpoint and gives, at every checkpoint, each cell's strongest wrong
  class and its margin.
- `readout W DIR` writes `DIR/readout.csv`, the geometry of the readout rows `r_q` of the units
  ordered by `log₅`:
  - `d_Δ = mean_q ‖r_q − r_{q·5^Δ}‖² / mean_q ‖r_q‖²` for `Δ = 1..48`;
  - the power `p_k` at multiplicative frequency `k`, with `96 − k` folded in.

  A test checks `d_Δ = 2 Σ_k p_k (1 − cos 2πkΔ/96)`.
- `attribute W D H EARLY LATE A B RIVAL` prints the margin of cell `(A, B)` against `RIVAL` at
  two checkpoints. For each group of weights (the embedding rows of `A`, `B`, the label and the
  rival; the other rows; `up` and `down` of every block) it also prints two changes of that
  margin:
  - from reverting the group to `EARLY` inside `LATE`;
  - from moving the group alone to `LATE` inside `EARLY`.
- `influence W D H DIR SEED LR:WD:EPS A B RIVAL FROM TO` takes the checkpoints of epochs
  `FROM..=TO`. Between consecutive ones it predicts the change of that margin to first order: the
  margin's gradient against the step `−S·lr·g/(√v̂ + ε)` over the `S` updates, with `g` the
  full-batch training gradient and `v̂` read from the first checkpoint. It writes two files:
  - `DIR/influence-A-B.csv`, with the prediction per pair and per weight group;
  - `DIR/influence-A-B-cells.csv`, with each training cell's share of the prediction, summed
    over the pairs.

  A test checks the GPU gradient of the margin against central differences of the binary64
  model.
- `flow W D H DIR SEED LR:WD:EPS FROM TO [STRIDE]` (`src/flow.rs`) takes the checkpoints of
  epochs `FROM, FROM + STRIDE, …` up to `TO`. Between consecutive ones it writes three groups of
  numbers to `DIR/flow.csv`, or to `DIR/flow-STRIDE.csv` when a stride is given:
  - the change of the effective rank `r` of `K̂` through `χ_1`;
  - its first order along the actual change of `K̂`, split into training and held-out cells;
  - the same quantities for the step of the full-batch gradient under Adam's preconditioner.
    This includes how far that step moves `K̂` against the actual change, and the exact change
    of `r` that it causes.

  The first order uses `dr = Re Σ conj(W) dK̂` with `W = (2S₁/S₂²)(Q − (S₁/S₂²)K̂)`. Here `Q` is
  the polar factor, which one-sided Jacobi gives (`spectrum::polar`). Tests check two things:
  - this formula and the singular values against central differences and `singular_values`;
  - the GPU gradient of `Re⟨W, K̂⟩` against the binary64 model.
- `average W D H DIR SEED LR:WD:EPS FROM WINDOWS EPOCHS` (`src/average.rs`) replays the run
  update by update from `DIR/e{FROM}.bin`, after skipping `10·FROM` batches of the sampler. It
  checks every replayed epoch bit for bit against its checkpoint and reports how many differ.
  The replay is cut into `WINDOWS` windows of `EPOCHS` epochs, and each window has a center, the
  mean of its weights. Three models predict the step from one center to the next:
  - the full-batch gradient at the window's first weights;
  - the full-batch gradient at the center;
  - the full-batch gradient averaged over the window's weights.

  Each model's gradient is taken under Adam's preconditioner. The models are compared with the
  actual step in the weights, in `K̂` and in the first order of `r`, in
  `DIR/average-EPOCHS.csv`. Each weight group's part of the actual step and of the center
  model's step goes into `DIR/average-EPOCHS-groups.csv`. `DIR/average-EPOCHS-spheres.csv`
  (`src/sphere.rs`) follows the rows of `E` and each `Down_l`, which the table sees only through
  their directions, and each `Up_l` as a control. For each one it gives:
  - the radius, its growth over the window, and the first-order and centrifugal parts of that
    growth;
  - the angular path within the window and the angular swing about the center;
  - the angle the center's direction turns, the angle the center model would turn it, and the
    cosine of the two turns.
- `resume W D H DIR SEED LR:WD:EPS FROM EPOCHS MODE OUT [--save EVERY]` continues the run from
  `DIR/e{FROM}.bin`, AdamW state included, for `EPOCHS` epochs of 10 updates each. It writes
  `OUT/curve.csv` and a checkpoint every `EVERY` epochs (25 by default) and at the last epoch, so
  `spectra` and `drift` read `OUT` as a run and a later `resume` can continue it.
  `MODE` sets the batches:
  - `mini` uses the run's own sampler and skips `10·FROM` batches, which reproduces the run;
  - `mini:S` uses a sampler with seed `S`;
  - `full` takes every update on the whole training half.

  It prints the share of weights with `√v̂ ≥ ε` and the median `√v̂/ε`, at the start and at the
  end.
- `linear W D H DIR SEED FROM TO...` prints, for each `TO`, how well the model linearized at
  `DIR/e{FROM}.bin` gives the logits of `DIR/e{TO}.bin` (`src/lazy.rs`). It compares `Δz` with
  `J(θ₀)·δ` and with the midpoint `J((θ₀ + θ₁)/2)·δ`, `δ = θ₁ − θ₀`, on both halves, after
  subtracting each cell's mean over the classes. It also gives the correlation of the held-out
  margin changes, each taken against the cell's final rival. `J·δ` is a central difference along
  `δ`; a test checks it against the binary64 model.
- `margins W D H DIR SEED LR:WD:EPS` writes `DIR/margins.csv`. For each checkpoint and half it
  gives the loss and the least, 1% quantile and median margin, and it counts the held-out cells
  below the least training margin.
- `velocity W D H DIR SEED LR:WD:EPS` writes `DIR/velocity.csv` (`src/velocity.rs`). Under the
  gradient flow of the train loss `L`, each margin moves in loss time `s = −log L` at
  `v = ⟨∇m, G⟩/‖G‖²`, `G = −∇L/L`. For each checkpoint it gives:
  - `s` and `‖G‖`;
  - the train velocities: least, median, and the mean weighted by loss, which is ≈ 1;
  - the held-out velocities: least with its cell, median, and how many are below 0;
  - the margin and velocity of the weakest held-out cell.
- `units W D H EARLY LATE A B` prints, for each block, the mean `|Up·x|` on cell `(A, B)` and the
  hidden units whose pre-activation there changes sign between the two checkpoints, in binary64
  (`model::preactivations`).

## Runs

All runs use β = (0.9, 0.98) and batches of 512. A trial is rate : decay : ε, with a constant rate,
or rate : decay : ε : recipe (`src/recipe.rs`, S8 of `task.md`). A recipe joins with `+` the changes
`ls=A` (labels smoothed by A), `cap=M` (no gradient from a cell of margin ≥ M), `up=L` (ℓ² on `Up`),
`freeze=E` (no `Up` gradient from epoch E), `wsd=S-E` (rate constant to epoch S, then linear to 0
at epoch E) and `amsgrad` (above).
`grid` ran on `rotate90-analytic capri-micro-v2 W D H runs/capri-micro-v2/grid 11,17,23 TRIALS
--full-table --whole`; it records the held-out count of each epoch and the first epoch at which
both halves are full. Every other run is `target/release/capri-micro-v2 train` with the trials
listed.

| Run | Shapes | Seeds | Epochs | Trials |
| --- | --- | --- | ---: | --- |
| cross-check | W16/D4/H16 | 11, 17 | 5 | 0.01 : 0.01 : 1e-8 |
| grid | W16/D4/H16, W16/D8/H16, W24/D4/H24, W32/D4/H32 | 11, 17, 23 | 600 | {0.003, 0.01, 0.03, 0.1} : {0, 0.001, 0.01, 0.1} : 1e-8 |
| eps | W32/D4/H32 | 11, 17, 23 | 1000 | 0.01 : 0 : {1e-8, 1e-6, 1e-5, 1e-4, 1e-3} |
| search | W32/D4/H32 | 11, 17, 23, 29, 31 | 1500 | {0.01, 0.03, 0.1} : 0 : {1e-8, 3e-5, 1e-4, 3e-4}; 0.01 : {0.01, 0.1} : 1e-4 |
| search | W16/D4/H16 | 11, 17, 23 | 2000 | {0.01, 0.03, 0.1} : {0, 0.01} : {1e-8, 1e-4} |
| search | W24/D4/H24, W16/D8/H16 | 11, 17, 23, 29, 31 | 1500 | {0.01, 0.03} : 0 : {1e-8, 1e-4} |
| narrow | W32/D2/H32, W32/D4/H16 | 11, 17, 23, 29, 31 | 1500 | 0.03 : 0 : 3e-4; 0.1 : 0 : {3e-4, 1e-3} |
| narrow | W24/D4/H24 | 11, 17, 23, 29, 31 | 1500 | {0.03, 0.1} : 0 : {3e-4, 1e-3} |
| confirm | W32/D4/H32 | 11, 17, 23, 29, 31, 37, 41, 43, 47, 53 | 2500 | {0.1, 0.2} : 0 : {3e-4, 1e-3}; 0.1 : 0.001 : 3e-4; 0.03 : 0 : 3e-4 |
| recipe | W32/D4/H32 | 11, 17, 23, 29, 31, 37, 41, 43, 47, 53 | 700–2500 | 0.1 : 0 : 3e-4 : {cap=6, cap=7, wsd=300-600, wsd=600-1200, wsd=1200-2400}; ls=0.01 on 29, 37 |
| recipe | W32/D4/H32 | 29 | 2600 | 0.1 : 0 : 3e-4 : wsd=1500-2500 |
| bounded | W128/D1/H128, `--bound 6` | 11, 17, 23, 29, 31, 37, 41, 43, 47, 53 | 10000, `--hold 1000` | 0.001 : {0.01, 0} : 1e-8 |
| bounded/cells-N | W128/D1/H128, `--bound 6`, `--cells N` | 11, 17, 23, 29 | 20000 updates | 0.001 : 0.01 : 1e-8 |
| race/seeds | W128/D1/H128, `--bound 6` | weights, split and batches 1001–1200 each | 300 | 0.001 : 0.01 : 1e-8 |

A run *holds* when it has no miss in the last third of its epochs.

## Findings

**The kernels reproduce the original engine.** On the cross-check, the held-out count of every
epoch equals that of `rotate90-analytic capri-micro-v2 16 4 16`, the same model on the
layer-by-layer engine of `rotate90_analytic` with FP32 products: 76, 77, 79, 83, 91 on seed 11 and
82, 83, 82, 80, 90 on seed 17. The first search run of W32/D4/H32 (seed 11, 0.01 : 0) repeats
the grid's epochs too: full at 117, then misses to the end.

**At Adam's usual ε = 10⁻⁸, no rate and no decay keeps the answer.** In `grid`, W16/D4/H16 is
never full; its best held-out count is 4,645. The three larger shapes reach full on most runs,
then miss again. Over the runs full before epoch 500, held-out misses fall on 32–100% of the
later epochs for W16/D8, 5–95% for W24/D4 and 17–81% for W32/D4. Only 1 of 92 such runs has
no miss in epochs 501–600. The misses hit the training half too. In W32/D4 at 0.01 : 0, the
training loss falls to about 10⁻⁴ but jumps to 10⁻² every few dozen epochs, through epoch 1000.

**A larger ε stops the jumps.** In `eps`, at ε ≤ 10⁻⁶ the jumps go on to the end. At ε = 10⁻⁵
seed 11 is quiet after its last miss at epoch 743. At ε = 10⁻⁴ seed 11's loss falls smoothly from
about epoch 300; the last misses of the three seeds are at epochs 249, 525 and 434. At ε = 10⁻³
seed 11 stalls with the loss near 10⁻³, and one held-out equation flickers to the end. ε barely
moves the first full epoch: 117–240 at every ε. A hypothesis, not measured here: while
`√v̂ ≫ ε`, Adam's step is about the rate however small the gradient, too large near a minimum
with a small loss; once `√v̂ < ε` it becomes a gradient step of rate `lr/ε`, which shrinks with
the gradient.

**Decay breaks the hold.** W32/D4/H32 at 0.01 : 0 : 1e-4 holds on 5/5 seeds; with decay 0.01 or
0.1 on none, with last misses at epochs 1002–1500. In `confirm`, decay 0.001 at 0.1 : · : 3e-4
holds on 2/10 seeds against 9/10 without it. A hypothesis: the table and each `Down` reach the
loss only through an RMSNorm. Decay shrinks them without changing the function, and that turns
each step through a larger angle.

**The smallest model that holds is W32/D4/H32, 11,296 weights.** W16/D4/H16 is never full in
2000 epochs at any of its 12 trials; the best run answers 9,308 of 9,312. W16/D8/H16 (5,648
weights), W24/D4/H24 (6,936), W32/D2/H32 and W32/D4/H16 (7,200 each) are full on most seeds.
But apart from one run of W32/D4/H16, none holds, at ε 10⁻⁴ to 10⁻³ as well. On W24/D4/H24
at 0.01 : 0 : 1e-4, the training loss stays between 2·10⁻³ and 3·10⁻² in epochs 1251–1500.

**Recommended trial: W32/D4/H32 at 0.1 : 0 : 3e-4.** On 10 seeds and 2500 epochs, every seed is
full by epoch 38–120 (median 59), and 9 hold. Their last misses fall at epochs 69–576.

Seed 29 is the exception. It has no miss from epoch 251 to 1750. Then one held-out equation is
missed on most epochs to the end, while the training loss falls smoothly from 9·10⁻⁵ to 7·10⁻⁵.
That is a slow drift, not a jump. It ends later. Continued with its own batches, the run flickers
over epochs 7466–7552 and has no miss from epoch 7553 to 8500. From epoch 1250 the training is the
gradient flow of the training loss: full batches and rates 0.025–0.5 at the same rate × time give
the same margins (S7g–S7h of `task.md`). That flow puts the end of the drift at epoch 7550. It also
predicts a second drift, and the run confirms it. Another held-out cell, (14, 1), is missed from
epoch 22,871 on: to epoch 25,000 in the run, and to the equivalent of 50,000 in the flow. So seed 29
does not hold (S7l of `task.md`).

The neighbours do worse:

| Trial | Full | Full by epoch | Hold |
| --- | ---: | --- | ---: |
| 0.1 : 0 : 1e-3 | 10/10 | 42–262 | 8/10 |
| 0.2 : 0 : 3e-4 | 10/10 | 42–1977 | 8/10 |
| 0.2 : 0 : 1e-3 | 9/10 | 60–1404 | 8/10 |
| 0.03 : 0 : 3e-4 | 9/10 | 68–272 | 9/10 |

**What holds the held-out cells: stopping the flow in time.** Since the late phase is the gradient
flow of the training loss, lr and ε only set its speed. A recipe can act only through the loss, a
regularizer or the schedule (S8 of `task.md`). On the 10 seeds of the recommended trial:

| Change | Hold |
| --- | ---: |
| rate to 0 over epochs 600–1200 (`wsd=600-1200`) | 10/10 |
| no gradient from cells of margin ≥ 7 (`cap=7`) | 9/10 |
| the same at margin 6 (`cap=6`) | 7/10 |
| labels smoothed by 0.01 (`ls=0.01`) | 0/2, optimizer jumps |

With `wsd` the weights are fixed from epoch 1200. What decides is the flow time τ, the epochs at
rate 0.1 that the schedule amounts to. τ = 450 (`wsd=300-600`) freezes seeds 17 and 31 before
their last miss: 8/10. τ = 900 and τ = 1800 hold 10/10. τ = 2000 (`wsd=1500-2500`) freezes seed 29
inside its drift, which the flow starts at τ = 1845. The margin caps stop by themselves, but at a
time the margins set: three seeds at cap 6, and one at cap 7, stop with a held-out cell wrong.
The window (576, 1845) is measured on these 10 seeds, not derived.

**The units compute in Dirichlet characters.** `characters` (S9 of `task.md`) reads every hidden
signal through the products `χ_{k₁}(a) χ_{k₂}(b)` of multiplicative characters, and through
additive ones as a control. The table holds the 10 seeds of `cap=7` at epoch 2500, and
initialization for seeds 11 and 29. The top-8 shares are medians over the units of a block:

| Signal | Top 8, `χ` | Top 8, `ψ` | Quotient `k₁ + k₂ ≡ 0` | Product `k₁ = k₂` |
| --- | ---: | ---: | ---: | ---: |
| any signal at initialization | 0.14–0.19 | 0.13–0.17 | ≤ 0.002 | ≤ 0.002 |
| `Up₀ · x` | 0.96–0.99 | 0.10–0.12 | 0 | 0 |
| `SiLU(Up₀ · x)` | 0.83–0.90 | 0.09–0.10 | 0.09–0.11 | 0.08–0.10 |
| write of block 0 | 0.62–0.71 | 0.08–0.14 | 0.34–0.50 | 0.02 |
| `Up₃ · x` | 0.88–0.94 | 0.07–0.14 | 0.16–0.46 | ≤ 0.01 |
| write of block 3 | 0.69–0.80 | 0.02–0.05 | 0.67–0.78 | ≤ 0.013 |

The chain runs in three steps:
- each pre-activation lies on a few products of the table's own frequencies, and block 0's is
  exactly a sum `f(a) + g(b)`;
- SiLU makes functions of `a / b` and of `a b` in equal parts;
- the writes keep the quotient and drop the product.

This is a clock on logarithms: `cos(ω log a)` and `cos(ω log b)` become `cos(ω (log a − log b))`.
The basis appears with the solve (seed 29: epoch 20, train 894/4656; seed 11: epoch 30). It does
not change in seed 29's drifts: these move coefficients inside it. Limits: one shape, eight of the
ten seeds only under `cap=7`, and the dynamics have not been decomposed by character.

**The training dynamics in characters: a clock that generalizes, and a rest that does not.**
`decompose` (S10 of `task.md`) splits the logits into a task part, a function of `a / (b q)` and
hence of the characters `χ_k(a) χ̄_k(b) χ̄_k(q)`, and parts that depend on the cell. Seeds 11 and 29,
the real runs to epoch 2500, and the flows to equivalent epoch 50000:
- At initialization the logits copy the inputs. The `a` and `b` parts, `⟨r_a, r_q⟩` and
  `⟨J r_b, r_q⟩`, hold 0.54 and 0.40 of the power.
- The solve recruits characters one at a time. Seed 29 builds `χ_19` alone, from amplitude 0.56
  at epoch 15 to 15.6 at epoch 30, and by epoch 20 the task part already holds 0.86 of the power.
  But one character cannot separate the classes: `19 · 5 ≡ −1`, so the task margin stays 0.07.
  `χ_14` arrives at epoch 40 (amplitude 6.6), when 4312 of 4656 training cells are right. More
  characters follow (45, 38, 28), and amplitude moves away from the first ones. Every phase stays
  within 0.09 of 0: each character peaks at the label.
- Late, the task part is a clock that only improves. The ℓ² norm of its amplitudes holds at
  14–15, while the task margin rises 12.1 → 15.4 (seed 29) and 11.9 → 15.6 (seed 11). The flow
  moves amplitude between characters: in seed 29, `χ_14` 9.8 → 4.9 and `χ_38` 5.4 → 8.2; in seed
  11 a new character, `χ_10`, grows to 4.8. This margin is the same on every cell, held-out or
  not.
- The rest is the part that differs from cell to cell. It is small in power (0.05–0.06) but has
  an RMS of 2.5–2.8 per logit, the same on training and held-out cells, and it does not shrink
  late. From equivalent epoch 20000 it makes 68–74% of the logits' motion, and 83–88% of the
  training gradient lies in it.
- Both drifts of seed 29 are rest. Cell (14,1) loses 3.98 of margin over equivalent epochs
  20000–22500: 3.95 of it is rest, and the task part gains 0.04. The first drift, its recovery,
  and seed 11's dips divide the same way.

So a held-out cell is right as long as its rest deviation stays below the task margin. The task
margin is a function of about 48 amplitudes and grows. The rest is where the generalization gap
`Γ` lives.

**Where the rest comes from: intermodulation in the blocks.** `rest` (S11 of `task.md`) traces the
rest of seeds 29 and 11 at several checkpoints and across both drifts. The sources add up to it
to within 10⁻¹².
- The input and the readout do not make it. `x₀` gives exactly nothing. Of the rest, 89–96%
  passes through the same characters of the readout that carry the task (seed 29: 14, 19, 28,
  38, 45); the rows' residual outside them gives 4–11%.
- The blocks make it by mixing characters. Several sources contribute:
  - products `χ_k1(a) χ_k2(b)` of unrelated frequencies (`k₁ ≠ ±k₂`) in the writes give 62–69%
    of it, more in deeper blocks: 0.09–0.12 in block 0, 0.16–0.23 in blocks 2 and 3;
  - the RMSNorm of the writes, whose scale differs from cell to cell, gives 12–21%, mostly in
    blocks 0 and 1 (36% at epoch 100);
  - the quotient read at another frequency of `q` gives 10–14%;
  - products `χ_k(ab)` give 2–12%.
- Half the rest is harmless. 47–62% of it is the clock with amplitudes that depend on the column
  `b`. Two thirds of that comes from the unrelated products and a third from the RMSNorm. Every
  column keeps a positive clock margin: at least 7.5 in seed 29 at epoch 1250, and 12.9–16.5 in
  column `b = 1`. Cross-talk adds 10–14% and the row 2–4%.
- The drifts sit in the broadband remainder, 25–37% of the rest, whose strongest product holds at
  most 1.2% of it. In cell (92,1), over equivalent epochs 1250–5000, the remainder goes
  −11.1 → −19.6, and the column part moves by only −1.1. In cell (14,1), over 20000–25000, it
  goes −18.5 → −30.7, and the column part by −0.3. Each drift has several sources:
  - in (92,1), block 2's unrelated products (−3.2), block 2's RMSNorm (−2.8) and block 3's
    (−1.2);
  - in (14,1), the unrelated products of blocks 3 and 2 (−4.6, −3.8) and block 0's RMSNorm
    (−2.7).

So the rest is intermodulation distortion. The SiLU of a sum of characters makes products of
every pair of them, and the RMSNorm multiplies each write by a function of the cell. Some of
these products survive the write and are read through the clock's own characters. Its column
half rescales each column's clock; its broadband part is what the late flow moves.

**How one block divides, by intervention.** `explain` (S15 of `task.md`) changes one-block networks,
W128/D1/H128, and counts the right answers among the held-out cells with `a ≠ 0`. Three cohorts of the same
ten seeds at their stops: SiLU without decay (`runs/hold`), and bounded-silu, `c = 6`, with Capri-Milli v3's
decay 0.01 and without (`runs/bounded`). The norm is v3's in all of them. Medians, and the range over the
ten networks:

| Change | SiLU, decay 0 | bounded, 0.01 | bounded, 0 |
| --- | --- | --- | --- |
| none | 100.0% (100.0 to 100.0) | 100.0% (100.0 to 100.0) | 100.0% (99.9 to 100.0) |
| the main frequencies of the rows alone | 99.9% (99.9 to 100.0) | 99.9% (99.8 to 100.0) | 100.0% (99.8 to 100.0) |
| without them | 3.5% (0.8 to 10.3) | 3.1% (1.7 to 7.4) | 3.7% (1.7 to 11.1) |
| the four strongest frequencies alone | 99.4% (97.6 to 99.9) | 99.4% (97.7 to 99.9) | 99.3% (0.0 to 100.0) |
| the main ones turned in the numerator: at the foretold answer | 99.3% (96.3 to 100.0) | 99.5% (88.7 to 100.0) | 99.3% (91.0 to 100.0) |
| the odd part of the activation alone | 1.2% (1.0 to 1.6) | 1.6% (1.4 to 1.8) | 1.5% (1.2 to 1.9) |
| the even part alone | 1.0% (0.8 to 1.2) | 1.0% (0.8 to 1.2) | 1.0% (0.9 to 1.2) |
| without the path past the block | 96.3% (94.4 to 97.8) | 97.3% (96.1 to 98.1) | 97.0% (95.9 to 97.8) |
| each unit cut to one wave | 99.5% (98.1 to 99.7) | 98.9% (15.9 to 99.8) | 99.5% (98.6 to 99.8) |
| the 64 strongest units of 128 alone | 91.3% (86.4 to 99.0) | 95.0% (15.2 to 98.0) | 95.8% (84.2 to 98.2) |
| the candidates' rows cut to the main frequencies | 100.0% (100.0 to 100.0) | 100.0% (100.0 to 100.0) | 100.0% (100.0 to 100.0) |


- **The waves carry the answer.** The main frequencies, 7 to 10 of 48, hold 28% to 29% of the rows' power
  and are enough; the rows' constant has 63%, the other frequencies the rest. As many additive waves answer
  1.2% to 1.5%. Turned by `x → x · 5^shift` in one role, the main frequencies move the answer by that shift;
  the others, turned, leave it where it is. Four frequencies are enough for 99% in the median, but not on
  seed 23 of the third cohort, where the four strongest, 6, 36, 16 and 32, are all even: even characters
  cannot tell `q` from `−q`, the two tie, and a tie is counted as wrong; with the fifth, 13, 99.98% are
  right. No single frequency is needed: at least 98.9% stay right without any one.
- **The even part of the activation divides, the odd part cancels.** The clock, the part of the logits that
  depends on `a / (b q)` alone, comes from the even part. The odd part is as needed all the same: the path
  past the block votes for `q = a` and the even part adds functions of one number, and the odd part takes
  both away. In the numerator's part of the logits the three have the sizes 9.6, 10.2 and 16.0, and 2.8 is
  left (bounded, 0.01). `h/2 + h²/4` in place of the activation answers 37%, 57% and 44% in the three
  cohorts: the inputs, median 1.0 in SiLU, are too large for it.
- **The units' waves give the clock.** With each unit's `u`, `v` and `w` reduced to one wave at the
  frequency of `u`, the activation of their sum gives the clock's margin to a few percent in the median, 80%
  to 105% over the networks. The formula to second order, `Σ ABC cos(φ_u − φ_v − φ_w) / 8`, is 1.2 to 1.8
  times too large.
- **What limits the hidden cells is kept in part in the candidates' rows.** The clock alone has a margin of
  24 on every cell, and the least held-out margin is 0.9, 1.5 and 1.7 in the medians. With the candidates'
  rows cut to the main frequencies it rises to 4.6, 5.3 and 4.7, on all 30 networks and at all 106 trained
  checkpoints of the SiLU cohort, and every held-out cell is right; the least trained margin falls from 19
  to 7, 9 and 8. One network, bounded without decay on seed 11, still missed 3 held-out cells after 10,000
  epochs: so cut, it answers all. The frequencies are read from the weights, not from the answers. The other
  frequencies add 2.8 to the right answer's score on trained cells and 1.2 on held-out ones (medians,
  bounded, 0.01).
- **Decay changes little.** Between 0.01 and 0 neither the share of the other frequencies nor the least
  margin over the clock's differs (4 networks one way, 3 or 6 the other). The units are the purer waves
  *without* it on 9 networks, with one tie; on seeds 11 and 43 only the ones trained with decay fall to 16%
  and 89% when each unit is cut to one wave. That was not predicted.

- **Between 25% and 30% of the table the rule appears.** Bounded-silu, decay 0.01, 20,000 updates on `N` trained
  cells, seeds 11, 17, 23 and 29: every trained cell is right at every `N`, and of the held-out half are right

  | `N` | 466 to 1862 (5% to 20%) | 2328 (25%) | 2794 (30%) | 3259 (35%) | 3725 (40%) | 4656 (50%) |
  | --- | --- | --- | --- | --- | --- | --- |
  | held out | 1.8% to 2.2% | 2.7% to 9.2% | 93.7% to 98.3% | 99.6% to 99.9% | 99.4% to 100% | 99.9% to 100% |

  The number of updates is a choice: at 25% the networks may still be on their way.

Of the nine predictions written before the SiLU networks were read, the second (either part of SiLU alone,
and its second-order form), the fifth in its second half (units of one wave have the larger least margin)
and the sixth (half of the units are enough) failed, and the seventh as a formula to second order. Of the
seven written before the bounded networks were read, a to f held as medians and g, that decay makes the
solution cleaner, failed. Limits: one shape, one block, no attention; the 5% that makes a frequency main is
a choice; the clock is a mean over all cells, so that it answers all of them is no evidence by itself.

**Why training finds waves, and why each network finds others.** S16 of `task.md`; fifteen tracks of
runs, each attacked by a reviewer with runs of its own and corrected. The notes of a track are
`waves/<track>.md`: `symmetry`, `equations`, `causes`, `prediction`,
`planting`, `census`, `timeline`, `groups`, `memory`, `count`, `ideal`, `swap`, `fit-sufficient`,
`fit-sensitivity`, `fit-learned`. Runs on the processor were made before the tracks
were merged; the merged trainer rounds in another way, so it repeats them only up to rounding. Four networks
trained on the graphics card were repeated after the merge, bit for bit to epoch 45. Networks are W128/D1/H128 with bounded SiLU at c = 6, half of the
table and 300 epochs unless said otherwise. A *winner* is a frequency with at least 5% of the units'
strength. The *start* is the random first weights. A *cause* below was changed on purpose; what was
only read off is called a reading.

In short: waves come from the symmetry of the table. That symmetry treats the frequencies alike, so it
cannot choose among them, and the accidents of the first weights and of the training half do. About a
third of the final strengths is traced to two causes in the first weights, another 0.29 is decided by
the start in a way these scores do not read, 0.25 by the half together with the start, by an unknown
mechanism.

| Step | Status | Number |
| --- | --- | --- |
| The table couples a wave only to itself, so a single free unit ends in one wave | derived; seen on free units | 100% of the units with the constant removed |
| With the symmetry the network uses waves; on a rule without it, it learns the rule without waves | intervention on the table, 3 networks a table | 0.84 of a unit's power in one wave; without symmetry 94% held out (median; one network 78%) and no waves |
| A whole network ends in waves *because* a single unit does | guess | |
| Training first writes a list of the cells; a wave is paid by all cells at once and overtakes a list unit near 2,000 cells | price derived and computed; that it is the reason is a guess | no rule at 1862 cells, late at 2328, always at 2794 |
| Renaming `x` to `x^m` sends winners `K` to `mK`: the task has no favourite among frequencies of one gcd | derived; checked | 0.99 of the winners |
| Every network first answers `q = a`. That vote taxes all waves alike | derived; tested by taking the vote out | tax −253.4 derived, −253 measured |
| Cause 1: how strong a wave happens to be in the number table | intervention | four waves raised by 20%: 56 of 64 win, 7 of 64 untouched |
| Cause 2: the self copy `Re Σ u w̄`. A wave that `Down` writes as `Up` reads it adds to the vote for `a` and loses, one written with a minus gains | sign derived; intervention | table untouched, sizes held: 11 of 15 losers win; copies shuffled among the waves: strengths follow the new ones at −0.38, the old at 0.00 |
| Waves act on one another through the even half of the activation, in updates 10 to 200 | intervention, equal row powers | waves left alone while others are turned keep 0.62 of their order |
| The training half acts only through the start, mostly in epochs 5 to 45 | intervention; mechanism unknown | the half alone 0.02 |
| A wave that is ahead pulls away, and winners keep losers out | intervention | the lead grew in 74 of 74 pairs; winners held at zero from epoch 45: 74 new ones for 77 |
| The number of winners is where training stops, not a target | growth measured; loss by intervention | 4 to 5 at epoch 150, 6 at 300, 7 at 500, 7.5 to 8 at 1000; at epoch 500 a softer loss has 11, a sharper one 5 |

What decides the logarithm of a frequency's final strength (24 starts of the crossed design, frequency 48
left out; scores fitted on 176 other networks):

| Part | Share |
| --- | --- |
| strength in the number table | 0.289 ± 0.015 |
| self copy, on top of it | 0.061 ± 0.007 |
| other readings of the first weights | 0.057 ± 0.008 |
| rest of the start, not read by these scores | 0.294 ± 0.017 |
| the start together with the training half | 0.248 ± 0.016 |
| batch order | 0.051 |

The unread rest is not one hidden number. With equal strengths in the table, at least 0.72 ± 0.06 of the
outcome needs the table, `Up` and `Down` at once. It has to be run rather than read: 206 readings of the
first weights foretell the strengths at epoch 100 with correlation 0.66, the same readings after 200
imitated updates with 0.87. On natural starts, winners are ranked above losers in 0.88 of the pairs by a
closed-form race that starts after the vote for `a` is cancelled, with nothing fitted (`ideal`), against
0.84 by the strength in the table.

Open: how the half acts; what gives each wave its own speed; what the waves compete for; whether the self
copy is punished through the rows or through the units (`fit-sensitivity` and `ideal` disagree, and the
former cut the path only in a loss without the vote for `a`). Weak points: the 5% mark (frequency 48 wins
4.3 times as often as another wave at 5% and 0.2 times at 10%), three networks a table behind the second
step, one shape and one recipe throughout.

**Mask 647: the input norm does not remove the rest.** Bit 4 of the normalization search puts
an RMSNorm before `Up`, so SiLU sees a state of the same length on every cell. Under ReLU with
the write norm on, that only changes the write norm's effective `ε`; under SiLU it is a different
model. Both masks trained 10,000 epochs on the seeds of `runs/confirm` (`runs/mask647`, a
checkpoint every 250):

| Run | Mask | Seeds | Recipe | Epochs |
|---|---|---|---|---|
| `m647-w32-d4-h32` | 647 | 11–53 | 0.1:0:3e-4 | 10,000 |
| `w32-d4-h32` (control) | 643 | 11–53 | 0.1:0:3e-4 | 10,000 |

The control repeats `runs/confirm` row for row through epoch 2500. Mask 647:

- solves later on 8 of 10 seeds: median 126 epochs against 59, and 2882 and 2237 on seeds 29
  and 53;
- misses held-out cells after epoch 2500 on seeds 17, 29, 37 and 53, where 643 misses only on
  seed 29;
- has the lower least held-out margin after epoch 2500 on 7 of 10 seeds, and the larger rest
  on 8 of 10 at epoch 10,000.

None of these splits passes p < 0.05 on ten seeds; what holds is that 647 is better on none.
The rest keeps its broadband part, and the write norm's modulation grows. On the seeds that fail
under 647, most of the rest is cross-talk: mirror clocks `χ_k(aq/b)` at the task's own
frequencies, which point at `b/a`. Mask 643 has them too, on seeds 17 and 31, and holds there
with margin ≈ 3, so they are not fatal by themselves.
