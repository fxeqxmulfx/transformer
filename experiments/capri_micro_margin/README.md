# A positive margin for capri-micro on division modulo 97

## Question

Can W16/D4/FFN16 mask-675 capri-micro (`Transformer.Rotate90.CapriMicro.CapriNorm`)
classify the whole division table modulo 97 with one positive margin? That is: weights
for which, on all 97 × 96 equations `a / b` with `b ≠ 0`, the logit of the quotient
exceeds every other logit by a fixed positive amount. Lean states this as
`fourBlock_division97_positiveMargin` in
`src/Transformer/Rotate90/CapriMicro/BlockMargins.lean`. The task is to find such weights
and to prove the margin in Lean.

## Method

`src/model.rs` is the real-arithmetic forward pass of `CapriNorm.hidden_eq_fold` in
binary64:

- the tied rows `r_q = RMSNorm(E_q)` and the input `r_a + J r_b`;
- four layers `x + g · RMSNorm(Down · RMSNorm(ReLU(Up · x)))`, with `g = 1/√8` and
  `ε = 10⁻⁵`;
- the tied readout `⟨x, r_q⟩`.

Its cross-entropy gradient is checked against central differences
(`cargo test --release`). `src/main.rs` trains the model on all 9312 equations with AdamW
(β = 0.9, 0.98, linear warmup, then a cosine decay). The `margin` command reports the least
margin over the table; with a number of bits, it reports it after rounding.

`export` rounds a checkpoint to 12 fractional bits. It scales the normalized rows by
`1 − 2⁻¹⁰` first, so that every row has mean square below one. It writes the result as the
Lean data modules `Grid/TrainedRows.lean` and `Grid/Trained.lean`. In Lean, those rows are
exact normalized rows: each embedding row is the rounded row times `√(ε / (1 − m_q))`. The
proof then runs every equation in the kernel on a grid of 128 fractional bits.
`Grid/Steps.lean` through `Grid/Equation.lean` carry a Euclidean error radius through each
step. That radius uses the Frobenius bounds of the matrices and the factor 317 by which
RMSNorm with `ε = 10⁻⁵` can stretch a difference. The checks need
`μ / 2¹²⁸ + 2 (4096 ρ + 1) / 2¹²⁸` of room between the scores. With `μ = 2¹²⁷`, that
proves the margin `1/2`.

## Runs

All runs use batch 512. `probe-s1` and the four `sweep-s1-lr*` runs ran an earlier trainer
without the decay and warmup arguments.

| Run | Seed | Epochs | Learning rate | Decay | Warmup | Least margin | Correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `probe-s1` | 1 | 50 | 0.01 | – | – | −6.70 | 431 |
| `sweep-s1-lr0.003` | 1 | 2000 | 0.003 | – | – | −0.62 | 9237 |
| `sweep-s1-lr0.01` | 1 | 2000 | 0.01 | – | – | −0.52 | 8481 |
| `sweep-s1-lr0.03` | 1 | 2000 | 0.03 | – | – | −1.00 | 8533 |
| `sweep-s1-lr0.1` | 1 | 2000 | 0.1 | – | – | −0.10 | 9300 |
| `a-s11` | 11 | 1000 | 0.2 | 0.01 | 20 | **0.620** | **9312** |
| `a-s17` | 17 | 1000 | 0.2 | 0.01 | 20 | −0.08 | 3171 |
| `a-s23` | 23 | 1000 | 0.2 | 0.01 | 20 | −0.05 | 4706 |
| `b-s1` | 1 | 3000 | 0.1 | 0.01 | 20 | −0.18 | 9302 |
| `c-s1` | 1 | 2000 | 0.3 | 0.001 | 20 | −0.31 | 9126 |

## Findings

- One run of ten, `a-s11`, answers all 9312 equations, with least margin 0.620. The others
  stop short. The seeds of the same recipe end at 3171 and 4706 correct, so training this
  small model is unreliable. No run was tried beyond these.
- Rounding `a-s11` to 12 fractional bits, with the rows scaled by `1 − 2⁻¹⁰`, keeps every
  answer. The least margin of the rounded model in binary64 is 0.624976. The Frobenius
  bounds of its matrices are 16, 14, 14, 14 for the up maps and 13, 11, 9, 5 for the down
  maps.
- The certificate's radius after four layers is 1.457 · 10²⁹ grid units, about 2⁹⁷. At 128
  fractional bits, the score error it allows is below 2⁻¹⁷. The margin `1/2` leaves
  0.125 to spare against 0.625.
- The kernel checks all 97 numerators in 25 theorems of four numerators each
  (`Grid/Margins0.lean` to `Grid/Margins3.lean`). Run alone with `lake env lean`, one theorem
  took 18 s and peaked at 5.9 GB of resident memory. Under `lake build`, each file of six or
  seven theorems took 95 to 100 s and peaked at 4.6 GB. The four files import one another,
  so `lake build` runs them one at a time. The whole check takes about 6.5 minutes.
- `fourBlock_division97_positiveMargin` is proved with the weights `Grid.trained.weights`
  and margin `1/2`. The only axioms are `propext`, `Classical.choice` and `Quot.sound`.

## Reproduce

```sh
cargo test --release
THREADS=4 cargo run --release -- train runs/a-s11 11 1000 0.2 512 0.01 20
cargo run --release -- margin runs/a-s11/weights.txt 12
cargo run --release -- export runs/a-s11/weights.txt ../../src/Transformer/Rotate90/CapriMicro/Grid
```

Then, from the repository root:

```sh
LAKE_ARTIFACT_CACHE=false lake build Transformer.Rotate90.CapriMicro.BlockMargins
```

The trained weights are in `runs/` and are not committed. The generated Lean data is
committed.

## Can the same Micro architecture learn addition modulo seven?

For residue tokens 5 and 4 the requested class is 2. Reducing the tied vocabulary to seven rows gives 2,160 parameters at the same width 16, four blocks, FFN width 16 and mask 675. We trained from scratch with the existing binary64 forward pass, gradient and AdamW optimizer. Every fit took 500 full-batch updates, with a peak rate of 0.03, 20 warmup steps, cosine decay and weight decay 0.01. Only the final weights were scored.

| Training examples | Test | Seed 11 | Seed 17 | Seed 23 |
| --- | --- | ---: | ---: | ---: |
| One ordered pair, (5,4) | That same pair | 1/1 | 1/1 | 1/1 |
| All ordered pairs | Entire training table | 49/49 | 49/49 | 49/49 |
| All pairs except (4,5) and (5,4) | Both missing orders | 0/2 | 0/2 | 0/2 |
| Four-fold cross-validation | Each ordered pair held out once | 6/49 | 5/49 | 7/49 |

Every cross-validation model classified all its training pairs correctly. For each residue, the four unordered pairs that produce it are shuffled with split seed 101 and assigned to different folds. A pair and its reverse stay together. Uniform guessing would average 7 correct out of 49. Even with 47 training pairs, each seed predicted 5 for the missing (5,4). In this schedule the model fit the complete table, but its accuracy on unseen pairs remained low. The operands here are tokens. Recognizing handwriting would require an image input.

Reproduce the 21 fits and record each predicted class and its true-class margin in a new directory:

```sh
cargo run --release --locked --offline -- sum7 runs/add7-token-check
```
