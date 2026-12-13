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

- at W16/D4/H16 and W24/D2/H32 the GPU logits match a binary64 forward pass to a relative
  `10⁻⁴`, and the gradient matches central differences of the binary64 loss to a relative
  `10⁻³` in the table and in each matrix;
- the first AdamW update moves each weight by the rate against its gradient's sign, after the
  decay;
- the split holds each equation once, and an epoch covers the training half.

```sh
cargo build --release
target/release/capri-micro-v2 train 16 4 16 runs/OUT 11,17,23 EPOCHS LR:WD[:EPS]...
```

A trial `0.01:0:1e-4` trains at rate 0.01, decay 0 and Adam's `ε = 10⁻⁴`; `0.01:0` keeps
`ε = 10⁻⁸`. `train` appends one row per epoch to `OUT/w16-d4-h16-curves.csv` (both halves' counts and mean
losses) and one row per run to `OUT/w16-d4-h16-summary.csv`: the first full epoch, the epochs
after it that miss some equation, the last such epoch and the final counts.

## Runs

| Run | Shape | Seeds | Epochs | Rate : decay |
| --- | --- | --- | ---: | --- |
| cross-check | W16/D4/H16 | 11, 17 | 5 | 0.01 : 0.01 |

## Findings

**The kernels reproduce the original engine.** On the cross-check, the held-out count of every
epoch equals that of `rotate90-analytic capri-micro-v2 16 4 16`, the same model on the
layer-by-layer engine of `rotate90_analytic` with FP32 products: 76, 77, 79, 83, 91 on seed 11 and
82, 83, 82, 80, 90 on seed 17.
