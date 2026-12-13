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

Capri-Milli v2 of [`capri_milli_v2`](../capri_milli_v2), rewritten in Kernite 0.10.1 with every
number in FP32 (the Python program runs its products in BF16). The window is `a, b, c`, the
answer is read at `c`, and the RMS-normalized table serves both lookup and readout. Each block is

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

## Checks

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

## Runs

| Label | Width / heads / FFN / blocks | Updates | Seed | Rate, decay |
| --- | --- | ---: | ---: | --- |
| `l32-w128-f128-s0-u30k` | 128 / 4 / 128 / 32 | 30,000 | 0 | 3 · 10⁻³, 10⁻⁴ |

## Findings

Pending.
