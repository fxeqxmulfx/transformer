# Capri-Milli v8

Can we bound the learned read queries and gains without changing the first
gradient? The current v8 does so by centering each transformation at its
initial value. On N-Hop Lookup, all 666,152 initial derivatives matched the
previous v8 bit for bit at each of the five training depths, with and without
NVFP4 rounding of projection adjoints.

| Architecture in `model.txt` | Projection column before scaling | Read queries and gains |
| --- | --- | --- |
| [`v7-norm-e`](../capri_milli_v7) | $w/\lVert w\rVert_2$ for nonzero columns | Raw |
| `v8-norm-e` | $w/\sqrt{\lVert w\rVert_2^2+10^{-5}}$ | Raw |
| **`v8-bounded-controls`** | Same as `v8-norm-e` | Bounded, centered at initialization |

All three share the same raw initialization, parameter count, tied table,
pass schedule, optimizer and one-dimensional LeRoPE. The [planner](../capri_milli_v7/src/model.rs)
uses the same workspace for both v8 revisions. The [Kernite 0.11.0 kernel](../capri_milli_v7/src/kernels/controls.kernite)
computes the controls once per forward pass and applies their derivatives
once after summing contributions from all uses.

## Why center the gains?

| Raw parameter | Effective value | Start | Derivative at the start |
| --- | --- | --- | --- |
| 16 attention gains | $1+\tanh(r-1)$ | 1 | 1 |
| 8 gate expansion gains | $\tanh(r)$ | 0 | 1 |
| 8 depth and 8 memory queries | $u=q/\sqrt{1+\lVert q\rVert_2^2/128}$ | Zero vector | Identity |

The attention gains lie in $(0,2)$ and the gate gains in $(-1,1)$ in real
arithmetic. A symmetric $2\tanh(r/2)$ would give slope $1-(1/2)^2=0.75$
at effective gain one. Centering keeps the full slope. In fact all the new
maps differ from the identity only at cubic order near their starting
points, so the real loss also has the same **initial Hessian** as `v8-norm-e`.

The [derivation](gradient.md) separates these local bounds from a global
claim. With rotary offsets held fixed, the loss gradient in the remaining
parameters is globally Lipschitz. With all parameters free, the unchanged
exponential frequency map gives a counterexample on N-Hop Lookup.

## Which gradients reach the raw parameters?

Write $d=\sqrt{1+q^\top q/128}$. For an incoming derivative $h$ the
query receives $(h-u(u^\top h)/128)/d$. The kernel scales by
$\max(1,\max_i |q_i|)$ before squaring so a large finite query stays
representable. Both gain maps have derivative $1-\tanh^2(r-c)$ about their
respective center $c$. The implementation evaluates this as $4a/(1+a)^2$
with $a=\exp(-2|r-c|)$ to keep small derivatives in the tails.

The [column kernel](../capri_milli_v7/src/kernels/directions.kernite) adds
$10^{-5}$ once per column across 24 block and 16 controller matrices. Put
$b=\sqrt{10^{-5}+w^\top w}$, $s=\sqrt{\text{outputs}/\text{inputs}}$ and
let $g$ be the effective expansion gain or one for an ungated projection.
The derivative of $sgw/b$ against $h$ is

$$
\nabla_w F=\frac{sg}{b}\left(h-w\frac{w^\top h}{b^2}\right).
$$

At $w=0$ the column receives $sg h/\sqrt{10^{-5}}$. Each expansion column
contributes $s(w^\top h)/b$ to the derivative of its effective gain even
when the gate is closed. This lets an initially zero gain learn.

## Checks at fixed weights

| Check | Result |
| --- | --- |
| [Execution plans](../capri_milli_v7/src/bounded_controls.rs) | For N-Hop and modular division at depths 1–10 the only changes from `v8-norm-e` are the control transformations and the addresses of the affected values and derivatives. Includes inference and both training paths. |
| [CUDA controls](../capri_milli_v7/src/bounded_controls.rs) | Values and derivatives matched an independent double-precision calculation within test tolerances, including queries of order $10^{25}$ and gains near zero and saturation. Rotary offsets were untouched. |
| [CUDA columns](../capri_milli_v7/src/stabilized_columns.rs) | All 40 matrices and eight gain derivatives passed double-precision comparisons including zero and tiny columns for v7 and the first v8 revision. |
| [Full initial gradient](../capri_milli_v7/src/tests/bounded_controls.rs) | Seed 101, 640 questions, one through five passes, ordered reductions. Both v8 revisions agreed bit for bit on 3,200 logits and 666,152 derivatives under ordinary arithmetic and, separately, under `--nvfp4 weights` with a shared draw. |
| [Full loss away from initialization](../capri_milli_v7/src/tests/bounded_controls.rs) | Seed 100, three passes. Central differences in the unit gradient direction for each of the five groups (head gains, rotary offsets, depth queries, memory queries and gate gains) agreed within 0.14% relative error. |
| [Zero column](../capri_milli_v7/src/tests/projections.rs) | In `v8-norm-e` with three passes and a zero column in the last Down matrix, the loss derivative was 166.20859. A central difference at distance $10^{-5}$ gave 166.19485. |
| [KL0](../capri_milli_v7/src/tests/projections.rs) | After reloading both v8 revisions with a zero column and nonzero gate gains, logits and probabilities matched bit for bit for 640 questions at five passes across both training paths and independently packed inference prefixes. |

### Does six help NVFP4?

Six is the largest magnitude in the [E2M1 codebook](../capri_milli_v7/src/kernels/nvfp4.kernite).
A tensor multiplier and a per-block scale determine the decoded range.
The `weights` policy rounds operands in the two projection adjoints.
The scalar gains and the forward pass keep their ordinary arithmetic.

The [comparison](../capri_milli_v7/src/tests/gain_rounding.rs) used raw weights
from the v7 seed 101 KL0 checkpoint at update 250 as a fixed input to v8.
At five passes we held the effective gains, batch and all 32 rounding draws
fixed across candidate maps. At a given effective gain $g$, the symmetric
map $G\tanh(r/G)$ multiplies the incoming derivative by $1-(g/G)^2$.
Changing coordinates affects only the final 24 gain derivatives. We
recomputed those factors in double precision for each row.

| Gain map | Head gradient norm ratio | Gate gradient norm ratio | Relative RMS error of full gradient |
| --- | ---: | ---: | ---: |
| Centered | 0.999017 | 0.999793 | 8.28096% |
| Symmetric limits 2 and 1 | 0.765221 | 0.999793 | 8.28088% |
| Symmetric limits 6 and 6 | 0.973913 | 0.999994 | 8.28106% |

The two ratios divide the ordinary raw gain gradient norm by its effective
counterpart. Relative RMS is $\sqrt{\operatorname{mean}_i\lVert\hat h_i-h\rVert^2}/\lVert h\rVert$
with $h$ the full ordinary gradient
in the same coordinates. The head gradient changes substantially between
the first two rows while the total relative rounding error barely moves.
This comparison used frozen weights. The training run below used ordinary
projection adjoints throughout.

## Does v8 still learn N-Hop Lookup?

**Seed 101 reached six hops at update 11,500.** We stopped the run after
the 12,000 report, with 101 of 512 seven-hop questions correct. The
[historical v7 Norm-E run](../capri_milli_v7/README.md#three-paired-kl0-runs-per-architecture)
on the same seed reached ten hops at update 6,500. The older run used a
different head epsilon. This partial run leaves final convergence open.

We kept the 30,000-update schedule, original curriculum, KL0 checks,
AdamW peak rate 0.001 and decay 0.1. Every 250 updates the model attempts
512 validation questions at the current hop count with five passes.
At least 461 correct answers advance the next training batch by one hop.

| Hops | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First update above threshold | 500 | 2,000 | 4,500 | 4,750 | 5,000 | 5,500 | 11,500 |
| Correct out of 512 | 497 | 472 | 465 | 512 | 512 | 462 | 484 |

At update 7,500 the same weights answered 109 of 512 six-hop validation
questions with five passes, 509 with six and 512 with seven. The fixed test
has 4,096 questions at each length. The following counts use the same
checkpoint and test questions with only the inference depth changed.

| Passes | 1–4 hops | 5 | 6 | 7 | 8 | 9 | 10 | Correct out of 40,960 | Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 16,384 | 4,095 | 771 | 810 | 851 | 788 | 814 | 24,513 | 59.8462% |
| 10 | 16,384 | 4,096 | 4,096 | 4,079 | 3,706 | 2,731 | 931 | 36,023 | 87.9468% |

The [frozen workspace](../capri_milli_v7/src/workspace.rs) reuses storage
after the last consumer of each tensor. This fits ten passes on the 4 GiB
RTX 3050 Laptop GPU with 148,583,264 bytes of tensor storage including
KL0 audit capacity. The training process kept its original allocation.
The ten-pass audit passed on all 640 questions at update 7,500.

To reproduce the snapshot in a fresh run, keep the full schedule and
copy the eight-byte header and 666,152 FP32 weights before the two AdamW
moment arrays. The local interrupted run retains its last automatic
optimizer checkpoint at update 10,000. Its later validation reports are
in the training log.

```sh
runner=target/release/capri-milli-v8
directory=runs/lookup-reproduction-seed-101
"$runner" train --seed 101 --kl0 --updates 30000 --stop-at 7500 --save "$directory"
head --bytes=2664616 "$directory/resume.bin" > "$directory/weights-7500.bin"
for passes in 5 10; do
    "$runner" evaluate "$directory/weights-7500.bin" --passes "$passes"
done
"$runner" kl0 "$directory/weights-7500.bin" --passes 10
"$runner" train --seed 101 --kl0 --updates 30000 --stop-at 12000 --save "$directory"
```

## Reproduction

Run from this directory with CUDA 13 and cuBLAS for the GPU checks. The
last command uses the [v7 reference checkpoint](../capri_milli_v7/README.md#what-runs-on-the-gpu)
at `../capri_milli_v7/runs/nvfp4-v7/original/resume.bin`.

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo test --release --locked
cargo test --release --locked --manifest-path ../capri_milli_v7/Cargo.toml
cargo test --release --locked --manifest-path ../capri_milli_v7/Cargo.toml -- --ignored --test-threads=1 --nocapture stabilized_columns bounded_controls
cargo test --release --locked --manifest-path ../capri_milli_v7/Cargo.toml --lib frozen_gain_comparison -- --ignored --test-threads=1 --nocapture
```

## Running v8

Keep `model.txt` beside `final.bin`. The N-Hop loader chooses the correct
v8 model from the manifest. Each trainer checks the saved identity before
resuming. Training defaults to `v8-bounded-controls`. The original v8
trainer remains available as `capri_milli_v7::train_with_stabilized_projections`.
Division accepts `v8` for the current version and `v8-norm-e` for the
earlier one. It retains the original large v7 workspace.

```sh
cargo build --release --locked
target/release/capri-milli-v8 train --seed 101 --kl0
target/release/capri-milli-v8 evaluate runs/v8-bounded-controls-kl0-seed-101
target/release/capri-milli-v8 kl0 runs/v8-bounded-controls-kl0-seed-101 --passes 5
target/release/division train v8 101 runs/division-v8-bounded-controls-seed-101 160000
target/release/division evaluate v8 101 runs/division-v8-bounded-controls-seed-101 160000 5
```
