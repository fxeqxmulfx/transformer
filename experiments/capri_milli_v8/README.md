# Capri-Milli v8

What gradient reaches a projection column when every entry is zero?
[Capri-Milli v7 Norm-E](../capri_milli_v7) assigns zero to both the column
and its derivative there. Version 8 adds $10^{-5}$ **once per column** to
the sum of squares, before the square root. This is the only change to the
model. It applies to the 24 block matrices and 16 controller matrices.

| Model | Column before the existing scale and gain | Derivative at zero |
| --- | --- | --- |
| v7 Norm-E | $w/\lVert w\rVert_2$ for a nonzero column | Kernel returns zero by convention |
| v8 | $w/\sqrt{\lVert w\rVert_2^2+10^{-5}}$ | $I/\sqrt{10^{-5}}$ |

The two versions share the [planner](../capri_milli_v7/src/model.rs) and
[Kernite 0.11.0 kernel](../capri_milli_v7/src/kernels/directions.kernite).
Both keep the original initialization, 666,152 N-Hop parameters, tied table,
one-dimensional LeRoPE, queries, gains, pass schedule and optimizer.
Each of the 16 rotary planes pairs channels $i$ and $i+16$ using one
token position. No new bounds are imposed on the learned controls.
The column map is smooth everywhere in v8. Global Lipschitz continuity
of the full loss gradient remains a separate question.

## What changed in the backward pass?

Let $r=\sqrt{10^{-5}+w^\top w}$, let $s=\sqrt{\text{outputs}/\text{inputs}}$,
and let $g$ be the expansion gain or one for an ungated projection.
Differentiating $sgw/r$ against the incoming derivative $h$ gives

$$
\nabla_w F=\frac{sg}{r}\left(h-w\frac{w^\top h}{r^2}\right).
$$

Each expansion column contributes $s(w^\top h)/r$ to the derivative
of its shared gain, including when the gain is zero. At $w=0$ the
column receives $sg h/\sqrt{10^{-5}}$. Positive rescaling of a nonzero
raw column now changes the length of its effective value.

## Checks at fixed weights

| Check | Result |
| --- | --- |
| [Execution plans](../capri_milli_v7/src/stabilized_columns.rs) | With seed 101 the initial weights matched exactly. For N-Hop and modular division, the only difference in inference and both training plans at depths 1–10 was the column offset. |
| [CUDA columns](../capri_milli_v7/src/stabilized_columns.rs) | All 40 matrices and eight gain derivatives matched an independent double-precision calculation within the test tolerances for both versions, including zero and tiny columns. |
| [Full N-Hop loss](../capri_milli_v7/src/tests/projections.rs) | With three passes and the first column of the last Down matrix set to zero, the gradient along its unit gradient direction was 166.20859. A central difference at distance 10⁻⁵ gave 166.19485, a relative difference of 0.0083%. |
| [KL0](../capri_milli_v7/src/tests/projections.rs) | At five passes, logits and probabilities matched bit for bit on 640 questions for both training paths and independently packed inference prefixes. |

The two N-Hop checks set the eight gains to 0.25 to exercise feedback.
No optimizer step was taken. Training accuracy has not been measured.

Run from this directory with CUDA 13 and cuBLAS available for the GPU checks.

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo test --release --locked
cargo test --release --locked --manifest-path ../capri_milli_v7/Cargo.toml stabilized_columns -- --ignored --test-threads=1 --nocapture
```

## Running v8

The N-Hop executable defaults to five inference passes. Keep `model.txt`
beside `final.bin`. The raw tensor shapes are identical in v7 and v8, so
the v8 loader requires a v8 manifest. Each trainer checks the saved run
identity before resuming. The shared division executable takes an explicit
version and uses the original large v7 workspace.

```sh
cargo build --release --locked
target/release/capri-milli-v8 train --seed 101 --kl0
target/release/capri-milli-v8 evaluate runs/v8-norm-e-kl0-seed-101
target/release/capri-milli-v8 kl0 runs/v8-norm-e-kl0-seed-101 --passes 5
target/release/division train v8 101 runs/division-v8-seed-101 160000
target/release/division evaluate v8 101 runs/division-v8-seed-101 160000 5
```
