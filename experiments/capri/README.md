# Capri

Capri is a real causal decoder with one residual stream, a tied vocabulary
table and the RMSNorm placement of Rotate90 mask 92. This experiment
checks the native forward and backward passes and trains the decoder on
the frozen GPT stress tasks.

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
x = E[tokens]
gain = 1 / sqrt(2 * layers)

for each layer:
    a = CausalSSMax(LeRoPE(QKNorm(x @ Wq, x @ Wk)), x @ Wv, s) @ Wo
    x = x + gain * a
    n = RMSNorm(x)
    z = ReLU(RMSNorm(n @ W1))
    x = n + gain * (z @ W2)

logits = RMSNorm(x) @ E.T
```

The mask shares `n` between the FFN input and skip and applies RMSNorm
to the full preactivation row and the final residual row. These RMSNorms
use `sqrt(mean(x²) + 1e-5)`. The FFN expands to four times model width.
The attention and FFN writes both use additive residuals. Embeddings and
projections start from independent Gaussian samples with standard
deviation 0.02.

## Training and replay

Capri uses Rust, Kernite 0.8.0 and FP32 forward and backward arithmetic.
The decoder keeps one residual output per layer and recomputes the
internal activations of each block during the backward pass. This reuses
the same attention workspace at every layer.
The build reads the [pinned GPT checkout](../phasor_value_transport/README.md#reproducing-the-pair-address-baseline)
for matrix products, ordinary real attention, LeRoPE, stable cross-entropy,
AdamW and the frozen data and scorer. Run the following from this directory.

```sh
cargo +stable test --release --locked --offline -- --include-ignored --test-threads=1
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/canonical-ssmax.XXXXXXXX)
target/release/capri train suite-boolean-and-shift 0 1000 "$out/seed0"
target/release/capri replay "$out/seed0"
```

`train CASE SEED STEPS NEW_DIR [LAYERS]` uses the case's width, head
count and batch size. The optional last argument overrides depth. The
pinned attention kernels support head widths 16, 32 and 128. At width
16 they process adjacent heads in pairs. The trainer shuffles the
training split each epoch and uses AdamW with learning rate `1e-3`,
betas `(0.9, 0.98)`, weight decay `1e-4` and masked cross-entropy.
It saves FP32 weights and scores at the requested final update.
`replay` verifies the checkpoint digest, rebuilds the same case and
recomputes the split scores in a separate process. Use build `1d667c70`
to replay inverse-width checkpoints made before the learned scales.

## Boolean AND shift check

On the reference case's two-layer model, seed 0 and 1,000 updates gave
128/128 exact training sequences, 7/7 on `validation/novel` and 64/64 on
`test`. Independent replay matched all reported split scores. The seven
tests include a scalar FP64 forward oracle at each supported head width,
prefix causality and finite differences for the full parameter vector,
the shared LeRoPE frequencies and the learned SSMax scales. All eight
scales in the two-layer run moved from 1 into the range 1.0134–1.0425.

On an RTX 3050 Laptop GPU with 4 GiB, the same case also completes two
updates and an independent replay at both 64 and 256 layers. These runs
check execution at depth. With the earlier inverse-width placement at
`1d667c70`, recomputing activations produced byte-identical weights to
retaining them on the two-layer training run and the 64-layer check.

```sh
for depth in 64 256; do
    target/release/capri train suite-boolean-and-shift 0 2 "$out/depth-$depth" "$depth"
    target/release/capri replay "$out/depth-$depth"
done
```
