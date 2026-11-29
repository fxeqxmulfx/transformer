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
gain = 1 / sqrt(2 * layers)

block(layer, x):
    a = CausalSSMax(LeRoPE(QKNorm(x @ Wq, x @ Wk)), x @ Wv, s) @ Wo
    x = x + gain * a
    n = RMSNorm(x)
    z = ReLU(RMSNorm(n @ W1))
    return n + gain * (z @ W2)

x = run_stack(E[tokens])
logits = RMSNorm(x) @ E.T
```

The mask shares `n` between the FFN input and skip and applies RMSNorm
to the full preactivation row and the final residual row. These RMSNorms
use `sqrt(mean(x²) + 1e-5)`. The FFN expands to four times model width.
The attention and FFN writes both use additive residuals. Embeddings and
projections start from independent Gaussian samples with standard
deviation 0.02.

## Middle-layer loop

The one- and two-layer models apply each block once. From three stored
layers onward, Capri follows the three-pass replay topology of
[Inkling 2 Mini](../inkling_stress/README.md#model). The first and last
layers run once. Each middle pass starts again from the first layer's
saved output and shares the same layer weights. The last layer reads
the third pass. A model with `L >= 3` therefore executes `2 + 3*(L-2)`
blocks. The residual multiplier uses the number of stored layers.

Capri treats its middle stack as one core block and reads the preceding
pass's final state at the same token position. Each middle layer owns
one gate on the shared residual stream. The gate projects the normalized
input and message to width `max(1, D/16)`, then projects to `2D` channels
for the tanh forget and admit gates. The second projection starts at
zero, so all three passes initially give the same result. Backward
accumulates the gradients from every use of a shared layer and follows
both the saved input and message dependencies.

```text
run_stack(x):
    x = block(1, x)
    if layers == 1:
        return x
    if layers == 2:
        return block(2, x)

    prelude = x
    previous = none
    repeat 3 times:
        x = prelude
        for layer = 2 .. layers-1:
            if previous exists:
                m = RMSNorm(previous)
                b = concat(RMSNorm(x), RMSNorm(m)) @ Wdown[layer]
                forget, admit = split(tanh(b @ Wup[layer]))
                x = (1 - forget) * x + admit * m
            x = block(layer, x)
        previous = x
    return block(layers, x)
```

## Training and replay

Capri uses Rust, Kernite 0.8.0 and FP32 forward and backward arithmetic.
The decoder keeps one residual output per block application and recomputes the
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
Use `a81faf46` for checkpoints with three or more layers made before the
middle-layer loop. Existing one- and two-layer canonical SSMax checkpoints
can be replayed with the current build.

## Boolean AND shift check

On the reference case's two-layer model, seed 0 and 1,000 updates gave
128/128 exact training sequences, 7/7 on `validation/novel` and 64/64 on
`test`. Independent replay matched all reported split scores. The nine
tests include a scalar FP64 forward oracle at each supported head width,
prefix causality and finite differences for the full parameter vector,
the shared LeRoPE frequencies and the learned SSMax scales. They also
check the restarted schedule, closed-gate equivalence and derivatives
through the prelude, reused weights and the message gate. All eight SSMax
scales in the two-layer run moved from 1 into the range 1.0134–1.0425.
Repeating the two-layer run after adding the loop gives byte-identical
weights to `a81faf46`.

With three stored layers and five block applications, the same 1,000
updates reach 128/128, 7/7 and 64/64 on the same splits. The saved
checkpoint independently replays these scores.

On an RTX 3050 Laptop GPU with 4 GiB, the same case completes two updates
and an independent replay at both 64 and 256 stored layers, with 188 and
764 block applications respectively. With the earlier inverse-width placement at
`1d667c70`, recomputing activations produced byte-identical weights to
retaining them on the two-layer training run and the 64-layer check.

```sh
target/release/capri train suite-boolean-and-shift 0 1000 "$out/depth-3" 3
target/release/capri replay "$out/depth-3"
for depth in 64 256; do
    target/release/capri train suite-boolean-and-shift 0 2 "$out/depth-$depth" "$depth"
    target/release/capri replay "$out/depth-$depth"
done
```

## LeRoPE multi-key retrieval

Karypis et al., *LeRoPE: Learnable RoPE Frequencies Improve Language
Modeling* (arXiv:2607.10134v1), report validation perplexity for 52M to 2.52B
decoders pretrained on English C4 with 2,048-token contexts (§§4.1, 5.1).
Their Figure 2 then tests the 2.52B models on multi-key
Needle-in-a-Haystack (§5.2), with 2, 4, 8, 16 or 32 keys and the target
pair placed at eleven relative depths from 0% to 100%. It averages exact
retrieval accuracy across depths for each key count.

Capri ports that grid to a controlled token-level experiment. One of the
distinct key–value pairs supplies the answer, the other pairs are
distractors, and the query at the end names the key to look up. Each
prompt draws from disjoint banks of 64 keys, 64 values and 31 filler
tokens. Depth is the target pair's relative index among the available
two-token slots before the query. Training samples the key count uniformly
from the five settings and the target position uniformly from all slots.
The model receives supervision on the answer token only. Evaluation uses
the same context length, a separate RNG stream and 32 examples per cell
in the paper's depth grid. It scores the full-vocabulary argmax.
Each variant sees the same training and evaluation examples and starts with
the same shared model weights.

| Position encoding | Rotary frequencies |
| --- | --- |
| RoPE | Fixed, base 10,000 |
| p-RoPE | Same frequencies for the fastest 75% of bands, zero for the slowest 25% |
| LeRoPE | All bands learn one shared log-offset per band from zero, with a separate unit gradient norm cap and no weight decay on the offsets (§3.1) |

This port uses three Capri layers, five block applications, width 64, two
heads, batch size 8 and the Capri optimizer for the other weights. It
uses synthetic filler and task-specific training instead of the paper's
natural text and C4 pretraining. The command supports even context
lengths from 66 to 2,048. The JSON report includes counts and mean
answer NLL at each depth, depth-averaged accuracy by key count and the
final log-frequency offsets.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/lerope-niah.XXXXXXXX)
target/release/capri lerope-test 42 3000 128 "$out/seed42"
target/release/capri lerope-test 43 3000 128 "$out/seed43"
jq '.variants[] | {position, keys: [.evaluations[] | {keys, correct, examples}]}' "$out/seed42/result.json"
```

In the 128-token pilot on an RTX 3050 Laptop GPU, each variant trained
for 3,000 updates and answered 1,760 held-out queries per seed.

| Seed | RoPE | p-RoPE | LeRoPE |
| ---: | ---: | ---: | ---: |
| 42 | 38/1,760 (2.16%) | 54/1,760 (3.07%) | 55/1,760 (3.13%) |
| 43 | 50/1,760 (2.84%) | 61/1,760 (3.47%) | 63/1,760 (3.58%) |

Uniform guessing among the 64 value tokens gives 1.56% expected
accuracy. LeRoPE leads p-RoPE by one and two answers across the two
seeds. The low retrieval accuracy in all three variants limits
what this pilot can say about the effect of learned frequencies.

### Multiple training queries and replay depth

The Inkling 2 Mini [Basis Recall Easy
experiment](../inkling_stress/README.md#results) supervises eight queries
per table and evaluates different numbers of passes at fixed weights.
Capri's `niah-queries` tests both ideas with fixed RoPE. The arms share
the initialization, optimizer, update count and sampled haystacks. In
training they reserve the last 16 tokens for the query suffix. Both arms
have the same last query. The single-query arm fills the rest of the
suffix with filler tokens. The multiple-query arm asks up to eight
distinct keys from the table and supervises each query. In the query
suffix, answers appear only as labels.

Evaluation uses the existing single-query NIAH grid, including the same
prompts as the frequency experiment for each seed. Each trained model
runs that grid with one, two and three middle passes on the same
parameters, for three, four and five layer applications, respectively.
The report records the number of supervised training targets and exact
counts and NLL by key count and depth. It also records the hashes of the
two saved weight files. Training uses three middle passes.

`niah-query-swap` reloads the saved weights, verifies their digests and
reproduces the original three-pass scores. It also asks for another
key from each unchanged haystack. It reports changed predictions and
the number of haystacks answered correctly for both queries.

```sh
cargo +stable build --release --locked --offline
mkdir -p runs
out=$(mktemp -d runs/niah-queries.XXXXXXXX)
target/release/capri niah-queries 42 3000 128 "$out/seed42"
target/release/capri niah-queries 43 3000 128 "$out/seed43"
jq '.variants[] | {training, supervised_targets, passes: [.evaluations[] | {passes, correct, examples}]}' "$out/seed42/result.json"
for seed in 42 43; do
    target/release/capri niah-query-swap "$out/seed$seed" > "$out/seed$seed/query-swap.json"
done
```

Both RTX 3050 Laptop GPU runs used 3,000 updates, context length 128
and 24,000 training sequences per arm. The multiple-query arms
supervised 143,908 and 143,824 targets, about six times as many
as the single-query arms. Each entry counts exact answers out of 1,760.

| Seed | Training queries | 1 pass | 2 passes | 3 passes | Both keys correct at 3 passes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Single | 36 | 34 | 33 | 0 |
| 42 | Multiple | 241 | 319 | 326 | 9 |
| 43 | Single | 60 | 51 | 60 | 0 |
| 43 | Multiple | 256 | 275 | 286 | 3 |

Most of the gain from replay in the multiple-query arms appeared on the
second pass. A uniform guess among the values in the haystack would yield
341 expected correct answers across the balanced grid. The multiple-query
models changed only 75 and 134 predictions when the queried key changed.
They both showed weak key-dependent retrieval at this update budget.
