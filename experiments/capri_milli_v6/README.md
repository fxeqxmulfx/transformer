# Capri-Milli v6

## Question

Can a layer choose how much of each earlier write to use while starting with the residual sum of
[Capri-Milli v5](../capri_milli_v5)? This experiment changes how the model reads its residual history.
Each layer runs once. The activation, the positions of the RMS norms and the tied classifier stay as in v5.

| Model | Sources at a token | Input after each write | Parameters at the default shape |
| --- | --- | --- | ---: |
| v5 | Running sum | Add the normalized write times γ | 405,664 |
| v6 | Normalized embedding and every normalized write separately | Learned attention over the sources with the v5 coefficients as the prior | 406,688 |

## One read

Let `L` be the number of layers, `D` the width and `γ = 1/√(2L)`. At a token the first source is
its RMS-normalized embedding with weight 1. Each new source is a normalized branch output with weight γ.
All the sources are available to each later read at that same token.

```text
score[i] = log(weight[i]) + dot(query, row[i]) / √D
probability = softmax(score)
read = sum(weight) · sum over i of probability[i] · row[i]
```

The learned query at a read is shared across tokens. It starts at zero. With `k` earlier writes,
the initial probabilities are `1/(1 + kγ)` for the embedding and `γ/(1 + kγ)` for each write.
The outside multiplier `1 + kγ` cancels the denominator. This gives the v5 sum at every read
in real arithmetic, including the input to the classifier.

## The forward pass

```text
table = RMSNormRows(embeddingTable)
sources = [(table[token], 1)]
for each layer:
    input = read(sources, layer.attentionQuery)
    append (RMSNorm(layer.Out(attention(input))), γ) to sources
    input = read(sources, layer.feedForwardQuery)
    append (RMSNorm(layer.Down(boundedSiLU(layer.Up(input)))), γ) to sources
output = read(sources, outputQuery)
logits = table · output
```

The first attention has only the embedding, so that read is the identity and has no query parameter.
The same input feeds Q, K and V. Causal token attention still normalizes projected Q and K per head,
uses LeRoPE and SSMax, and mixes values across visible positions. The activation is
`boundedSiLU(u) = 6 tanh(u / 6) σ(u)`. No RMSNorm follows a depth read.
The final query can see all `2L + 1` sources.

The new parameters are `2L` query rows of width `D`. In checkpoint order these are the first
feed-forward query, the second attention query, the second feed-forward query, and so on through
the last feed-forward query and the output query. They follow the v5 parameters. The model uses
the same initial draws as v5. The queries use FP32 AdamW without decay, like the SSMax gains and
LeRoPE offsets. The table and projection matrices retain the requested decay. Both versions use
β₁ = 0.9, β₂ = 0.98 and Adam ε = 10⁻⁸.

The [Rust/Kernite implementation](../capri_milli_mixed/src/recipe/depth.rs) stores the normalized
sources and the inputs to the matrix products in BF16. The [kernel](../capri_milli_mixed/src/recipe/depth/kernels.rs)
accumulates dot products, a stable online softmax, the mixture and source gradients in FP32.
The saved mean and softmax denominator let the reverse pass differentiate both uses of each source.
In particular, if the incoming gradient is `g`, the mass is `M`, the mean before multiplication is
`mean` and a source has probability `p`, its score derivative is `M p dot(g, row − mean)`.
Each source also receives `M p g` directly. A write's RMSNorm backward runs after all its readers
have contributed. Reading `k + 1` sources takes work proportional to `(k + 1) D` per token,
so the total cost of the depth reads grows quadratically with depth.

## Running it

Run in this directory with a CUDA GPU. The [division runner](../capri_milli_mixed/src/division.rs)
is shared with v5. The four-layer defaults use width 128, four heads, feed-forward width 128,
2,048 triples per update, rate 0.01 and decay 0.01. The task is `(a / b + c) mod 97`.
The split hides every triple of 500 pairs `(a / b, c)`. A seed fixes the split, initial weights and batches.

```sh
cargo build --release --locked
cargo test --release --locked -- --include-ignored --test-threads=1 --nocapture

# Short training and checkpoint check
target/release/capri-milli-v6 train --updates 4000 --seed 3 --save runs/checkpoint
target/release/capri-milli-v6 evaluate runs/checkpoint 4000

# Same schedule and stop as the v5 cohort
target/release/capri-milli-v6 train --seed 100 --updates 441047 --stop-at 160000 --rate 0.01 --decay 0.01
```

Additional training options are `--width`, `--heads`, `--feed-forward`, `--layers`, `--windows`,
`--hide-pairs` and `--save-every` (a multiple of 250 with `--save`). Checkpoints contain FP32
weights for evaluation. The `residual depth-attention` field in `shape.txt` identifies v6.

## Checks and findings

The [binary64 reference](src/reference.rs) materializes the scores and takes an ordinary softmax.
On three windows at depths 1, 3 and 4 every input at zero queries agrees with v5 to within 10⁻¹²
per coordinate. On the GPU, v5 rounds the stream after each addition, while v6 rounds each source
and each read. With four layers at width 128 the relative Euclidean difference in logits across
67 windows was 0.50% at zero queries against GPU v5 and 0.48% at nonzero queries against binary64 v6.

Central differences on a two-layer, width-16 model check all 4,698 parameters against GPU gradients.
Relative errors for the four query rows ranged from 0.48% to 2.37%. The two SSMax gain gradients
had 13.59% relative error as a batch. Contributions near −51 and +50 largely canceled on the first gain.
Per window the gain vector errors were 0.35% to 0.71%. The test checks these separately and verifies
that the GPU batch gradient agrees with the sum of the individual GPU gradients.

At seed 3 with a schedule of 4,000 updates, the full-set accuracies were as follows.
The v5 command uses the same flags as v6. The short run checks training and reloading.

| Model | Training triples | Other held-out triples | Hidden pairs |
| --- | ---: | ---: | ---: |
| v5 | 2.25% | 1.99% | 1.00% |
| v6 | 2.26% | 1.98% | 1.00% |

Two v6 runs produced identical final weight files. Reloading reproduced the printed scores.
The two near-chance results on hidden pairs leave the generalization question open.

## Paired comparison at rate 0.001 and decay 0.1

We used the strongest setting in the [paused v5 search](../capri_milli_v5#adamw-search-at-update-160000)
and its three seeds. Both versions trained through update 160,000 of the same 441,047-update schedule,
before cooldown. Only v6 adds the zero-initialized depth queries and replaces each residual sum with a read.
The first 90% column for each version uses a sample of 16,384 hidden triples scored every 250 updates.
The final accuracies cover all 48,000 hidden triples and all 403,632 other held-out triples.

| Seed | First 90% v5 | First 90% v6 | Hidden v5 | Hidden v6 | Other held-out v5 | Other held-out v6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 62,250 | 123,750 | 96.91% | 98.48% | 98.99% | 99.06% |
| 101 | 80,000 | 51,750 | 96.74% | 99.96% | 98.94% | 99.94% |
| 102 | 86,500 | 57,750 | 98.43% | 98.14% | 99.20% | 99.16% |
| Mean accuracy | | | 97.36% | **98.86%** | 99.04% | **99.39%** |

The paired differences on hidden triples were +1.57, +3.22 and −0.29 percentage points, averaging
**+1.50 points**. The sampled hidden accuracy averaged over the last 40,000 updates was 96.63% for
v5 and 97.22% for v6. The endpoint difference is larger than the difference over those 160 samples.

The median first crossing fell from 80,000 to 57,750 updates, but seed 100 took almost twice as many
updates with v6. The time printed at the last report averaged 96.1 seconds for v5 and 158.1 seconds
for v6 on the RTX 5070 Ti. These timings include intermediate evaluations. The GPU was also used for
short checks during the v5 search. The comparison fixes the number of updates, with no equal-time
budget. Three seeds used for choosing the v5 setting give limited evidence about new seeds.

The following commands reproduce the v6 side. For every seed, scoring the saved weights again
reproduced all printed final losses and accuracies.

```sh
for seed in 100 101 102; do
    directory="runs/rate-0.001-decay-0.1/seed-$seed"
    mkdir -p "$directory"
    target/release/capri-milli-v6 train --rate 0.001 --decay 0.1 --seed "$seed" \
        --stop-at 160000 --save "$directory" > "$directory/train.log"
    target/release/capri-milli-v6 evaluate "$directory" 160000
done
```

## Can a second pass help a frozen v6?

The [memory probe](examples/memory.rs) uses the checkpoints above. Run it from this directory.

```sh
cargo test --release --locked --all-targets -- --include-ignored --test-threads=1
cargo run --release --locked --example memory -- runs/rate-0.001-decay-0.1
```

For each token, take the mean of the four normalized writes from layers two and three.
Call this message `m`. This is the memory read at zero query. Replay the model from its
original input, keeping the entire first pass fixed. At the attention and feed-forward
inputs of those two layers, replace the current read `x` with a mixture `y = x + a · signal`.
All three attention projections receive the same mixture. The first and fourth layers
keep their original rules. The final read sees the nine sources of the new pass only.

We tested three signals and two outputs. Direct uses `y`. Preserve uses
`y · sqrt((mean(x²) + ε) / (mean(y²) + ε))`, with ε = 10⁻⁵. Both return the exact original
input at zero coefficient. A separate control applies ordinary RMSNorm to `x` at the same
four sites with memory disabled. It measures the cost of changing the scale of a trained
model. The CPU reference uses binary64 throughout, so v6 is rescored alongside every
variant. Small differences from the BF16 scores above are expected.

For each seed and variant, choose a single shared coefficient by minimum cross-entropy
on the first 1,024 shuffled training triples. The grid is 0 and ±{1, 2, 4, 8}/64.
Freeze that choice before scoring all 48,000 hidden triples. No checkpoint weights change.

The message RMS over all three positions of the calibration examples ranged from 0.496
to 0.505 at initialization and from 0.495 to 0.527 at update 160,000. The corresponding
four core input RMS values ranged from 1.088 to 1.955 after training. The equal mixture
is close to the 0.5 estimate from uncorrelated unit writes even at these checkpoints.

Correct answers per seed, pooled accuracy and mean cross-entropy on hidden triples follow.
The coefficients column gives `64a` in seed order.

| Signal | Output | Coefficients | 100 | 101 | 102 | Accuracy | Loss |
|---|---|---|---:|---:|---:|---:|---:|
| v6 | Original | — | 47,284 | 47,980 | 47,114 | 98.874% | 0.037900 |
| Mean | Direct | −2, 8, −1 | 47,289 | 47,980 | 47,113 | 98.876% | 0.037855 |
| Mean | Preserve | −2, 8, −1 | 47,292 | 47,981 | 47,119 | 98.883% | 0.037762 |
| Twice the mean | Direct | −1, 8, 0 | 47,289 | 47,976 | 47,114 | 98.874% | 0.037715 |
| Twice the mean | Preserve | −1, 8, 0 | 47,292 | 47,980 | 47,114 | 98.879% | 0.037611 |
| RMSNorm of mean | Direct | −2, 8, 0 | 47,249 | 47,976 | 47,114 | 98.847% | 0.038267 |
| RMSNorm of mean | Preserve | −2, 8, 0 | 47,258 | 47,980 | 47,114 | 98.856% | 0.038133 |
| Disabled | RMSNorm of input | 0, 0, 0 | 45,443 | 44,951 | 44,644 | 93.776% | 0.227171 |

Ordinary RMSNorm with memory disabled cost 7,340 correct answers across the three runs.
The strongest accuracy gain was 14 answers out of 144,000, spread +8, +1, +5 across seeds.
That margin on a nearly solved task is too small to choose a gate. Doubling the signal
can be undone exactly by halving the coefficient. Only the grid boundaries and spacing
distinguish these two families here. A learned query and a separate gate for each projection
could yield different results. This probe leaves open how extra passes affect lookup depth
when the model trains with feedback.
