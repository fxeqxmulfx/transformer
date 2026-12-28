# Capri-Milli v7

Can a second attention over depth, reading four writes from the previous pass,
extend how many lookups the [v6](../capri_milli_v6) model can follow? Compare
the three message scales below with and without restoring the scale of the
current input. The primary comparison uses the same weights at five and ten
passes. Training never calls for more than five.

| Model | Signal | Output | Parameters |
| --- | --- | --- | ---: |
| v6 | No feedback | Original v6 read | 402,976 |
| v7-A | Mean under learned attention | Direct | 666,144 |
| v7-B | Twice the mean | Direct | 666,144 |
| v7-C | RMSNorm of the mean | Direct | 666,144 |
| v7-D | Mean under learned attention | Preserve | 666,144 |
| v7-E | Twice the mean | Preserve | 666,144 |
| v7-F | RMSNorm of the mean | Preserve | 666,144 |

## One token across passes

The model has width 128, four heads and four layers, each with feed-forward
width 128. The normalized table has 68 rows, including the five answer letters.
The classifier reads only those five rows at the question positions. Ordinary
depth attention uses the normalized embedding with weight 1 and each normalized
Out and Down write with weight γ = 1/√8. With learned query q, it returns

```text
probabilities = softmax(log(weights) + rows · q / √128)
input = sum(weights) · weighted_sum(probabilities, rows)
```

The first layer runs once. Every pass of layers two and three starts with the
same three sources left by layer one. The first pass bypasses feedback. Every
later pass reads the previous pass's four normalized core writes in order,
two from each layer. Both layers consult that same previous set while making
their own fresh writes. Only the last pass's four writes reach layer four.
It runs once, leaving nine sources for the final read. There is no dependence
of γ on the pass count.

Each core layer has separate message queries and rank-64 controllers for Q, K,
V and the feed-forward input. Q, K and V start with the same ordinary read.
The feed-forward read includes the latest attention write. For a current
input x, write N for RMSNorm with ε = 0.00001. All products below outside
matrix projections are coordinatewise.

```text
message = weighted_sum(softmax(memory · messageQuery / √128), memory)
hidden = narrow(concatenate(N(x), N(message)))
mixed = (1 − tanh(forget(hidden))) · x + tanh(admit(hidden)) · signal(message)
direct = mixed
preserve = mixed · sqrt((mean(x²) + ε) / (mean(mixed²) + ε))
```

The narrow matrices start Gaussian with standard deviation 1/16. The two output
matrices and all depth and message queries start at zero. Both output rules
give x when the gate is closed. The gradient follows all uses of the shared
weights and all previous messages. The first pass has no controller path.
[Model and reverse pass](src/model.rs) · [gate](src/kernels/gate.kernite) ·
[depth reads](src/kernels/reads.kernite)

## Paired comparison

We use the synthetic answer-first [N-Hop Lookup task](../capri_milli_v3#the-task).
Each table maps five names bijectively to the next pool of five. Options come first, the tables
in reverse order next, and the questions last. All models use the same Rust
generator and the same initial v6 parameters at each seed, 100, 101 and 102.
The window draw depends on the seed, update, window index and current curriculum
bound. The bound starts at zero and rises by one up to ten when the model answers
at least 90% of 512 validation questions at the bound. We check every 250 steps
using one pass for v6 and five for v7. Different learning speeds can therefore
change the training questions. Test questions stay identical across runs.

Each of 30,000 updates has 64 windows of ten questions. Training samples zero
to the current bound of tables and starts each question at a random pool.
Causal attention pads the 140-token maximum to 144. The padding is after all
questions and has no targets. For v7, the update draws one to five passes
uniformly with the [v3 pass schedule](../capri_milli_v3/capri_milli_v3.cu#L563).
We optimize the final pass only. AdamW has peak rate 0.001, decay 0.1,
β₁ = 0.9, β₂ = 0.98 and ε = 10⁻⁸. The rate warms up for 300 updates and
decays by cosine over the last 3,000. The embedding and projection matrices
decay. Queries, gains and rotary offsets do not. The rotary offset gradient
has norm capped at one.

The common GPU implementation uses Rust, Kernite and cuBLAS, with CUDA graphs
per pass count. We use FP32 storage and accumulation and request the cuBLAS
fast BF16 mode for products. Atomic additions to shared gradients can change
the trajectory between reruns. This is a fresh v6 baseline on N-Hop.

We score each model after 30,000 updates. We also save v7 at the last whole
update whose cumulative matrix multiply-add count fits the v6 training budget.
This includes the projections, controller matrices, dense attention products,
five-way classifier and their reverse passes. At one pass this costs
3 × (9,216 × 4 × (6 × 128² + 2 × 144 × 128) + 640 × 5 × 128) multiply-adds.
Each extra pass adds 3 × 9,216 × (2 × (6 × 128² + 2 × 144 × 128) + 8 × 32,768).
Depth reductions, normalization, optimizer work and evaluation are excluded.
The matched checkpoint is early in the original schedule, before cooldown.
This comparison measures matrix work. Elapsed time is logged separately.

Test accuracy uses 4,096 fresh single-question windows per hop count from one
to ten. A question starts at the first table and chance is 20%. The v6
prediction is independent of the pass count, so we evaluate it once.
Every v7 checkpoint is evaluated at 1, 2, 3, 5 and 10 passes.

## Reproduction

Run in this directory with CUDA 13, cuBLAS and at least 11 GiB free on device
zero. The original runs use an RTX 5070 Ti. Run the GPU tests and the cohort
separately. Each process reserves its own scratch.

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cargo build --release --locked
cargo test --release --locked -- --include-ignored --test-threads=1 --nocapture
cargo clippy --release --locked --all-targets -- -D warnings
mkdir -p runs/lookup
target/release/capri-milli-v7 runs/lookup >>runs/lookup/progress.log 2>&1
target/release/capri-milli-v7 runs/lookup --report >runs/lookup/comparison.csv
```

Use a fresh directory to start over. Run the same command in the existing
directory to skip complete runs and resume the remaining ones. Each seed
directory has the latest 2,500-step checkpoint with AdamW moments, the final
weights, the matched weights for v7, and the per-hop counts in `scores.csv`.
The binary checkpoints store the update and curriculum bound as little-endian
32-bit unsigned integers, then the FP32 weights and, for resume, both moment
vectors. The [tests](src/tests.rs) compare against the v6 binary64 reference,
check closed and open feedback, causality, and directional derivatives
through three passes of all six variants. The generator and budget tests
also run on CPU alone.

The report can also run during training. It reads only complete score files,
checks every per-hop count against the row total and the requested seed,
budget, step and pass count, and reports percentages. Empty seed cells mark
unfinished runs. Only compare pooled percentages once all three seeds are present.

## Follow-up at the full v7 budget

The early matched v7 checkpoint precedes its cooldown. To compare two finished
schedules at equal matrix work, train a new v6 from the original initialization
at each seed. Take the sum of the costs of the 30,000 actual v7 updates on
that seed and divide by the cost of one v6 update, rounding down. Both the
warmup and cooldown follow the resulting schedule. This gives 89,050, 88,764
and 89,076 v6 updates for seeds 100, 101 and 102. No v6 run continues from
a cooled-down checkpoint.

```sh
target/release/capri-milli-v7 runs/lookup --long-baseline >>runs/lookup/extended.log 2>&1
target/release/capri-milli-v7 runs/lookup --report >runs/lookup/comparison.csv
```

The same protocol can be replicated on three new seeds, 103, 104 and 105.
The replication changes only the seeds of the training draws, pass counts
and initialization. The validation and test questions stay fixed.

```sh
target/release/capri-milli-v7 runs/lookup --replicate >>runs/lookup/replication.log 2>&1
target/release/capri-milli-v7 runs/lookup --replicate --long-baseline >>runs/lookup/replication.log 2>&1
target/release/capri-milli-v7 runs/lookup --replicate --report >runs/lookup/replication.csv
```

## Inspect the paired results

```sh
target/release/capri-milli-v7 runs/lookup --explore
```

Open `runs/lookup/lookup-accuracy.html` locally. It starts with D and F at ten
passes. Select either model, the seed group, the training budget and the v7
pass count to compare accuracy at each chain length. The difference is the
second model minus the first in percentage points. The page reads no external
files. Regenerate it to include new results. Only seeds with all eight runs,
including the long baseline, are included so every pair uses the same seeds.

## Which dense product fits these projections?

The [standalone comparison](examples/dense.rs) uses 9,216 tokens and the three
forward projection shapes from the experiment. Run on an idle GPU. Times below
are microseconds per product on the RTX 5070 Ti, taking the median of three
processes. Each process warms up for three graph launches and measures the
median of eleven launches, each repeating the same product 64 times.

```sh
cargo build --release --locked --example dense
for trial in 1 2 3; do
    target/release/examples/dense > "runs/lookup/dense-$trial.csv"
done
```

| Kernel | 128 → 128 | 256 → 64 | 64 → 256 |
|---|---:|---:|---:|
| cuBLAS as requested by the training runner | 10.882 | 10.732 | 11.235 |
| Kernite Dense 0.11.0, one warp | 9.044 | 10.314 | 10.133 |
| Four warps | 14.826 | 12.129 | 25.648 |
| Shared memory | 13.873 | 18.663 | 14.987 |
| Packed, repack both operands | 16.223 | 25.466 | 19.351 |
| Packed, reuse weight panels | 15.469 | 24.671 | 18.566 |

The input is FP32. All methods receive the same BF16-rounded weight values,
stored in FP32 for cuBLAS and in BF16 for Dense. Weight conversion from an
optimizer master is outside these timings. Dense's packed kernel works in
rounds of 192 elements and panels of 128 tokens and 128 output coordinates.
It pads these short inner dimensions and packs each new input. The unshared
one-warp kernel has the lowest measured time here. The relative Euclidean
errors against binary64 sampled across 32 tokens range from 0.00161 to
0.00167 for the one-warp kernel, 0.00039 to 0.00051 for packed Dense and
0.00020 to 0.00021 for cuBLAS. Switching would change training arithmetic.

At three passes the forward projections include 48 ordinary products and
16 of each controller shape. Multiplying the isolated differences by those
counts gives about 113 µs, under 1% of a measured 13.24 ms training step.
This estimate excludes backward products, attention, reductions and changes
in cache behavior. The training backend stayed fixed for every model.
