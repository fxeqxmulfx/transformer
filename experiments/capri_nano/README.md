# capri-nano: a short run and its kernel certificate

Does the exact-real AdamW trajectory of capri-nano reach a perfect held-out
score on division modulo 97, and can Lean's kernel check it?

Capri-nano is the cheapest run found of the original square capri-mini. It is
`Transformer.Rotate90.CapriMini.fast (depth := 4) (seed := 421)`: W32 × 4,
7,200 weights, tied table, He variance `2/width`, the seeded table split and
sampler, batches of 512 rows, Fast AdamW (peak 0.1, β = (0.9, 0.98), ε = 1e-8,
decay 1e-4), budget 20,000. `runs/` holds the generated data and is not
committed. `fast` ends a run whose loss is above 2.5 at three quarters of `cap`.

## Runs

| Command | What it runs | What it found |
| --- | --- | --- |
| `fast from=1 to=1500 depth=2,3,4,6,8 cap=600` | binary64 runs of the bare Fast profile, split seed = training seed | 70 of 7,495 are perfect before update 600. By `updates² × (weights + 1000)` seed 421 with depth 4 is the cheapest: first perfect at update 467, margin 0.0263. Next is seed 392 with depth 8 (384 updates, 11,296 weights). |
| `fast from=1500 to=6000 depth=3,4 cap=480` | the same for more seeds at two depths | none of 9,000 is perfect before update 480 |
| `search` | random profiles (width, depth, schedule, peak, β, decay) | shorter runs exist, such as 317 updates at W32 × 6, but not with the Fast profile |
| `growth`, `radius` | divergence of two binary64 runs; first-order growth of a provable radius | 16.2 bits for each update and 7,561 bits to update 467, with one radius for each table row and matrix |
| `cert p=8200 until=520` | the grid trajectory and its certificate | first perfect at update 467 with margin 0.0263, as in binary64 |
| `wrong` | one wrong held-out row of each earlier state | 467 rows |

`cert` starts with 8,200 fractional bits and drops 17 to 24 for each update, so
that all radii stay near 2^64 ulps; 431 bits are left at update 467.

## The certificate

`src/Transformer/Rotate90/CapriNano` proves sound a program on natural
numbers; `scripts/CapriNanoGrid` loads the data of `runs/cert` into it. Each
state is a module with the digits and radii of the weights, moments and roots.
For each update the kernel evaluates:

* the sampler's order and the slots of the batch;
* the forward and backward pass of each row of the batch, with a Euclidean
  error radius for each channel vector, and the digits and radius of each
  chunk's gradient;
* the AdamW update of each weight, and the radii of each table row and matrix;
* a wrong answer on one held-out row of the state before the update.

The last state's 4,656 held-out rows are all answered with a margin above the
radii. `Final` states

```lean
theorem Transformer.Grokking.FiniteRecovery.CapriNano.firstPerfect_fast_four :
    FirstPerfect (fast 4 421) 467
```

about the exact-real run: update 467 is the first perfect state. The search,
the binary64 runs and the generator are not part of the proof.

The build of 2026-11-30, under the earlier name `CapriMiniGrid`, checked all of
it: 467 update modules, 467 wrong rows and 24 held-out modules, with `#print axioms` giving `propext`,
`Classical.choice` and `Quot.sound`. With 22 jobs it took 2 h 36 min, 56 hours
of summed module time. The memory in use on the machine, sampled during the
build and partly due to another one, was 86 GB at most. Its object files take 83 GB.

## Reproduction

The crate uses kernite 0.8.1 and kernite-graph-engine 0.8.1. From this folder:

```sh
cargo build --release
```

From the root of the checkout (`cert` takes 40 minutes and 63 GB in `runs/cert`):

```sh
export LAKE_ARTIFACT_CACHE=false
lake build CapriNanoGrid
lake env lean --run scripts/CapriNanoGridInitial.lean 8200
(cd experiments/capri_nano && ./target/release/capri-nano cert p=8200 until=520)
(cd experiments/capri_nano && ./target/release/capri-nano wrong)
lake env lean --run scripts/CapriNanoGridModules.lean 467
systemd-run --user --scope -p MemoryMax=100G env LEAN_NUM_THREADS=22 lake build CapriNanoGrid.Run.Final
```

The modules are not a default target. Lake does not track the files in `runs/cert`:
after new data, remove `.lake/build/lib/lean/CapriNanoGrid/Run`.
