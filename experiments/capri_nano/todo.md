# CAPRI Nano v2 convergence plan

Paused on 2027-01-02. All experiment processes stopped. No automatic restart.

## Goal

For every 32-bit seed, find or prove the existence of **one constant positive
rate** for which the same continued GD trajectory eventually answers all
9,409 sums modulo 97 strictly correctly and its full training gradient tends
to zero. Keep the original shuffle, Box–Muller initialization, tied width 32,
four residual blocks, full batch, no momentum, no decay and no schedule.
The 100,000-update cutoff concerns only the experimental first hit.

## What we have

- [Fixed rates](fixed_rate.md) establish gradient convergence for all splits
  and initial weights at sufficiently small rates. The bound does not cover
  the practical rates tested so far.
- [Angular stationarity](angular_stationarity.md) gives an analytic argument
  for a loss gap of order $t^{-1/2}$ and a radius-scaled gradient of order
  $t^{-1/8}$ or smaller. Every normalized accumulation point is tangentially
  stationary under sufficient descent. The analytic inequality in §2 still
  needs formal verification.
- [Window margins](solution_set.md) allow a large set of different solutions.
  With vanishing gradient, a uniform positive reserve in every sufficiently
  late fixed-length mean transfers to the original iterates. Even one
  favorable epoch per comparison per window suffices. The favorable epochs
  can differ. Proving such a reserve from training alone remains open.
- [Basis growth](basis_growth.md) separates linear work, motion power and
  changes of rank. Absolute leading power is convex in the effective table.
  Its fraction can rise as absolute power falls. Neither guarantees answers.
- [The experiments](README.md#can-a-window-solve-the-task-even-if-every-state-fails)
  include a certified example on seed 571 at rate 0.1. All eight states
  6,138–6,145 fail separately. Their mean scores solve every pair. The first
  classifier on the mean hidden states also solves every pair, while mean
  raw weights give 232 errors. Checkpoint intervals do not certify the
  entire exact-real trajectory.

## Next proof steps

1. Restore the three local Lean drafts using the commands below. Their
   individual builds passed. The full build stopped when the root import
   file changed during a separate commit. Recheck before landing.
2. Connect the scalar bounds in `angularDecay` to the actual group radii,
   derivative and loss. Formalize the analytic curve argument separately.
   Check whether radial signs at accumulation points follow without assuming
   convergence of the effective parameters.
3. Characterize the connected component of the stationary level reached by
   GD. Seek a positive margin on that component or a bound forcing visits
   to the favorable side of each comparison in bounded time. A single hit
   is insufficient. Seed 1 solved at 807 and failed again at 1,027–1,050.
4. Test whether concentration in a small set of Fourier pairs and correct
   alignment of hidden states with the classifier can be controlled together.
   Select leaders at the start of each block. Measure the energy outside
   those planes and the worst rival margin separately. Challenge any bound
   on 521, 571 and 839559434 before generalizing to unseen seeds.
5. Close both conclusions at the same rate. The exhaustive split scan
   covers all seeds structurally. Training and the finite block checks
   cover samples only.

## Local restart

Use a fresh worktree with the shared runs directory linked. From the
repository root, with no other edit to the import file during the build,

```sh
pause=experiments/capri_nano/runs/paused-2027-01-02
cp -n "$pause"/{QuadraticGap,ForceBudget,AngularDecay}.lean src/Transformer/Rotate90/CapriNanoVersionTwo/
git apply --check "$pause/rotate_import.patch" && git apply "$pause/rotate_import.patch"
export LAKE_ARTIFACT_CACHE=false
lake build Transformer.Rotate90.CapriNanoVersionTwo.AngularDecay
lake build
lake env lean scripts/Axioms.lean
cargo run --offline --release --manifest-path scripts/native_index/Cargo.toml
cargo run --offline --release --manifest-path scripts/native_index/Cargo.toml -- --check
```

Run `#print axioms` on the new theorems and commit the generated `INDEX.md`
with the sources. The pause directory is local and ignored. Keep Rust and
Kernite 0.11.0 for experiments. Push every checked commit.

## Interrupted computations

Preserve partial files before rerunning. A missing final `first full` line
in `training.log` indicates an unfinished run. Restart those seeds from
their original initialization in fresh directories. Skip completed runs
after verification. Do not treat partial logs as misses.

| Directory under `runs/` | Completed training logs | Interrupted seeds or remaining scope |
| --- | ---: | --- |
| `addition-unit-rate-contiguous-100000` | 511 | 765, 769, 770 and remaining seeds in 256–1023 excluding 421 |
| `addition-unit-rate-rare-coverage-100000` | 164 | 2310541181, 2354915486 and remaining entries in `paused-2027-01-02/rare_seeds.txt` |
| `addition-half-rate-first-solution-100000` | 20 total | 785 and remaining members of 768–831 |
| `addition-double-rate-first-solution-100000` | 43 total | 808 and remaining members of 768–831 |
| `addition-unit-rate-gradient-100000` | 4 | Continue the study with 35 and 8 using `stop=budget` |

- Restart the [47-state interval check](README.md#how-can-all-longer-averages-be-checked-at-once)
  for seed 1, epochs 807–1,500. Only 768 rows were logged before shutdown.
  The full certificate is pending. The two-state check passed.
- Repeat `solution-set` through 100,000 for 1, 41, 421 and 729157413.
  The training checkpoints are complete. The distance replays stopped
  near epochs 26,000–27,500.
- Restart `verify-solutions replay=true winner_history=true enclose_witnesses=true`
  at rate 1 on 521 and 571 in the contiguous directory. Then audit the
  completed cohorts and compare rates on matched seeds. All three
  deadline misses known at rate 1 solved at 0.1, 0.5 and 2.
