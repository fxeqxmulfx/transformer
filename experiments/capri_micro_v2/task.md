# Task: a metric that proves convergence for the flat spectrum

## Rules

1. Write every report as tersely as possible. The readers are agents, not humans.
2. Before saying something needs much work, search `INDEX.md` (and `dt find`). It may be done.
3. Write each subtask and its result to this file, in *Subtasks*.

## Task

Find a metric that helps prove that training converges on a flat-spectrum task. Earlier work
may hold many false paths and dead ends. The flat-spectrum picture itself may need rethinking.

## Context

- Note: `review/flat_spectrum.md` (Lemma 1, Theorems A–G). Its *How it fits together*
  says the link to training is a heuristic. Moved parts: `review/flat_spectrum_moved.md`.
- Lean: `Transformer.Grokking.FlatSpectrum` and its `.Training`, `.Training.Scope`,
  `.TablePart`, `.Recall`, `.FeatureCodes` and `.BlockCut`. All have 0 `sorry`.
- Target: `review/grok_division_convergence.md`. "Held-out accuracy → 1" is false
  without a condition on the split. The note leaves the positive claim open.
- Model at hand: this experiment, Capri-Micro v2. `src/main.rs` logs both halves' counts and
  losses every epoch; add a metric there.

## Known dead ends (verify before relying)

- **Weight decay at its optimum.** Lemma 1 plus Theorem A: a flat kernel (`K*K = N I`, no
  zero entry) is never the least-nuclear-norm fill of a proper Ω. So the optimum of weight
  decay does not recover it (`FlatSpectrum/Training/`, WD1–WD7).
- **AdamW with ε > 0.** WD17–WD20 (`Training/Adam*.lean`): near-minimizers, and the limits of
  runs on `U, V`, never fit Ω exactly. Same obstruction.
- **Constant rate at ε = 1e-8.** Rest points are unstable when `lr·H·(1−λ|θ|)²/ε ≫ 38`. This
  is a hand estimate, not in Lean. Earlier p = 97 convergence under WSD came from the rate
  going to 0.
- **Width mean-field transfer.** Vacuous at W = 64 (`Grokking/FiniteRecovery/MeanFieldWidth/`).
- **Spectral peak κ.** Orders tasks within a family; gives no threshold.

## Data from this experiment (2026-12-13)

Constant rate, β = (0.9, 0.98), batch 512. Details and the run table are in `README.md`;
per-epoch curves are in `runs/{eps,search,narrow,confirm}`.

- W16/D4/H16: never full in 2000 epochs, for lr ∈ {0.01, 0.03, 0.1}, wd ∈ {0, 0.01} and
  ε ∈ {1e-8, 1e-4}. Best 9308/9312.
- W32/D4/H32 at lr 0.1, wd 0, ε 3e-4 (10 seeds, 2500 epochs): full by epoch 38–120, and
  9/10 have no miss after epoch ≤ 576.
- Same model, ε ≤ 1e-6: full, then train-loss spikes from 1e-4 to 1e-2 and misses to the end.
- wd ≥ 0.001: does not hold (2/10 at wd 0.001, 0/5 at 0.01 and 0.1).
- Two failure modes. (a) Optimizer jumps at small ε, on both halves. (b) Seed 29 above is
  clean from epoch 251 to 1750; then one held-out equation is wrong on most epochs while the
  train loss falls smoothly (9e-5 → 7e-5). That is a drift of generalization, not an
  optimizer jump.
- Hence the runs that converge and hold have wd = 0, so Lemma 1's penalty is absent. Every
  weight except `Up` enters through an RMSNorm, so the loss is scale-invariant in it.

## Subtasks

Format: `S<n>`, then the goal, the status (open/done/dead end) and the result, citing a
file, a declaration or a commit.

Runs for S1–S5: W32/D4/H32, lr 0.1, 2500 epochs, checkpoints every 25 epochs.
`hold` = seed 11, wd 0, ε 3e-4; `drift` = seed 29, wd 0, ε 3e-4; `spike` = seed 11, wd 0,
ε 1e-8; `decay` = seed 11, wd 1e-3, ε 3e-4.

- S0. Checkpoints (params, m, v, step) and a `metrics` command. Status: done. `train --save K`,
  `metrics`, `src/probe.rs`; λ by 30 power rounds, FD step 1e-5·‖θ‖ (1e-4..1e-6 agree ≤ 0.5%).
  Dead end: step 1e-3 overestimates λ at loss < 1e-4 (×2 at e1000, ×60 at e6000); numbers from it
  were dropped.
- S1. Optimizer regime: share of weights with √v̂ < ε; lr·λ_max(P⁻¹H), P = diag(√v̂ + ε), vs
  38 = 2(1+β₁)/(1−β₁); λ_max(H) of the full train loss. Expect hold < 38 after T, spike ≈ 38.
  Status: open.
- S2. Margins and angles: min margin train/held-out over the bound W(2+√(D/2)); norms and
  momentum-step angles of E, Up, Down; the drifting held-out cell of `drift`. Status: open.
- S3. Flat spectrum in the χ basis: r_eff, energy on χ(a)χ̄(b), ‖K̂‖_S1 vs M, train vs
  held-out. Status: open.
- S4. Spectral edge (2604.06256): Gram of 20 updates, g₂₃, k*, F_k by discrete log. Status: open.
- S5. Frank–Wolfe gap ⟨∇L, θ⟩ + ‖∇L‖₁/λ, ‖θ‖∞·λ for `decay` (2404.04454). Status: open.
