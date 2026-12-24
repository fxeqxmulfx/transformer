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
  optimizer jump. S7j, S7l: it ends at e7553, and a second one starts at e22871.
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
  Status: dead end. `metrics.csv` in `runs/probe{,-long}/ckpt/*`, commits 92da6fbfc, 28823deb1.
  - hold: gd share 0.10 (e50), 0.995 (e100), 1.0 from e200: Adam is heavy ball at rate lr/ε.
    lr·λ_pre 13.9 (e50) → 4.1 (e1000) → 2.5 (e6000); λ_plain 0.18 → 0.0075. Minibatch max
    ≤ 13.2, short batch ≤ 29.9 (≤ 6.3 and 13.4 from e500). 0/97 checkpoints ≥ 38.
  - decay: collapse inside epoch 1212 from a smooth state (e1211: loss 7e-5, gd 1.0, lr·λ_pre
    9.2, batch max 13.6, short 14.5; 36.0 at e1209). 0/97 full or batch ≥ 38, 1/97 short.
    Second collapse e2250–2275 from 6.1/7.5/21.6. Precursor: step angle +30%/epoch, train min
    margin 7.97 → 7.0. After it gd → 0 (sign regime), norms jump.
  - spike: sign regime (gd 0.003). ≥ 38 at 3/97 full, 10/97 batch max, 12/97 short; all at
    raised loss (≥ 1e-4), i.e. during a spike, not before it (25-epoch spacing).
  - Transition (`runs/probe-fine`, every epoch): the solve runs in the sign regime (gd ≤ 0.003
    through e40), lr·λ_pre 6–13 (seed 11) and 6–30 (seed 29), batch max ≤ 35; the GD regime
    starts after the solve (gd 0.1–0.3 at e50–60, 0.86–0.98 at e80).
  - So 38 is not necessary for collapse (decay) and does not separate hold from drift
    (both 2–4). No proof route through edge-of-stability.
- S2. Margins and angles: min margin train/held-out over the bound W(2+√(D/2)); norms and
  momentum-step angles of E, Up, Down; the drifting held-out cell of `drift`. Status: done; a
  symptom, not a mechanism.
  - Margins ≤ 8% of the bound 109.25 (train min ≈ 8 at e2500).
  - hold: norms freeze (‖E‖ ≈ 91), step angle → 2e-5.
  - drift: held-out min margin 3.0 (e1000) → 2.25 (e1125) → 1.3 (e1500) → 0.06 (e2000) →
    −0.22 (e2500) while train min margin rises 7.0 → 7.9. Failing cell (92, 1): 3.63 (e1200) →
    0.30 (e1775) → < 0.
  - Row residuals of the table against mean + 8 strongest multiplicative frequencies: top rows
    0.41–0.44, near the mean: no single bad embedding row.
- S3. Flat spectrum in the χ basis: r_eff, energy on χ(a)χ̄(b), ‖K̂‖_S1 vs M, train vs
  held-out. Status: done; best signal. `spectra.csv`, commits 1aac64a9a, 2f626e50b.
  - Rethink: through ψ_1 the task kernel is flat (r_eff 96), through χ_1 rank one (r_eff 1);
    test `task_kernels_are_flat_through_psi_and_rank_one_through_chi`. Flatness is a property of
    the additive basis, not of the task.
  - mul_top8 (table power in 8 strongest multiplicative frequencies) leads accuracy: seed 11
    0.11 → 0.38 at e24 (train 609/4656, held-out 141) → 0.95 at e27–36 with the solve; seed 29
    0.20 → 0.82 over e12–24 (`runs/probe-fine`). Frequencies fixed by epoch 1–6 (s29: 19, 37,
    45, 14; s11: 24, 7, 5, 26), same per seed across ε and wd. add_top8 stays 0.09–0.14.
  - After the solve mul_top8 decays 0.93 → 0.85 by e2500 (spike 0.76); equal in hold and drift
    (0.854, 0.851): no separation.
  - r_eff(K̂ through χ_1), all 9312 cells, label-free (model outputs only): 40–47 in the
    transition, then → 1. hold: falls 1.061 (e250) → 1.0061 (e2500) → 1.0030 (e6000). drift:
    min 1.0133 at e1250, then up to 1.0217 (e2375); held-out min margin falls from e1125. Same
    for χ_48.
    Candidate Lyapunov quantity: r_eff(K̂_χ) − 1. Lags the margin by ~125 epochs. Rises per
    step (25 epochs, from e250): hold 13/90, drift 35/90; per 100 epochs to e6000: 1/57 (ε 3e-4),
    4/57 (ε 1e-3).
  - Per-cell defect |K̂ − σ₁uv*| of the best rank-one fit through χ_1, label-free (commit
    6188bc213). Train max: hold 2.3e-2 (e250) → 2.2e-3 (e2500) → 9.9e-4 (e6000); drift min 2.6e-3
    at e1375, then up to 6.2e-3. Held-out max: hold 0.03–0.056 over e1000–2500, 0.0076 at e6000;
    drift 0.04 (e1000) → 0.10 (e1250) → 0.20 (e1500) → 0.51 (e2500). Its argmax cell is the
    least-margin held-out cell at e1000–1600 of drift (64:67 to e1375, 92:1 from e1400, switching
    in the same checkpoint); over all checkpoints from e250: drift 76/91, hold 41/91, ε 1e-3
    53/58. Locates the weak held-out cell without labels; does not lead the margin.
  - Certificate through χ_1 alone is weak: |K̂ − χ_1(t)| < (1 − cos(2π/96))/2 = 1.07e-3 implies
    p_t > 1/2 (a ≠ 0), but held-out defects are 1e-2–1e-1 at 100% accuracy. One character is too
    coarse; a certificate needs all χ_k (p_t = Σ_k χ̄_k(t) K̂_k / 96 + p_0 term) or the orbits.
- S4. Spectral edge (2604.06256): Gram of 20 updates, g₂₃, k*, F_k by discrete log. Status: dead
  end. `edge` command, `runs/probe-dense` (400 epochs, deltas per epoch), commit 53f5b408b.
  - Absolute g₂₃ falls 10³–10⁴× (hold 144 → 0.019, drift 91 → 0.005, decay 143 → 0.004), but
    the trace falls 3342 → 1.36: step size shrinking, not consolidation. Holds at wd 0, against
    the source's 0/12 wd-0 controls (there no grokking delay; here full by e40–120).
  - Shares: s1 0.56–0.59 at e20 in all runs; then hold/drift 0.13–0.16, decay 0.25–0.38, spike
    erratic (0.16–0.59, trace 28–4100). k* = 1 after e150 in hold/drift/decay.
  - Does not separate hold from drift. F_k not run: S3 measures the character alignment of the
    table directly.
- S5. Frank–Wolfe gap ⟨∇L, θ⟩ + ‖∇L‖₁/λ, ‖θ‖∞·λ for `decay` (2404.04454). Status: dead end
  (vacuous). Columns linf, grad_l1, grad_dot_theta of `metrics.csv`, commit 53f5b408b.
  - decay: λ‖θ‖∞ ≤ 0.0052 from e250 (0.0016 at e2250): the ball is inactive, KKT = ∇L = 0. FW
    gap ≈ ‖g‖₁/λ = 2.4–32 at smooth checkpoints, never → 0. Hypotheses of the source fail anyway
    (constant lr, minibatches).
  - ‖g‖₁: hold 2.5–6e-3, drift 1–5e-3 (e1000–2500); decay ~1e-2 in cycle 1, cycle 2 rises
    2.4e-3 (e1500) → 1.1e-2 (e2200) before the collapse at e2250–2275. Weak precursor.
  - |cos(g, θ)| ≤ 6e-3 in all four runs from e250 (bound ‖g‖₂ ≥ ‖g‖₁/√n). All groups but Up enter through an
    RMSNorm (ε 1e-5, radial gain ε/r³: `rmsJacobian_radial`), so ⟨g_G, w_G⟩ ≈ 0.
  - Mechanism of the decay failure (hand, not in Lean): in the GD regime a rest point of AdamW
    has g = −λεθ, so λε‖w_G‖² = −⟨g_G, w_G⟩ ≈ 0: none with w_G ≠ 0. Norms shrink by e^{−ηλ} per
    step (measured ×0.905 per 100 epochs = e^{−0.1}), the angular rate grows ∝ 1/‖w‖², and the
    run collapses at ‖E‖ ≈ 32 (e1212) and 27 (e2267); norms jump ×1.75–1.95, period ≈ 1050
    epochs. At wd 0 norms freeze (‖E‖ ≈ 91) and the angular rate decays. So wd > 0 cannot hold
    at constant lr here; consistent with WD17–WD20.

## Conclusion (2026-12-13)

- Dead ends: sharpness vs 38 (S1), margins as mechanism (S2), spectral edge g₂₃ (S4), ℓ∞ FW
  gap (S5).
- Best metric: the table read through a multiplicative character (S3). mul_top8 leads accuracy;
  r_eff(K̂_χ) − 1 falls while a run holds and rises in drift; the rank-one defect finds the weak
  held-out cell without labels. None leads the held-out margin.
- Metric for a proof (S7h–S7k): the margin gap Γ = min_heldout m − min_train m, read in loss
  time s = −log L_train. From e1250 on (tested; the solve ends by e120), training is the
  gradient flow of L_train (S7h). Along it L falls, so s rises, and with N·L ≤ 1 the train
  minimum γ ≥ s − log(2N) rises with it (`margin_of_crossEntropy_le` per cell; measured
  γ ≈ s − 1.4…1.7). Held-out accuracy is 1 exactly when γ + Γ > 0. A convergence proof
  therefore needs (i) γ → large along the flow, a train-only statement, and (ii) a uniform lower
  bound on Γ, the generalization statement.
- Both fail on this recipe (S7l), so the target is false here. Over eq ≤ 50000, (i) γ grows like
  0.4·log τ (9.15 → 9.35 over eq 26250–46250). For (ii), Γ makes excursions of 10–14, carried by
  Up weights that no training cell holds. Seed 29 misses a held-out cell over e1845–7552 and from
  e22871 on (real run to e25000, flow to eq 50000). The flow predicts each drift of the real run
  to within a few epochs. Seed 11 holds to eq 50000, with Γ widening −3.8 → −5.7. Seed 29's split
  meets the recovery condition (S6), so the failure is in the dynamics: the late flow maximizes
  train margins and leaves the held-out cells free.
- Recipe that holds (S8): stop the flow inside the clean window. `wsd=600-1200` (rate to 0 by
  e1200, flow time τ = 900) holds 10/10 for good. τ < 576 freezes unsettled seeds, and τ > 1845
  freezes seed 29 inside its drift; both edges were confirmed. Loss changes do not hold.
- Dirichlet basis (S9): the units compute in it, not only the table. On 10 seeds Up
  pre-activations are 88–99% on 4 pairs of χ_k1(a)χ_k2(b), against 7–14% through ψ. SiLU makes
  χ(a/b) and χ(ab) equally, and the writes keep χ(a/b) (0.67–0.78 by block 3) and drop χ(ab).
  The basis appears with the solve and does not change in drifts.
- Dynamics by character (S10): the logits split into a task part f(a/(bq)) =
  Σ_k c_k χ_k(a)χ̄_k(b)χ̄_k(q), with phases 0 and a uniform margin that rises monotonically
  (12 → 15.4 along the flow, at nearly constant ‖A‖₂), and a cell-specific rest. The rest has RMS
  ≈ 2.6 on train and held-out cells alike, makes 70% of the late motion, and carries both drifts
  in full. Held-out margin ≥ task margin(A) − rest deviation: Γ lives in the rest.
- Source of the rest (S11): intermodulation in the blocks, not the input or the readout. Other
  products χ_k1(a)χ_k2(b) in the writes give 2/3, the per-cell RMSNorm scale 1/5, and
  cross-talk 1/10. Half of the rest is a column-modulated clock with every column margin > 7; the
  broadband third carries both drifts, from several blocks at once.
- Mask 647 (S12): normalizing each block's input removes no part of the rest; it moves power
  into the write-norm modulation. On ten paired seeds it solves later (8 of 10) and holds no
  better (late misses on 4 seeds against 643's 1). Mirror clocks χ_k(aq/b) occur under both
  masks.
- Rethink of the flat spectrum, already in Lean: through ψ the division kernel is flat and M
  does not return it (`isFlat_divKernel`, `not_returned_div97`); through every χ it has rank one
  (`rank_one_and_flat_sixTasks`, 4th conjunct, for a·b). Theorem E
  (`forall_isMinOn_vecMulVec_iff_connected_of_entries`): M returns a unimodular rank-one kernel
  from Ω iff Ω's graph is connected and holds a permutation's graph. The model's table is
  multiplicative (mul_top8 0.85–0.95, add_top8 0.09), so the readout that matters is χ, where
  the obstruction is absent.
- S6. Lean: M returns `χ(a b⁻¹)` on the units from the training half of `mask97`. Status: done.
  - Existing: `powerKernel_minimum_iff` (FeatureCodes/PoweredDivision.lean): `[χ((a/b)^k)]` on
    units, rank one, returned from any Ω with connected graph + permutation graph. Missing was
    only the certificate for a real split (review: "Not formalized: ... certificates ... for the
    training splits").
  - `TablePart/DivUnits.lean`: `unitSeen97`, a Hamiltonian path c₀r₀…c₉₅r₉₅ of the training
    graph as data (`div97Rows`, `div97Cols`, checked by `decide +kernel` in `div97_path`, ~5 s),
    `connected_unitSeen97`, `exists_perm_unitSeen97`, `returned_div97` (∀ χ, k),
    `readout_decides_div97` (k = 1, 5: ψ not returned ∧ χ returned). Axioms standard.
  - Path generator: `div97_staircase` in `experiments/table_part` (Pósa rotations, SplitMix64(97));
    test `lean_div97_staircase_is_generated`.
  - Capri-Micro v2 splits differ from `mask97` (seeded shuffle). Numerically (test
    `training_halves_meet_the_character_recovery_condition`, `src/data.rs`): the training halves
    of seeds 11 and 29 are connected on the units and hold a perfect matching. So M returns
    `[χ(a/b)]` from the drifting seed-29 half too: drift is a failure of the dynamics, not of the
    data.
  - Limits: units only (row a = 0 excluded); M is the min-nuclear-norm completion, not training.
    Says nothing about the dynamics (S7).
- S7: dynamics. Why training drives r_eff(K̂_χ) → 1 at wd 0 and what makes it rise in drift
  (seed 29 from e1250). Status:
  - done: where the drift lives (S7b) and that it is first-order gradient flow, diffuse over the
    training cells (S7c);
  - done (S7d): r_eff → 1 decomposed into a net motion of the held-out table plus a positive
    roughness term;
  - S7e, S7f: averaged models fit the slow motion in the weights, not in the table; the normalized
    groups keep their radii and turn off the gradient (E rows);
  - S7g: not minibatch noise: full-batch updates from e1250 reproduce r_eff and the seed-29 drift
    within the spread of three noise realizations;
  - S7h–S7k (2026-12-13): from e1250 training is the gradient flow of the train loss (rate- and
    noise-free below lr·λ_pre = 38); not lazy; seed 29's drift ends at e7553 (predicted by the
    flow, confirmed by the real run). Margins in loss time s = −log L: train min ≈ s + const,
    held-out min = train min + Γ;
  - S7l: a second drift of seed 29, cell (14,1), from e22871 (flow eq 22865, real run confirmed),
    carried by Up₀; Γ down to −14.1; held-out convergence fails on seed 29. Status: answered.
  - S8: stopping the flow inside the clean window, `wsd=600-1200` (τ = 900), holds 10/10; the
    window edges (τ 576, 1845) are confirmed from both sides; loss changes (cap, ls, Up decay,
    Up freeze) do not hold.
  - Held-out min margin (`drift`, column heldout_min). Seed 29: peak 3.15 (e750), −0.22 (e2500),
    cell (92,1) (label 92, rival 2), monotone from e500: 11.3 → −0.22. Seed 11 (`probe-long`,
    6000 ep): peak 3.95 (e1500), dip 3.11 (e2800, cell (45,45)), back to 4.03 (e5500). So a drift
    is a dip that does not turn by e2500 (S7j: it turns, and ends at e7553); it starts at e500,
    before r_eff rises.
  - S7a `drift`: extrapolate one checkpoint's step, θ' = θ − K·lr·m̂/(√v̂+ε), K = 25 epochs.
    Predicted held-out margin change ~ −10, actual ±0.3; corr ≈ 0; sign agreement on the 50
    weakest 0.2–0.5. The step is ~40× the net drift: oscillation dominates (heavy ball, rate lr/ε);
    m̂ follows the last 48-cell batch. Dead end.
  - `rivals`: 7 of the 8 weakest held-out cells of seed 29 at e2500 have a rival at Δlog₅ = ±15
    from the label. Seed 29's top frequencies are 14, 19, 45, 38 and 28. At Δ = 15 the phase gaps
    of 19, 45 and 38 are 3/96, 3/96 and 6/96: nearly aliased. S3's k = 37 is early only; p37 ≈ 0.001
    later.
  - `readout`: D(Δ) = mean_q ‖r_q − r_{q·5^Δ}‖² / mean ‖r‖² = 2 Σ_k p_k (1 − cos 2πkΔ/96) (test
    `readout_distances_are_the_power_spectrum`). min_Δ D rises in both seeds, because power
    spreads: seed 29 0.58 → 0.73 (Δ = 15, 41); seed 11 0.62 → 0.77. Readout geometry does not
    separate drift from hold. Dead end.
  - S7b `attribute`: forward attribution, which applies one group's change early→late to the early
    weights.
    - Seed 29, cell (92,1), e500 → e2500: Δm = −11.54; the group sum is −11.3, so the groups are
      additive.
    - Groups that cut the margin: up2 −10.5, up0 −5.0, up3 −1.6, E1 −1.3, down0 −1.3.
    - Groups that help: E2 +2.4, down1 +2.0, E92 +1.8, down2 +1.2, down3 +1.2.
    - The same picture holds in both halves: up2 −7.1 (e500 → e1250) and −8.4 (e1250 → e2500).
    - The reverse attribution (revert one group in late) is not additive: its sum is +32.
  - Contrast cells, where every group has |Δ| ≤ 3 and none dominates:
    - seed 29 (64,67), e1000 → e2500: Δm −1.6;
    - seed 11 (45,45), e500 → e2500: Δm −2.4;
    - seed 11 (91,58), e500 → e2500: Δm +1.3.
  - Result: the drift is one held-out cell, carried by the Up weights (W → H) of block 2 and,
    second, of block 0. The cell's own embedding rows and the readout rows move to help. The drift
    shows neither in the readout geometry nor in a one-step extrapolation.
  - S7c `influence`: Δm ≈ ∇m·Δθ, with Δθ = −S·lr·g/(√v̂ + ε). Here g is the full-batch training
    gradient (not m̂) and v̂ comes from the checkpoint. g is the mean of the cells' gradients g_i,
    so the change splits over training cells (TracIn with Adam's preconditioner).
    - Every 25 epochs (e500 → e2500, 80 pairs) it is too noisy:
      - Σ = −30 ± 30 (1 SE) against −11.5 actual; per-pair corr 0.04;
      - only up2 stands out, at −17.5 ± 6.6.
    - Every epoch (`runs/probe-s7`, `train 32 4 32 runs/probe-s7 29 1250 0.1:0:3e-4 --save 1`,
      which matches `probe` bit for bit at e500 and e1250; 750 pairs over e500 → e1250):
      - Σ predicted −6.7 ± 5.1 against −8.0 actual; per-pair corr 0.29.
      - By group: up2 −10.1 ± 1.0, up3 −2.5 ± 0.35, up0 −2.1 ± 0.23, E +2.5 ± 0.56, down2
        +1.5 ± 0.56, down3 +0.9 ± 0.33. This matches S7b's attribution over e500 → e1250.
      - So the drift is first order in the full-batch gradient flow under Adam's preconditioner.
        It is neither minibatch noise nor second order. S7a failed through m̂ and sparse
        sampling.
    - By training cell (dense run): the terms nearly cancel. The 466 most negative cells sum to
      −880 and the 466 most positive to +872; the net is −6.7. Class sums, total / up2:

      | Class | n | Total | up2 |
      | --- | ---: | ---: | ---: |
      | label = rival 2 | 42 | −15.3 | −13.5 |
      | label = 92 | 58 | +6.4 | +17.8 |
      | same a = 92 | 48 | −12.2 | +0.6 |
      | same b = 1 | 48 | +17.7 | +2.2 |
      | the other 4459 | 4459 | −2.7 | −16.9 |

      In up2 the drift is the diffuse bulk plus the rival's cells, against the label's cells.
    - By the label's offset d = log₅ label − log₅ 92: up2 is most negative at d = 81 (the rival,
      −13.7), then d = 40, 18 and 70 (≈ −8 each). It is most positive at d = 0 (+17.8) and d = 55
      (+10.5). d = ±15 (the aliasing of the rivals) is not singled out.
    - No SE per class: the per-cell file sums over the pairs.
  - Result S7c: no small set of training cells drives the drift. It is the slightly negative
    residual of the whole training gradient's push on up2, a sum that nearly cancels. Nothing in
    the data singles out (92,1). This matches S6, where M recovers χ from the seed-29 half.
  - S7d `flow` (`src/flow.rs`): why r_eff(K̂_χ1) → 1.
    - Exact first order: dr = Re Σ_c conj(W_c) dK̂_c, with W = (2S₁/S₂²)(Q − (S₁/S₂²)K̂).
      Here S₁ = Σσ_i, S₂² = Σσ_i² and Q = UV* is the polar factor, from one-sided Jacobi
      (`spectrum::polar`).
    - Tests:
      - `polar`'s σ equal `singular_values`;
      - the formula for dr matches central differences;
      - the GPU gradient of Re⟨W, K̂⟩ matches the binary64 model.
    - V = 1 − σ₁²/S₂² is not a proxy for r − 1. V ≈ 2e-6 when r − 1 ≈ 0.014, because
      r − 1 ≈ 2Σ_{i≥2}σ_i/σ₁ is set by many small σ_i.
    - Runs: `runs/probe-s7`, seeds 11 and 29, a checkpoint every epoch over e0–2500
      (`train 32 4 32 runs/probe-s7 11,29 2500 0.1:0:3e-4 --save 1`), bit-identical to `probe`.
      Stride-1 sums, where fo is the first order along the actual ΔK̂ and residual = actual − fo:

      | Seed | Window | actual | fo train | fo held-out | residual |
      | --- | --- | ---: | ---: | ---: | ---: |
      | 11 | 250–750 | −0.046 | −0.006 | −0.200 | +0.160 |
      | 11 | 750–1250 | −0.0058 | −0.0007 | −0.031 | +0.026 |
      | 11 | 1250–1750 | −0.0018 | −0.0005 | −0.017 | +0.016 |
      | 11 | 1750–2500 | −0.0015 | −0.0005 | −0.018 | +0.017 |
      | 29 | 250–750 | −0.063 | −0.004 | −0.223 | +0.164 |
      | 29 | 750–1250 | −0.0053 | −0.0006 | −0.032 | +0.027 |
      | 29 | 1250–1750 | +0.0053 | −0.0002 | −0.009 | +0.015 |
      | 29 | 1750–2500 | +0.0026 | −0.0002 | −0.010 | +0.012 |

      Before e250 the first order is not valid: in e0–60 r falls 7.9 → 2.2 in one sweep.
    - (1) Where: about 98% of the first order after e250 comes from held-out cells. So r_eff → 1
      is the held-out table approaching rank one; the training cells are already fitted.
    - (2) The residual is > 0 in 100% of the epochs after e250, in both seeds. It shrinks with the
      stride: in seed 11, e1250–1750, it is 0.0161, 0.0049 and 0.0013 at strides 1, 5 and 25
      (`flow … 250 2500 STRIDE`). So it is the Bregman term of the convex nuclear norm over the
      epoch-scale roughness of K̂, not curvature of the net path.
    - (3) At stride 25 the first order is within 20–40% of the actual change.
      - Seed 11 (hold) moves downhill: −0.0031 (e1250–1750) and −0.0026 (e1750–2500).
      - Seed 29 (drift) moves uphill: +0.0042 and +0.0018.
      - The roughness is the same in both: 0.0013 and 0.0011 against 0.0011 and 0.0009.
      - So the drift is a net uphill motion of the held-out table, not more noise.
    - (4) The gradient flow at the checkpoints does not model the table's motion. Medians over
      e1000–1250 (`flow-1.csv`), seed 11 / seed 29:
      - the step −S·lr·P·g moves K̂ 193× / 15× more than the actual epoch;
      - the cosine with the actual ΔK̂ is 0.08 / 0.40;
      - its exact Δr sums to +130 / +6.7, against an actual −0.002 / −0.001;
      - its first-order Δr is 40–600× the actual change, with the right sign: cos_P(∇r, g) > 0
        in 57–100% of the epochs.

      The motion per epoch is a small residual of an oscillation (heavy ball at the rate
      lr/ε = 333). It follows the gradient more in drift (cos 0.40 against 0.08), as S7c found
      for the margin.
  - Result S7d: r_eff → 1 is the held-out table approaching rank one under a slow net motion. Per
    epoch, the roughness of K̂ adds a positive convexity term that is as large as the first order.
    In drift the net motion turns uphill while the roughness stays as it is.
  - Consequence for a proof: r − 1 (≈ 2‖tail‖_*/σ₁) is no Lyapunov function of the gradient
    flow, since that flow is not the motion (4). A proof needs two things:
    - an averaged flow for the oscillating regime, under which the held-out tail shrinks;
    - a bound on the roughness of K̂ in the tail directions per epoch.

    Neither is built.
  - S7e `average` (`src/average.rs`): averaged dynamics.
    - Replay: training is replayed update by update from e250: the sampler skips 10·FROM batches,
      and every replayed epoch is compared with its checkpoint, 2250/2250 bit-identical per seed.
    - Windows of N = 250 updates (25 epochs), 90 per seed over e250–2500. The window's center θ̄
      is the mean of its weights.
    - Three models predict the step from one center to the next (the mean over both windows):
      - snapshot −N·lr·P₀∇L(θ₀);
      - center −N·lr·P̄∇L(θ̄);
      - time −lr Σ_t P_t∇L(θ_t).

      The oscillation term is time − center.
    - Medians by phase follow (250–750, 750–1250, 1250–1750, 1750–2500; both seeds).
      `average-25.csv`, `average-25-groups.csv`.
    - (1) The center path is smooth. The first order of r with the midpoint gradient equals the
      actual Δr to 3 digits in every phase (s11 e250–750: −0.0402 against −0.0401). Swing (RMS of
      the weights about the center) / step = 0.35–0.41.
    - (2) In the weights, averaging works. The center and time models give cos 0.60–0.84 with
      the actual step and a norm ratio of 1.12–1.30; time ≈ center. The snapshot gives cos
      0.09–0.17 and a ratio of 5–10.
    - (3) In the table, both fail. Predicted ΔK̂ is 6.5–208× the actual, with cos −0.2–0. On
      training cells it is 20–635×, on held-out cells 6–163×. The actual ΔK̂ lies 97–99.9% on
      held-out cells.
    - (4) By group: each group's part of the step applied alone, ‖ΔK̂‖ over the actual ‖ΔK̂‖.
      - Actual: 0.1–1.8 per group, additive (the sum is within 0.04–0.30 of the actual).
      - Center model: down0 1.9–6.4, down1 2.2–7.5, E 1.3–3.9, down2 0.6–2.5, up3 0.3–2.7,
        up2 1.4–2.5, and up0, up1 0.4–0.9 like the actual.
      - So the overshoot sits in the groups whose output passes RMSNorm (rows of E; Down_l).
        Their actual motion hardly moves K̂; the averaged gradient moves it 2–7× more.
    - (5) Δr: fo_center has the actual's sign in 7 of 8 phase cells, at 0.8–10× its size. It
      is wrong in s29 e1250–1750: −0.014 against +0.0063. The oscillation term changes fo by
      −0.024 to +0.065, which is not small for r.
    - (6) Drift (s29 after e1250): the largest actual group is up2 (1.3–1.8), as in S7b, and the
      center model gets it (1.4–2.2).
    - r at the centers ≈ r at the checkpoints (|difference| ≤ 6e-4, no fixed sign).
  - Result S7e: averaging fixes the motion in the weights (cos 0.1 → 0.6–0.8) but not in the
    table. The averaged gradient's error lies in the normalized groups (Down_l, E): there it moves
    K̂ 2–7× more than the real motion does. Neither model is a model of K̂'s slow motion, so
    neither gives r's.
  - S7f: the normalized groups on their spheres (`src/sphere.rs`, `average-25-spheres.csv`, same
    replay as S7e). Medians by phase.
    - Units: each E row (97 spheres in R³², by RMSNorm of the row) and each Down_l (one sphere,
      by RMSNorm of the block's output). Each Up_l is a control. RMS_EPS = 1e-5 against mean
      squares ≈ 1/32, so the invariance holds to ~3e-4.
    - (1) The radii are frozen.
      - E rows are at ρ ≈ 9.2 (s11) and 9.8 (s29), about 9× the initial 1.0. The matrices are at
        41–47, about 7.5× the initial 5.7.
      - Per 25 epochs |Δρ/ρ| ≤ 1.6e-4, falling to 1e-6–1e-5. E and Down grow; Up shrinks.
      - 95% of the growth is first order (the radial part of Adam's per-coordinate step); 5% is
        centrifugal Σ‖s⊥‖²/2ρ.
      - So the error of the averaged models is not radial.
    - (2) The directions oscillate. Over a window, the angular path is 2–8× the net turn of the
      center, and swing/net is 0.3–0.54.
    - (3) The center model's turn against the actual turn: its size pred/net is 1.0–1.5. Their
      cosine across θ̄, pooled over the units of a group:

      | Group | s11 e250–750 | s11 e1750–2500 | s29 e250–750 | s29 e1750–2500 |
      | --- | ---: | ---: | ---: | ---: |
      | E | 0.66 | 0.31 | 0.65 | 0.54 |
      | down0 | 0.83 | 0.68 | 0.86 | 0.76 |
      | down1 | 0.85 | 0.70 | 0.87 | 0.75 |
      | up3 | 0.73 | 0.56 | 0.88 | 0.83 |
      | down3 | 0.90 | 0.86 | 0.97 | 0.95 |
      | up0 | 0.90 | 0.83 | 0.91 | 0.83 |

      Across groups and phases the cosine falls as path/net rises: down3 has path/net 1.9–3.7
      and cos 0.86–0.97; E has 5–6.8 and 0.31–0.66.
    - (4) Within each sphere, the actual net turn and the predicted one differ by 0.6–0.9 of the
      turn. In S7e the actual turn moves K̂ 2–7× less than the predicted one does. So the actual
      turn runs along directions where the table hardly changes, and the error points across
      them.
    - (5) In hold (s11) the oscillation grows against the net turn as training goes on, and the
      gradient explains less: the cosine for E falls to 0.31. In drift (s29) the net turn stays
      closer to the gradient (E 0.54), as S7c–S7e found.
  - Result S7f: the error is not radial. The normalized groups keep their radii and oscillate in
    angle 2–8× their net turn. The smaller a group's net turn against its path, the worse the
    averaged full-batch gradient predicts it, with E rows the worst. In hold, the slow motion of
    the E rows is mostly not the averaged full-batch gradient.
  - Next: minibatch noise, which every full-batch model leaves out. Test it by intervention:
    continue from e1250 with full-batch updates (the same Adam, 10 updates per epoch), and compare
    r_eff and the held-out margins with the minibatch run.
- S7g: minibatch noise by intervention (`resume`,
  `runs/probe-s7/resume/s{11,29}-{mini,mini1,mini2,full}`).
  From `probe-s7/e01250.bin`, 1250 more epochs of 10 updates each, the same AdamW state and
  hyperparameters. `mini` is the run's own sampler, and it reproduces the checkpoints
  `probe-s7/e01275`, `e01300` bit for bit. `mini1` and `mini2` use samplers with seeds 1 and 2.
  `full` takes every update on all 4656 training cells.
  - Regime: at e1250 no weight has √v̂ ≥ ε, and the median √v̂/ε is 0.004–0.005; at e2500 it is
    0.002–0.003 in mini and < 0.0005 in full. So P = 1/(√v̂+ε) is 1/ε to within 0.5% in every run,
    and `full` is heavy-ball GD at rate lr/ε ≈ 333. It differs from `mini` only by the noise.
  - r_eff(K̂_χ₁) and the held-out min margin (`spectra`, `drift`):

    | Seed | Run | r e1500 | r e2000 | r e2500 | min e1750 | min e2000 | min e2475 |
    | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
    | 11 | mini | 1.0082 | 1.0073 | 1.0061 | 3.66 | 3.50 | 3.07 |
    | 11 | mini1 | 1.0083 | 1.0073 | 1.0062 | 3.45 | 3.47 | 3.19 |
    | 11 | mini2 | 1.0084 | 1.0073 | 1.0062 | 3.58 | 3.48 | 3.03 |
    | 11 | full | 1.0082 | 1.0073 | 1.0061 | 3.56 | 3.47 | 3.22 |
    | 29 | mini | 1.0158 | 1.0210 | 1.0212 | 0.45 | 0.06 | −0.12 |
    | 29 | mini1 | 1.0150 | 1.0218 | 1.0231 | 0.10 | −0.13 | −0.67 |
    | 29 | mini2 | 1.0154 | 1.0230 | 1.0220 | 0.21 | −0.42 | −0.29 |
    | 29 | full | 1.0155 | 1.0220 | 1.0224 | 0.23 | −0.21 | −0.33 |

    At e1250: s11 r 1.0094, min 3.81; s29 r 1.0133, min 2.02.
  - The weakest cells are the same in all four runs. For s29 it is (92,1) from e1500, and every
    run misclassifies it by e2000–e2250 (4655/4656). For s11 it moves among (45,45), (67,58),
    (56,58) and (50,14). At e2475 the train loss agrees to 1% within each seed: 7.3e-5 (s29),
    9.8e-5 (s11).
  - `full` lies inside the spread of the three noise realizations and near their mean; for s29 at
    e2000, r is 1.0220 against a mean of 1.0219. The noise only scatters the path: ±0.001 in r and
    ±0.3 in the margin over 1250 epochs.
  - Result S7g: the noise does not set the slow motion. Without it, r_eff still falls in hold
    (s11) and rises in drift (s29) at the same speed, and cell (92,1) still fails. The slow motion
    belongs to the deterministic map θ ↦ heavy-ball step at rate 333. The S7e–S7f averaged
    gradient models miss it in the table: either through the map's discreteness or through their
    averaging (S7h: the averaging).
  - Next: the step size by intervention. Run `full` from e1250 at lr 0.05 and 0.025 for 2× and 4×
    the epochs (the same lr·t). If r_eff and the margins then follow lr·t, the flow sets the slow
    motion and the S7e models fail only in their averaging. If they change with lr, the
    discreteness (the oscillation) sets it.
- S7h: the step size by intervention (`resume … full`,
  `runs/probe-s7/resume/s{11,29}-full-lr{1.0,0.5,0.2,0.05,0.025}`).
  From e1250, full-batch updates at each lr for 1250·0.1/lr epochs, so lr·t is the same. A run's
  epoch e is compared with the lr-0.1 epoch 1250 + (e − 1250)·lr/0.1.
  - lr 0.025, 0.05, 0.2 and 0.5 reproduce lr 0.1 (`full` of S7g) at every equivalent epoch to
    four digits in r_eff and 0.01 in the held-out min margin, in both seeds. The cells agree, and
    so does the train loss, to three digits. Seed 29 at equivalent e2000: r 1.0219–1.0220, min −0.20
    to −0.21 @ (92,1).
  - lr 1.0: seed 29 also reproduces (r 1.0224 at equivalent e2500). Seed 11 collapses: train loss
    0.1 and r_eff 4.8 at equivalent e1500, and 4655/4656 held-out at e2500. Here lr·λ_pre (S1) at
    lr 0.1 is 3.9 for s11 and 2.5 for s29, so at lr 1.0 it is 39 and 25, against the heavy-ball
    edge 2(1+β₁)/(1−β₁) = 38. The edge is confirmed: S1 found that it does not separate hold from
    drift, and it does decide stability.
  - Result S7h: from e1250 the motion is the gradient flow dθ/dτ = −∇L(θ)/ε of the train loss,
    τ = lr·updates. Neither the rate nor the noise (S7g) enters while lr·λ_pre < 38. So S7a and S7e
    failed through their own averaging. Each extrapolated a single step of 25 epochs = 250 updates
    through a stiff system: lr·λ_pre ≈ 2–4 per update gives ~10³ along the stiff directions, hence
    the overshoot of K̂ by 6–208×.
- S7i: is the flow lazy? (`linear`, `src/lazy.rs`). On the `full` path, Δz from e1250 to e_T
  against J(θ₁₂₅₀)·δ and J(θ_mid)·δ, δ = θ_T − θ₁₂₅₀. Logits are centered per cell, and JVPs are
  central differences with steps 1e-4 and 1e-3 of ‖θ‖, which agree to 3 digits.

  | e_T | ‖δ‖/‖θ‖ | rel. err. J(θ₀)δ s29 / s11 | rel. err. J(θ_mid)δ | held-out Δm corr, θ₀ / mid |
  | --- | ---: | ---: | ---: | ---: |
  | 1275 | 0.0034 | 0.018 / 0.019 | 1e-4 | 0.9999 / 1.0 |
  | 1500 | 0.029 | 0.13 / 0.15 | 0.007 / 0.009 | 0.97 / 0.9999 |
  | 2000 | 0.074 | 0.29 / 0.41 | 0.035 / 0.075 | 0.85 / 0.82, 0.998 / 0.995 |
  | 2500 | 0.107 | 0.39 / 0.57 | 0.067 / 0.12 | 0.73 / 0.69, 0.99 / 0.985 |

  (92,1) over e1250–2500: actual Δm −3.62, J(θ₀)δ −2.91, J(θ_mid)δ −4.32.
  - Result S7i: not lazy. The tangent kernel changes at O(‖δ‖): the error of J(θ₀)δ is ≈ 4–5 ×
    ‖δ‖/‖θ‖, and the midpoint error is third order. But the drift direction is present in J(θ₀)
    along the realized δ (80% of the (92,1) drop). A frozen-kernel (convex, kernel-SVM) model of
    the late phase is ruled out over 1250 epochs.
- S7j: margin distributions along the flow (`margins`, `margins.csv`). Seed 29, `full`, e1250 →
  e2500. Train: min 7.25 → 8.01, 1% quantile 7.94 → 8.64, median 10.36 → 11.22. Held-out: min
  2.02 → −0.33, 1% quantile 5.65 → 5.87, median 9.73 → 10.60. The held-out bulk rises with the
  train bulk (median +0.87 each). 496–566 held-out cells lie below the train min, and one cell
  falls through 0. The 8 weakest held-out cells at e2500 are (92,1) −0.33 (rival 2), (64,67) 1.19
  (rival 70), then 3.9–4.6. So drift is a tail of single held-out cells (rivals at Δlog₅ = ±15 from
  the label, S7a), not a fall of the held-out half.
  - Long flow (`resume … 0.5:0:3e-4 1250 9750 full`, `runs/probe-s7/resume/s{11,29}-flow`,
    equivalent epoch eq = 1250 + 5(e − 1250); s = −log L_train):

    | Seed | eq | s | train min | held-out min (cell) | gap Γ = held-out min − train min |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | 11 | 1250 | 8.67 | 7.01 | 3.81 | −3.20 |
    | 11 | 9250 | 10.45 | 9.19 | 3.82 | −5.38 |
    | 11 | 15250 | 10.84 | 9.43 | 5.51 | −3.92 |
    | 29 | 1250 | 8.80 | 7.25 | 2.02 | −5.23 |
    | 29 | 5750 | 10.20 | 8.42 | −2.66 (92,1) | −11.08 |
    | 29 | 9250 | 10.48 | 8.69 | 3.80 | −4.89 |
    | 29 | 15250 | 10.74 | 9.02 | 4.52 | −4.50 |

    Train min, 1% quantile and median rise monotonically in s (min slope 0.9–1.1). The held-out
    1% quantile and median keep a fixed offset to the train ones (median −0.55). Γ stays in
    [−5.4, −3.2] for s11. For s29 it dips to −11.1 and returns to −4.5 from eq 9250.
  - Seed 29 under the flow: (92,1) is wrong from eq 1845 to eq 7550, then right. The real
    minibatch run (`resume … 2500 6000 mini`, `runs/probe-s7/resume/s29-mini-long`, bit-for-bit
    the original training) flickers over e7466–7552 and has no held-out miss from e7553 to
    e8500. The flow's prediction (eq 7550) is the real epoch.
  - Result S7j: the first drift of seed 29 is an excursion of the gap Γ below −γ (γ = train min
    margin) while γ is still small, and it ends at e7553. The 2500-epoch runs stopped inside it.
    (Corrected by S7l: a second drift starts at e22871, so seed 29 does not hold.)
- S7k: the margins' velocity in loss time (`velocity`, `src/velocity.rs`). Under the flow,
  ds/dτ = ‖∇L‖²/(εL), so each cell's margin obeys dm_c/ds = v_c = ⟨∇m_c, G⟩/‖G‖², G = −∇L/L,
  free of ε and lr. J·G is a central difference (S7i). Checks: the loss-weighted mean of train
  v is 1.01–1.06 (≈ 1 by construction), and Δm/Δs of (92,1) between checkpoints matches the
  mean v at their ends (−7.0/−6.9, −3.15/−3.25, −0.92/−0.98, −0.11/−0.15).
  - ‖G‖: 0.55 at the minibatch checkpoint e1250, 0.042 after 250 full-batch epochs, 0.021 at
    eq 14250 (s29). A minibatch state lies off the slow manifold; this is the stiff part that
    S7a/S7e extrapolated.
  - Median v: 1.1–1.5 for both halves. The share of held-out cells with v < 0 rises from 22%
    to 34% (s29, eq 1500 → 14250), and the least v falls from −10 to −31. These are mostly cells
    (a, 1) at large margins: (75,1), (69,1), (57,1), (79,1). Train cells with v < 0 exist too
    (min −5 to −26). The flow holds up only the cells that carry loss; the others wander.
  - (92,1), s29: v −8.8 (eq 1500), ≈ 0 (eq 2500), −5.3, −6.6 (eq 3750, 5000), then +11.8, +27.5,
    +35.1 (eq 6250–8750); the margin goes −0.32 → −2.45 → +2.73.
  - Result S7k: v describes every margin exactly and is free of the rate and the noise. In loss
    time the train minimum moves at ~1 and the bulk at ~1.1–1.5, while single held-out cells
    swing between −31 and +35 and change sign. A sign condition on v is
    therefore no certificate. What stays bounded in the data is Γ.
- S7l: the flow to eq 50000 and a second drift (`runs/probe-s7/resume/s{11,29}-flow`, `units`,
  `attribute`; real run `runs/probe-s7/resume/s29-mini-long2`, e8500 → e25000 with the run's own
  batches).
  - Seed 11: 4656/4656 at every epoch to eq 50000. Held-out min 3.8–5.7; Γ −3.2 → −5.7, widening
    from eq 21250 (−3.8) to eq 46250 (−5.7) while the train min gains only 9.55 → 9.82.
  - Seed 29: the flow misses a second cell, (14,1), label 14, rivals 72 → 41 → 39, from eq 22865
    to the end. Its margin goes 12.67 (eq 17500, above the train min 9.0) → 9.26 → 1.01 (eq
    22500) → −4.68 (eq 30000) → −1.04 (eq 46250), with v down to −151. Γ: −14.1 (eq 26250),
    −10.4 (eq 46250). The real minibatch run misses from e22871 (flow: eq 22865), on 2106 of the
    2130 epochs to e25000, with held-out loss 1.2e-4 → 9.3e-4.
  - `attribute`, eq 20000 → 25000 (margin 9.26 → −4.04): Up₀ carries it. Reverting Up₀ alone to
    eq 20000 gives +12.0; moving Up₀ alone to eq 25000 gives −10.5; every other group is ≤ 1.2.
    The first drift (92,1), e1250 → e2500, was mostly in Up₂ (+9.4/−8.4), then Up₀ and Down₁.
  - Not a kink crossing: mean |pre-activation| on (14,1) is 4.4–10. Over eq 20000 → 22500, where
    the margin falls 9.26 → 1.01, no unit of any block changes sign on (14,1) (`units`). The few
    sign changes elsewhere are at |pre| < 0.7.
  - Column b = 1: (92,1) and (14,1) lie in it, and so do most of the least v (S7k). It
    is not thin data: seed 29's training half holds 48 cells of column 1, the median over columns
    (seed 11: 60).
  - Loss time slows down: s 10.98 → 11.20 over eq 26250–46250 (L ∝ τ^−0.4), and the train min
    gains 0.2 over it.
  - Result S7l: the recipe does not converge on held-out for seed 29. The flow predicts every
    drift of the real run to a few epochs. Seed 29 misses a held-out cell over eq 1845–7552 and
    from eq 22865 to at least eq 50000. In the reduction of S7h–S7k, (i) γ grows like 0.4·log τ in
    the late flow, and (ii) Γ makes excursions of 10–14 against γ ≈ 9. Both are carried by Up
    weights that no training cell holds. So no train-side metric can prove held-out convergence
    for this recipe: the statement is false on seed 29 over the horizon tested, although its
    split meets the recovery condition (S6).
- S8: a recipe change that keeps the held-out cells (`src/recipe.rs`; a recipe is the fourth field
  of a trial, `LR:WD:EPS:ls=A+cap=M+up=L+freeze=E+wsd=S-E`). From the solve on, the update is the
  gradient flow of the train loss (S7h): lr and ε only rescale its time while √v̂ ≪ ε. So only the
  loss, a regularizer or the schedule can act. The plain recipe stays bit-for-bit the same
  (resume from e1250 matches `probe-s7/e01300`). Tests: the smoothed gradient against binary64,
  and the cap silencing exactly the rows past it.
  - Screen on seed 29 from e1250, full batch at lr 0.5 (`runs/probe-s7/recipe/s29-*`). At eq 5000,
    plain has held-out min −2.4 and Γ −11.1.
    - up=1e-8 (ℓ² on Up only, g_up += λθ_up): same as plain (min −2.77).
    - up=1e-7: unstable (train loss to 7e-3 at eq 6250); drift at eq 1705–3455, Γ −10.2 at
      eq 10000.
    - freeze=1250 (no Up gradient): no miss to eq 6420, then (92,1) again; min 2.02 → −0.64 by
      eq 10000; the train min stalls at 7.81.
    - ls=0.01 and ls=0.1 switched on at e1250: the first update collapses the net (train
      1356/4656), since the smoothed gradient at margins ≈ 10 is ~10²× the CE one at rate
      lr/ε = 1667. It re-solves within ~10 epochs. Afterwards Γ is −1.3…−1.7 (ls=0.01) and
      −0.85 (ls=0.1), against −5…−11 plain: smoothing equalizes the margins. A switch is not the
      recipe, so it was tested from scratch.
  - From scratch, 10 seeds (11, 17, 23, 29, 31, 37, 41, 43, 47, 53), minibatch, lr 0.1, ε 3e-4,
    wd 0 (`runs/recipe-*`):

    | Recipe | Epochs | Hold (final 4656/4656) | Last misses of the holding seeds | Failures |
    | --- | ---: | ---: | --- | --- |
    | plain (`confirm`) | 2500 | 9/10 to e2500 | 69–576 | 29 (drift, S7j/S7l) |
    | ls=0.01 | stopped | 0/2 | — | 29: jumps on both halves to e2407; 37: 4647/4623 at e2500 |
    | cap=6 | 2500 | 7/10 | 59–236 | 17 (4649), 31 (4655), 37 (4655) |
    | cap=7 | 2500 | 9/10 | 63–865 | 31 (4654) |
    | wsd=600-1200 | 1300 | 10/10 | 69–576 | — |

  - ls=0.01 from scratch: seed 29 is full at e44–78, then jumps on both halves at e1357–1363
    (train 4603, held-out 4566). These are the jumps of failure mode (a): with smoothing, per-cell
    gradients do not vanish, so Adam leaves the √v̂ ≪ ε regime. The run was stopped after 2 seeds.
  - cap=M (cells with margin ≥ M give no gradient) stops by itself. Seed 29 at cap 6 has weights
    identical from e500 to e2500 (‖δ‖ = 0; only Adam's moments differ), train loss 2.7103e-3
    throughout, held-out 4656 from e237. But it freezes whatever holds when it stops. Seed 31 at
    cap 7 is 4656 at e200, misses from e300 and stops at e895; at cap 6 it is 4656 at e600 and
    stops at e640 with a miss. Training only the cells below M leaves the others unsupported, so
    held-out cells move during the capped phase as in the late flow.
  - wsd=600-1200 (rate constant to e600, linear to 0 at e1200, 0 after): 10/10, with every last
    miss before the decay ends (≤ e576), and the weights are fixed from e1200 on. Its flow time
    is τ = 600 + 300 = 900 lr-0.1 epochs. That lies after every seed's last plain miss (τ ≤ 576)
    and before seed 29's drift (τ = 1845, S7j).
  - The WSD window decides by its flow time τ alone (`runs/recipe-wsd-{early,late,past}`):

    | Window | τ (lr-0.1 epochs) | Hold | Flow prediction |
    | --- | ---: | ---: | --- |
    | wsd=300-600 | 450 | 8/10 (17, 31: 4655) | before plain last misses of 17, 31 (e555, e558) |
    | wsd=600-1200 | 900 | 10/10 | inside (576, 1845) |
    | wsd=1200-2400 | 1800 | 10/10 | inside, 45 before seed 29's drift (eq 1845, S7j) |
    | wsd=1500-2500 | 2000 | seed 29: 4655 | past the drift: (92,1) at −0.21 in the flow |

  - Result S8: on this recipe, the change that keeps the held-out cells is to stop the flow. The
    rate falls to 0 so that the total flow time τ = ∫ lr dt / 0.1 lies in the clean window
    (576, 1845) of all 10 seeds. Then the weights are fixed and the held-out cells stay right.
    `wsd=600-1200` (τ = 900) gives 10/10. The window's edges are those of the flow: the last
    held-out miss of any seed under plain training, and the start of seed 29's drift. Each was
    confirmed from both sides. Changing the loss does not help: margin caps stop at a time set
    by the margins, not by the held-out cells (7/10, 9/10). Smoothing and Up decay bring back
    optimizer jumps, and freezing Up only delays the drift. Limits: 10 seeds of one shape. The
    window is measured, not derived. No train-only signal of its edges was found, and the edges
    depend on the seed (seed 29's right edge is the earliest seen).
- S9: does the model compute in the Dirichlet basis, beyond the table (S3)? (`characters`,
  `src/characters.rs`.)
  - Method:
    - each hidden signal u(a,b) on a,b ≠ 0, indexed by (log₅ a, log₅ b), gets a 2D DFT over
      ℤ/96, which gives its power on χ_k1(a)χ_k2(b);
    - classes: a (k2 = 0), b (k1 = 0), quotient (k1 + k2 ≡ 0, a function of a/b), product
      (k1 = k2), other;
    - top8 is the share of the 8 strongest products, as a median over units; the control is the
      same through ψ_r1(a)ψ_r2(b) on 97×97;
    - signals: pre = Up_l·x, act = SiLU(pre), write = RMSNorm(Down·act) channels; binary64,
      label-free.
  - Tests:
    - `characters_land_in_their_class`: χ(a/b) by modular inverse → quotient; χ(ab) → product;
      3 + χ(a) → a, with Parseval; ψ(a−b) → additive top8 1, multiplicative < 0.05;
    - `first_block_preactivations_are_sums`: block-0 pre is exactly f(a) + g(b), block 1's is
      not.
  - Runs:
    - `runs/probe-s7/characters-s{11,29}{,-flow}.{csv,txt}`: e0–2500, and the flow to eq 50000;
    - `runs/recipe-cap7/characters-s*.{csv,txt}`: 10 seeds at e2500 (cap=7 recipe).
  - Init (e0): pre top8 is 0.16–0.19 through χ and 0.15–0.17 through ψ; quotient ≤ 0.002 for
    every signal.
  - Trained (s11, s29 at e100–2500; 10 cap7 seeds at e2500): pre top8 is 0.88–0.99 through χ
    against 0.07–0.14 through ψ, in every block. The peaks are at the table's frequencies:
    - s11: (0,±26), (0,±24), (±5,∓5), (±44,∓44);
    - s29: (±14,0), (0,±19), (±45,∓45), (±38,∓38), and (±28,∓28), with 28 = 2·14 a SiLU
      harmonic;
    - s23's table uses 48, the Legendre symbol.
  - Path of a/b (10 seeds):
    - block-0 pre is f(a) + g(b) exactly (quotient 0);
    - SiLU makes quotient and product in equal parts: block-0 act 0.089–0.111 against
      0.084–0.100;
    - the write keeps the quotient and drops the product: block-0 write 0.34–0.50 against
      0.020–0.024;
    - the write quotient rises with depth to 0.67–0.78 in block 3 (product ≤ 0.013); the pre
      quotient goes 0 → 0.03–0.05 → 0.09–0.18 → 0.16–0.46.
  - Writes are less concentrated: block-3 write top8 is 0.69–0.80 (ψ 0.02–0.05) and other is
    0.07–0.12. In block-0 writes, a alone stays at 0.36–0.50 while b alone is 0.03–0.11.
    Unexplained; a guess is that it cancels ⟨r_a, r_q⟩, not checked.
  - Timing:
    - s29 at e20 (train 894/4656): block-0 pre top8 0.59, block-3 write quotient 0.51;
    - s11 at e20 (train 469): 0.23 and 0.006; at e30 (train 3478): 0.71 and 0.34.

    The basis appears with the solve.
  - Drifts: no change of basis. The s29 flow at e1500/e2000 (inside drift 1) and at e5500/e6000
    (eq 22500/25000, around drift 2 at eq 22865) matches the neighbouring checkpoints and seed 11
    to within 0.01–0.03 in every class share and top8. The drift moves coefficients inside the
    basis (cf. S7c, S7l).
  - The `key` column (products of the table's 4 strongest frequencies) is fragile, because the
    table's ranking changes along the flow:
    - s29: 14 leaves the top 4 by eq 20000, while block-0 units still peak at 14;
    - s11: 24 is replaced by 10 at eq 35000, while block 2 still peaks at (0,±24).

    Use top8 instead.
  - Result S9: yes, for the units and not only for the table. On 10 seeds:
    - every Up pre-activation is 88–99% on 4 conjugate pairs of products χ_k1(a)χ_k2(b), against
      7–14% through additive characters;
    - SiLU makes χ(a/b) and χ(ab) terms equally;
    - the writes keep χ(a/b) (quotient 0.67–0.78 by block 3) and drop χ(ab) (≤ 0.013).

    This is the multiplicative clock: cos(ω log a), cos(ω log b) → product →
    cos(ω(log a − log b)). Limits:
    - one shape and one recipe (8 seeds only under cap=7);
    - shares, not a proof;
    - the dynamics are not decomposed by character.
- S10: training dynamics by character (`decompose`, `src/decompose.rs`).
  - Method:
    - take z̃, the logits on units a,b,q ≠ 0 less each cell's mean over q;
    - split z̃ into 5 orthogonal parts:
      - task f(log a − log b − log q) = Σ_k c_k χ_k(a)χ̄_k(b)χ̄_k(q); the same margin for every
        cell, task margin = f(0) − max_{d≠0} f(d);
      - bias h(q);
      - a-part (a,q);
      - b-part (b,q);
      - rest;
    - the same split for the train gradient p − y in the logits and for Δz̃ between checkpoints;
    - the weakest held-out cell's margin change splits exactly between the parts;
    - A_k = 2|c_k|, with phases arg c_k.
  - Tests:
    - `parts_find_their_terms_and_are_orthogonal`;
    - `a_margin_change_is_split_between_the_parts`, with exact hand values.
  - Runs: `runs/probe-s7/decompose-s{11,29}{,-flow}{.csv,-frequencies.csv,.txt}`.
  - Init: a 0.54, b 0.40 (⟨r_a, r_q⟩ and ⟨J r_b, r_q⟩: x₀ copies its inputs); task 0.
  - Solve, one character first:
    - s29: χ_19 alone, A 0.56 (e15) → 8.5 (e20) → 15.6 (e30). The task share goes 0 → 0.86 by
      e20, but the task margin is 0.07 (19·5 ≡ −1, rival d = 5) and train is 894/4656. χ_14
      enters at e40 (6.6), with train 4312.
    - s11: χ_26 first (e25–30), with 5 and 24 just behind; task share 0.12 (e25) → 0.67 (e30) →
      0.89 (e40).
  - e40–1250:
    - characters keep entering (s29: 45, 38, 28; s11: 44, 48), and amplitude leaves the first
      ones (s29 χ_19 15.6 → 5.8; s11 χ_26 12.3 → 7.0);
    - the task margin goes 2.5 → 12.1 (s29) and 4.9 → 11.9 (s11);
    - |arg c_k| ≤ 0.09: every character peaks at the label.
  - Late flow (eq 1250 → 50000):
    - ‖A‖₂ stays nearly constant (s29 14.5–15.4, s11 14.1–14.9);
    - the task margin goes 12.1 → 15.4 (s29) and 11.9 → 15.6 (s11), so margin/‖A‖₂ rises
      monotonically, 0.81 → 1.00 and 0.80 → 1.10;
    - amplitude is redistributed: s29 χ_14 9.8 → 4.9, χ_28 3.2 → 7.5, χ_38 5.4 → 8.2; s11 χ_5
      10.0 → 7.6, χ_10 < 0.3 → 4.8;
    - the a-part falls 0.084 → 0.057.
  - Rest:
    - its share of the z̃ power is 0.05–0.06, but its RMS per logit is 2.5–2.8, the same on train
      and held-out cells: s29 2.80/2.83 (e1250) and 2.66/2.71 (eq 50000); s11 gap ≤ 0.006;
    - it does not shrink late (s29 2.54 at eq 7500 → 2.66 at eq 50000);
    - held-out min ≈ task margin − rest deviation (s29 at eq 50000: 15.4 against −0.96).
  - Motion:
    - the rest's share of ‖Δz̃‖² goes 0.35–0.38 (eq 1250–2500) → 0.68–0.74 (from eq 20000);
      the task share goes 0.56 → 0.04;
    - gradient: rest share 0.83 → 0.88, task 0.16 → 0.11; at e5–30 about half is task.
  - Drifts are rest:
    - (92,1), flow eq 1250–5000: rest −0.52, −0.54, −1.46, with task +0.12…+0.41; recovery
      eq 5000–7500: rest +2.32 of dm +2.16;
    - (14,1), eq 20000–22500: dm −3.98 = rest −3.95, task +0.04, others ≤ 0.07;
    - the real run (e1250–1750: rest −2.24, −1.49) and s11's (45,45) dip (rest −0.56, −0.32)
      split the same way.
  - Result S10: the dynamics split in two.
    - (i) The task part is a clock with phases 0. Its uniform margin rises monotonically
      (12 → 15.4) as amplitude is redistributed at nearly constant ‖A‖₂; it generalizes
      exactly.
    - (ii) A cell-specific rest of RMS ≈ 2.6, equal on train and held-out cells, makes 70% of
      the late motion, takes 83–88% of the gradient, and carries both drifts in full.

    A held-out cell fails where its rest deviation exceeds the task margin. For a proof: margin
    ≥ task margin(A) − max rest deviation. The first term is a function of 48 amplitudes; the
    second is Γ in another form. Open:
    - the best margin/‖A‖₂ within the characters in use (not computed);
    - the source of the rest (S9: off-class products in the writes).
- S11: where the rest comes from (`rest`, `src/rest.rs`).
  - Method:
    - the logits are exactly ⟨x₀, r_q⟩ + g Σ_l ⟨v_l/s_l, r_q⟩ (v_l the raw write, s_l its RMS),
      and the rest is linear, so it splits exactly between sources:
      - x₀ (no rest);
      - per block, the write at fixed scale 1/s̄_l, split by the (k1,k2) class of each channel:
        ab (k1 or k2 = 0, no rest), quotient, product, other;
      - per block, the norm modulation v_l(1/s_l − 1/s̄_l);
    - a separate split between the readout's character part r^χ (mean + the task's characters)
      and the residual r^⊥;
    - the rest split into the clock χ_k(a/(bq)) modulated by the column (functions of (b, a/q)),
      by the row ((a, bq)), by the label ((q, a/b), cross-talk), and a broadband remainder;
    - per source: shares of the rest, of the column part and of the remainder, and its part of a
      cell's margin; column clock margins; the 3D spectrum.
  - Tests:
    - `sources_add_up_to_the_rest_of_the_logits` (against `model::logits`; x₀ and ab give no
      rest);
    - `modulations_find_their_clocks_and_are_orthogonal`;
    - `the_spectrum_finds_a_product_of_characters`.
  - Runs: `runs/probe-s7/rest-*.{csv,txt}`. Seed 29: e100, e500, flow e1250, e2000, e5000,
    e6000. Seed 11: e2500, flow e11000. The sources add up to within 1e-12.
  - Readout: χ part 0.89–0.96 of the rest, r^⊥ 0.04–0.11. x₀: 0.
  - Source classes (shares of the rest):
    - other products 0.62–0.69 (0.49 at e100); by block 0.09–0.12, 0.14–0.17, 0.20–0.23,
      0.16–0.22;
    - norm modulation 0.12–0.21 (0.36 at e100), blocks 0–1 0.06–0.09 each, block 3 ≈ 0;
    - quotient (cross-talk) 0.10–0.14;
    - product 0.02–0.12.
  - Rest structure:
    - column-modulated clock 0.47–0.62, made by other products (0.63–0.72) and the norm
      (0.17–0.35);
    - label (cross-talk) 0.10–0.14 (all from the quotient class); row 0.02–0.04;
    - broadband remainder 0.25–0.37, made by other products (0.84–0.87) and the norm
      (0.09–0.10); its top product is ≤ 1.2% of it;
    - the top 12 products of the whole rest are column-modulated (k3 = −k1): 12 of 12 at
      eq 20000, 11 of 12 at e1250 (the other is cross-talk (28,−28,28)). Example: (38,−19,−38) =
      χ_38(a/(bq))χ_19(b).
  - Column clock margins stay positive: min 7.5 (s29 e1250) to 11.4 (s11 eq 50000); column b = 1
    12.9–17.2.
  - Drifts are broadband:
    - (92,1) vs 2, eq 1250 → 5000: rest at the cell −10.4 → −20.1, broadband −11.1 → −19.6,
      column +0.7 → −0.4. Sources: block-2 other −3.2, block-2 norm −2.8, block-3 norm −1.2,
      block-0 norm −0.7, block-0 other −0.5, block-1 norm +0.4.
    - (14,1) vs 41, eq 20000 → 25000: rest −13.1 → −26.3, broadband −18.5 → −30.7, column
      +5.2 → +4.8. Sources: block-3 other −4.6, block-2 other −3.8, block-0 norm −2.7,
      block-1 norm −0.8, block-1 other −0.7.
  - Result S11: the rest is intermodulation distortion in the blocks, not the input (0) or the
    readout (r^⊥ ≤ 11%).
    - SiLU of a sum of characters makes every pairwise product; the writes keep some products
      of unrelated frequencies (2/3 of the rest, more in deeper blocks).
    - The per-cell RMSNorm scale multiplies each write by a function of the cell (1/5).
    - The quotient is read at wrong q frequencies (1/10).

    Half of the rest rescales each column's clock and stays harmless (every column's clock
    margin > 7). The broadband third carries both drifts, from several blocks at once. Open:
    - why the writes cannot cancel the unrelated products (capacity: 32 hidden units per block?);
    - whether a recipe or architecture change (no write norm, wider H) shrinks the broadband
      part.
- S12: mask 647, the RMSNorm of each block's input (bit 4), against mask 643.
  - Why: S11 puts 1/5 of the rest, and by the largest sources 27–45% of the two drifts, in the
    per-cell scale of the write norm. Without an input norm, `Up` reads the raw state, whose
    length varies by cell (|x₀|² = 2W + 2⟨r_a, J r_b⟩), so SiLU works at a different point of
    its curve on each cell. Under ReLU with the write norm on (the Field Notes sweep, step 9),
    bit 4 only changes the effective ε of the write norm, ε → εd², because ReLU and both
    matrices pass a positive factor; that is why it looked neutral there. SiLU does not pass
    it, so under SiLU 647 is a different model. Bit 4 leaves the write norm's modulation 1/s
    in place.
  - Code: `Shape::input_norm`, `--mask 647` on every command; runs are named `m647-w…`. The
    engine normalizes the state into `inputs[l]` before `Up` and carries the gradient back
    through `norm_back`; no new kernel.
  - Checks: the GPU logits, the loss gradient and the margin gradient against the binary64
    model and central differences under both masks; skipping the input-norm backward fails the
    test; all four compute-sanitizer tools report 0 on a 647 run; 643 replays seed 29 bit for
    bit through e200 against its old checkpoints.
  - Runs: `runs/mask647`, W32/D4/H32, recipe 0.1:0:3e-4, seeds 11–53 as in `runs/confirm`,
    10,000 epochs, a checkpoint every 250; mask 647 first, then mask 643 as the control at the
    same length.
  - Result S12: `runs/mask647/{decompose,rest}-{643,m647}-s*` (`decompose-643-ctl-s*` for the
    control). The control's curves equal `runs/confirm` through e2500 (all 25,000 rows), and the
    committed binary reproduces the 647 checkpoints of s11 and s53 at e250 bit for bit.
    - First full: 647 later on 8 of 10 seeds (median 126 vs 59 epochs; s29 2882, s53 2237);
      sign test 8:2, p = 0.11.
    - Last miss: 643 holds from e600 on 9 of 10 seeds, s29 misses to e7552. 647 misses after
      e2500 on s17 (to e8032), s29 and s37 (to e10000) and s53 (to e3790): worse on 3 seeds,
      better on none, s29 bad under both (p = 0.25).
    - Least held-out margin after e2500, 643 → 647: s11 3.14 → 4.09, s17 3.73 → −0.33,
      s23 2.93 → 0.64, s29 −2.59 → −1.44, s31 2.98 → 0.34, s37 0.90 → −0.96, s41 4.06 → 2.71,
      s43 1.17 → 2.18, s47 4.68 → 1.88, s53 3.92 → −0.38: higher on 3, lower on 7 (p = 0.34).
    - Rest RMS at e10000: higher under 647 on 8 of 10 (2.52–4.40 vs 2.31–3.45; lower on s31,
      s43), p = 0.11. Write-norm modulation power at e10000: higher on 7 of 10 (lower on s29,
      s37, s53, where the cross-talk takes most of the rest).
    - Two groups by the label (cross-talk) share of the rest:
      - holding s11, s23, s31, s41, s43, s47: label 0.10–0.24 at e2500 (0.10–0.20 at e5000), rest
        RMS 2.44–2.90, least held-out margin after e2500 ≥ 0.34;
      - failing or marginal s17, s29, s37, s53: label 0.28–0.43 at e2500 (0.42–0.61 at e5000),
        rest RMS 3.29–4.08, least held-out margin −1.44 to 1.24; on s37 and s53 the label share
        and the RMS keep rising (0.35 → 0.67, 0.28 → 0.52).
      The split does not carry over to 643: there s31 holds (least held-out margin after e2500
      2.98) with label 0.46–0.52 and RMS 3.3–3.4, and s29 fails (−2.59) with label 0.11–0.12.
    - The cross-talk is mirror clocks: products (k, −k, k) = χ_k(aq/b) at the task's own
      frequencies, which peak at q = b/a, not a/b. Largest on 647 s17 k = 15 (0.15 of the
      rest), s37 k = 20, 15, 33 (0.19, 0.11, 0.08), s53 k = 45, 4 (0.19, 0.11), s29 k = 40. Source:
      the quotient class of the writes. They are not new with 647: 643 s31 has k = 42, 28 (0.18,
      0.10) and 643 s17 k = 22 (0.18), and both hold with margin ≈ 3.
    - On the first five pairs (s11, s17, s23, s29, s31; absolute powers, share × RMS²):
      write-norm modulation higher on 5 of 5 at e2500 (1.05–3.16 vs 0.91–1.52); other products
      lower on 4 of 5 at e2500 (s23 5.30 → 2.52) but on 1 of 5 at e10000; broadband higher on 4
      of 5 at e10000.
    - Reading: bit 4 removes no part of the rest; it moves power into the write-norm
      modulation, and on no metric is 647 better across seeds. It solves later and holds no
      better; none of the paired differences passes p < 0.05 on ten seeds. Mirror clocks occur
      under both masks and are not fatal by themselves. Not checked: that the failing cells'
      rival is b/a.
- S13: a wide, shallow model, W128/D1, against the W32/D4/H32 control of S12.
  - Why: S11 leaves open whether the writes cannot cancel the unrelated products for lack of
    capacity, and W = 128 > p gives the readout a 31-dimensional kernel, where a write is
    invisible to the logits. The user: at width 128 depth 1 is enough. Never tried: the search
    and narrow cohorts stop at width 32, and narrower holds worse there (e1500, lr 0.1: W32/H16
    1 of 5 seeds, W24/H24 3 of 5, W32/H32 5 of 5).
  - Runs: `runs/wide`, W128/D1/H128, recipe 0.1:0:3e-4, seeds 11–53, 10,000 epochs, a
    checkpoint every 250. At e200 seeds 11 and 29 solve the training half and hold 4501 and
    4628 of 4656 held-out cells. A W128/D1/H32 cohort was dropped: the user's rule is that the
    FFN is never narrower than the embedding, H ≥ W.
  - lr 0.1: stopped after two seeds. Neither solves the held-out half by e10000: s11 4632 and
    s17 4595 of 4656. The training half is solved early, and the held-out count rises without a
    lapse (s11 4556 at e1000 → 4632 at e10000, held-out loss 0.074 → 0.019): slow
    generalization, not drift. lr 0.1 was tuned for W32/D4, and at D = 1 the write gain is
    g = 1/√2, not 1/√8.
  - lr 0.01, wd 0, ε 3e-4: stopped at seed 11 e4000 for the user's ε. Same picture: training half
    solved by e500, held-out 4516 → 4604 at e4000, rising without a lapse.
  - lr 0.01, wd 0, Adam ε 1e-8 (the user's recipe): stopped by the user during seed 11, about
    e9800 (curve rows to e9665, checkpoints to e9750). Faster to 99.9%: held-out 4621 at e1000,
    4653 at e2500, against 4548–4584 for the other recipes. Then a plateau: 4641–4655 of 4656
    from e2000 on, never full; 4652–4654 from e6000. Held-out loss bottoms at 1.56e-3 near
    e6000 and creeps up to 1.77e-3 at e9000.
  - lr 0.001, wd 0, Adam ε 1e-8: seed 11 only (complete), then stopped for the user's lr 0.0001.
    First full at e2780; one cell flips until the last miss at e7064, then all 4656 held through
    e10000 (2936 epochs). Held-out loss falls throughout: 1.83e-3 at e2000, 1.38e-3 at e4000,
    1.04e-3 at e7000, 7.5e-4 at e10000, unlike lr 0.01.
  - Analysis of that seed (S10 `decompose`, S11 `rest`, S9 `characters`; CPU, binary64; files
    `runs/wide/an-lr0001-s11-*`, control `runs/wide/an-ctl643-s11-*` = W32/D4/H32 seed 11 at
    0.1:0:3e-4 from S12). `decompose` now also prints the weakest held-out cell's margin by part.
    The two runs differ in shape, lr and ε at once.

    | e10000 (e2500)         | W128/D1, lr 0.001, ε 1e-8 | W32/D4, lr 0.1, ε 3e-4 |
    |------------------------|---------------------------|------------------------|
    | task margin            | 26.2 (24.7)               | 14.5 (12.7)            |
    | min train / held       | 20.3 / 1.38 (19.2 / −0.26) | 9.2 / 4.18 (7.7 / 3.15) |
    | RMS task / a / b / rest | 9.2 / 2.7 / 1.3 / 2.5     | 10.4 / 2.7 / 0.8 / 2.5 |
    | rest RMS train / held  | 2.466 / 2.543             | 2.463 / 2.465          |
    | weakest held cell      | (22,38) 21 vs 89          | (30,32) 7 vs 34        |
    | its margin = task + bias + a + b + rest | 27.0 + 0.6 − 12.7 − 3.3 − 10.3 | 15.5 + 0.3 − 1.3 − 4.5 − 5.8 |

    - The parts have about the same RMS in both, yet the wide model's task margin is twice the
      control's: its task part is more peaked at the label. Margin below the task margin: on the
      training half 5.9 (wide) and 5.3 (control) at e10000; on the held-out half 24.8 and 10.3.
      At the weakest held-out cell the a, b and rest parts take 26–28 in the wide model, 6.8–7.1
      times their joint RMS 3.9, and 9.7–11.6 in the control, 2.5–3.1 times its 3.7–3.9 (e2500,
      e10000). So the wide model's a, b and rest parts are more specific to the training cells.
      Its rest is 3% larger on held-out cells than on training cells, against 0.1% in the control.
    - The flipping cell is (68,52), label 61 against 96: the weakest held-out cell at e2000 and at
      every checkpoint from e2750 to e9500. Its margin is −0.38, 0.16 and 1.22 at e5000, e7000 and
      e9500: task 26.8 / 27.5 / 28.2, bias 1.5 / 1.7 / 1.6, a −11.0 at all three, b −4.7 / −4.4 /
      −4.2, rest −13.1 / −13.5 / −13.4. From e2750 to e7000 the task part adds 1.75 there and the
      rest takes 1.95 back (−0.01 to −0.25 per 250 epochs). From e7250 to e9500 the task adds 0.74
      and the rest 0.12, and the margin turns positive.
    - The rest at (68,52) against 96, by source, e2500 → e10000: the block's broadband products
      ("other") −7.5 → −10.3, quotient −1.4 → −1.9, product −0.5 → −1.1, write norm −2.2 → 0.0.
      Over all cells: other 0.67–0.69 of the rest, quotient 0.16–0.18, product 0.06–0.07, norm
      0.10 → 0.07. The control's, summed over its blocks at e2500: other 0.62, quotient 0.14,
      norm 0.18. The rest's spectrum has more broadband than the control's (e2500, e5000): column
      0.44 against 0.53–0.57, other 0.33 against 0.26–0.28. The share outside the readout's
      characters ("readout ⊥") is 0.14–0.16, against 0.08–0.11.
    - Up as in S9: a unit's pre-activation holds 79–83% of its power in its 8 strongest products
      χ_k1(a)χ_k2(b), against 14% in its 8 strongest additive characters; keys {7, 12, 22, 23}.
      The single block's write is mostly quotient (0.57–0.58), then a (0.35).
    - Why the held-out loss keeps falling: the task margin grows about 0.2 per 1000 epochs and the
      held-out rest RMS falls slowly (2.62 → 2.54), while the weakest cell's losses stay near 27.
  - lr 0.0001, wd 0, Adam ε 1e-8 (the user's next step), 10,000 epochs: skipped by the user after
    five seeds, during s37. s11 and s31 never full (4639 and 4654 of 4656 at e10000); s17 first
    full e1760, last miss e9322; s23 e4030, last miss e4723; s29 e5907, last miss e6799.
  - Next (user): lr 0.001, wd 0, ε 1e-8, 10 seeds, up to 100,000 epochs, stopping a seed once
    both halves are answered for 1000 epochs in a row (`--hold 1000`), to `runs/hold`.
    Seed 11 replays the run above bit for bit (33 checkpoints to e8000 and all 8064 curve rows
    equal) and stops at e8064 as it should. All 10 seeds reach the hold:

    | seed | first full | lapses after | last miss | stop | held min at the last 5 checkpoints |
    |------|-----------|--------------|-----------|------|------------------------------------|
    | 11   | 2780      | 3708         | 7064      | 8064 | 0.09 0.32 0.33 0.49 0.57           |
    | 17   | 602       | 145          | 1012      | 2012 | 0.31 0.60 0.67 0.85 0.85           |
    | 23   | 519       | 67           | 659       | 1659 | 0.74 1.25 0.87 0.43 0.02           |
    | 29   | 1440      | 598          | 2480      | 3480 | 0.21 0.46 0.45 0.67 0.78           |
    | 31   | 627       | 35           | 695       | 1695 | 1.30 1.56 0.84 0.81 0.53           |
    | 37   | 313       | 27           | 346       | 1346 | 2.07 1.41 0.98 1.01 1.02           |
    | 41   | 405       | 4            | 425       | 1425 | 1.90 2.31 2.44 1.99 2.25           |
    | 43   | 1040      | 83           | 1215      | 2215 | 0.15 1.59 1.75 2.33 2.48           |
    | 47   | 558       | 68           | 664       | 1664 | 0.86 1.21 1.15 0.92 0.95           |
    | 53   | 761       | 16           | 803       | 1803 | 1.51 1.58 1.44 1.72 1.80           |

  - Does it converge on every seed (the user's conjecture)? Analysis of `runs/hold`
    (`decompose` on every checkpoint, files `runs/hold/an-s*`; `resume ... mini` continuations,
    `runs/hold/cont-s*`):
    - At the stop every held-out minimum sits near the boundary: 0.02–2.48, against task margins
      23–27. It falls at the stop on s23 and s31.
    - A 1000-epoch hold is not convergence. Continued with its own batches (`resume` replays
      e7250 of s11 bit for bit), s23 misses one held-out cell again from e1763, 104 epochs after
      its stop, on 119 of the next 1000 epochs, the last at e2627. s31 holds all 1000.
    - The weakest cell of s23 at the stop, (63,80) label 2 against 16: task 25.6, bias 0.8,
      a −13.0, b −4.0, rest −9.4. From e1250 its a part fell −12.6 → −13.0 and its rest −8.8 → −9.4
      while its task part rose 25.2 → 25.6.
    - Label lift (new in `decompose`): the mean of the a, b and rest parts at the label, over
      each half. The task part holds the mean over all cells, so the halves' lifts cancel exactly
      (`n_train · train + n_held · held = 0`; a test checks it). At the stops: a ±0.32–0.43,
      b ±0.42–0.47, rest ±0.37–0.53, train up and held-out down; together 1.1–1.5 against task
      margins 23–27. On s11 it shrinks slowly: ±1.48 at e1000, ±1.25 at e8064. The mean
      held-out penalty is small; the minimum is set by a tail of a few (cell, rival) pairs at
      about 7 RMS of the parts (above).
    - Late Adam is in the ε regime: at e7000 of s11 the median √v̂/ε is 0.003 and the share of
      weights with √v̂ ≥ ε rounds to 0.000, so the step is lr·m̂/ε, momentum SGD at rate
      lr/ε = 1e5. The scored training loss rounds to 0 in FP32 by e2659 (s23) and e2695 (s31).
    - Reading: 10 of 10 seeds reach a 1000-epoch hold by e8064, which bounds the rate of seeds
      that never do below 26% (95%). The user (2026-12-13): holding is the long-term behaviour,
      with at most rare oscillations; the proposed 100,000-epoch run without `--hold` is declined
      as a false path. Every lapse seen here is one cell near zero margin while the held-out loss
      falls. The one contrary datum is from another recipe: W32/D4 seed 29 (lr 0.1, ε 3e-4) lapses
      again from e22871.
- S14: why the Dirichlet basis: margin maximization (`neurons`, `src/neurons.rs`; user's choice).
  - Source: Morwani et al., arXiv 2311.07568 (local in `papers/`), §3 and Theorem `thm:cyclic`
    of §4. A network `Σ_i (u_i(a) + v_i(b))² w_i` (one hidden layer, x², no bias, one-hot inputs)
    trained on the *whole* table of `ℤ_p`, `p` prime, `m ≥ 4(p − 1)`: every network of maximal
    `L_{2,3}` margin has
    - (P1) neurons of one frequency ζ in u, v and w;
    - (P3) phases with θ_u + θ_v = θ_w;
    - (P2) every frequency 1..(p−1)/2 used.

    The link to training is Wei et al. 2019: as the L_{2,3} penalty λ → 0, the global minimizers'
    normalized margin tends to the maximum. On the units, `a/b` is subtraction in ℤ/96 through
    the discrete log, so the frequencies are the Dirichlet characters χ_k. Not in Lean (INDEX.md
    has no 2311.07568).
  - Gaps to this model:
    - SiLU, RMSNorm and a residual instead of x², so not homogeneous;
    - tied embeddings `r` read through Up and Down instead of free u, v, w;
    - a training half instead of the whole table;
    - Adam (AdamW at wd 0), with no penalty, instead of the λ → 0 limit of a penalized loss.
      Late it is momentum SGD in the ε regime (S13). So the link is the implicit bias of GD (Lyu &
      Li 2020, arXiv 1906.05890, local): a KKT point of the ℓ2 max-margin problem, not the global
      maximum for L_{2,3} that Wei et al. give;
    - 96 is not prime: the theorem is stated for prime p, and §6 says that for general groups
      only a subset of representations may be used.
  - Method: unit k of block 0, `u(a) = Up_k·r_a`, `v(b) = Up_k·J r_b`, `w(q) = Down_k·r_q`; exact
    at D = 1 (tests rebuild the pre-activations and the D = 1 logits to 1e-12). Each is DFT'd over
    ℤ/96 by discrete log, with ±k folded:
    - conc: the dominant k's share of the power without the constant (the paper's "maximum
      normalized power");
    - same k: the share of strength `rms u · rms v · rms w` whose three dominant k agree;
    - align: cos(φ_u − φ_v − φ_w) at u's k, the sign with which SiLU's x²/4 term helps the label
      (division: log q = log a − log b).
  - Runs: `runs/hold/neurons-s*.csv`, W128/D1/H128, lr 0.001, wd 0, ε 1e-8 (`runs/hold`), at
    each seed's `--hold` stop; s11 also at e0–e8064.

    | checkpoint      | conc u/v/w (median) | same k    | align median / weighted | k ≥ 1% of strength |
    |-----------------|---------------------|-----------|-------------------------|--------------------|
    | s11 e0          | 0.087/0.089/0.089   | 0.00      | −0.16 / −0.09           | 34                 |
    | s11 e250        | 0.30/0.35/0.40      | 0.82      | 0.98 / 0.94             | 8                  |
    | s11 e2750       | 0.73/0.69/0.75      | 0.90      | 0.97 / 0.93             | 10                 |
    | s11 e8064       | 0.73/0.74/0.78      | 0.90      | 0.97 / 0.92             | 11                 |
    | 10 seeds, stop  | 0.60–0.80           | 0.86–0.93 | 0.96–0.98 / 0.91–0.94   | 10–15              |

  - Result:
    - P3 holds: the phases sum as the max-margin neuron's, align 0.96–0.98 against −0.16 at
      init, from e250 on.
    - P1 half holds: u, v and w share one frequency on 86–93% of the strength, but each unit
      keeps 60–80% of its power there, against ≈ 1 for x² with L_{2,3} and ≈ 0.9 for ReLU with
      L2 in the paper.
    - P2 fails: 10–15 frequencies carry ≥ 1% of the strength and 6–8 carry ≥ 8%, a different set
      per seed (s11: 7, 12, 22, 23, 43, 45, 47; s17: 6, 7, 9, 10, 26, 37, 44, 19).
    - Reading: the units have the shape of max-margin neurons, set early (e250). The network is
      not at the full table's maximum margin, which uses every frequency and has every cell on
      the margin.
    - The open question for convergence: what the maximum margin is on the *training half*. On
      the whole table it is the clock, uniform on every cell. On a half, the dual certificate
      `q*` must live on the training cells, and the uniform `q` no longer diagonalizes in
      characters. Whether the half's max-margin network still answers the held-out cells is
      unknown. It decides whether margin maximization (the late flow, S7) generalizes.
  - Earlier working hypothesis (user, 2026-12-14), replaced below: the training half's max-margin
    network keeps the solution, i.e. answers every held-out cell. Not computed. The check would be a CPU trainer
    of `Σ(u_a + v_b)² w` (384 units, CE + L_{2,3}, λ → 0) on ℤ/96: first the whole table against
    the theorem, then seed 11's half against its held-out cells; about 2–3 hours, with the risk of
    a KKT point short of the maximum. Deferred.
  - The user: the held-out loss falls. Measured (`runs/hold`): it falls near the stop on all 10
    seeds, with bumps of ≤ 5% per 250 epochs. A held-out mean loss below log 2/4656 = 1.49e-4
    certifies every held-out cell: each cell's loss ≤ 4656·mean < log 2, so p_label > 1/2.
    - s53 first crosses at e1486, s43 at e1877, and s31 at e2301 (continuation). Each is above
      again for 170, 44 and 33 epochs after its first crossing, with no miss.
    - s23's continuation lapses at 7.8e-4 while its loss falls 8.0e-4 → 5.6e-4 (e1759 → e2659).
      Above the threshold, lapses and a falling loss coexist.
  - Working hypothesis (user, 2026-12-14): along training the held-out loss tends to 0, so the
    solution holds. The implication is the bound above: below 1.49e-4 every held-out cell is
    answered. The hypothesis is the limit. Not shown; W128/D1 at lr 0.01, ε 1e-8 bottomed at
    1.56e-3 and rose (S13).
  - Under that hypothesis, does the model learn in the Dirichlet basis (user)?
    - Output: yes. The task part f(a/(bq)) = Σ_k c_k χ_k(a)χ̄_k(b)χ̄_k(q) is the cell average of z̃,
      so f(0) − f(d) is the mean over unit cells of z(label) − z(label shifted by d). Each term is
      at least its cell's margin, so task margin ≥ mean margin ≥ min margin (s11 e10000: 26.2 ≥
      20.3 train, 1.4 held). If both losses tend to 0, every margin grows without bound and so does
      the clock's.
    - Uniqueness: the characters are the joint eigenvectors of the group's shifts, the only basis
      in which the task is diagonal, up to relabeling k. In Lean: flat through ψ
      (`isFlat_divKernel`), rank one through each χ_k (`rank_one_and_flat_sixTasks`).
    - Not implied:
      - that the units are single-character (measured in S9 and S14, not derived; max margin
        would derive it, the deferred hypothesis);
      - which frequencies, or how many (f(0) > f(d) for d ≠ 0 needs only a few);
      - that the rest vanishes.
  - Second working hypothesis (user, 2026-12-14), H2: the units learn the Dirichlet basis. Each
    unit's u(a), v(b) and w(q) lie on one character χ_k, with phases aligned for a/(bq). Supported
    numerically, not derived:
    - S9, W32/D4, 10 seeds: Up pre-activations 88–99% on 4 pairs χ_k1(a)χ_k2(b), against 7–14% on ψ;
    - S14, W128/D1, 10 seeds: 86–93% of the strength on a k shared by u, v and w; alignment
      0.96–0.98, against −0.16 at init; 60–80% of each unit's power on its k.

    With H1 (held-out loss → 0), the chain reads: the units are χ_k (H2) → the logits hold the
    clock, whose margin bounds every cell's from below (shown) → the solution holds (H1 plus the
    1.49e-4 bound).
- S15: how the network divides, by intervention (`explain`, `src/explain.rs`; the user, 2026-12-24:
  a full computed analysis of `a / b mod 97` in practice, and where it stops).
  S9–S14 read shares, phases and margins. None of them changes the network and looks at the answers,
  so they do not say which part is needed, which is enough, and how much of the network the clock
  explains. W128/D1/H128 of `runs/hold`, 10 seeds, at their stops; the shorter tests at every
  checkpoint. All shares are of the 9,216 cells with `a ≠ 0`, against all 97 candidates.
  - Written before the first run. *Main* frequencies: those with 5% of the units' strength.
    1. The path past the block is not needed: without `⟨x₀, r_q⟩` at least 99% of the held-out
       cells stay right, and with it alone about 1% are.
    2. With `h/2` in place of SiLU about 1% are right; with the even part `(h/2) tanh(h/2)` alone, at
       least 99%; with `h/2 + h²/4`, at least 95%.
    3. With the main frequencies of the rows alone at least 99% are right, without them at most 5%.
    4. Turned by `u → u g^e` in the numerator alone, the main frequencies carry at least 95% of the
       answers to `q g^e`; the other frequencies, turned, leave at least 95% where they were.
    5. With each unit cut to its one frequency at least 99% of the held-out cells are right, and the
       least held-out margin is higher than the trained network's.
    6. Half of the units, the strongest, are enough for 99%.
    7. `Σ ABC cos(φ_u − φ_v − φ_w) / 8` over the units, one number per frequency, gives the clock's
       amplitudes to within 20%.
    8. In training the network cut to its main frequencies answers held-out cells before the whole
       network does.
    9. Trained on fewer cells for as many updates, the network stops answering the held-out half
       somewhere between 15% and 30% of the table.
  - The SiLU networks, before any other was read: predictions 1, 3, 4 and 9's design stand as written; 2
    fails (neither the odd nor the even part of SiLU answers more than 4% alone), 5 fails in its second
    half and 6 fails (64 units answer 91%). So what follows is a test on new networks.
  - The user, 2026-12-24: bounded-silu, and norm and decay as in Capri-Milli v3. The norm is v3's already:
    normalized rows, read and answered through, and each write `RMSNorm` times `1/√(2D)`, no norm
    before `Up`. The decay of v3 is 0.01; `runs/hold` has 0. New networks: `--bound 6`, decay 0.01, the
    ten seeds of `runs/hold`, to a hold of 1000 epochs or 10,000 epochs; the same with decay 0 as a
    control (`runs/bounded`). Written before any of them was read by `explain`, medians over the seeds
    unless said otherwise, at decay 0.01:
    a. The clock comes from the even part of the activation: its size there is at least 90% of the
       whole clock's, and at most 10% in the odd part. The odd part cancels: the numerator's part of the
       logits is at least 3 times smaller than the odd part's own.
    b. Neither part of the activation alone answers more than 10%.
    c. The main frequencies of the rows alone answer at least 99.5% of the held-out cells; without them
       at most 15% are right; turned in one role they move at least 98% of the answers as foretold.
    d. The four strongest frequencies answer at least 98%, and no single main frequency is needed: at
       least 98% stay right without any one of them, on every seed.
    e. With the candidate's rows cut to the main frequencies every held-out cell is right and the least
       held-out margin is higher than the trained network's, on at least 9 of 10 seeds. The least margin
       of the trained cells is lower on all.
    f. Units cut to one frequency each answer at least 98% of the held-out cells, and their waves give the
       clock's margin to within 15%.
    g. Decay makes the solution cleaner: at 0.01 the other frequencies hold a smaller share of the rows'
       power than at 0, and the least held-out margin over the clock's margin is higher.
- S16: why does training find waves, and why other ones in each network? (The user, 2026-12-24: "it most
  beautiful question", with as many agents as possible; computed, not in Lean.)
  - The hypothesis to break, written before any run: the table's symmetry makes the trilinear coupling of
    `u`, `v` and `w` diagonal in the characters, so each frequency grows by itself, faster the larger it
    is. The frequencies that start slightly ahead win, the normalized rows bound how many fit, and the
    start decides which. Then (a) the winners can be told from the first weights, (b) a frequency made
    larger at the start wins and one taken out never does, (c) another split or batch order changes few of
    them, (d) over many seeds no frequency is favoured but for what `gcd(k, 96)` changes, and (e) on a
    table of another group the network finds that group's waves, and on a table of no group none.
  - Tools: `--start`, `--table`, `--save-at`, seeds `WEIGHTS/SPLIT/BATCHES`, and `waves`
    (`src/waves.rs`). Shared data: `runs/race/seeds`, 200 seeds.
  - S15, outcome: README, "How one block divides, by intervention". Predictions 1 to 9 on SiLU: 1, 3, 4, 8 hold, 2 and 6
    fail, 5 holds in its first half alone (every unit one wave: 99.5% right, but the least margin falls), 7 fails as
    written and holds with the activation in place of its second order; 9 holds (`runs/bounded/cells-N`, README).
    a to f on bounded-silu hold as medians, g fails.
  - S16, outcome: README, "Why training finds waves, and why each network finds others"; notes on the branches
    `waves-<track>`. Of the hypothesis: (a) holds in part, the first weights rank a winner above a loser in about 0.88
    to 0.90 of the pairs, not in all; (b) holds for a frequency made larger (20%: 56 of 64 win) and nearly for one made
    smaller (10%: 1 of 24 wins); (c) fails for the split, which changes about half of the winners, and holds for the
    batch order; (d) holds but for 48, a sign and not a wave, which wins often and weakly; (e) holds, with three
    networks a table. Wrong in its reasoning: the frequencies do not grow each by itself, and the normalized rows do
    not set how many there are. The final comparison of the tracks and the reviews are in
    `runs/race/reviews/third-round` (ignored by git), with the scripts of the budget.
