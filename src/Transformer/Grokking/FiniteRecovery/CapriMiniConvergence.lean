module

public import Transformer.Grokking.FiniteRecovery.CapriMini
public import Transformer.Rotate90.CapriMini.Total

/-!
# The terminal certificate for capri-mini with WSD

The capri-mini WSD schedule in `experiments/rotate90_analytic/src/adamw_plan.rs`
decays to zero. The Lean schedule holds that endpoint for its infinite
continuation. Once the rate is zero, parameter updates vanish even
though minibatches and moments continue to advance. The convergence
question therefore reduces to verifying the actual terminal weights.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90.CapriMini
open Filter
open scoped Topology

/-- WSD keeps cosine progress at one at and past its endpoint. -/
theorem wsd_rate_zero (peak : ℝ) (budget step : ℕ) (hbudget : 5 ≤ budget)
    (hstep : budget ≤ step) : Schedule.rate .wsd peak budget step = 0 := by
  let start := budget - budget / 5
  have hstart : start < budget := by dsimp only [start]; omega
  have hden : (0 : ℝ) < ((budget - start : ℕ) : ℝ) := by
    exact_mod_cast (show 0 < budget - start by omega)
  have hpi : Real.pi * (↑(budget - start : ℕ) : ℝ) / ↑(budget - start : ℕ) = Real.pi := by
    field_simp
  simp [Schedule.rate, Schedule.cooldownStart, ← show start = budget - budget / 5 from rfl,
    hstart, hstart.trans_le hstep, min_eq_right hstep, hpi]

example : Schedule.rate .wsd (3/25) 6000 6000 = 0 :=
  wsd_rate_zero _ _ _ (by decide) (Nat.le_refl _)

/-- A scheduled update at zero learning rate preserves all weights. -/
theorem step_weights_eq_of_rate_zero {cfg : RunConfig} {t : ℕ} {s s' : RunState cfg}
    (h : cfg.schedule.rate cfg.adamw.peakRate cfg.budget (t + 1) = 0)
    (hs : step t s = some s') : s'.weights = s.weights := by
  unfold step at hs
  cases hbatch : nextBatch t s with
  | none => simp [hbatch] at hs
  | some pair =>
      obtain ⟨sampler, batch⟩ := pair
      simp [hbatch, stepFromBatch] at hs
      subst s'
      funext i
      simp [RunState.weights, h, Transformer.Grokking.AdamW.scalarNativeStep]

/-- Any full-table correctness certificate for the actual endpoint of a
zero-tail schedule proves convergence. Conversely, any solution limit
must be that endpoint. This uses the total seeded sampler. -/
theorem converges_iff_endpoint_solves (cfg : RunConfig) (last : ℕ)
    (hzero : ∀ t, last ≤ t → cfg.schedule.rate cfg.adamw.peakRate cfg.budget (t + 1) = 0) :
    ConvergesToDivision cfg ↔
      ∃ s, run cfg last = some s ∧ SolvesDivision s.weights := by
  choose states hstates using run_total cfg
  have htail (k : ℕ) : (states (last + k)).weights = (states last).weights := by
    induction k with
    | zero => rfl
    | succ k ih =>
        have hnext := hstates (last + k + 1)
        change (run cfg (last + k)).bind (step (last + k)) = _ at hnext
        rw [hstates (last + k)] at hnext
        exact (step_weights_eq_of_rate_zero (hzero _ (by omega)) hnext).trans ih
  have htend : Tendsto (fun t => (states t).weights) atTop (𝓝 (states last).weights) := by
    apply tendsto_const_nhds.congr'
    apply Filter.eventually_atTop.2
    refine ⟨last, fun t ht => ?_⟩
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le ht
    exact (htail k).symm
  constructor
  · rintro ⟨w, limit, hrun, hw, hsolves⟩
    have hweights : w = fun t => (states t).weights := by
      funext t
      simpa [hstates, eq_comm] using hrun t
    subst w
    rw [tendsto_nhds_unique hw htend] at hsolves
    exact ⟨states last, hstates last, hsolves⟩
  · rintro ⟨s, hs, hsolves⟩
    have heq : states last = s := by simpa [hstates] using hs
    exact ⟨fun t => (states t).weights, (states last).weights,
      fun t => by simp [hstates], htend, heq ▸ hsolves⟩

/-- The successful numerical W12 × 8 profile of seed 11, interpreted in
the exact real-arithmetic recurrence in `CapriMini.Training`. -/
noncomputable def seed11Wsd : RunConfig := wsd 8 11 6000 (3/25) (1/10000) 6

/-- A finite target for the certificate of the seed-11 WSD experiment
in `experiments/rotate90_analytic/README.md`. -/
theorem seed11_converges_iff_endpoint_solves :
    ConvergesToDivision seed11Wsd ↔
      ∃ s, run seed11Wsd 6000 = some s ∧ SolvesDivision s.weights :=
  converges_iff_endpoint_solves _ _ fun t ht =>
    wsd_rate_zero _ 6000 (t + 1) (by decide) (by omega)

end Transformer.Grokking.FiniteRecovery.CapriMini
