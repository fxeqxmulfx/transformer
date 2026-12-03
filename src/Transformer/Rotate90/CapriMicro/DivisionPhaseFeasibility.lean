module

public import Transformer.Rotate90.CapriMicro.DivisionMixedPhasePath
public import Transformer.Rotate90.CapriMicro.DivisionAdamWPrefixMargin
public import Transformer.Grokking.AdamW.PhaseMixtureFeasibility
public import Mathlib.Analysis.Calculus.Deriv.Prod

/-!
# Feasible phase mixtures for active division scores

Source: `review/flat_spectrum.md`, *Testing feasibility of a phase
mixture*. The finite alternative applies to estimated lower bounds on
the slopes of the active constraints. A passing estimate supplies a
positive mixture and hence a native continuation into the strict region.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Set Filter Matrix Grokking.AdamW
open scoped Topology

/-- Omit the zero coefficients of a nonnegative phase mixture to
obtain a finite list with positive shares and the same velocity. -/
theorem exists_divisionMixedPhasePlan_of_nonneg (w : Weights 8 16 4) {p : ℕ}
    (batch : ℕ → List (Fin 9312)) (a : Fin p → ℝ) (ha : ∀ j, 0 ≤ a j) :
    ∃ plan : List (Fin p × ℝ), (∀ step ∈ plan, 0 < step.2) ∧
      divisionMixedPhaseVelocity w batch plan = ∑ j, a j • divisionFrozenPhaseVelocity w p batch j := by
  let phases := (univ : Finset (Fin p)).filter (fun j => 0 < a j)
  let plan := phases.toList.map fun j => (j, a j)
  refine ⟨plan, ?_, ?_⟩
  · intro step hstep
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hstep
    exact (mem_filter.mp (mem_toList.mp hj)).2
  · simp only [divisionMixedPhaseVelocity, plan, List.map_map, Function.comp_def, sum_map_toList]
    apply sum_subset (filter_subset _ _)
    intro j _ hj
    have hzero : a j = 0 :=
      le_antisymm (le_of_not_gt (fun h => hj (mem_filter.mpr ⟨mem_univ j, h⟩))) (ha j)
    rw [hzero, zero_smul]

/-- Every nonzero nonnegative weighting of the active constraints must
have a phase with positive estimated slope. Passing this test on lower
bounds gives a positive plan for the actual linearized scores. -/
theorem exists_divisionMixedPhasePlan_of_dual_lower {I : Type*} [Fintype I]
    (w : Weights 8 16 4) {p : ℕ} (batch : ℕ → List (Fin 9312))
    (derivative : I → Weights 8 16 4 →L[ℝ] ℝ) (lower : Matrix I (Fin p) ℝ)
    (hle : ∀ i j, lower i j ≤ derivative i (divisionFrozenPhaseVelocity w p batch j))
    (hdual : ∀ dual : I → ℝ, (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i →
      ∃ j, 0 < ∑ i, dual i * lower i j) :
    ∃ plan : List (Fin p × ℝ), (∀ step ∈ plan, 0 < step.2) ∧
      ∀ i, 0 < derivative i (divisionMixedPhaseVelocity w batch plan) := by
  obtain ⟨a, ha, hpos⟩ := (exists_positive_phase_mixture_iff lower).mpr hdual
  obtain ⟨plan, hplan, hv⟩ := exists_divisionMixedPhasePlan_of_nonneg w batch a ha
  refine ⟨plan, hplan, fun i => ?_⟩
  rw [hv, map_sum]
  simp only [map_smul, smul_eq_mul]
  exact (hpos i).trans_le
    (sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hle i j) (ha j))

/-- A dual test on differentiable scores is enough to enter a common
strict region of the exact continuation. Derivatives are required only
for the scores at equality at the reached checkpoint. -/
theorem divisionContinuation_limit_mem_of_dual_phase_scores {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R S : Set (Weights 8 16 4)} (hR : IsOpen R) (hS : IsOpen S)
    (hstart : (old anchor).weights ∈ R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {I : Type*} [Fintype I] (score : I → Weights 8 16 4 → ℝ)
    (hcont : ∀ i, ContinuousAt (score i) (old anchor).weights)
    (hweak : ∀ i, 0 ≤ score i (old anchor).weights)
    (active : Finset I) (hactive : ∀ i, score i (old anchor).weights = 0 → i ∈ active)
    (derivative : active → Weights 8 16 4 →L[ℝ] ℝ)
    (hd : ∀ i : active, HasFDerivAt (score i.val) (derivative i) (old anchor).weights)
    (lower : Matrix active (Fin p) ℝ)
    (hle : ∀ i j, lower i j ≤ derivative i (divisionFrozenPhaseVelocity (old anchor).weights p batch j))
    (hdual : ∀ dual : active → ℝ, (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i →
      ∃ j, 0 < ∑ i, dual i * lower i j)
    (hscores : ∀ w, (∀ i, 0 < score i w) → w ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ w ∈ S := by
  obtain ⟨plan, hplan, hslope⟩ :=
    exists_divisionMixedPhasePlan_of_dual_lower (old anchor).weights batch derivative lower hle hdual
  let u := divisionMixedPhaseVelocity (old anchor).weights batch plan
  apply divisionContinuation_limit_mem_of_mixed_phase_tangent hold hpositive hp hperiod hbatch
    hR hS hstart hgrad plan hplan
  intro path h0 hpath
  have huv : HasDerivWithinAt path u (Ioi 0) 0 := hasDerivWithinAt_pi.mpr hpath
  have hall : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ i, 0 < score i (path t) := by
    apply eventually_all.mpr
    intro i
    by_cases hz : score i (old anchor).weights = 0
    · let j : active := ⟨i, hactive i hz⟩
      have hi : HasFDerivAt (score i) (derivative j) (path 0) := by
        rw [h0]
        exact hd j
      have hcurve := hi.comp_hasDerivWithinAt 0 huv
      exact eventually_pos_of_right_tangent hcurve (by rw [h0, hz]) (fun _ => hslope j)
    · have hpos : 0 < score i (path 0) := h0 ▸ lt_of_le_of_ne (hweak i) (Ne.symm hz)
      have hi : ContinuousAt (score i) (path 0) := by rw [h0]; exact hcont i
      exact (hi.continuousWithinAt.comp huv.continuousWithinAt (mapsTo_univ _ _)).tendsto
        |>.eventually_const_lt hpos
  exact hall.mono fun _ h => hscores _ h

example (w : Weights 8 16 4) :=
  exists_divisionMixedPhasePlan_of_nonneg w (p := 1) (fun _ => []) (fun _ => 0) (fun _ => le_rfl)

end Transformer.Rotate90.CapriMicro
