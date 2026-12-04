module

public import Transformer.Rotate90.CapriMicro.DivisionLimitViolations
public import Transformer.Rotate90.CapriMicro.DivisionPhaseNorm

/-!
# Native descent in an invariant weight ball

Source: `review/flat_spectrum.md`, *A bounded region for phase descent*.
The native decay and direction bound keep sufficiently small positive
mixtures inside the ball. Compact descent needs to examine only points
in that ball, where the radius score cannot be an active obstruction.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set
open scoped Topology

/-- One mixed phase path lowers the objective and stays in the
prescribed closed weight ball. -/
theorem divisionFrozenPhasePath_exists_bounded_worst_lt_of_mixed_right_slopes
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    {w : Weights 8 16 4} (hw : w ∈ R) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {I : Type*} [Fintype I] [Nonempty I] (score : I → Weights 8 16 4 → ℝ)
    (hcont : ∀ i, ContinuousAt (score i) w)
    (plan : List (Fin p × ℝ)) (hplan : ∀ step ∈ plan, 0 < step.2)
    {B : ℝ} (hB : 170 ≤ B) (hnorm : ‖w‖ ≤ B)
    (hslope : ∀ i, score i w = divisionWorstViolation score w →
      ∃ d < 0, HasDerivWithinAt (fun t => score i (divisionMixedPhaseWeights w batch plan t))
        d (Ioi 0) 0) :
    ∃ v, DivisionFrozenPhasePath R p batch w v ∧ ‖v‖ ≤ B ∧
      divisionWorstViolation score v < divisionWorstViolation score w := by
  have hpath := eventually_divisionFrozenPhasePath_mixed hR hw batch plan hplan hgrad
  have hle := eventually_divisionMixedPhaseWeights_norm_le w hp hperiod plan hplan hB hnorm
  have hlt := eventually_divisionMixedPhaseWeights_worst_lt_of_mixed_right_slopes
    w batch hgrad score hcont plan hslope
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨t, ht, hn, hscore⟩ := (hpath.and (hle.and hlt)).exists
  exact ⟨divisionMixedPhaseWeights w batch plan t, ht, hn, hscore⟩

/-- A native continuation with strict scores follows from descent in a
closed weight ball of radius at least 170. The slope test includes
the spectral and comparison scores. The auxiliary radius score is
negative at every point where a slope test is needed. -/
theorem divisionContinuation_limit_mem_of_bounded_violation_descent {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (χ : MulChar (ZMod 97) ℂ) {I : Type*} [Fintype I] (comparison : I → Weights 8 16 4 → ℝ)
    (hcomparison : ∀ i, Continuous (comparison i))
    {B : ℝ} (hB : 170 ≤ B) (hstart : ‖(old anchor).weights‖ ≤ B) :
    let observed := divisionObserved (old anchor).table
    let score := divisionLimitViolation χ observed (B + 1) comparison
    let worst := divisionWorstViolation score
    (∀ v ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v},
      ‖v‖ ≤ B → 0 ≤ worst v → worst v ≤ worst (old anchor).weights →
      v ∈ R ∧ ∃ plan : List (Fin p × ℝ), (∀ step ∈ plan, 0 < step.2) ∧
        ∀ i, i ≠ Sum.inl 2 → score i v = worst v →
          ∃ d < 0, HasDerivWithinAt (fun t => score i (divisionMixedPhaseWeights v batch plan t))
            d (Ioi 0) 0) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ ∀ i, score i w < 0 := by
  dsimp only
  intro hdescent
  let start := (old anchor).weights
  let observed := divisionObserved (old anchor).table
  let score := divisionLimitViolation χ observed (B + 1) comparison
  let worst := divisionWorstViolation score
  let domain := {v : Weights 8 16 4 | ‖v‖ ≤ B}
  have hscore := continuous_divisionLimitViolation χ observed (B + 1) comparison hcomparison
  have hcont : Continuous worst := continuous_divisionWorstViolation score hscore
  have hdomain : IsCompact domain := by
    simpa only [domain, Metric.closedBall, dist_zero_right] using
      isCompact_closedBall (0 : Weights 8 16 4) B
  have hcompact : IsCompact (domain ∩ {v | worst v ≤ worst start}) :=
    hdomain.inter_right (isClosed_le hcont continuous_const)
  have hstep (v : Weights 8 16 4) (hv : v ∈ closure {v | DivisionFrozenPhasePath R p batch start v})
      (hn : v ∈ domain) (hbad : 0 ≤ worst v) (hlevel : worst v ≤ worst start) :
      ∃ u, DivisionFrozenPhasePath R p batch v u ∧ u ∈ domain ∧ worst u < worst v := by
    obtain ⟨hvr, plan, hplan, hslope⟩ := hdescent v hv hn hbad hlevel
    apply divisionFrozenPhasePath_exists_bounded_worst_lt_of_mixed_right_slopes hR hvr hp hperiod
      (hgrad v hvr) score (fun i => (hscore i).continuousAt) plan hplan hB hn
    intro i hi
    by_cases he : i = Sum.inl 2
    · subst i
      have hc : 0 ≤ score (Sum.inl 2) v := by rwa [hi]
      change 0 ≤ ‖v‖ - (B + 1) at hc
      exact False.elim (by linarith only [hc, show ‖v‖ ≤ B from hn])
    · exact hslope i he hi
  obtain ⟨v, hv, hlt⟩ := divisionFrozenPhasePath_exists_of_compact_descent_within hR hgrad start worst hcont
    (show start ∈ domain from hstart) hcompact hstep
  obtain ⟨rate, state, w, hagree, hpos, hzero, hpath, hlim, htable, hpass⟩ :=
    divisionContinuation_limit_mem_of_frozen_phase_path hold hpositive hp hperiod hbatch hR hgrad
      hv (isOpen_lt hcont continuous_const) hlt
  exact ⟨rate, state, w, hagree, hpos, hzero, hpath, hlim, htable,
    fun i => (Finset.sup'_lt_iff _).mp hpass i (by simp only [Finset.mem_univ])⟩

end Transformer.Rotate90.CapriMicro
