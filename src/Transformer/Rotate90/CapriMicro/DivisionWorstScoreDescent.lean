module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseDescent
public import Transformer.Rotate90.CapriMicro.DivisionPhaseFeasibility
public import Mathlib.Topology.Order.Lattice

/-!
# Descending the maximum of the division violations

Source: `review/flat_spectrum.md`, *Descent of the worst violation*.
Only the scores attaining the current maximum need a strictly
descending direction. The dual feasibility test for those scores
gives one finite phase path lowering the maximum. On a compact
starting sublevel this can give a common strict native limit, even
when the initial scores are positive.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set Matrix
open scoped Topology

/-- The largest violation among a nonempty finite family of tests. -/
noncomputable def divisionWorstViolation {I : Type*} [Fintype I] [Nonempty I]
    (violation : I → Weights 8 16 4 → ℝ) (w : Weights 8 16 4) : ℝ :=
  univ.sup' univ_nonempty (fun i => violation i w)

/-- The tests attaining the largest violation at the current weights. -/
noncomputable def divisionWorstViolations {I : Type*} [Fintype I] [Nonempty I]
    (violation : I → Weights 8 16 4 → ℝ) (w : Weights 8 16 4) : Finset I :=
  open Classical in
    univ.filter (fun i => violation i w = divisionWorstViolation violation w)

/-- Finitely many continuous violation scores have a continuous maximum. -/
theorem continuous_divisionWorstViolation {I : Type*} [Fintype I] [Nonempty I]
    (violation : I → Weights 8 16 4 → ℝ) (hcont : ∀ i, Continuous (violation i)) :
    Continuous (divisionWorstViolation violation) :=
  Continuous.finset_sup'_apply univ_nonempty (fun i _ => hcont i)

/-- The maximum decreases along a continuous path with negative right slopes
for its maximal scores. Source: `review/flat_spectrum.md`, *Descent of the worst violation*. -/
theorem eventually_divisionWorstViolation_lt_of_right_slopes
    {w : Weights 8 16 4} (path : ℝ → Weights 8 16 4) (h0 : path 0 = w)
    (hpath : ContinuousWithinAt path (Ioi 0) 0)
    {I : Type*} [Fintype I] [Nonempty I] (violation : I → Weights 8 16 4 → ℝ)
    (hcont : ∀ i, ContinuousAt (violation i) w)
    (hslope : ∀ i, violation i w = divisionWorstViolation violation w →
      ∃ d < 0, HasDerivWithinAt (fun t => violation i (path t)) d (Ioi 0) 0) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), divisionWorstViolation violation (path t) <
      divisionWorstViolation violation w := by
  let top := divisionWorstViolation violation w
  have hall : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ i, violation i (path t) < top := by
    apply eventually_all.mpr
    intro i
    have hle_top : violation i w ≤ top := Finset.le_sup' (fun j => violation j w) (mem_univ i)
    by_cases hz : violation i w = top
    · obtain ⟨d, hd, hc⟩ := hslope i hz
      have hbase : 0 ≤ top - violation i (path 0) := by rw [h0, hz]; exact sub_nonneg.mpr le_rfl
      exact (eventually_pos_of_right_tangent (hc.const_sub top) hbase (fun _ => neg_pos.mpr hd)).mono
        fun _ ht => sub_pos.mp ht
    · have hlt : violation i (path 0) < top := h0 ▸ lt_of_le_of_ne hle_top hz
      have hi : ContinuousAt (violation i) (path 0) := h0.symm ▸ hcont i
      exact (hi.continuousWithinAt.comp hpath (mapsTo_univ _ _)).tendsto
        |>.eventually_lt_const hlt
  exact hall.mono fun _ ht => (Finset.sup'_lt_iff _).mpr fun i _ => ht i

/-- The maximum decreases for all sufficiently small positive scales
of a mixture with negative right slopes for its maximal scores. -/
theorem eventually_divisionMixedPhaseWeights_worst_lt_of_mixed_right_slopes
    (w : Weights 8 16 4) {p : ℕ} (batch : ℕ → List (Fin 9312))
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {I : Type*} [Fintype I] [Nonempty I] (violation : I → Weights 8 16 4 → ℝ)
    (hcont : ∀ i, ContinuousAt (violation i) w)
    (plan : List (Fin p × ℝ))
    (hslope : ∀ i, violation i w = divisionWorstViolation violation w →
      ∃ d < 0, HasDerivWithinAt (fun t => violation i (divisionMixedPhaseWeights w batch plan t))
        d (Ioi 0) 0) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ),
      divisionWorstViolation violation (divisionMixedPhaseWeights w batch plan t) <
        divisionWorstViolation violation w := by
  let path := divisionMixedPhaseWeights w batch plan
  let u := divisionMixedPhaseVelocity w batch plan
  have huv : HasDerivWithinAt path u (Ioi 0) 0 := hasDerivWithinAt_pi.mpr
    fun i => (hasDerivAt_divisionMixedPhaseWeights w batch plan hgrad i).hasDerivWithinAt
  exact eventually_divisionWorstViolation_lt_of_right_slopes path
    (divisionMixedPhaseWeights_zero _ _ _) huv.continuousWithinAt violation hcont hslope

/-- Negative right derivatives for the maximal scores along a mixed
phase path give a strictly smaller maximum. The slopes need only
exist along this path. -/
theorem divisionFrozenPhasePath_exists_worst_lt_of_mixed_right_slopes
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    {w : Weights 8 16 4} (hw : w ∈ R) {p : ℕ} (batch : ℕ → List (Fin 9312))
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {I : Type*} [Fintype I] [Nonempty I] (violation : I → Weights 8 16 4 → ℝ)
    (hcont : ∀ i, ContinuousAt (violation i) w)
    (plan : List (Fin p × ℝ)) (hplan : ∀ step ∈ plan, 0 < step.2)
    (hslope : ∀ i, violation i w = divisionWorstViolation violation w →
      ∃ d < 0, HasDerivWithinAt (fun t => violation i (divisionMixedPhaseWeights w batch plan t))
        d (Ioi 0) 0) :
    ∃ v, DivisionFrozenPhasePath R p batch w v ∧
      divisionWorstViolation violation v < divisionWorstViolation violation w := by
  have hpath := eventually_divisionFrozenPhasePath_mixed hR hw batch plan hplan hgrad
  have hlt := eventually_divisionMixedPhaseWeights_worst_lt_of_mixed_right_slopes
    w batch hgrad violation hcont plan hslope
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨t, ht, hs⟩ := (hpath.and hlt).exists
  exact ⟨divisionMixedPhaseWeights w batch plan t, ht, hs⟩

/-- The linear dual feasibility test supplies descending right slopes
when the maximal scores are differentiable. -/
theorem divisionFrozenPhasePath_exists_worst_lt_of_dual
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    {w : Weights 8 16 4} (hw : w ∈ R) {p : ℕ} (batch : ℕ → List (Fin 9312))
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {I : Type*} [Fintype I] [Nonempty I] (violation : I → Weights 8 16 4 → ℝ)
    (hcont : ∀ i, ContinuousAt (violation i) w)
    (derivative : (divisionWorstViolations violation w) → Weights 8 16 4 →L[ℝ] ℝ)
    (hd : ∀ i : divisionWorstViolations violation w, HasFDerivAt (violation i.val) (derivative i) w)
    (lower : Matrix (divisionWorstViolations violation w) (Fin p) ℝ)
    (hle : ∀ i j, lower i j ≤ -derivative i (divisionFrozenPhaseVelocity w p batch j))
    (hdual : ∀ dual : (divisionWorstViolations violation w) → ℝ,
      (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i → ∃ j, 0 < ∑ i, dual i * lower i j) :
    ∃ v, DivisionFrozenPhasePath R p batch w v ∧
      divisionWorstViolation violation v < divisionWorstViolation violation w := by
  obtain ⟨plan, hplan, hslope⟩ :=
    exists_divisionMixedPhasePlan_of_dual_lower w batch (fun i => -derivative i) lower hle hdual
  refine divisionFrozenPhasePath_exists_worst_lt_of_mixed_right_slopes hR hw batch hgrad violation
    hcont plan hplan ?_
  let path := divisionMixedPhaseWeights w batch plan
  let u := divisionMixedPhaseVelocity w batch plan
  have h0 : path 0 = w := divisionMixedPhaseWeights_zero _ _ _
  have huv : HasDerivWithinAt path u (Ioi 0) 0 := hasDerivWithinAt_pi.mpr
    fun i => (hasDerivAt_divisionMixedPhaseWeights w batch plan hgrad i).hasDerivWithinAt
  intro i hz
  let j : divisionWorstViolations violation w := ⟨i, mem_filter.mpr ⟨mem_univ i, hz⟩⟩
  have hi : HasFDerivAt (violation i) (derivative j) (path 0) := by rw [h0]; exact hd j
  exact ⟨derivative j u, neg_pos.mp (hslope j), hi.comp_hasDerivWithinAt 0 huv⟩

/-- The dual descent test on a compact starting sublevel guarantees a
native continuation whose weight limit satisfies all strict tests. -/
theorem divisionContinuation_limit_mem_of_worst_violation_descent {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {I : Type*} [Fintype I] [Nonempty I] (violation : I → Weights 8 16 4 → ℝ)
    (hcont : ∀ i, Continuous (violation i)) :
    let worst := divisionWorstViolation violation
    let level := worst (old anchor).weights
    IsCompact {w | worst w ≤ level} →
    (∀ w ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v},
      0 ≤ worst w → worst w ≤ level →
      let active := divisionWorstViolations violation w
      w ∈ R ∧ ∃ (derivative : active → Weights 8 16 4 →L[ℝ] ℝ) (lower : Matrix active (Fin p) ℝ),
        (∀ i : active, HasFDerivAt (violation i.val) (derivative i) w) ∧
        (∀ i j, lower i j ≤ -derivative i (divisionFrozenPhaseVelocity w p batch j)) ∧
        (∀ dual : active → ℝ, (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i →
          ∃ j, 0 < ∑ i, dual i * lower i j)) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ ∀ i, violation i w < 0 := by
  dsimp only
  intro hcompact hdual
  have hstep (w : Weights 8 16 4)
      (hw : w ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v})
      (hbad : 0 ≤ divisionWorstViolation violation w)
      (hlevel : divisionWorstViolation violation w ≤ divisionWorstViolation violation (old anchor).weights) :
      ∃ v, DivisionFrozenPhasePath R p batch w v ∧
        divisionWorstViolation violation v < divisionWorstViolation violation w := by
    obtain ⟨hwr, derivative, lower, hd, hle, h⟩ := hdual w hw hbad hlevel
    exact divisionFrozenPhasePath_exists_worst_lt_of_dual hR hwr batch (hgrad w hwr) violation
      (fun i => (hcont i).continuousAt) derivative hd lower hle h
  obtain ⟨rate, state, w, hagree, hpos, hzero, hrun, hlim, htable, hneg⟩ :=
    divisionContinuation_limit_mem_of_compact_descent hold hpositive hp hperiod hbatch
      hR hgrad _ (continuous_divisionWorstViolation violation hcont) hcompact hstep
  exact ⟨rate, state, w, hagree, hpos, hzero, hrun, hlim, htable,
    fun i => (Finset.sup'_lt_iff _).mp hneg i (mem_univ i)⟩

example : Continuous (divisionWorstViolation (fun (_ : Unit) (w : Weights 8 16 4) => ‖w‖)) :=
  continuous_divisionWorstViolation _ (fun _ => continuous_norm)

end Transformer.Rotate90.CapriMicro
