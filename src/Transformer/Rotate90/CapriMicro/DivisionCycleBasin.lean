module

public import Transformer.Rotate90.CapriMicro.DivisionCycleDefectBasin

/-!
# Entry into a contracting native cycle from a nearby checkpoint

Source: `review/flat_spectrum.md`, *Warming the retained buffers before attraction*.
A strictly interior weight checkpoint suffices for entry into a contracting
cycle. Both retained buffers can warm at small positive rates, and the
bias clock grows along these actual updates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

/-- The fixed-point-centered basin uses zero balance defect. -/
theorem divisionContinuation_exists_weighted_tail_of_near_checkpoint_of_averaged_step {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center : Weights 8 16 4) {radius padding B q maxGain : ℝ}
    (hpadding : 0 < padding) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hq : 0 ≤ q) (hq' : q < 1) (hmaxGain : 0 < maxGain)
    (hstart : dist (baseline anchor).weights center < radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hcontract : AveragedStepContracts (divisionCycleWeightedTargetAt anchor p batch effective)
      center (Metric.closedBall center (radius + padding)) q maxGain) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) :=
  divisionContinuation_exists_weighted_tail_of_near_checkpoint_with_defect hbaseline anchor hbefore
    hp effective herate hepos batch hperiod hbatch center center hpadding modulus hmod hq hq' hmaxGain
    hstart (mul_pos (sub_pos.mpr hq') (dist_nonneg.trans_lt hstart))
    hB hL hcontract.with_zero_defect hcontract

/-- The nearby-checkpoint theorem for a contractive target map and a general
gradient modulus. -/
theorem divisionContinuation_exists_weighted_tail_of_near_checkpoint_of_modulus {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center : Weights 8 16 4) {radius padding B q : ℝ}
    (hpadding : 0 < padding) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (baseline anchor).weights center < radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + padding),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) :=
  divisionContinuation_exists_weighted_tail_of_near_checkpoint_of_averaged_step hbaseline anchor
    hbefore hp effective herate hepos batch hperiod hbatch center hpadding modulus hmod
    hq hq' zero_lt_one hstart hB hL (AveragedStepContracts.of_target_bound hcontract)

/-- The nearby-checkpoint theorem with a linear gradient modulus. -/
theorem divisionContinuation_exists_weighted_tail_of_near_checkpoint {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center : Weights 8 16 4) {radius padding L q : ℝ}
    (hpadding : 0 < padding) (hL₀ : 0 ≤ L) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (baseline anchor).weights center < radius)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ L * dist w v)
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + padding),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  have hrad : 0 < radius := dist_nonneg.trans_lt hstart
  let U := Metric.closedBall center (radius + padding)
  have hcenter : center ∈ U := Metric.mem_closedBall.mpr (by rw [dist_self]; positivity)
  let value (j : Coordinate 8 16 4 × Fin p) := |divisionCycleGradient center batch j.1 j.2|
  obtain ⟨bound, hbound⟩ := (Set.finite_range value).bddAbove
  let B := bound + L * (radius + padding)
  have hbase (i : Coordinate 8 16 4) (t : ℕ) : |divisionCycleGradient center batch i t| ≤ bound := by
    have he : batch (t % p + (t / p) * p) = batch (t % p) := hperiod.nat_mul (t / p) (t % p)
    rw [Nat.mul_comm (t / p) p, Nat.mod_add_div] at he
    rw [divisionCycleGradient, he]
    exact hbound (Set.mem_range_self (f := value) (i, ⟨t % p, Nat.mod_lt _ hp⟩))
  have hB (i : Coordinate 8 16 4) (t : ℕ) (w : Weights 8 16 4) (hw : w ∈ U) :
      |divisionCycleGradient w batch i t| ≤ B := by
    calc
      _ ≤ |divisionCycleGradient w batch i t - divisionCycleGradient center batch i t| +
          |divisionCycleGradient center batch i t| := by
        simpa only [sub_zero] using abs_sub_le (divisionCycleGradient w batch i t)
          (divisionCycleGradient center batch i t) 0
      _ ≤ L * dist w center + bound := add_le_add (hL i t w center hw hcenter) (hbase i t)
      _ ≤ _ := by
        dsimp only [B]
        rw [add_comm bound]
        exact add_le_add (mul_le_mul_of_nonneg_left (Metric.mem_closedBall.mp hw) hL₀) le_rfl
  exact divisionContinuation_exists_weighted_tail_of_near_checkpoint_of_modulus hbaseline anchor
    hbefore hp effective herate hepos batch hperiod hbatch center hpadding (fun d => L * d)
    (IsDivisionCycleModulus.linear hL₀) hq hq' hstart hB hL hcontract

end Transformer.Rotate90.CapriMicro
