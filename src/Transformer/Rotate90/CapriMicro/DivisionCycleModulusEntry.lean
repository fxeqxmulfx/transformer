module

public import Transformer.Rotate90.CapriMicro.DivisionCycleDefectEntry

/-!
# A finite entry test for the native attraction region

Source: `review/flat_spectrum.md`, *A finite entry test for the native attraction region*.
At the entry boundary, check the weight ball and two retained buffers.
An explicit rate cap keeps all intermediate weights in the larger gradient
ball. The tracking error fits within the contraction margin, so the next
period boundary is again in the inner ball.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW
open scoped Topology

/-- Finite entry around the limiting fixed point uses zero balance defect. -/
theorem divisionContinuation_tendsto_of_averaged_step_entry
    {initial : ℝ} (hi : 0 < initial) {effective : ℕ → ℝ} (hepos : ∀ t, 0 < effective t)
    {seed : UInt32} {native : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation native t seed = some (s t))
    (anchor : ℕ) (htailRate : ∀ t, native (anchor + t) = divisionNativeRate initial effective t)
    (hpos : ∀ t, 0 ≤ native t)
    {p : ℕ} (hp : 0 < p) (herate : Function.Periodic effective p)
    (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (s t) t).2 = batch t)
    (center : Weights 8 16 4) {radius step B em ev q maxGain : ℝ}
    (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hstep₀ : 0 ≤ step) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (s anchor).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (s anchor) p batch anchor em ev)
    (hrate :
      let cap := divisionDecayScale initial effective 1 * ∑ r ∈ range p, effective r
      cap ≤ 1 ∧ (max ‖(s anchor).weights‖ (170 : ℝ) / 100 + 17 / 10) * cap ≤ step)
    (hm : modulus step ≤ em / 10) (hv : 2 * B * (modulus step) ≤ ev / 50)
    (hbudget :
      let cap := (98 / 100 : ℝ) ^ (2001 + anchor)
      let scale := modulus ((p : ℝ) * step)
      100 * divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) ≤ (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      v ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hsize : ∀ n, divisionCycleBlockGain initial (∑ r ∈ range p, effective r) n ≤ maxGain)
    (hcontract : AveragedStepContracts (divisionCycleWeightedTargetAt anchor p batch effective) center
      (Metric.closedBall center (radius + (p : ℝ) * step)) q maxGain) :
    (∀ t ≥ anchor, (s t).weights ∈ Metric.closedBall center (radius + (p : ℝ) * step)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) :=
  divisionContinuation_tendsto_of_averaged_step_entry_with_defect hi hepos hpath anchor htailRate hpos hp herate
    batch hperiod hbatch center center modulus hmod hstep₀ hq hq' hstart hbuffers hrate hm hv
    (by simpa only [add_zero] using hbudget) hB hL hsize hcontract.with_zero_defect hcontract

/-- A contracting target gives the finite-entry criterion for all legal gains. -/
theorem divisionContinuation_tendsto_of_cycle_entry_from_of_modulus
    {initial : ℝ} (hi : 0 < initial) {effective : ℕ → ℝ} (hepos : ∀ t, 0 < effective t)
    {seed : UInt32} {native : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation native t seed = some (s t))
    (anchor : ℕ) (htailRate : ∀ t, native (anchor + t) = divisionNativeRate initial effective t)
    (hpos : ∀ t, 0 ≤ native t)
    {p : ℕ} (hp : 0 < p) (herate : Function.Periodic effective p)
    (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (s t) t).2 = batch t)
    (center : Weights 8 16 4) {radius step B em ev q : ℝ}
    (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hstep₀ : 0 ≤ step) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (s anchor).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (s anchor) p batch anchor em ev)
    (hrate :
      let cap := divisionDecayScale initial effective 1 * ∑ r ∈ range p, effective r
      cap ≤ 1 ∧ (max ‖(s anchor).weights‖ (170 : ℝ) / 100 + 17 / 10) * cap ≤ step)
    (hm : modulus step ≤ em / 10) (hv : 2 * B * (modulus step) ≤ ev / 50)
    (hbudget :
      let cap := (98 / 100 : ℝ) ^ (2001 + anchor)
      let scale := modulus ((p : ℝ) * step)
      100 * divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) ≤ (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      v ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + (p : ℝ) * step),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    (∀ t ≥ anchor, (s t).weights ∈ Metric.closedBall center (radius + (p : ℝ) * step)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  have hM : 0 < ∑ r ∈ range p, effective r :=
    sum_pos (fun r _ => hepos r) (nonempty_range_iff.mpr hp.ne')
  exact divisionContinuation_tendsto_of_averaged_step_entry hi hepos hpath anchor htailRate hpos hp herate
    batch hperiod hbatch center modulus hmod hstep₀ hq hq' hstart hbuffers hrate hm hv hbudget hB hL
    (fun n => ((divisionCycleBlockGain_bounds hi hM).1 n).2) (AveragedStepContracts.of_target_bound hcontract)

end Transformer.Rotate90.CapriMicro
