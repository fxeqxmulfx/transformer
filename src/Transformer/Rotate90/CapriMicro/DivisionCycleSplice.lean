module

public import Transformer.Rotate90.CapriMicro.DivisionCycleDefectSplice

/-!
# A contracting tail after a reached native checkpoint

Source: `review/flat_spectrum.md`, *Changing rates at a reached native checkpoint*.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW
open scoped Topology

/-- The fixed-point-centered splice has zero balance defect. -/
theorem divisionContinuation_exists_weighted_tail_of_averaged_step_entry {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (baseline t) t).2 = batch t)
    (center : Weights 8 16 4) {radius padding B em ev q maxGain : ℝ}
    (hpadding : 0 < padding) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hq : 0 ≤ q) (hq' : q < 1) (hmaxGain : 0 < maxGain)
    (hem : 0 < em) (hev : 0 < ev)
    (hstart : dist (baseline anchor).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (baseline anchor) p batch anchor em ev)
    (hclear : 100 * divisionCycleDirectionError B ((98 / 100 : ℝ) ^ (2001 + anchor)) em ev <
      (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hcontract : AveragedStepContracts (divisionCycleWeightedTargetAt anchor p batch effective)
      center (Metric.closedBall center (radius + padding)) q maxGain) :
    ∃ (native : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, native t = oldRate t) ∧ (∀ t, 0 < native t) ∧ Tendsto native atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation native t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      (∀ t ≥ anchor, (s t).weights ∈ Metric.closedBall center (radius + padding)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) :=
  divisionContinuation_exists_weighted_tail_of_defect_entry hbaseline anchor hbefore
    hp effective herate hepos batch hperiod hbatch center center hpadding modulus hmod hq hq' hmaxGain
    hem hev hstart hbuffers (by simpa only [add_zero] using hclear) hB hL hcontract.with_zero_defect hcontract

/-- Target-map contraction implies switched-tail convergence with a general
gradient modulus. -/
theorem divisionContinuation_exists_weighted_tail_of_entry_of_modulus {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (baseline t) t).2 = batch t)
    (center : Weights 8 16 4) {radius padding B em ev q : ℝ}
    (hpadding : 0 < padding) (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hq : 0 ≤ q) (hq' : q < 1)
    (hem : 0 < em) (hev : 0 < ev)
    (hstart : dist (baseline anchor).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (baseline anchor) p batch anchor em ev)
    (hclear : 100 * divisionCycleDirectionError B ((98 / 100 : ℝ) ^ (2001 + anchor)) em ev <
      (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ modulus (dist w v))
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + padding),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    ∃ (native : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, native t = oldRate t) ∧ (∀ t, 0 < native t) ∧ Tendsto native atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation native t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      (∀ t ≥ anchor, (s t).weights ∈ Metric.closedBall center (radius + padding)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) :=
  divisionContinuation_exists_weighted_tail_of_averaged_step_entry hbaseline anchor hbefore
    hp effective herate hepos batch hperiod hbatch center hpadding modulus hmod hq hq' zero_lt_one
    hem hev hstart hbuffers hclear hB hL (AveragedStepContracts.of_target_bound hcontract)

/-- The switched-tail result with a linear gradient modulus. -/
theorem divisionContinuation_exists_weighted_tail_of_entry {seed : UInt32} {oldRate : ℕ → ℝ}
    {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (baseline t) t).2 = batch t)
    (center : Weights 8 16 4) {radius padding B L em ev q : ℝ}
    (hpadding : 0 < padding) (hL₀ : 0 ≤ L) (hq : 0 ≤ q) (hq' : q < 1)
    (hem : 0 < em) (hev : 0 < ev)
    (hstart : dist (baseline anchor).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (baseline anchor) p batch anchor em ev)
    (hclear : 100 * divisionCycleDirectionError B ((98 / 100 : ℝ) ^ (2001 + anchor)) em ev <
      (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + padding) →
      v ∈ Metric.closedBall center (radius + padding) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ L * dist w v)
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + padding),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    ∃ (native : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, native t = oldRate t) ∧ (∀ t, 0 < native t) ∧ Tendsto native atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation native t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      (∀ t ≥ anchor, (s t).weights ∈ Metric.closedBall center (radius + padding)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  exact divisionContinuation_exists_weighted_tail_of_entry_of_modulus hbaseline anchor hbefore hp effective
    herate hepos batch hperiod hbatch center hpadding (fun d => L * d) (IsDivisionCycleModulus.linear hL₀)
    hq hq' hem hev hstart hbuffers hclear hB hL hcontract

example (seed : UInt32) :=
  divisionContinuation_periodic_splice
    (fun t => (divisionAdamWContinuation_total (fun _ => 1) t seed).choose_spec)
    3 (fun _ _ => zero_lt_one) (initial := 1) zero_lt_one
    (p := 10) (by decide) (effective := fun _ => 1) (fun _ => rfl) (fun _ => zero_lt_one)

end Transformer.Rotate90.CapriMicro
