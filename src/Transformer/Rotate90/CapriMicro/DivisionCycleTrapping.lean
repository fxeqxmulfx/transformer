module

public import Transformer.Rotate90.CapriMicro.DivisionCycleModulusEntry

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

open Filter Finset
open scoped Topology

/-- Finite entry with a linear gradient modulus. -/
theorem divisionContinuation_tendsto_of_cycle_entry_from
    {initial : ℝ} (hi : 0 < initial) {effective : ℕ → ℝ} (hepos : ∀ t, 0 < effective t)
    {seed : UInt32} {native : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation native t seed = some (s t))
    (anchor : ℕ) (htailRate : ∀ t, native (anchor + t) = divisionNativeRate initial effective t)
    (hpos : ∀ t, 0 ≤ native t)
    {p : ℕ} (hp : 0 < p) (herate : Function.Periodic effective p)
    (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : ∀ t ≥ anchor, (divisionContinuationSample (s t) t).2 = batch t)
    (center : Weights 8 16 4) {radius step B L em ev q : ℝ}
    (hstep₀ : 0 ≤ step) (hL₀ : 0 ≤ L) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (s anchor).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (s anchor) p batch anchor em ev)
    (hrate :
      let cap := divisionDecayScale initial effective 1 * ∑ r ∈ range p, effective r
      cap ≤ 1 ∧ (max ‖(s anchor).weights‖ (170 : ℝ) / 100 + 17 / 10) * cap ≤ step)
    (hm : L * step ≤ em / 10) (hv : 2 * B * (L * step) ≤ ev / 50)
    (hbudget :
      let cap := (98 / 100 : ℝ) ^ (2001 + anchor)
      let scale := L * ((p : ℝ) * step)
      100 * divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) ≤ (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      v ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ L * dist w v)
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + (p : ℝ) * step),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    (∀ t ≥ anchor, (s t).weights ∈ Metric.closedBall center (radius + (p : ℝ) * step)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  exact divisionContinuation_tendsto_of_cycle_entry_from_of_modulus hi hepos hpath anchor htailRate
    hpos hp herate batch hperiod hbatch center (fun d => L * d) (IsDivisionCycleModulus.linear hL₀)
    hstep₀ hq hq' hstart hbuffers hrate hm hv hbudget hB hL hcontract

/-- The original finite-entry criterion for a single periodic schedule. -/
theorem divisionContinuation_tendsto_of_cycle_entry
    {initial : ℝ} (hi : 0 < initial) {effective : ℕ → ℝ} (hepos : ∀ t, 0 < effective t)
    {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate initial effective) t seed = some (s t))
    {p : ℕ} (hp : 0 < p) (herate : Function.Periodic effective p)
    (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (first : ℕ)
    (hbatch : ∀ t ≥ first * p, (divisionContinuationSample (s t) t).2 = batch t)
    (center : Weights 8 16 4) {radius step B L em ev q : ℝ}
    (hstep₀ : 0 ≤ step) (hL₀ : 0 ≤ L) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (s (first * p)).weights center ≤ radius)
    (hbuffers : DivisionCycleBuffersClose (s (first * p)) p batch (first * p) em ev)
    (hrate :
      let cap := divisionDecayScale initial effective (first * p + 1) * ∑ r ∈ range p, effective r
      cap ≤ 1 ∧ (max ‖(s (first * p)).weights‖ (170 : ℝ) / 100 + 17 / 10) * cap ≤ step)
    (hm : L * step ≤ em / 10) (hv : 2 * B * (L * step) ≤ ev / 50)
    (hbudget :
      let cap := (98 / 100 : ℝ) ^ (2001 + first * p)
      let scale := L * ((p : ℝ) * step)
      100 * divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) ≤ (1 - q) * radius)
    (hB : ∀ i t w, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t| ≤ B)
    (hL : ∀ i t w v, w ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      v ∈ Metric.closedBall center (radius + (p : ℝ) * step) →
      |divisionCycleGradient w batch i t - divisionCycleGradient v batch i t| ≤ L * dist w v)
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + (p : ℝ) * step),
      dist (divisionCycleWeightedTarget p batch effective w) center ≤ q * dist w center) :
    (∀ t ≥ first * p, (s t).weights ∈ Metric.closedBall center (radius + (p : ℝ) * step)) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by

  let rebased := divisionDecayScale initial effective (first * p)
  have hre : 0 < rebased := divisionDecayScale_pos hi (fun t => (hepos t).le) _
  refine divisionContinuation_tendsto_of_cycle_entry_from hre hepos hpath (first * p)
    (divisionNativeRate_rebase_period initial herate first)
    (fun t => (divisionNativeRate_pos_lt hi hepos t).1.le) hp herate batch hperiod hbatch
    center hstep₀ hL₀ hq hq' hstart hbuffers ?_ hm hv hbudget hB hL ?_
  · dsimp only [rebased]
    rw [← divisionDecayScale_rebase_period initial herate first 1]
    exact hrate
  · intro w hw
    rw [divisionCycleWeightedTargetAt_mul first p hp hperiod]
    exact hcontract w hw

end Transformer.Rotate90.CapriMicro
