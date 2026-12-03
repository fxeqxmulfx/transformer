module

public import Transformer.Rotate90.CapriMicro.DivisionCycleBasinContinuity
public import Transformer.Grokking.AdamW.AveragedStepFixedPoint

/-!
# A native continuation from an approximate cycle balance

Source: `review/flat_spectrum.md`, *A fixed point near an approximate balance*.
The root displacement is charged once for the reached weight and once
for the outer gradient ball. A strict gap gives room for buffer warm-up
and the within-period motion of the actual continuation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

/-- A candidate with a small cycle defect yields an exact fixed point
reachable as a native continuation limit. The final ball of radius
`displacement` can carry any bounds required at the limit. -/
theorem divisionContinuation_exists_weighted_tail_of_approximate_cycle_fixedPoint
    {seed : UInt32} {oldRate : ℕ → ℝ} {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (candidate : Weights 8 16 4) {R displacement q maxGain : ℝ}
    (hq : 0 ≤ q) (hq' : q < 1) (hmaxGain : 0 < maxGain)
    (hdefect : dist (divisionCycleWeightedTargetAt anchor p batch effective candidate) candidate ≤
      (1 - q) * displacement)
    (hstart : dist (baseline anchor).weights candidate + 2 * displacement < R)
    (hgrad : ∀ r < p, ContinuousOn (fun w => divisionBatchGradient CapriMini.epsilon w (batch r))
      (Metric.closedBall candidate R))
    (hcontract : AveragedStepPairwiseContracts (divisionCycleWeightedTargetAt anchor p batch effective)
      (Metric.closedBall candidate R) q maxGain) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState) (z : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 z) ∧
      divisionCycleWeightedTargetAt anchor p batch effective z = z ∧
      z ∈ Metric.closedBall candidate displacement := by
  let F := divisionCycleWeightedTargetAt anchor p batch effective
  let start := (baseline anchor).weights
  have hqpos : 0 < 1 - q := sub_pos.mpr hq'
  have hd : 0 ≤ displacement := nonneg_of_mul_nonneg_right (dist_nonneg.trans hdefect) hqpos
  have hsmall : displacement ≤ R := by linarith only [hstart, dist_nonneg (x := start) (y := candidate), hd]
  obtain ⟨z, hz, hfixed, hnear⟩ := hcontract.exists_fixedPoint_near (hd.trans hsmall) hq hq' hmaxGain
    (hdefect.trans (mul_le_mul_of_nonneg_left hsmall hqpos.le))
  have hznear : dist z candidate ≤ displacement := hnear.trans ((div_le_iff₀ hqpos).mpr
    (by rw [mul_comm]; exact hdefect))
  let outer := R - dist z candidate
  have hinner : dist start z < outer := by
    have ht := dist_triangle start candidate z
    rw [dist_comm candidate z] at ht
    change dist start candidate + 2 * displacement < R at hstart
    dsimp only [outer]
    linarith only [ht, hznear, hstart]
  let radius := (dist start z + outer) / 2
  let padding := outer - radius
  have hpadding : 0 < padding := by dsimp only [padding, radius]; linarith only [hinner]
  have hentry : dist start z < radius := by dsimp only [radius]; linarith only [hinner]
  have hsubset : Metric.closedBall z (radius + padding) ⊆ Metric.closedBall candidate R := by
    intro w hw
    apply Metric.mem_closedBall.mpr
    have h := (dist_triangle w z candidate).trans
      (add_le_add (Metric.mem_closedBall.mp hw) le_rfl)
    exact h.trans_eq (by dsimp only [padding, outer]; ring)
  have hc := hcontract.at_fixedPoint hz hfixed
  obtain ⟨rate, s, hsameRate, hpos, hzero, hpath, hsame, hlim⟩ :=
    divisionContinuation_exists_weighted_tail_of_continuous_cycle_averaged_step hbaseline anchor hbefore
      hp effective herate hepos batch hperiod hbatch z hpadding hq hq' hmaxGain hentry
      (fun r hr => (hgrad r hr).mono hsubset)
      (fun w hw => hc w (hsubset hw))
  exact ⟨rate, s, z, hsameRate, hpos, hzero, hpath, hsame, hlim, hfixed, Metric.mem_closedBall.mpr hznear⟩

end Transformer.Rotate90.CapriMicro
