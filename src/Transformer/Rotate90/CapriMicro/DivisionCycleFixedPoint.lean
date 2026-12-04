module

public import Transformer.Rotate90.CapriMicro.DivisionCycleBasinContinuity
public import Transformer.Grokking.AdamW.AveragedStepFixedPoint

/-!
# A native continuation from an approximate cycle balance

Source: `review/flat_spectrum.md`, *A fixed point near an approximate balance*.
The candidate retains the tracking ball. Its balance defect uses part
of the trapping budget, and the limit is the exact fixed point inside
that ball.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

/-- Both the reached checkpoint and the fixed-point displacement
must fit strictly inside the candidate ball. The same ball controls
the tracked updates through convergence to the exact fixed point. -/
theorem divisionContinuation_exists_weighted_tail_in_candidate_ball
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
    (hstart : dist (baseline anchor).weights candidate < R)
    (hdisplacement : displacement < R)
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
  let defect := dist (F candidate) candidate
  have hR : 0 ≤ R := (dist_nonneg.trans_lt hstart).le
  have hqpos : 0 < 1 - q := sub_pos.mpr hq'
  obtain ⟨z, hz, hfixed, hnear⟩ := hcontract.exists_fixedPoint_near hR hq hq' hmaxGain
    (hdefect.trans (mul_le_mul_of_nonneg_left hdisplacement.le hqpos.le))
  have hznear : dist z candidate ≤ displacement := hnear.trans ((div_le_iff₀ hqpos).mpr
    (by rw [mul_comm]; exact hdefect))
  let lower := max (dist (baseline anchor).weights candidate) displacement
  have hlower : lower < R := max_lt hstart hdisplacement
  let radius := (lower + R) / 2
  have hlr : lower < radius := by dsimp only [radius]; linarith only [hlower]
  let padding := R - radius
  have hpadding : 0 < padding := by dsimp only [padding, radius]; linarith only [hlower]
  have hentry : dist (baseline anchor).weights candidate < radius := (le_max_left _ _).trans_lt hlr
  have hroom : defect < (1 - q) * radius := hdefect.trans_lt
    (mul_lt_mul_of_pos_left ((le_max_right _ _).trans_lt hlr) hqpos)
  have hball : Metric.closedBall candidate (radius + padding) = Metric.closedBall candidate R := by
    rw [show radius + padding = R by dsimp only [padding]; ring]
  obtain ⟨B, modulus, hmod, hB, hL⟩ := divisionCycleGradient_exists_modulus
    (isCompact_closedBall candidate R) hp hperiod hgrad
  have htrap := hcontract.with_defect (Metric.mem_closedBall.mpr (by rw [dist_self]; exact hR))
    (show dist (F candidate) candidate ≤ defect from le_rfl)
  have hc := hcontract.at_fixedPoint hz hfixed
  rw [← hball] at hB hL htrap hc
  obtain ⟨rate, s, hsameRate, hpos, hzero, hpath, hsame, hlim⟩ :=
    divisionContinuation_exists_weighted_tail_of_near_checkpoint_with_defect hbaseline anchor hbefore
      hp effective herate hepos batch hperiod hbatch candidate z hpadding modulus hmod hq hq' hmaxGain
      hentry hroom hB hL htrap hc
  exact ⟨rate, s, z, hsameRate, hpos, hzero, hpath, hsame, hlim, hfixed, Metric.mem_closedBall.mpr hznear⟩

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
  have hqpos : 0 < 1 - q := sub_pos.mpr hq'
  have hd : 0 ≤ displacement := nonneg_of_mul_nonneg_right (dist_nonneg.trans hdefect) hqpos
  exact divisionContinuation_exists_weighted_tail_in_candidate_ball hbaseline anchor hbefore
    hp effective herate hepos batch hperiod hbatch candidate hq hq' hmaxGain hdefect
    (by linarith only [hstart, hd])
    (by linarith only [hstart, hd, dist_nonneg (x := (baseline anchor).weights) (y := candidate)])
    hgrad hcontract

end Transformer.Rotate90.CapriMicro
