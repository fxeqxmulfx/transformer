module

public import Transformer.Grokking.AdamW.AveragedStepContraction
public import Mathlib.Topology.MetricSpace.Contracting

/-!
# An exact fixed point near a candidate

Source: `review/flat_spectrum.md`, *A fixed point near an approximate balance*.
Apply Banach's theorem to one positive averaged step on the closed
candidate ball. Both the defect and the contraction improve in
proportion to the gain, so the resulting bound is gain-independent.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Set
open scoped NNReal

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]

/-- If the candidate defect fits in the contraction budget of the
closed ball, it contains an exact fixed point of the target map. -/
theorem AveragedStepPairwiseContracts.exists_fixedPoint_near
    {F : E → E} {candidate : E} {R q maxGain : ℝ}
    (h : AveragedStepPairwiseContracts F (Metric.closedBall candidate R) q maxGain)
    (hR : 0 ≤ R) (hq : 0 ≤ q) (hq' : q < 1) (hmax : 0 < maxGain)
    (hdefect : dist (F candidate) candidate ≤ (1 - q) * R) :
    ∃ z ∈ Metric.closedBall candidate R, F z = z ∧
      dist z candidate ≤ dist (F candidate) candidate / (1 - q) := by
  let gain := min 1 maxGain
  have hpos : 0 < gain := lt_min zero_lt_one hmax
  have hgain : gain ∈ Icc 0 maxGain := ⟨hpos.le, min_le_right _ _⟩
  let f (w : E) := (1 - gain) • w + gain • F w
  let k := 1 - gain * (1 - q)
  have hk₀ : 0 ≤ k := by
    have hsmall : gain ≤ 1 := min_le_left _ _
    dsimp only [k]
    nlinarith only [hsmall, mul_nonneg hpos.le hq]
  have hk₁ : k < 1 := sub_lt_self _ (mul_pos hpos (sub_pos.mpr hq'))
  have hc : candidate ∈ Metric.closedBall candidate R := Metric.mem_closedBall.mpr (by rw [dist_self]; exact hR)
  have hcstep : dist (f candidate) candidate = gain * dist (F candidate) candidate := by
    simp only [f, dist_eq_norm, averaged_step_sub_center, sub_self, smul_zero, zero_add, norm_smul,
      Real.norm_eq_abs, abs_of_pos hpos]
  have hf (w) (hw : w ∈ Metric.closedBall candidate R) (v) (hv : v ∈ Metric.closedBall candidate R) :
      dist (f w) (f v) ≤ k * dist w v :=
    h w hw v hv gain hgain
  have hmaps : MapsTo f (Metric.closedBall candidate R) (Metric.closedBall candidate R) := by
    intro w hw
    apply Metric.mem_closedBall.mpr
    calc
      dist (f w) candidate ≤ dist (f w) (f candidate) + dist (f candidate) candidate := dist_triangle _ _ _
      _ ≤ k * R + gain * ((1 - q) * R) := by
        rw [hcstep]
        exact add_le_add ((hf w hw candidate hc).trans
          (mul_le_mul_of_nonneg_left (Metric.mem_closedBall.mp hw) hk₀))
          (mul_le_mul_of_nonneg_left hdefect hpos.le)
      _ = R := by dsimp only [k]; ring
  let K : ℝ≥0 := ⟨k, hk₀⟩
  have hcontract : ContractingWith K (hmaps.restrict f _ _) :=
    ⟨hk₁, lipschitzWith_iff_dist_le_mul.mpr fun w v => hf w w.property v v.property⟩
  obtain ⟨z, hz, hfix, _, _⟩ :=
    ContractingWith.exists_fixedPoint' Metric.isClosed_closedBall.isComplete hmaps hcontract hc (edist_ne_top _ _)
  have hfz : f z = z := hfix
  have hsub := averaged_step_sub_center z (F z) z gain
  change f z - z = _ at hsub
  rw [hfz, sub_self, smul_zero, zero_add] at hsub
  refine ⟨z, hz, sub_eq_zero.mp ((smul_eq_zero.mp hsub.symm).resolve_left hpos.ne'), ?_⟩
  have he : dist z candidate ≤ k * dist z candidate + gain * dist (F candidate) candidate := by
    calc
      dist z candidate ≤ dist z (f candidate) + dist (f candidate) candidate := dist_triangle _ _ _
      _ = dist (f z) (f candidate) + gain * dist (F candidate) candidate := by rw [hfz, hcstep]
      _ ≤ _ := add_le_add (hf z hz candidate hc) le_rfl
  apply (le_div_iff₀ (sub_pos.mpr hq')).mpr
  apply le_of_mul_le_mul_left _ hpos
  dsimp only [k] at he
  nlinarith only [he]

example : ∃ z ∈ Metric.closedBall (0 : ℝ) 1, (fun _ : ℝ => 1 / 2) z = z ∧
    dist z 0 ≤ dist (1 / 2 : ℝ) 0 / (1 - 0) := by
  have h : AveragedStepPairwiseContracts (fun _ : ℝ => 1 / 2) (Metric.closedBall 0 1) 0 1 := by
    intro x _ y _ a ha
    rw [dist_eq_norm, add_sub_add_right_eq_sub, ← smul_sub, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg (sub_nonneg.mpr ha.2), ← dist_eq_norm, sub_zero, mul_one]
  exact h.exists_fixedPoint_near zero_le_one le_rfl zero_lt_one zero_lt_one
    (by norm_num [Real.dist_eq])

end Transformer.Grokking.AdamW
