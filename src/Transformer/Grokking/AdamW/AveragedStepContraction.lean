module

public import Transformer.Grokking.AdamW.ScheduledConvergence

/-!
# Contraction of small averaged updates

Source: `review/flat_spectrum.md`, *Contraction of the native averaged step*.
An update contracts if the actual averaging coefficient is small enough.
A perturbation of the target enters the distance estimate with the same
coefficient as the ideal target.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Set

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The ideal averaged step reduces the distance to the center at rate
`1 - q` per unit of averaging gain, for all gains up to `maxGain`. -/
def AveragedStepContracts (F : E → E) (center : E) (U : Set E) (q maxGain : ℝ) : Prop :=
  ∀ w ∈ U, ∀ a ∈ Icc 0 maxGain,
    dist ((1 - a) • w + a • F w) center ≤ (1 - a * (1 - q)) * dist w center

/-- The gain-dependent distance bound applied to pairs of weights. -/
def AveragedStepPairwiseContracts (F : E → E) (U : Set E) (q maxGain : ℝ) : Prop :=
  ∀ w ∈ U, ∀ v ∈ U, ∀ a ∈ Icc 0 maxGain,
    dist ((1 - a) • w + a • F w) ((1 - a) • v + a • F v) ≤ (1 - a * (1 - q)) * dist w v

/-- A fixed point in the pairwise contraction region is an attraction center. -/
theorem AveragedStepPairwiseContracts.at_fixedPoint {F : E → E} {U : Set E} {q maxGain : ℝ}
    (h : AveragedStepPairwiseContracts F U q maxGain)
    {center : E} (hc : center ∈ U) (hfixed : F center = center) :
    AveragedStepContracts F center U q maxGain := by
  intro w hw a ha
  have hb := h w hw center hc a ha
  simpa only [hfixed, ← add_smul, sub_add_cancel, one_smul] using hb

/-- Centering an averaged step preserves the averaging coefficients. -/
theorem averaged_step_sub_center (w v center : E) (a : ℝ) :
    (1 - a) • w + a • v - center = (1 - a) • (w - center) + a • (v - center) := by
  rw [smul_sub, smul_sub, ← add_sub_add_comm, ← add_smul, sub_add_cancel, one_smul]

/-- A contractive target map gives the usual averaged-step estimate
for gains in the entire unit interval. -/
theorem AveragedStepContracts.of_target_bound {F : E → E} {center : E} {U : Set E} {q : ℝ}
    (hF : ∀ w ∈ U, dist (F w) center ≤ q * dist w center) :
    AveragedStepContracts F center U q 1 := by
  intro w hw a ha
  have h := hF w hw
  simp only [dist_eq_norm] at h ⊢
  rw [averaged_step_sub_center]
  refine (norm_add_le _ _).trans ?_
  have ha' : 0 ≤ 1 - a := sub_nonneg.mpr ha.2
  simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg ha.1, abs_of_nonneg ha']
  have hmul := mul_le_mul_of_nonneg_left h ha.1
  nlinarith only [hmul]

/-- A perturbation of the target changes the ideal step's distance
bound by at most the gain times the target error. -/
theorem AveragedStepContracts.perturbed {F : E → E} {center : E} {U : Set E} {q maxGain : ℝ}
    (h : AveragedStepContracts F center U q maxGain) {w : E} (hw : w ∈ U)
    {a : ℝ} (ha : a ∈ Icc 0 maxGain) (actual : E) :
    dist ((1 - a) • w + a • actual) center ≤
      (1 - a * (1 - q)) * dist w center + a * ‖actual - F w‖ := by
  let ideal := (1 - a) • w + a • F w
  have he : dist ((1 - a) • w + a • actual) ideal = a * ‖actual - F w‖ := by
    rw [show ideal = (1 - a) • w + a • F w by rfl, dist_eq_norm, add_sub_add_left_eq_sub,
      ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_nonneg ha.1]
  exact (dist_triangle _ ideal _).trans (by rw [he, add_comm (a * ‖actual - F w‖)]; exact add_le_add_left (h w hw a ha) _)

example : AveragedStepContracts (fun w : ℝ => -2 * w) 0 (univ : Set ℝ) 0 (1 / 3) := by
  intro w _ a ha
  have hpos : 0 ≤ 1 - 3 * a := by linarith only [ha.2]
  simp only [Real.dist_eq, sub_zero, smul_eq_mul, mul_one]
  rw [show (1 - a) * w + a * (-2 * w) = (1 - 3 * a) * w by ring,
    abs_mul, abs_of_nonneg hpos]
  nlinarith only [mul_nonneg ha.1 (abs_nonneg w)]

example : AveragedStepContracts (fun _ : ℝ => 0) 0 (univ : Set ℝ) 0 1 :=
  AveragedStepContracts.of_target_bound (fun _ _ => by simp)

end Transformer.Grokking.AdamW
