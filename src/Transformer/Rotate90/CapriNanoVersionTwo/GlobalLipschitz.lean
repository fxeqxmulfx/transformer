module

public import Transformer.Rotate90.CapriNanoVersionTwo.AdditionDerivative

/-!
# Global Lipschitz constants of the tied addition loss and its gradient

Source `experiments/capri_nano/global_bounds.md`, §1. The constants exist
uniformly. Any proposed constants for even a single training list constrain
the symmetric differences of three loss values. The numerical enclosures
of those values are separate Rust checks.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Set
open scoped NNReal

/-- Global bounds note, (1). The same two Lipschitz constants apply to all
training lists, including lists with repeated pairs. -/
theorem uniformAdditionLipschitz :
    ∃ lossBound gradientBound : ℝ≥0, ∀ training : AdditionTraining,
      LipschitzWith lossBound (additionLoss training) ∧
      LipschitzWith gradientBound (gradient (additionLoss training)) := by
  obtain ⟨_, lossBound, gradientBound, estimates⟩ := uniformAdditionSmoothness
  refine ⟨lossBound, gradientBound, ?_⟩
  intro training
  obtain ⟨_, bounded, _, controlled⟩ := estimates training
  refine ⟨lipschitzWith_of_nnNorm_fderiv_le (𝕜 := ℝ) ?_ ?_, controlled⟩
  · exact ((additionMeanLossSmooth training).comp additionNormalizationSmooth).differentiable
      two_ne_zero
  intro weight
  have estimate := bounded weight
  rw [gradient, LinearIsometryEquiv.norm_map] at estimate
  exact NNReal.coe_le_coe.mp estimate

/-- Fixed rate note, (3). Keep the proposed constant on the right so
the quadratic model can also test a proposed bound on a single split. -/
theorem additionQuadraticBoundOfLipschitz {training : AdditionTraining} {bound : ℝ≥0}
    (controlled : LipschitzWith bound (gradient (additionLoss training)))
    (weight motion : AdditionWeights) :
    additionLoss training (weight + motion) ≤ additionLoss training weight +
      inner ℝ (gradient (additionLoss training) weight) motion +
      (bound : ℝ) / 2 * ‖motion‖ ^ 2 := by
  let objective := additionLoss training
  let line := fun time : ℝ => weight + time • motion
  let slope := fun time : ℝ => inner ℝ (gradient objective (line time)) motion
  let start := inner ℝ (gradient objective weight) motion
  let curvature := (bound : ℝ) * ‖motion‖ ^ 2
  let upper := fun time : ℝ => objective weight + start * time + curvature / 2 * time ^ 2
  have smooth : Differentiable ℝ objective :=
    ((additionMeanLossSmooth training).comp additionNormalizationSmooth).differentiable two_ne_zero
  have derivative (time : ℝ) : HasDerivAt (objective ∘ line) (slope time) time := by
    have velocity : HasDerivAt line motion time := by
      simpa only [one_smul] using ((hasDerivAt_id' time).smul_const motion).const_add weight
    simpa only [InnerProductSpace.toDual_apply_apply, slope] using
      (smooth (line time)).hasGradientAt.hasFDerivAt.comp_hasDerivAt time velocity
  have comparison (time : ℝ) (inside : time ∈ Ico (0 : ℝ) 1) :
      slope time ≤ start + curvature * time := by
    have boundAlong := controlled.dist_le_mul (line time) weight
    rw [dist_eq_norm_sub, dist_eq_norm_sub, show line time - weight = time • motion from
      add_sub_cancel_left _ _, norm_smul, Real.norm_of_nonneg inside.1] at boundAlong
    have estimate := (real_inner_le_norm (gradient objective (line time) -
      gradient objective weight) motion).trans
      (mul_le_mul_of_nonneg_right boundAlong (norm_nonneg _))
    rw [inner_sub_left] at estimate
    dsimp only [slope, start, curvature]
    linarith only [estimate]
  have upperDerivative (time : ℝ) : HasDerivAt upper (start + curvature * time) time := by
    have identity := hasDerivAt_id' time
    have computed := ((identity.const_mul start).const_add (objective weight)).fun_add
      ((identity.fun_pow 2).const_mul (curvature / 2))
    convert computed using 1
    norm_num
    ring
  have endpoint := image_le_of_deriv_right_le_deriv_boundary
    (f := objective ∘ line) (f' := slope) (a := 0) (b := 1)
    (B := upper) (B' := fun time => start + curvature * time)
    (fun time _ => (derivative time).continuousAt.continuousWithinAt)
    (fun time _ => (derivative time).hasDerivWithinAt)
    (by simp [line, upper])
    (fun time _ => (upperDerivative time).continuousAt.continuousWithinAt)
    (fun time _ => (upperDerivative time).hasDerivWithinAt)
    comparison (x := 1) (by norm_num)
  simp only [Function.comp_apply, line, one_smul, upper, start, curvature, objective,
    mul_one, one_pow] at endpoint
  linarith only [endpoint]

example (training : AdditionTraining) (weight motion : AdditionWeights) :
    ∃ bound : ℝ≥0, additionLoss training (weight + motion) ≤ additionLoss training weight +
      inner ℝ (gradient (additionLoss training) weight) motion +
      (bound : ℝ) / 2 * ‖motion‖ ^ 2 := by
  obtain ⟨_, bound, estimates⟩ := uniformAdditionLipschitz
  exact ⟨bound, additionQuadraticBoundOfLipschitz (estimates training).2 weight motion⟩

/-- Global bounds note, (2). Opposite displacements cancel the linear
terms. Both bounds apply to the same three values of the raw loss. -/
theorem additionSymmetricDifferenceBounds {training : AdditionTraining}
    {lossBound gradientBound : ℝ≥0}
    (lossControl : LipschitzWith lossBound (additionLoss training))
    (gradientControl : LipschitzWith gradientBound (gradient (additionLoss training)))
    (weight motion : AdditionWeights) :
    let difference := additionLoss training (weight + motion) +
      additionLoss training (weight - motion) - 2 * additionLoss training weight
    difference ≤ 2 * (lossBound : ℝ) * ‖motion‖ ∧
    difference ≤ (gradientBound : ℝ) * ‖motion‖ ^ 2 := by
  dsimp only
  rw [sub_eq_add_neg weight motion]
  constructor
  · have change (shift : AdditionWeights) :
        additionLoss training (weight + shift) - additionLoss training weight ≤
          (lossBound : ℝ) * ‖shift‖ := by
      have estimate := lossControl.dist_le_mul (weight + shift) weight
      rw [Real.dist_eq, dist_eq_norm_sub, add_sub_cancel_left] at estimate
      exact (le_abs_self _).trans estimate
    have backward := change (-motion)
    rw [norm_neg] at backward
    linarith only [change motion, backward]
  · have forward := additionQuadraticBoundOfLipschitz gradientControl weight motion
    have backward := additionQuadraticBoundOfLipschitz gradientControl weight (-motion)
    rw [inner_neg_right, norm_neg] at backward
    linarith only [forward, backward]

example (training : AdditionTraining) :
    ∃ lossBound gradientBound : ℝ≥0, ∀ weight motion : AdditionWeights,
      let difference := additionLoss training (weight + motion) +
        additionLoss training (weight - motion) - 2 * additionLoss training weight
      difference ≤ 2 * (lossBound : ℝ) * ‖motion‖ ∧
      difference ≤ (gradientBound : ℝ) * ‖motion‖ ^ 2 := by
  obtain ⟨lossBound, gradientBound, estimates⟩ := uniformAdditionLipschitz
  obtain ⟨lossControl, gradientControl⟩ := estimates training
  exact ⟨lossBound, gradientBound, additionSymmetricDifferenceBounds lossControl gradientControl⟩

end Transformer.Rotate90.CapriNanoVersionTwo
