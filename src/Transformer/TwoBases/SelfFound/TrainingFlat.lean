module

public import Transformer.Landscape.SaddleAvoidance.SublevelConvergence

/-!
# Weight decay empties a model whose error is flat at `0`

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJointEmpty`. This file is general.

A function is flat at `0` (`IsFlatAtZero`) when its derivative vanishes there faster than the
distance to `0`. A product of two functions is flat when both are `0` at `0` and one has the
derivative `0` there (`isFlatAtZero_mul`), so a product of three linear functions is. Sums and
squared distances keep it.

* `flat_descent_empties`: if the error is flat, then from every start near `0` gradient descent on
  the error with weight decay converges to `0`. Every step brings the weights nearer to
  `0`, at least by the factor `1 - rate * decay / 2`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Asymptotics Filter Topology InnerProductSpace
open Transformer.Landscape.SaddleAvoidance

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A function whose derivative vanishes at `0` faster than the distance to `0`. -/
def IsFlatAtZero {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] (function : E → F) : Prop :=
  (fun weights => fderiv ℝ function weights) =o[𝓝 0] fun weights : E => weights

lemma fderiv_mul_zero {first second : E → ℂ} (firstSmooth : ContDiff ℝ 1 first)
    (secondSmooth : ContDiff ℝ 1 second) (first_zero : first 0 = 0) (second_zero : second 0 = 0) :
    fderiv ℝ (fun weights => first weights * second weights) 0 = 0 := by
  have h := ((firstSmooth.differentiable one_ne_zero).differentiableAt (x := 0)).hasFDerivAt.mul
    ((secondSmooth.differentiable one_ne_zero).differentiableAt (x := 0)).hasFDerivAt
  exact h.fderiv.trans (ContinuousLinearMap.ext fun _ => by simp [first_zero, second_zero])

/-- A product is flat when both factors are `0` at `0` and the derivative of one of them is. -/
lemma isFlatAtZero_mul {first second : E → ℂ} (firstSmooth : ContDiff ℝ 1 first)
    (secondSmooth : ContDiff ℝ 1 second) (first_zero : first 0 = 0) (second_zero : second 0 = 0)
    (derivative_zero : fderiv ℝ second 0 = 0) :
    IsFlatAtZero fun weights => first weights * second weights := by
  have firstDerivative (weights : E) :=
    ((firstSmooth.differentiable one_ne_zero).differentiableAt (x := weights)).hasFDerivAt
  have secondDerivative (weights : E) :=
    ((secondSmooth.differentiable one_ne_zero).differentiableAt (x := weights)).hasFDerivAt
  have firstBound : first =O[𝓝 0] fun weights : E => ‖weights‖ := by
    simpa [first_zero] using (firstDerivative 0).isBigO_sub.norm_right
  have secondBound : second =o[𝓝 0] fun weights : E => ‖weights‖ := by
    simpa [second_zero, derivative_zero] using (secondDerivative 0).isLittleO.norm_right
  have firstLimit : (fun weights => fderiv ℝ first weights) =O[𝓝 0] fun _ => (1 : ℝ) :=
    ((firstSmooth.continuous_fderiv one_ne_zero).tendsto 0).isBigO_one ℝ
  have secondLimit : (fun weights => fderiv ℝ second weights) =o[𝓝 0] fun _ => (1 : ℝ) := by
    rw [isLittleO_one_iff, ← derivative_zero]
    exact (secondSmooth.continuous_fderiv one_ne_zero).tendsto 0
  have total := (firstBound.smul_isLittleO secondLimit).add (secondBound.smul_isBigO firstLimit)
  simp only [smul_eq_mul, mul_one] at total
  exact (total.congr_left fun weights =>
    ((firstDerivative weights).mul (secondDerivative weights)).fderiv.symm).of_norm_right

lemma isFlatAtZero_sum {I F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] (indices : Finset I)
    {function : I → E → F} (smooth : ∀ i, Differentiable ℝ (function i))
    (flat : ∀ i, IsFlatAtZero (function i)) :
    IsFlatAtZero fun weights => ∑ i ∈ indices, function i weights := by
  refine (IsLittleO.sum fun i (_ : i ∈ indices) => flat i).congr_left fun weights => ?_
  rw [Finset.sum_apply, fderiv_fun_sum fun i _ => (smooth i).differentiableAt]

lemma isFlatAtZero_const_mul {function : E → ℝ} (scale : ℝ) (smooth : Differentiable ℝ function)
    (flat : IsFlatAtZero function) : IsFlatAtZero fun weights => scale * function weights :=
  (flat.const_smul_left scale).congr_left fun weights =>
    (fderiv_const_mul (smooth weights) scale).symm

/-- The square of the distance to a target is flat when the function is. -/
lemma isFlatAtZero_norm_sub_sq {function : E → ℂ} (smooth : Differentiable ℝ function)
    (flat : IsFlatAtZero function) (target : ℂ) :
    IsFlatAtZero fun weights => ‖function weights - target‖ ^ 2 := by
  have bounded : (fun weights => function weights - target) =O[𝓝 0] fun _ => (1 : ℝ) :=
    ((smooth.continuous.sub continuous_const).tendsto 0).isBigO_one ℝ
  have product := (bounded.norm_left.mul_isLittleO (IsLittleO.norm_norm flat)).const_mul_left 2
  simp only [one_mul] at product
  refine (IsBigO.of_bound 1 (Eventually.of_forall fun weights => ?_)).trans_isLittleO
    product.of_norm_right
  rw [((smooth.differentiableAt.hasFDerivAt (x := weights)).sub_const target).norm_sq.fderiv,
    one_mul, Real.norm_of_nonneg (by positivity), two_smul, two_mul]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_) <;>
    exact (ContinuousLinearMap.opNorm_comp_le _ _).trans_eq (by rw [innerSL_apply_norm])

variable [CompleteSpace E]

/-- **A flat error with weight decay empties the weights near `0`.** -/
theorem flat_descent_empties {error : E → ℝ} (smooth : Differentiable ℝ error)
    (flat : IsFlatAtZero error) {decay : ℝ} (decay_pos : 0 < decay) :
    ∃ radius > 0, ∀ rate, 0 < rate → rate * decay ≤ 1 → ∀ start : E, ‖start‖ < radius →
      Tendsto (fun step => (gradientStep
        (fun weights => error weights + decay / 2 * ‖weights‖ ^ 2) rate)^[step] start)
        atTop (𝓝 0) := by
  obtain ⟨radius, radius_pos, small⟩ :=
    Metric.eventually_nhds_iff_ball.mp (flat.def (half_pos decay_pos))
  refine ⟨radius, radius_pos, fun rate rate_pos rate_le start hstart => ?_⟩
  set loss := fun weights => error weights + decay / 2 * ‖weights‖ ^ 2 with hloss
  have gradient_eq (weights : E) :
      gradient loss weights = gradient error weights + decay • weights := by
    refine HasGradientAt.gradient (hasGradientAt_iff_hasFDerivAt.mpr ?_)
    convert (smooth weights).hasGradientAt.hasFDerivAt.add
      ((hasStrictFDerivAt_norm_sq weights).hasFDerivAt.const_mul (decay / 2)) using 1
    ext direction
    simp
    ring
  have step_le (weights : E) (near : ‖weights‖ < radius) :
      ‖gradientStep loss rate weights‖ ≤ (1 - rate * decay / 2) * ‖weights‖ := by
    have own : ‖gradient error weights‖ ≤ decay / 2 * ‖weights‖ := by
      rw [gradient, LinearIsometryEquiv.norm_map]
      exact small weights (mem_ball_zero_iff.mpr near)
    have split : gradientStep loss rate weights =
        (1 - rate * decay) • weights - rate • gradient error weights := by
      rw [gradientStep, gradient_eq, smul_add, smul_smul, sub_smul, one_smul]
      abel
    rw [split]
    refine (norm_sub_le _ _).trans ?_
    rw [norm_smul, norm_smul, Real.norm_of_nonneg (sub_nonneg.mpr rate_le),
      Real.norm_of_nonneg rate_pos.le]
    nlinarith [mul_le_mul_of_nonneg_left own rate_pos.le]
  have factor_nonneg : 0 ≤ 1 - rate * decay / 2 := by linarith [mul_pos rate_pos decay_pos]
  have factor_lt : 1 - rate * decay / 2 < 1 := by linarith [mul_pos rate_pos decay_pos]
  have run_le (step : ℕ) : ‖(gradientStep loss rate)^[step] start‖ ≤
      (1 - rate * decay / 2) ^ step * ‖start‖ := by
    induction step with
    | zero => simp
    | succ step ih =>
      have near : ‖(gradientStep loss rate)^[step] start‖ < radius := (ih.trans
        (mul_le_of_le_one_left (norm_nonneg _) (pow_le_one₀ factor_nonneg factor_lt.le))).trans_lt
          hstart
      rw [Function.iterate_succ_apply', pow_succ', mul_assoc]
      exact (step_le _ near).trans (mul_le_mul_of_nonneg_left ih factor_nonneg)
  refine squeeze_zero_norm run_le ?_
  simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one factor_nonneg factor_lt).mul_const ‖start‖

/-- A constant error is flat. `joint_descent_empties` applies the theorem to the network. -/
example := flat_descent_empties (error := fun _ : ℝ => 1) (differentiable_const 1)
  (by simp [IsFlatAtZero]) one_pos

end Transformer.TwoBases.SelfFound
