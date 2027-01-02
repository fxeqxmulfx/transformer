module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.NormNum

/-!
# An endpoint obstruction to a small gradient Lipschitz constant

Source `experiments/capri_nano/endpoint_bounds.md`, § "Can the perpendicular
component help?" Use a polynomial primitive to perform the integration by
parts. The direction may be any nonzero displacement between endpoints.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Set

variable {Space : Type*} [NormedAddCommGroup Space] [InnerProductSpace ℝ Space]

/-- Endpoint bounds note, inequality preceding (2). The velocity bound is
in units of squared norm per unit time. The multiplier is a free real. -/
theorem endpointMomentBound {gradient velocity : ℝ → Space} {loss : ℝ → ℝ}
    {direction : Space} {upper : ℝ} (multiplier : ℝ)
    (derivative : ∀ time ∈ Icc (0 : ℝ) 1, HasDerivAt gradient (velocity time) time)
    (slope : ∀ time ∈ Icc (0 : ℝ) 1, HasDerivAt loss (-inner ℝ direction (gradient time)) time)
    (bounded : ∀ time ∈ Icc (0 : ℝ) 1, ‖velocity time‖ ^ 2 ≤ upper) :
    ‖gradient 0 - gradient 1‖ ^ 2 + 2 * multiplier *
        (2 * (loss 1 - loss 0) + inner ℝ direction (gradient 0 + gradient 1)) -
        multiplier ^ 2 * ‖direction‖ ^ 2 / 3 ≤ upper := by
  let change := gradient 0 - gradient 1
  let weight := fun time : ℝ => 1 - 2 * time
  let vector := fun time => change + (multiplier * weight time) • direction
  let primitive := fun time =>
    -2 * inner ℝ (vector time) (gradient time) + 4 * multiplier * loss time +
      multiplier * inner ℝ change direction / 2 * weight time ^ 2 +
      multiplier ^ 2 * ‖direction‖ ^ 2 / 6 * weight time ^ 3
  let rate := fun time =>
    -2 * inner ℝ (vector time) (velocity time) -
      2 * multiplier * inner ℝ change direction * weight time -
      multiplier ^ 2 * ‖direction‖ ^ 2 * weight time ^ 2
  have computed (time : ℝ) (inside : time ∈ Icc (0 : ℝ) 1) :
      HasDerivAt primitive (rate time) time := by
    have linear : HasDerivAt weight (-2) time := by
      simpa [weight] using ((hasDerivAt_id' time).const_mul 2).const_sub 1
    have affine := ((linear.const_mul multiplier).smul_const direction).const_add change
    have product := (affine.inner ℝ (derivative time inside)).const_mul (-2)
    have corrected := product.fun_add ((slope time inside).const_mul (4 * multiplier))
    have quadratic := (linear.fun_pow 2).const_mul (multiplier * inner ℝ change direction / 2)
    have cubic := (linear.fun_pow 3).const_mul (multiplier ^ 2 * ‖direction‖ ^ 2 / 6)
    convert (corrected.fun_add quadratic).fun_add cubic using 1
    norm_num [rate, vector, real_inner_smul_left]
    ring
  have estimate (time : ℝ) (inside : time ∈ Icc (0 : ℝ) 1) :
      rate time ≤ ‖change‖ ^ 2 + upper := by
    have square := sq_nonneg ‖vector time + velocity time‖
    rw [norm_add_sq_real] at square
    have vectorNorm : ‖vector time‖ ^ 2 = ‖change‖ ^ 2 +
        2 * (multiplier * weight time) * inner ℝ change direction +
        multiplier ^ 2 * ‖direction‖ ^ 2 * weight time ^ 2 := by
      dsimp [vector]
      rw [norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
        mul_pow, sq_abs]
      ring
    rw [vectorNorm] at square
    dsimp [rate]
    linarith only [square, bounded time inside]
  have result := (convex_Icc (𝕜 := ℝ) (0 : ℝ) 1).image_sub_le_mul_sub_of_deriv_le
    (f := primitive) (C := ‖change‖ ^ 2 + upper)
    (fun time inside => (computed time inside).continuousAt.continuousWithinAt)
    (fun time inside =>
      (computed time (interior_subset inside)).differentiableAt.differentiableWithinAt)
    (fun time inside => by
      rw [(computed time (interior_subset inside)).deriv]
      exact estimate time (interior_subset inside))
    0 (by norm_num) 1 (by norm_num) (by norm_num)
  have identity : inner ℝ change (gradient 0) - inner ℝ change (gradient 1) = ‖change‖ ^ 2 := by
    rw [← inner_sub_right]
    exact real_inner_self_eq_norm_sq change
  change ‖change‖ ^ 2 + _ - _ ≤ upper
  rw [inner_add_right]
  norm_num [primitive, vector, weight, inner_add_left, real_inner_smul_left] at result
  linarith only [result, identity]

/-- Endpoint bounds note, (2), after choosing the best multiplier and
clearing the squared length. For a segment Lipschitz constant use the
squared constant times the squared displacement for `upper`. -/
theorem integratedEndpointBound {gradient velocity : ℝ → Space} {loss : ℝ → ℝ}
    {direction : Space} {upper : ℝ} (positive : 0 < ‖direction‖ ^ 2)
    (derivative : ∀ time ∈ Icc (0 : ℝ) 1, HasDerivAt gradient (velocity time) time)
    (slope : ∀ time ∈ Icc (0 : ℝ) 1, HasDerivAt loss (-inner ℝ direction (gradient time)) time)
    (bounded : ∀ time ∈ Icc (0 : ℝ) 1, ‖velocity time‖ ^ 2 ≤ upper) :
    ‖direction‖ ^ 2 * ‖gradient 0 - gradient 1‖ ^ 2 +
      3 * (2 * (loss 1 - loss 0) + inner ℝ direction (gradient 0 + gradient 1)) ^ 2 ≤
      ‖direction‖ ^ 2 * upper := by
  let moment := 2 * (loss 1 - loss 0) + inner ℝ direction (gradient 0 + gradient 1)
  let multiplier := 3 * moment / ‖direction‖ ^ 2
  have cancellation : multiplier * ‖direction‖ ^ 2 = 3 * moment :=
    div_mul_cancel₀ _ positive.ne'
  have bound := mul_le_mul_of_nonneg_left
    (endpointMomentBound multiplier derivative slope bounded) positive.le
  change ‖direction‖ ^ 2 * _ + 3 * moment ^ 2 ≤ _
  have equality : ‖direction‖ ^ 2 * (‖gradient 0 - gradient 1‖ ^ 2 +
      2 * multiplier * moment - multiplier ^ 2 * ‖direction‖ ^ 2 / 3) =
      ‖direction‖ ^ 2 * ‖gradient 0 - gradient 1‖ ^ 2 + 3 * moment ^ 2 := by
    linear_combination -(multiplier * ‖direction‖ ^ 2 - 3 * moment) / 3 * cancellation
  rw [← equality]
  exact bound

-- At x = 1 - t the loss (1 - x)³ / 3 - (1 - x) has a unit starting
-- gradient, a nonzero moment and a nonconstant gradient derivative.
private def exampleGradient (time : ℝ) : ℝ := 1 - time ^ 2
private noncomputable def exampleLoss (time : ℝ) : ℝ := 1 / 3 * time ^ 3 - time

example : ‖exampleGradient 0 - exampleGradient 1‖ ^ 2 + 2 * (-1 : ℝ) *
    (2 * (exampleLoss 1 - exampleLoss 0) +
      inner ℝ (1 : ℝ) (exampleGradient 0 + exampleGradient 1)) -
    (-1 : ℝ) ^ 2 * ‖(1 : ℝ)‖ ^ 2 / 3 ≤ 4 := by
  apply endpointMomentBound (velocity := fun time => -2 * time)
  · intro time _
    unfold exampleGradient
    convert ((hasDerivAt_id' time).fun_pow 2).const_sub 1 using 1
    norm_num
  · intro time _
    unfold exampleLoss
    convert (((hasDerivAt_id' time).fun_pow 3).const_mul (1 / 3)).fun_sub
      (hasDerivAt_id' time) using 1
    norm_num [exampleGradient, Real.inner_apply]
    ring
  · rintro time ⟨lower, upper⟩
    rw [Real.norm_eq_abs, sq_abs]
    nlinarith

example : ‖(1 : ℝ)‖ ^ 2 * ‖exampleGradient 0 - exampleGradient 1‖ ^ 2 +
    3 * (2 * (exampleLoss 1 - exampleLoss 0) +
      inner ℝ (1 : ℝ) (exampleGradient 0 + exampleGradient 1)) ^ 2 ≤ ‖(1 : ℝ)‖ ^ 2 * 4 := by
  apply integratedEndpointBound (velocity := fun time => -2 * time)
  · norm_num
  · intro time _
    unfold exampleGradient
    convert ((hasDerivAt_id' time).fun_pow 2).const_sub 1 using 1
    norm_num
  · intro time _
    unfold exampleLoss
    convert (((hasDerivAt_id' time).fun_pow 3).const_mul (1 / 3)).fun_sub
      (hasDerivAt_id' time) using 1
    norm_num [exampleGradient, Real.inner_apply]
    ring
  · rintro time ⟨lower, upper⟩
    rw [Real.norm_eq_abs, sq_abs]
    nlinarith

end Transformer.Rotate90.CapriNanoVersionTwo
