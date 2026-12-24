module

public import Transformer.Landscape.SaddleAvoidance

/-!
# A line along which a loss curves down

Source: the strict saddles of arXiv:1710.07406 (Lee, Panageas, Piliouras, Simchowitz, Jordan,
Recht), `IsStrictSaddle` in `Transformer.Landscape.SaddleAvoidance`. A critical point is a strict
saddle when the loss, read along one line through it, has a negative square term
(`isStrictSaddle_of_line`), because the Hessian along the line is twice that term
(`inner_fderiv_gradient_of_line`). The loss of a product unit has degree six, so the line is a
polynomial of degree six.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open InnerProductSpace
open Transformer.Landscape.SaddleAvoidance

variable {space : Type*} [NormedAddCommGroup space] [InnerProductSpace ℝ space]
  [FiniteDimensional ℝ space]

/-- The Hessian of a loss along a line is twice the square term of the loss on that line. -/
lemma inner_fderiv_gradient_of_line {loss : space → ℝ} (smooth : ContDiff ℝ 2 loss)
    {point direction : space} {second third fourth fifth sixth : ℝ}
    (line : ∀ time : ℝ, loss (point + time • direction) = loss point + time ^ 2 * second +
      time ^ 3 * third + time ^ 4 * fourth + time ^ 5 * fifth + time ^ 6 * sixth) :
    inner ℝ (fderiv ℝ (gradient loss) point direction) direction = 2 * second := by
  have hline : ∀ time : ℝ, HasDerivAt (fun time : ℝ => point + time • direction) direction time :=
    fun time => by
      simpa using ((hasDerivAt_id time).smul_const direction).const_add point
  have hfirst : ∀ time : ℝ, inner ℝ (gradient loss (point + time • direction)) direction =
      2 * time * second + 3 * time ^ 2 * third + 4 * time ^ 3 * fourth + 5 * time ^ 4 * fifth +
        6 * time ^ 5 * sixth := fun time => by
    have h1 := (hasGradientAt_iff_hasFDerivAt.1
      (smooth.differentiable two_ne_zero (point + time • direction)).hasGradientAt).comp_hasDerivAt
        time (hline time)
    have h2 : HasDerivAt (fun time : ℝ => loss point + time ^ 2 * second +
        time ^ 3 * third + time ^ 4 * fourth + time ^ 5 * fifth + time ^ 6 * sixth)
        (2 * time * second + 3 * time ^ 2 * third + 4 * time ^ 3 * fourth +
          5 * time ^ 4 * fifth + 6 * time ^ 5 * sixth) time := by
      have hpow : ∀ (power : ℕ) (factor : ℝ), HasDerivAt (fun time : ℝ => time ^ power * factor)
          (power * time ^ (power - 1) * factor) time := fun power factor =>
        (hasDerivAt_pow power time).mul_const factor
      refine (((((hpow 2 second).const_add (loss point)).add (hpow 3 third)).add
        (hpow 4 fourth)).add (hpow 5 fifth)).add (hpow 6 sixth) |>.congr_deriv ?_
      norm_num
    exact h1.unique (h2.congr_of_eventuallyEq (Filter.Eventually.of_forall line))
  have hsecond : HasDerivAt (fun time : ℝ =>
      inner ℝ (gradient loss (point + time • direction)) direction)
      (inner ℝ (fderiv ℝ (gradient loss) point direction) direction) 0 := by
    have h1 := ((contDiff_gradient smooth).differentiable one_ne_zero
      point).hasFDerivAt.comp_hasDerivAt_of_eq 0 (hline 0) (by simp)
    simpa using h1.inner ℝ (hasDerivAt_const (0 : ℝ) direction)
  have hthird : HasDerivAt (fun time : ℝ => 2 * time * second + 3 * time ^ 2 * third +
      4 * time ^ 3 * fourth + 5 * time ^ 4 * fifth + 6 * time ^ 5 * sixth) (2 * second) 0 := by
    have hpow : ∀ (power : ℕ) (factor : ℝ), HasDerivAt (fun time : ℝ => time ^ power * factor)
        (power * (0 : ℝ) ^ (power - 1) * factor) 0 := fun power factor =>
      (hasDerivAt_pow power 0).mul_const factor
    have h := ((((hpow 1 (2 * second)).add (hpow 2 (3 * third))).add
      (hpow 3 (4 * fourth))).add (hpow 4 (5 * fifth))).add (hpow 5 (6 * sixth))
    refine (h.congr_of_eventuallyEq (Filter.Eventually.of_forall fun time => ?_)).congr_deriv ?_
    · simp only [Pi.add_apply]
      ring
    · norm_num
  rw [funext hfirst] at hsecond
  exact hsecond.unique hthird

/-- **A critical point with a line of negative square term is a strict saddle.** The square term is
half the second derivative along the line. -/
theorem isStrictSaddle_of_line {loss : space → ℝ} (smooth : ContDiff ℝ 2 loss)
    {point direction : space} (critical : gradient loss point = 0)
    {second third fourth fifth sixth : ℝ} (negative : second < 0)
    (line : ∀ time : ℝ, loss (point + time • direction) = loss point + time ^ 2 * second +
      time ^ 3 * third + time ^ 4 * fourth + time ^ 5 * fifth + time ^ 6 * sixth) :
    IsStrictSaddle loss point := by
  refine isStrictSaddle_of_inner_neg smooth critical (h := direction) ?_
  rw [inner_fderiv_gradient_of_line smooth line]
  linarith

/-- The origin is a strict saddle of `x ^ 4 - x ^ 2`, along the line itself. -/
example : IsStrictSaddle (fun point : ℝ => point ^ 4 - point ^ 2) 0 :=
  isStrictSaddle_of_line (by fun_prop) (direction := 1) (by rw [gradient_eq_deriv']; simp)
    (second := -1) (third := 0) (fourth := 1) (fifth := 0) (sixth := 0) (by norm_num)
    fun time => by simp; ring

end Transformer.TwoBases.SelfFound
