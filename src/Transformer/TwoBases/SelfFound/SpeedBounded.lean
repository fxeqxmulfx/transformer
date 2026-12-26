module

public import Transformer.TwoBases.SelfFound.SpeedStep

/-!
# The error bounds the product of the three lengths

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the forms of `SpeedForm`.

A form that is bounded from both sides, and a target that has little in common with it
(`IsBounded`), leave the error large when the product of the three lengths is large
(`IsBounded.product_le`). And they bound how far the error can fall (`IsBounded.fall_le`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped RealInnerProductSpace

variable {X Y Z H : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [NormedAddCommGroup Y]
  [InnerProductSpace ℝ Y] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [NormedAddCommGroup H]
  [InnerProductSpace ℝ H] {form : X → Y → Z → H} {target : H} {point start : X × Y × Z}
  {bound low strength reach rate : ℝ}

/-- The product of the three lengths. -/
noncomputable def volumeOf (point : X × Y × Z) : ℝ := ‖point.1‖ * ‖point.2.1‖ * ‖point.2.2‖

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
lemma volumeOf_nonneg (point : X × Y × Z) : 0 ≤ volumeOf point := by
  unfold volumeOf
  positivity

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
lemma volumeOf_sq (point : X × Y × Z) :
    volumeOf point ^ 2 = lengths point 0 * lengths point 1 * lengths point 2 := by
  simp only [volumeOf, lengths, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, mul_pow]

/-- How well a form is bounded from both sides, and how much the target has in common with it. -/
structure IsBounded (form : X → Y → Z → H) (target : H) (low bound strength : ℝ) : Prop where
  /-- It is additive and bounded. -/
  triple : IsTriple form bound
  /-- The lower bound is positive. -/
  low_pos : 0 < low
  /-- It is below the upper bound. -/
  low_le_bound : low ≤ bound
  /-- The form is not smaller than the lower bound says. -/
  low_le : ∀ first second third,
    low * (‖first‖ * ‖second‖ * ‖third‖) ≤ ‖form first second third‖
  /-- The strength of the target is not negative. -/
  strength_nonneg : 0 ≤ strength
  /-- The target has that much in common with the form. -/
  strong : HasStrength form target strength

omit [NormedAddCommGroup X] [InnerProductSpace ℝ X] [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
  [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] in
private lemma tripleError_eq (form : X → Y → Z → H) (target : H) (point : X × Y × Z) :
    tripleError form target point = 1 / 2 * ‖target‖ ^ 2 +
      (1 / 2 * ‖form point.1 point.2.1 point.2.2‖ ^ 2 -
        ⟪target, form point.1 point.2.1 point.2.2⟫) := by
  rw [tripleError, norm_sub_sq_real, real_inner_comm]
  ring

namespace IsBounded

variable (bounded : IsBounded form target low bound strength)

include bounded

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
/-- The error from above and below, in the product of the lengths. -/
lemma tripleError_mem (point : X × Y × Z) :
    1 / 2 * low ^ 2 * volumeOf point ^ 2 - strength * volumeOf point ≤
        tripleError form target point - 1 / 2 * ‖target‖ ^ 2 ∧
      tripleError form target point - 1 / 2 * ‖target‖ ^ 2 ≤
        1 / 2 * bound ^ 2 * volumeOf point ^ 2 + strength * volumeOf point := by
  have common := abs_le.mp (bounded.strong point.1 point.2.1 point.2.2)
  have above := pow_le_pow_left₀ (norm_nonneg _)
    (bounded.triple.norm_le point.1 point.2.1 point.2.2) 2
  have below := pow_le_pow_left₀ (mul_nonneg bounded.low_pos.le (volumeOf_nonneg point))
    (bounded.low_le point.1 point.2.1 point.2.2) 2
  rw [tripleError_eq]
  simp only [volumeOf] at *
  rw [mul_pow] at above below
  constructor <;> linarith [common.1, common.2]

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
/-- **The error bounds the product of the three lengths.** -/
lemma product_le (lower : tripleError form target point ≤ tripleError form target start) :
    low ^ 2 * volumeOf point ≤ bound * low * volumeOf start + 2 * strength := by
  have one := (bounded.tripleError_mem point).1
  have two := (bounded.tripleError_mem start).2
  have low_pos := bounded.low_pos
  have order := bounded.low_le_bound
  have strength_nonneg := bounded.strength_nonneg
  have volume := volumeOf_nonneg start
  have square : (low ^ 2 * volumeOf point - strength) ^ 2 ≤
      (bound * low * volumeOf start + strength) ^ 2 := by
    have scaled := mul_le_mul_of_nonneg_left (show 1 / 2 * low ^ 2 * volumeOf point ^ 2 -
      strength * volumeOf point ≤ 1 / 2 * bound ^ 2 * volumeOf start ^ 2 +
        strength * volumeOf start by linarith) (mul_nonneg zero_le_two (sq_nonneg low))
    have cross := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left order low_pos.le)
      (mul_nonneg strength_nonneg volume)
    nlinarith
  have positive : 0 ≤ bound * low * volumeOf start + strength := by
    have := low_pos.le.trans order
    positivity
  linarith [abs_le_of_sq_le_sq' square positive]

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
/-- The error falls by a bounded amount in all. -/
lemma fall_le (start point : X × Y × Z) :
    2 * (tripleError form target start - tripleError form target point) ≤
      (bound * volumeOf start + strength / low) ^ 2 := by
  have one := (bounded.tripleError_mem point).1
  have two := (bounded.tripleError_mem start).2
  have low_pos := bounded.low_pos
  have order : strength ≤ bound * (strength / low) := by
    rw [mul_div_assoc', le_div_iff₀ low_pos, mul_comm bound]
    exact mul_le_mul_of_nonneg_left bounded.low_le_bound bounded.strength_nonneg
  have cross := mul_le_mul_of_nonneg_right order (volumeOf_nonneg start)
  have square : 0 ≤ (low * volumeOf point - strength / low) ^ 2 := sq_nonneg _
  have expand : (low * volumeOf point - strength / low) ^ 2 = low ^ 2 * volumeOf point ^ 2 -
      2 * (strength * volumeOf point) + (strength / low) ^ 2 := by
    have cancel : low * (strength / low) = strength := mul_div_cancel₀ strength low_pos.ne'
    linear_combination (-2 * volumeOf point) * cancel
  rw [expand] at square
  nlinarith

end IsBounded

end Transformer.TwoBases.SelfFound
