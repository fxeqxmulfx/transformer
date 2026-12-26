module

public import Transformer.TwoBases.SelfFound.SpeedBend

/-!
# Close units have close gradients

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the forms of `SpeedForm`.

`lengthSq_slope_sub_le`: among vectors at most `reach` long the gradient of the error changes at
most `bend` times as much as the vectors do. So `bend` bounds the second derivative there, which is
what the theorem on strict saddles asks for in `SpeedOne`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped RealInnerProductSpace

variable {X Y Z H : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [NormedAddCommGroup Y]
  [InnerProductSpace ℝ Y] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [NormedAddCommGroup H]
  [InnerProductSpace ℝ H] {form : X → Y → Z → H} {target : H} {bound strength reach : ℝ}

/-- The sum of the three lengths. -/
noncomputable def lengthSum (point : X × Y × Z) : ℝ := ‖point.1‖ + ‖point.2.1‖ + ‖point.2.2‖

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
lemma lengthSum_nonneg (point : X × Y × Z) : 0 ≤ lengthSum point := by
  unfold lengthSum
  positivity

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
lemma lengthSum_sq_le (point : X × Y × Z) : lengthSum point ^ 2 ≤ 3 * lengthSq point := by
  simp only [lengthSum, lengthSq]
  nlinarith [sq_nonneg (‖point.1‖ - ‖point.2.1‖), sq_nonneg (‖point.1‖ - ‖point.2.2‖),
    sq_nonneg (‖point.2.1‖ - ‖point.2.2‖)]

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z]
  [InnerProductSpace ℝ H] in
/-- How the value moves between two points. -/
lemma norm_value_sub_le (triple : IsTriple form bound) {point other : X × Y × Z}
    (inside : Within reach point) (inside' : Within reach other) :
    ‖form point.1 point.2.1 point.2.2 - form other.1 other.2.1 other.2.2‖ ≤
      bound * reach ^ 2 * lengthSum (point - other) := by
  have split : form point.1 point.2.1 point.2.2 - form other.1 other.2.1 other.2.2 =
      form (point.1 - other.1) point.2.1 point.2.2 +
        form other.1 (point.2.1 - other.2.1) point.2.2 +
        form other.1 other.2.1 (point.2.2 - other.2.2) := by
    have one := triple.add_first other.1 (point.1 - other.1) point.2.1 point.2.2
    have two := triple.add_second other.1 other.2.1 (point.2.1 - other.2.1) point.2.2
    have three := triple.add_third other.1 other.2.1 other.2.2 (point.2.2 - other.2.2)
    rw [add_sub_cancel] at one two three
    rw [one, two, three]
    abel
  have one := triple.norm_le_of_le (le_refl ‖point.1 - other.1‖) inside.second inside.third
  have two := triple.norm_le_of_le inside'.first (le_refl ‖point.2.1 - other.2.1‖) inside.third
  have three := triple.norm_le_of_le inside'.first inside'.second (le_refl ‖point.2.2 - other.2.2‖)
  have sum := norm_add₃_le (a := form (point.1 - other.1) point.2.1 point.2.2)
    (b := form other.1 (point.2.1 - other.2.1) point.2.2)
    (c := form other.1 other.2.1 (point.2.2 - other.2.2))
  rw [split]
  simp only [lengthSum, Prod.fst_sub, Prod.snd_sub]
  linarith

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z]
  [InnerProductSpace ℝ H] in
/-- How the first order change moves between two points: six products, each with one part of the
change and one part of the distance between the points. -/
lemma tangent_sub_eq (triple : IsTriple form bound) (point other change : X × Y × Z) :
    tangent form point change - tangent form other change =
      form change.1 (point.2.1 - other.2.1) point.2.2 +
        form change.1 other.2.1 (point.2.2 - other.2.2) +
        (form (point.1 - other.1) change.2.1 point.2.2 +
          form other.1 change.2.1 (point.2.2 - other.2.2)) +
        (form (point.1 - other.1) point.2.1 change.2.2 +
          form other.1 (point.2.1 - other.2.1) change.2.2) := by
  have one := triple.add_second change.1 other.2.1 (point.2.1 - other.2.1) point.2.2
  have two := triple.add_third change.1 other.2.1 other.2.2 (point.2.2 - other.2.2)
  have three := triple.add_first other.1 (point.1 - other.1) change.2.1 point.2.2
  have four := triple.add_third other.1 change.2.1 other.2.2 (point.2.2 - other.2.2)
  have five := triple.add_first other.1 (point.1 - other.1) point.2.1 change.2.2
  have six := triple.add_second other.1 other.2.1 (point.2.1 - other.2.1) change.2.2
  rw [add_sub_cancel] at one two three four five six
  rw [tangent, tangent, one, two, three, four, five, six]
  abel

/-- **The gradient changes at most `bend` times as much as the vectors do.** -/
lemma lengthSq_slope_sub_le (triple : IsTriple form bound) (strength_nonneg : 0 ≤ strength)
    (strong : HasStrength form target strength) {point other slope otherSlope : X × Y × Z}
    (slopes : IsSlope form target point slope) (slopes' : IsSlope form target other otherSlope)
    (inside : Within reach point) (inside' : Within reach other) :
    lengthSq (slope - otherSlope) ≤
      bend bound strength reach ^ 2 * lengthSq (point - other) := by
  have reach_nonneg := inside.reach_nonneg
  have bound_nonneg := triple.bound_nonneg
  set change := slope - otherSlope with hchange
  set product := lengthSum change * lengthSum (point - other) with hproduct
  have product_nonneg : 0 ≤ product := mul_nonneg (lengthSum_nonneg _) (lengthSum_nonneg _)
  have six {weight : ℝ} (weight_nonneg : 0 ≤ weight) {value : X → Y → Z → ℝ}
      (le : ∀ first second third,
        value first second third ≤ weight * (‖first‖ * ‖second‖ * ‖third‖)) :
      value change.1 (point.2.1 - other.2.1) point.2.2 +
        value change.1 other.2.1 (point.2.2 - other.2.2) +
        (value (point.1 - other.1) change.2.1 point.2.2 +
          value other.1 change.2.1 (point.2.2 - other.2.2)) +
        (value (point.1 - other.1) point.2.1 change.2.2 +
          value other.1 (point.2.1 - other.2.1) change.2.2) ≤ weight * reach * product := by
    have near (first : ℝ) (first_nonneg : 0 ≤ first) {second third : ℝ} (second_nonneg : 0 ≤ second)
        (third_le : third ≤ reach) : weight * (first * second * third) ≤
          weight * (first * second * reach) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left third_le
        (mul_nonneg first_nonneg second_nonneg)) weight_nonneg
    have a := near _ (norm_nonneg change.1) (norm_nonneg (point.2.1 - other.2.1)) inside.third
    have b := near _ (norm_nonneg change.1) (norm_nonneg (point.2.2 - other.2.2)) inside'.second
    have c := near _ (norm_nonneg change.2.1) (norm_nonneg (point.1 - other.1)) inside.third
    have d := near _ (norm_nonneg change.2.1) (norm_nonneg (point.2.2 - other.2.2)) inside'.first
    have e := near _ (norm_nonneg change.2.2) (norm_nonneg (point.1 - other.1)) inside.second
    have f := near _ (norm_nonneg change.2.2) (norm_nonneg (point.2.1 - other.2.1)) inside'.first
    have rest : 0 ≤ weight * reach * (‖change.1‖ * ‖point.1 - other.1‖ +
        ‖change.2.1‖ * ‖point.2.1 - other.2.1‖ + ‖change.2.2‖ * ‖point.2.2 - other.2.2‖) := by
      positivity
    have expand : product = (‖change.1‖ + ‖change.2.1‖ + ‖change.2.2‖) *
      (‖point.1 - other.1‖ + ‖point.2.1 - other.2.1‖ + ‖point.2.2 - other.2.2‖) := rfl
    rw [expand]
    linarith [le change.1 (point.2.1 - other.2.1) point.2.2,
      le change.1 other.2.1 (point.2.2 - other.2.2), le (point.1 - other.1) change.2.1 point.2.2,
      le other.1 change.2.1 (point.2.2 - other.2.2), le (point.1 - other.1) point.2.1 change.2.2,
      le other.1 (point.2.1 - other.2.1) change.2.2]
  have turned : ‖tangent form point change - tangent form other change‖ ≤
      bound * reach * product := by
    rw [tangent_sub_eq triple]
    refine le_trans ?_ (six bound_nonneg triple.norm_le)
    refine norm_add₃_le.trans (add_le_add (add_le_add ?_ ?_) ?_) <;> exact norm_add_le _ _
  have common : -(strength * reach * product) ≤
      ⟪target, tangent form point change - tangent form other change⟫ := by
    have h := six strength_nonneg (value := fun first second third =>
      -⟪target, form first second third⟫)
      fun first second third => neg_le_of_neg_le (neg_le_of_abs_le (strong first second third))
    rw [tangent_sub_eq triple]
    simp only [inner_add_right]
    linarith
  have total : lengthSq change ≤ (2 * bound ^ 2 * reach ^ 4 + strength * reach) * product := by
    have own : lengthSq change =
        ⟪form point.1 point.2.1 point.2.2 - form other.1 other.2.1 other.2.2,
          tangent form point change⟫ +
        ⟪form other.1 other.2.1 other.2.2, tangent form point change - tangent form other change⟫ -
        ⟪target, tangent form point change - tangent form other change⟫ := by
      have one := slopes.pairing_eq change
      have two := slopes'.pairing_eq change
      have split : pairing change change = pairing slope change - pairing otherSlope change := by
        simp only [hchange, pairing, Prod.fst_sub, Prod.snd_sub, inner_sub_left]
        ring
      rw [← pairing_self, split, one, two]
      simp only [inner_sub_left, inner_sub_right]
      ring
    have first := (real_inner_le_norm (form point.1 point.2.1 point.2.2 -
      form other.1 other.2.1 other.2.2) (tangent form point change)).trans
        (mul_le_mul (norm_value_sub_le triple inside inside') (triple.norm_tangent_le inside change)
          (norm_nonneg _) (mul_nonneg (mul_nonneg bound_nonneg (sq_nonneg _)) (lengthSum_nonneg _)))
    have second := (real_inner_le_norm (form other.1 other.2.1 other.2.2)
      (tangent form point change - tangent form other change)).trans
        (mul_le_mul (triple.norm_le_of_le inside'.first inside'.second inside'.third) turned
          (norm_nonneg _) (by positivity))
    have same : bound * reach ^ 2 * lengthSum (point - other) * (bound * reach ^ 2 *
        (‖change.1‖ + ‖change.2.1‖ + ‖change.2.2‖)) = bound ^ 2 * reach ^ 4 * product := by
      rw [hproduct, lengthSum, lengthSum]
      ring
    rw [same] at first
    rw [own]
    linarith
  have factor_nonneg : 0 ≤ 2 * bound ^ 2 * reach ^ 4 + strength * reach := by positivity
  have square := pow_le_pow_left₀ (lengthSq_nonneg change) total 2
  have product_sq : product ^ 2 ≤ 9 * (lengthSq change * lengthSq (point - other)) := by
    rw [hproduct, mul_pow]
    have h := mul_le_mul (lengthSum_sq_le change) (lengthSum_sq_le (point - other)) (sq_nonneg _)
      (mul_nonneg zero_le_three (lengthSq_nonneg _))
    linarith
  have weights : (3 * (2 * bound ^ 2 * reach ^ 4 + strength * reach)) ^ 2 ≤
      bend bound strength reach ^ 2 := by
    refine pow_le_pow_left₀ (by positivity) ?_ 2
    rw [bend]
    have one : 0 ≤ bound ^ 2 * reach ^ 4 := by positivity
    have two : 0 ≤ strength * reach := by positivity
    linarith
  obtain zero | positive := (lengthSq_nonneg change).eq_or_lt
  · rw [← zero]
    exact mul_nonneg (sq_nonneg _) (lengthSq_nonneg _)
  · have scaled := mul_le_mul_of_nonneg_left product_sq (sq_nonneg
      (2 * bound ^ 2 * reach ^ 4 + strength * reach))
    have last := mul_le_mul_of_nonneg_right weights
      (mul_nonneg positive.le (lengthSq_nonneg (point - other)))
    rw [mul_pow] at square
    refine le_of_mul_le_mul_left ?_ positive
    nlinarith

end Transformer.TwoBases.SelfFound
