module

public import Transformer.TwoBases.SelfFound.SpeedForm

/-!
# How much the squared error of a product of three vectors bends

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the forms of `SpeedForm`.

`tripleError_add_le`: among vectors at most `reach` long, and for a change at most a quarter of that
in each of them, the error lies below its tangent plus half the `bend` times the squared length of
the change.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped RealInnerProductSpace

variable {X Y Z H : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [NormedAddCommGroup Y]
  [InnerProductSpace ℝ Y] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [NormedAddCommGroup H]
  [InnerProductSpace ℝ H] {form : X → Y → Z → H} {target : H} {point change : X × Y × Z}
  {bound strength reach : ℝ}

/-- A bound on the second derivative of the error among vectors at most `reach` long. -/
def bend (bound strength reach : ℝ) : ℝ := 10 * bound ^ 2 * reach ^ 4 + 4 * strength * reach

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
lemma Within.reach_nonneg (inside : Within reach point) : 0 ≤ reach :=
  (norm_nonneg _).trans inside.first

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
/-- What goes beyond the first order is small of second order, for the form and for its pairing with
the target. -/
lemma beyond_le (triple : IsTriple form bound) (strength_nonneg : 0 ≤ strength)
    (strong : HasStrength form target strength) (inside : Within reach point)
    (small : Within (reach / 4) change) :
    ‖beyond form point change‖ ≤ bound * (9 / 8 * reach * lengthSq change) ∧
      |⟪target, beyond form point change⟫| ≤ strength * (9 / 8 * reach * lengthSq change) := by
  obtain ⟨first, second, third⟩ := change
  obtain ⟨one, two, three⟩ := point
  obtain ⟨first_le, second_le, third_le⟩ := small
  obtain ⟨one_le, two_le, three_le⟩ := inside
  simp only at first_le second_le third_le one_le two_le three_le
  have total : ‖first‖ * ‖second‖ * ‖three‖ + ‖first‖ * ‖two‖ * ‖third‖ +
      ‖one‖ * ‖second‖ * ‖third‖ + ‖first‖ * ‖second‖ * ‖third‖ ≤
        9 / 8 * reach * lengthSq (first, second, third) := by
    have reach_nonneg := (norm_nonneg _).trans one_le
    have pair_one := mul_nonneg (norm_nonneg first) (norm_nonneg second)
    have pair_two := mul_nonneg (norm_nonneg first) (norm_nonneg third)
    have pair_three := mul_nonneg (norm_nonneg second) (norm_nonneg third)
    have a := mul_le_mul_of_nonneg_left three_le pair_one
    have b := mul_le_mul_of_nonneg_left two_le pair_two
    have c := mul_le_mul_of_nonneg_left one_le pair_three
    have d := mul_le_mul_of_nonneg_left third_le pair_one
    simp only [lengthSq]
    nlinarith [mul_nonneg reach_nonneg (sq_nonneg (‖first‖ - ‖second‖)),
      mul_nonneg reach_nonneg (sq_nonneg (‖first‖ - ‖third‖)),
      mul_nonneg reach_nonneg (sq_nonneg (‖second‖ - ‖third‖)),
      mul_nonneg reach_nonneg (sq_nonneg ‖third‖)]
  constructor
  · refine le_trans ?_ (mul_le_mul_of_nonneg_left total triple.bound_nonneg)
    refine (norm_add_le _ _).trans ?_
    have sum := norm_add₃_le (a := form first second three) (b := form first two third)
      (c := form one second third)
    linarith [triple.norm_le first second three, triple.norm_le first two third,
      triple.norm_le one second third, triple.norm_le first second third]
  · refine le_trans ?_ (mul_le_mul_of_nonneg_left total strength_nonneg)
    simp only [beyond, inner_add_right]
    refine (abs_add_le _ _).trans ?_
    have sum := abs_add_three ⟪target, form first second three⟫ ⟪target, form first two third⟫
      ⟪target, form one second third⟫
    linarith [strong first second three, strong first two third, strong one second third,
      strong first second third]

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
/-- **The error lies below its tangent plus half the bend** times the squared length of the change.
-/
lemma tripleError_add_le (triple : IsTriple form bound) (strength_nonneg : 0 ≤ strength)
    (strong : HasStrength form target strength) (inside : Within reach point)
    (small : Within (reach / 4) change) :
    tripleError form target (point + change) ≤ tripleError form target point +
      ⟪form point.1 point.2.1 point.2.2 - target, tangent form point change⟫ +
        bend bound strength reach / 2 * lengthSq change := by
  have reach_nonneg := inside.reach_nonneg
  have bound_nonneg := triple.bound_nonneg
  obtain ⟨far, hidden⟩ := beyond_le triple strength_nonneg strong inside small
  have near := triple.norm_tangent_le inside change
  have value := triple.norm_le_of_le inside.first inside.second inside.third
  have length_nonneg := lengthSq_nonneg change
  have sum_sq : (‖change.1‖ + ‖change.2.1‖ + ‖change.2.2‖) ^ 2 ≤ 3 * lengthSq change := by
    simp only [lengthSq]
    nlinarith [sq_nonneg (‖change.1‖ - ‖change.2.1‖), sq_nonneg (‖change.1‖ - ‖change.2.2‖),
      sq_nonneg (‖change.2.1‖ - ‖change.2.2‖)]
  have length_le : lengthSq change ≤ 3 / 16 * reach ^ 2 := by
    have one := pow_le_pow_left₀ (norm_nonneg _) small.first 2
    have two := pow_le_pow_left₀ (norm_nonneg _) small.second 2
    have three := pow_le_pow_left₀ (norm_nonneg _) small.third 2
    simp only [lengthSq]
    linarith
  have expand : tripleError form target (point + change) = tripleError form target point +
      ⟪form point.1 point.2.1 point.2.2 - target, tangent form point change⟫ +
        (⟪form point.1 point.2.1 point.2.2, beyond form point change⟫ -
          ⟪target, beyond form point change⟫) +
          1 / 2 * ‖tangent form point change + beyond form point change‖ ^ 2 := by
    rw [tripleError, tripleError, Prod.fst_add, Prod.snd_add, Prod.fst_add, Prod.snd_add,
      triple.value_add, add_sub_right_comm, norm_add_sq_real, inner_add_right]
    rw [← inner_sub_left (𝕜 := ℝ)]
    ring
  have first := (real_inner_le_norm (form point.1 point.2.1 point.2.2)
    (beyond form point change)).trans (mul_le_mul value far (norm_nonneg _) (by positivity))
  have second := neg_le_of_abs_le hidden
  have third : ‖tangent form point change + beyond form point change‖ ^ 2 ≤
      7 * (bound ^ 2 * reach ^ 4 * lengthSq change) := by
    have tangent_sq := pow_le_pow_left₀ (norm_nonneg _) near 2
    have beyond_sq := pow_le_pow_left₀ (norm_nonneg _) far 2
    have split : ‖tangent form point change + beyond form point change‖ ^ 2 ≤
        2 * ‖tangent form point change‖ ^ 2 + 2 * ‖beyond form point change‖ ^ 2 := by
      nlinarith [norm_add_le (tangent form point change) (beyond form point change),
        norm_nonneg (tangent form point change + beyond form point change),
        sq_nonneg (‖tangent form point change‖ - ‖beyond form point change‖)]
    have one := mul_le_mul_of_nonneg_left sum_sq
      (mul_nonneg (sq_nonneg bound) (pow_nonneg reach_nonneg 4))
    have two := mul_le_mul_of_nonneg_left length_le
      (mul_nonneg (mul_nonneg (sq_nonneg bound) (sq_nonneg reach)) length_nonneg)
    nlinarith
  rw [expand, bend]
  have rest := mul_nonneg (mul_nonneg (sq_nonneg bound) (pow_nonneg reach_nonneg 4)) length_nonneg
  have rest' := mul_nonneg (mul_nonneg strength_nonneg reach_nonneg) length_nonneg
  nlinarith

end Transformer.TwoBases.SelfFound
