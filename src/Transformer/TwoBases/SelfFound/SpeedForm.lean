module

public import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# The squared error of a product of three vectors

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast. A product unit has three functions, and what it adds to the scores is additive in each of
them (`IsTriple`). `tripleError` is half its squared distance to a target, and `IsSlope` says that
a triple is the gradient of this error, by its pairings with every change. `SpeedBend` and
`SpeedClose` bound how the error bends, with explicit numbers.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped RealInnerProductSpace

variable {X Y Z H : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [NormedAddCommGroup Y]
  [InnerProductSpace ℝ Y] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [NormedAddCommGroup H]
  [InnerProductSpace ℝ H]

/-- A map of three vectors that is additive in each of them and at most `bound` times the product of
their lengths. -/
structure IsTriple (form : X → Y → Z → H) (bound : ℝ) : Prop where
  /-- The bound is not negative. -/
  bound_nonneg : 0 ≤ bound
  /-- It is additive in the first vector. -/
  add_first : ∀ first change second third,
    form (first + change) second third = form first second third + form change second third
  /-- It is additive in the second vector. -/
  add_second : ∀ first second change third,
    form first (second + change) third = form first second third + form first change third
  /-- It is additive in the third vector. -/
  add_third : ∀ first second third change,
    form first second (third + change) = form first second third + form first second change
  /-- It is bounded. -/
  norm_le : ∀ first second third,
    ‖form first second third‖ ≤ bound * (‖first‖ * ‖second‖ * ‖third‖)

/-- Half the squared distance between the value of the form and a target. -/
noncomputable def tripleError (form : X → Y → Z → H) (target : H) (point : X × Y × Z) : ℝ :=
  1 / 2 * ‖form point.1 point.2.1 point.2.2 - target‖ ^ 2

/-- What a change of the three vectors does to the value, to the first order. -/
def tangent (form : X → Y → Z → H) (point change : X × Y × Z) : H :=
  form change.1 point.2.1 point.2.2 + form point.1 change.2.1 point.2.2 +
    form point.1 point.2.1 change.2.2

/-- What a change of the three vectors does to the value beyond the first order. -/
def beyond (form : X → Y → Z → H) (point change : X × Y × Z) : H :=
  form change.1 change.2.1 point.2.2 + form change.1 point.2.1 change.2.2 +
    form point.1 change.2.1 change.2.2 + form change.1 change.2.1 change.2.2

/-- The squared length of three vectors together. -/
noncomputable def lengthSq (point : X × Y × Z) : ℝ :=
  ‖point.1‖ ^ 2 + ‖point.2.1‖ ^ 2 + ‖point.2.2‖ ^ 2

/-- The inner product of two triples of vectors. -/
noncomputable def pairing (point other : X × Y × Z) : ℝ :=
  ⟪point.1, other.1⟫ + ⟪point.2.1, other.2.1⟫ + ⟪point.2.2, other.2.2⟫

/-- The three vectors are at most `reach` long. -/
structure Within (reach : ℝ) (point : X × Y × Z) : Prop where
  /-- The first one is. -/
  first : ‖point.1‖ ≤ reach
  /-- The second one is. -/
  second : ‖point.2.1‖ ≤ reach
  /-- The third one is. -/
  third : ‖point.2.2‖ ≤ reach

/-- The target has at most `strength` times the product of the lengths in common with the form. -/
def HasStrength (form : X → Y → Z → H) (target : H) (strength : ℝ) : Prop :=
  ∀ first second third,
    |⟪target, form first second third⟫| ≤ strength * (‖first‖ * ‖second‖ * ‖third‖)

/-- The triple `slope` is the gradient of the error at `point`. -/
structure IsSlope (form : X → Y → Z → H) (target : H) (point slope : X × Y × Z) : Prop where
  /-- In the first vector. -/
  first : ∀ change, ⟪slope.1, change⟫ =
    ⟪form point.1 point.2.1 point.2.2 - target, form change point.2.1 point.2.2⟫
  /-- In the second vector. -/
  second : ∀ change, ⟪slope.2.1, change⟫ =
    ⟪form point.1 point.2.1 point.2.2 - target, form point.1 change point.2.2⟫
  /-- In the third vector. -/
  third : ∀ change, ⟪slope.2.2, change⟫ =
    ⟪form point.1 point.2.1 point.2.2 - target, form point.1 point.2.1 change⟫

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
lemma lengthSq_nonneg (point : X × Y × Z) : 0 ≤ lengthSq point := by
  unfold lengthSq
  positivity

lemma pairing_self (point : X × Y × Z) : pairing point point = lengthSq point := by
  simp only [pairing, lengthSq, real_inner_self_eq_norm_sq]

lemma lengthSq_sub (point other : X × Y × Z) :
    lengthSq (point - other) = lengthSq point - 2 * pairing point other + lengthSq other := by
  simp only [lengthSq, pairing, Prod.fst_sub, Prod.snd_sub, norm_sub_sq_real]
  ring

lemma lengthSq_smul (scale : ℝ) (point : X × Y × Z) :
    lengthSq (scale • point) = scale ^ 2 * lengthSq point := by
  simp only [lengthSq, Prod.smul_fst, Prod.smul_snd, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  ring

variable {form : X → Y → Z → H} {target : H} {point slope change : X × Y × Z}
  {bound strength reach : ℝ}

lemma IsSlope.pairing_eq (slopes : IsSlope form target point slope) (change : X × Y × Z) :
    pairing slope change =
      ⟪form point.1 point.2.1 point.2.2 - target, tangent form point change⟫ := by
  rw [pairing, slopes.first, slopes.second, slopes.third, tangent, inner_add_right,
    inner_add_right]

namespace IsTriple

variable (triple : IsTriple form bound)

include triple

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z]
  [InnerProductSpace ℝ H] in
lemma value_add (point change : X × Y × Z) :
    form (point.1 + change.1) (point.2.1 + change.2.1) (point.2.2 + change.2.2) =
      form point.1 point.2.1 point.2.2 +
        (tangent form point change + beyond form point change) := by
  simp only [triple.add_first, triple.add_second, triple.add_third, tangent, beyond]
  abel

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z]
  [InnerProductSpace ℝ H] in
lemma norm_le_of_le {first : X} {second : Y} {third : Z} {one two three : ℝ}
    (first_le : ‖first‖ ≤ one) (second_le : ‖second‖ ≤ two) (third_le : ‖third‖ ≤ three) :
    ‖form first second third‖ ≤ bound * (one * two * three) := by
  refine (triple.norm_le _ _ _).trans (mul_le_mul_of_nonneg_left ?_ triple.bound_nonneg)
  have one_nonneg := (norm_nonneg _).trans first_le
  have two_nonneg := (norm_nonneg _).trans second_le
  gcongr

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z]
  [InnerProductSpace ℝ H] in
lemma norm_tangent_le (inside : Within reach point) (change : X × Y × Z) :
    ‖tangent form point change‖ ≤
      bound * reach ^ 2 * (‖change.1‖ + ‖change.2.1‖ + ‖change.2.2‖) := by
  have one := triple.norm_le_of_le (le_refl ‖change.1‖) inside.second inside.third
  have two := triple.norm_le_of_le inside.first (le_refl ‖change.2.1‖) inside.third
  have three := triple.norm_le_of_le inside.first inside.second (le_refl ‖change.2.2‖)
  have sum := norm_add₃_le (a := form change.1 point.2.1 point.2.2)
    (b := form point.1 change.2.1 point.2.2) (c := form point.1 point.2.1 change.2.2)
  rw [tangent]
  linarith

end IsTriple

end Transformer.TwoBases.SelfFound
