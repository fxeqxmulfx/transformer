module

public import Transformer.TwoBases.SelfFound.Defs

/-!
# The labels bind every unit by itself

Source: the claims T8a and T8d of the question whether product units find their bases by themselves.
Nothing is trained here: the theorems speak about every layer that reproduces the labels.

* `characterLayer_fits`: there is such a layer, with one unit for each character of the group.
* `least_width`: a layer that reproduces the labels has at least as many units as answers.
* `table_dual`: with exactly as many, the functions `out` and the functions `left j · right j base`
  are dual to each other.
* `unit_moves`: hence `left j (target a b) · right j base = left j a · right j b` in every unit.
  An equation for the whole layer, with one term for each unit, becomes one equation for each unit.

The three theorems on tables are stated for any operation `target` with a second input `base` that
leaves every first input alone; the sum has the base `0`, the quotient has the base `1`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

section Existence

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **A layer that reproduces the labels exists**: one unit for each character `ψ`, with
`ψ x · ψ y · conj (ψ q) / |G|`. This is a construction and says nothing about training. -/
theorem characterLayer_fits :
    FitsLabels (fun character : AddChar G ℂ => ⇑character) (fun character => ⇑character)
      fun character y => conj (character y) / Fintype.card G := by
  intro x y z
  have h : ∀ character : AddChar G ℂ, character x * character y *
      (conj (character z) / Fintype.card G) = character (x + y - z) / Fintype.card G := by
    intro character
    rw [sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
    ring
  simp_rw [unitScores, h]
  rw [← Finset.sum_div, AddChar.sum_apply_eq_ite]
  simp only [sub_eq_zero, @eq_comm G z]
  split_ifs <;> simp

end Existence

section Table

variable {A B k : Type*} [DecidableEq A] [Fintype k] {target : A → B → A} {base : B}
  {left : k → A → ℂ} {right : k → B → ℂ} {out : k → A → ℂ}

/-- The table at one fixed second input is the identity matrix, a product through the units. -/
lemma table_mul (unmoved : ∀ a, target a base = a)
    (fits : ∀ a b y, ∑ j, left j a * right j b * out j y = if y = target a b then 1 else 0) :
    (Matrix.of fun a j => left j a * right j base) * Matrix.of out = 1 := by
  ext a y
  simp only [Matrix.mul_apply, Matrix.of_apply, fits, unmoved, Matrix.one_apply, eq_comm]

/-- **A layer that reproduces the labels has at least as many units as there are answers.** Here
`target` is any operation with a second input `base` that leaves every first input alone. -/
theorem least_width [Fintype A] (unmoved : ∀ a, target a base = a)
    (fits : ∀ a b y, ∑ j, left j a * right j b * out j y = if y = target a b then 1 else 0) :
    Fintype.card A ≤ Fintype.card k := by
  have h := Matrix.rank_mul_le_left (Matrix.of fun a j => left j a * right j base) (Matrix.of out)
  rw [table_mul unmoved fits, Matrix.rank_one] at h
  exact h.trans (Matrix.rank_le_card_width _)

example : Fintype.card (ZMod 97) ≤ Fintype.card (AddChar (ZMod 97) ℂ) :=
  least_width (target := fun x y => x + y) (base := (0 : ZMod 97)) add_zero characterLayer_fits

variable [Fintype A]

/-- With as many units as answers, the functions `out i` and `left j · right j base` are dual. -/
theorem table_dual [DecidableEq k] (width : Fintype.card k = Fintype.card A)
    (unmoved : ∀ a, target a base = a)
    (fits : ∀ a b y, ∑ j, left j a * right j b * out j y = if y = target a b then 1 else 0)
    (i j : k) : ∑ y, out i y * (left j y * right j base) = if i = j then 1 else 0 := by
  have h := (Matrix.mul_eq_one_comm_of_card_eq k A ℂ width).mpr (table_mul unmoved fits)
  have hij := congrFun (congrFun h i) j
  rwa [Matrix.mul_apply, Matrix.one_apply] at hij

example (first second : AddChar (ZMod 97) ℂ) :=
  table_dual (target := fun x y => x + y) (base := (0 : ZMod 97)) AddChar.card_eq add_zero
    characterLayer_fits first second

/-- **Every unit moves with the operation**, by itself. -/
theorem unit_moves (width : Fintype.card k = Fintype.card A) (unmoved : ∀ a, target a base = a)
    (fits : ∀ a b y, ∑ j, left j a * right j b * out j y = if y = target a b then 1 else 0)
    (j : k) (a : A) (b : B) :
    left j (target a b) * right j base = left j a * right j b := by
  classical
  have h : ∑ y, (∑ i, left i a * right i b * out i y) * (left j y * right j base) =
      left j a * right j b := by
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    simp_rw [mul_assoc (_ * _) (out _ _), ← Finset.mul_sum, table_dual width unmoved fits]
    simp
  rw [← h]
  simp [fits]

example (character : AddChar (ZMod 97) ℂ) :=
  unit_moves (target := fun x y => x + y) (base := (0 : ZMod 97)) AddChar.card_eq add_zero
    characterLayer_fits character 5 7

end Table

end Transformer.TwoBases.SelfFound
