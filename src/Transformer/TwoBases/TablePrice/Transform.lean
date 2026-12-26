module

public import Transformer.TwoBases.TablePrice.Layers

/-!
# A unit against the answers, character by character

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. Parseval's identity for the
functions of a unit, in the form that the prices of real and of nearly complete tables need.

* `transform function character` is the sum of the function times the character.
* `sum_norm_sq_transform`: the squares sum to `|G|` times the square of the size.
* `card_mul_weighedPairing_one`: a unit against all pairs alike is the sum over the characters of
  the products of the three transforms, over `|G|`.
* `sum_norm_mul_transform_le`: Cauchy–Schwarz for two transforms.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The sum of a function times a character. -/
def transform (function : G → ℂ) (character : AddChar G ℂ) : ℂ := ∑ x, function x * character x

/-- The trivial character gives the sum. -/
lemma transform_zero (function : G → ℂ) : transform function 0 = ∑ x, function x := by
  simp [transform]

/-- A function less its mean has nothing of the trivial character. -/
lemma transform_centered_zero (function : G → ℂ) : transform (centered function) 0 = 0 := by
  have card_ne : (Fintype.card G : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [transform_zero]
  simp only [centered, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- The characters at a difference, summed over all of them. -/
lemma sum_character_mul_conj [DecidableEq G] (x y : G) :
    ∑ character : AddChar G ℂ, character x * conj (character y) =
      if x = y then (Fintype.card G : ℂ) else 0 := by
  have term : ∀ character : AddChar G ℂ, character x * conj (character y) =
      character (x - y) := fun character => by
    rw [sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
  simp only [term, AddChar.sum_apply_eq_ite, sub_eq_zero]

/-- **Parseval's identity.** -/
theorem sum_norm_sq_transform (function : G → ℂ) :
    ∑ character : AddChar G ℂ, ‖transform function character‖ ^ 2 =
      Fintype.card G * size function ^ 2 := by
  classical
  have complex : ∑ character : AddChar G ℂ,
      transform function character * conj (transform function character) =
        Fintype.card G * ∑ x, function x * conj (function x) := by
    calc _ = ∑ character : AddChar G ℂ, ∑ x, ∑ y,
          function x * conj (function y) * (character x * conj (character y)) := by
          refine sum_congr rfl fun character _ => ?_
          rw [transform, map_sum, sum_mul_sum]
          refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
          rw [map_mul]
          ring
      _ = ∑ x, ∑ y, function x * conj (function y) *
          ∑ character : AddChar G ℂ, character x * conj (character y) := by
          rw [Finset.sum_comm]
          refine sum_congr rfl fun x _ => ?_
          rw [Finset.sum_comm]
          exact sum_congr rfl fun y _ => (mul_sum _ _ _).symm
      _ = _ := by
          simp only [sum_character_mul_conj, mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true]
          rw [mul_sum]
          exact sum_congr rfl fun x _ => mul_comm _ _
  simp only [Complex.mul_conj'] at complex
  rw [size_sq_eq_sum]
  exact_mod_cast complex

/-- **A unit against all pairs alike, character by character.** -/
theorem card_mul_weighedPairing_one (left right out : G → ℂ) :
    Fintype.card G * weighedPairing (fun _ => 1) left right out =
      ∑ character : AddChar G ℂ, transform left character * transform right character *
        transform out (-character) := by
  classical
  calc _ = ∑ pair : G × G, ∑ answer, left pair.1 * right pair.2 * out answer *
        ∑ character : AddChar G ℂ, character (pair.1 + pair.2) * conj (character answer) := by
        rw [weighedPairing, mul_sum]
        refine sum_congr rfl fun pair _ => ?_
        simp only [sum_character_mul_conj, mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true]
        push_cast
        ring
    _ = ∑ character : AddChar G ℂ, ∑ pair : G × G, ∑ answer, left pair.1 * right pair.2 *
        out answer * (character (pair.1 + pair.2) * conj (character answer)) := by
        rw [Finset.sum_comm (s := (univ : Finset (AddChar G ℂ)))]
        refine sum_congr rfl fun pair _ => ?_
        rw [Finset.sum_comm (s := (univ : Finset (AddChar G ℂ)))]
        exact sum_congr rfl fun answer _ => mul_sum _ _ _
    _ = _ := by
        refine sum_congr rfl fun character _ => ?_
        rw [Fintype.sum_prod_type, transform, transform, transform, sum_mul_sum, sum_mul]
        refine sum_congr rfl fun x _ => ?_
        rw [sum_mul]
        refine sum_congr rfl fun c _ => ?_
        rw [mul_sum]
        refine sum_congr rfl fun answer _ => ?_
        rw [AddChar.map_add_eq_mul, AddChar.neg_apply, AddChar.map_neg_eq_conj]
        ring

/-- **Cauchy–Schwarz for two transforms**, the second one read at the opposite character or not. -/
lemma sum_norm_mul_transform_le (left right : G → ℂ) :
    ∑ character : AddChar G ℂ, ‖transform left character‖ * ‖transform right character‖ ≤
      Fintype.card G * (size left * size right) := by
  refine (Real.sum_mul_le_sqrt_mul_sqrt univ _ _).trans_eq ?_
  rw [sum_norm_sq_transform, sum_norm_sq_transform, Real.sqrt_mul (Nat.cast_nonneg _),
    Real.sqrt_mul (Nat.cast_nonneg _), Real.sqrt_sq (zero_le_size _), Real.sqrt_sq (zero_le_size _),
    mul_mul_mul_comm, Real.mul_self_sqrt (Nat.cast_nonneg _)]

lemma sum_norm_mul_transform_neg_le (left right : G → ℂ) :
    ∑ character : AddChar G ℂ, ‖transform left character‖ * ‖transform right (-character)‖ ≤
      Fintype.card G * (size left * size right) := by
  have turned : ∑ character : AddChar G ℂ, ‖transform right (-character)‖ ^ 2 =
      ∑ character : AddChar G ℂ, ‖transform right character‖ ^ 2 :=
    Equiv.sum_comp (Equiv.neg (AddChar G ℂ)) fun character => ‖transform right character‖ ^ 2
  refine (Real.sum_mul_le_sqrt_mul_sqrt univ _ _).trans_eq ?_
  rw [turned, sum_norm_sq_transform, sum_norm_sq_transform, Real.sqrt_mul (Nat.cast_nonneg _),
    Real.sqrt_mul (Nat.cast_nonneg _), Real.sqrt_sq (zero_le_size _), Real.sqrt_sq (zero_le_size _),
    mul_mul_mul_comm, Real.mul_self_sqrt (Nat.cast_nonneg _)]

end Transformer.TwoBases.TablePrice
