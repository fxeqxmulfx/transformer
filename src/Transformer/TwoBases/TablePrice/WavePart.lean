module

public import Transformer.TwoBases.TablePrice.FaintAlong

/-!
# A real unit near one character

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.

* `norm_shifted_pairing_le`: two functions times one character, against balanced extra weights. A
  character times itself is a constant, of which balanced weights see nothing, or a character
  again, so near one character they see little.
* `norm_shifted_pairing_le_share`: a bound for any character. What the two functions have of it goes
  into the constant.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {extra : G × G → ℝ} {norm wave overlap : ℝ}

lemma pairing_wave_left (faint : IsFaint extra norm wave overlap) {character : AddChar G ℂ}
    (nontrivial : character ≠ 0) (right : G → ℂ) :
    ‖weighedPairing extra character right 1‖ ≤
      wave * √(Fintype.card G : ℝ) * size right := by
  have sorted : weighedPairing extra character right 1 =
      ∑ c, (∑ x, (extra (x, c) : ℂ) * character x) * right c := by
    rw [weighedPairing, Fintype.sum_prod_type_right]
    refine sum_congr rfl fun c _ => ?_
    rw [sum_mul]
    exact sum_congr rfl fun x _ => by rw [Pi.one_apply]; ring
  have h := Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ
    (fun c => star (∑ x, (extra (x, c) : ℂ) * character x)) right
  simp only [star_star, norm_star] at h
  rw [sorted]
  exact h.trans (mul_le_mul_of_nonneg_right (faint.left_wave _ nontrivial) (zero_le_size right))

lemma pairing_wave_right (faint : IsFaint extra norm wave overlap) {character : AddChar G ℂ}
    (nontrivial : character ≠ 0) (left : G → ℂ) :
    ‖weighedPairing extra left character 1‖ ≤
      wave * √(Fintype.card G : ℝ) * size left := by
  have sorted : weighedPairing extra left character 1 =
      ∑ x, (∑ c, (extra (x, c) : ℂ) * character c) * left x := by
    rw [weighedPairing, Fintype.sum_prod_type]
    refine sum_congr rfl fun x _ => ?_
    rw [sum_mul]
    exact sum_congr rfl fun c _ => by rw [Pi.one_apply]; ring
  have h := Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ
    (fun x => star (∑ c, (extra (x, c) : ℂ) * character c)) left
  simp only [star_star, norm_star] at h
  rw [sorted]
  exact h.trans (mul_le_mul_of_nonneg_right (faint.right_wave _ nontrivial) (zero_le_size left))

/-! ## Two functions times one character -/

/-- A function times a character: a constant, a multiple of the character twice, and the rest. -/
lemma mul_character_eq (function : G → ℂ) {character : AddChar G ℂ}
    (other : -character ≠ character) :
    (fun x => function x * character x) = fun x => transform function character / Fintype.card G +
      (transform function (-character) / Fintype.card G * (character + character) x +
        beside function character x * character x) := by
  funext x
  have one := character_mul_conj character x
  rw [AddChar.add_apply]
  nth_rewrite 1 [eq_add_beside function other x]
  rw [along, along, AddChar.neg_apply, AddChar.map_neg_eq_conj, Complex.conj_conj]
  linear_combination (transform function character / Fintype.card G) * one

lemma pairing_mul_left (weight : G × G → ℝ) (value : ℂ) (left right out : G → ℂ) :
    weighedPairing weight (fun x => value * left x) right out =
      value * weighedPairing weight left right out := by
  simp only [weighedPairing, mul_sum]
  exact sum_congr rfl fun x _ => by ring

lemma pairing_mul_right (weight : G × G → ℝ) (value : ℂ) (left right out : G → ℂ) :
    weighedPairing weight left (fun x => value * right x) out =
      value * weighedPairing weight left right out := by
  simp only [weighedPairing, mul_sum]
  exact sum_congr rfl fun x _ => by ring

/-- **Near one character balanced extra weights give little.** -/
theorem norm_shifted_pairing_le (balanced : IsBalanced extra)
    (faint : IsFaint extra norm wave overlap) (left right : G → ℂ) {character : AddChar G ℂ}
    (other : -character ≠ character) (double_ne : character + character ≠ 0) :
    ‖weighedPairing extra (fun x => left x * character x) (fun c => right c * character c) 1‖ ≤
      ‖transform left (-character)‖ / Fintype.card G *
          (wave * √(Fintype.card G : ℝ) * size (beside right character)) +
        ‖transform right (-character)‖ / Fintype.card G *
          (wave * √(Fintype.card G : ℝ) * size (beside left character)) +
        norm * (size (beside left character) * size (beside right character)) := by
  rw [mul_character_eq left other, mul_character_eq right other, pairing_add_left,
    pairing_const_left balanced, zero_add, pairing_add_right, pairing_const_right balanced,
    zero_add, pairing_add_left, pairing_add_right, pairing_add_right, pairing_mul_left,
    pairing_mul_right, pairing_character balanced, mul_zero, mul_zero, zero_add, pairing_mul_left,
    pairing_mul_right, ← add_assoc]
  refine (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add ?_ ?_)) ?_)
  · rw [norm_mul, norm_div, Complex.norm_natCast]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    exact (pairing_wave_left faint double_ne _).trans_eq (by rw [size_mul_character])
  · rw [norm_mul, norm_div, Complex.norm_natCast]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    exact (pairing_wave_right faint double_ne _).trans_eq (by rw [size_mul_character])
  · exact (faint.pairs _ _).trans_eq (by rw [size_mul_character, size_mul_character])

/-- Balanced weights see two functions only less their means. -/
lemma pairing_centered (balanced : IsBalanced extra) (left right : G → ℂ) :
    weighedPairing extra left right 1 =
      weighedPairing extra (centered left) (centered right) 1 := by
  have split : ∀ function : G → ℂ, function = fun x =>
      (∑ y, function y) / Fintype.card G + centered function x := fun function => by
    funext x
    simp [centered]
  nth_rewrite 1 [split left, split right]
  rw [pairing_add_left, pairing_const_left balanced, zero_add, pairing_add_right,
    pairing_const_right balanced, zero_add]

/-- **Two functions of size one times any character**: what they have of it is lost. -/
theorem norm_shifted_pairing_le_share (balanced : IsBalanced extra)
    (faint : IsFaint extra norm wave overlap) (norm_nonneg : 0 ≤ norm) {left right : G → ℂ}
    (left_one : size left = 1) (right_one : size right = 1) (character : AddChar G ℂ) :
    ‖weighedPairing extra (fun x => left x * character x) (fun c => right c * character c) 1‖ ≤
      norm * (1 - ‖transform left character‖ * ‖transform right character‖ / Fintype.card G) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have sizes : ∀ function : G → ℂ, size function = 1 →
      size (centered fun x => function x * character x) ^ 2 =
        1 - ‖transform function character‖ ^ 2 / Fintype.card G := fun function one => by
    rw [size_centered_sq, size_mul_character, one, one_pow]
    rfl
  rw [pairing_centered balanced]
  refine (faint.pairs _ _).trans (mul_le_mul_of_nonneg_left ?_ norm_nonneg)
  have first := sizes left left_one
  have second := sizes right right_one
  set left_rest := size (centered fun x => left x * character x)
  set right_rest := size (centered fun x => right x * character x)
  have mean : left_rest * right_rest ≤ (left_rest ^ 2 + right_rest ^ 2) / 2 := by
    linarith [two_mul_le_add_sq left_rest right_rest]
  have shares : ‖transform left character‖ * ‖transform right character‖ / Fintype.card G ≤
      (‖transform left character‖ ^ 2 / Fintype.card G +
        ‖transform right character‖ ^ 2 / Fintype.card G) / 2 := by
    rw [← add_div, div_div, mul_comm (Fintype.card G : ℝ), ← div_div]
    refine div_le_div_of_nonneg_right ?_ card_pos.le
    linarith [two_mul_le_add_sq ‖transform left character‖ ‖transform right character‖]
  linarith

end Transformer.TwoBases.TablePrice
