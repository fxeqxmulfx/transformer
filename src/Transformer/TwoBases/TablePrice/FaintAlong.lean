module

public import Transformer.TwoBases.TablePrice.Faint

/-!
# The part of a function along a character, against extra weights

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
A real function has the same share along a character and along the opposite one. `beside` is what is
left of it without both.

* `size_beside_sq`: the squares of the three parts of a real function add up.
* `meeting_along_left`, `meeting_along_right`, `meeting_along_same`, `meeting_along_opposite`:
  what the parts along a character give the answers out of extra weights that are balanced and
  hardly seen (`IsFaint`).
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- What is left of a function without its parts along a character and along the opposite one. -/
noncomputable def beside (function : G → ℂ) (character : AddChar G ℂ) : G → ℂ :=
  across (across function character) (-character)

lemma transform_across_neg {function : G → ℂ} {character : AddChar G ℂ}
    (other : -character ≠ character) :
    transform (across function character) (-character) = transform function (-character) := by
  classical
  rw [transform_across, ite_eq_right other]

/-- **The three parts of a function.** -/
lemma eq_add_beside (function : G → ℂ) {character : AddChar G ℂ}
    (other : -character ≠ character) (x : G) :
    function x = along function character x + along function (-character) x +
      beside function character x := by
  have rest := transform_across_neg (function := function) other
  simp only [beside, across, along] at rest ⊢
  rw [rest]
  ring

/-- **The squares of the parts of a real function.** -/
lemma size_beside_sq {function : G → ℂ} (real : ∀ x, (function x).im = 0)
    {character : AddChar G ℂ} (other : -character ≠ character) :
    size (beside function character) ^ 2 =
      size function ^ 2 - 2 * (‖transform function character‖ ^ 2 / Fintype.card G) := by
  have first := size_across_sq function character
  have second := size_across_sq (across function character) (-character)
  rw [transform_across_neg other, transform_neg_of_real real, RCLike.norm_conj] at second
  rw [beside]
  linarith

/-! ## The part along a character -/

variable {extra : G × G → ℝ} {norm wave overlap : ℝ}

/-- The left function along a character. -/
lemma meeting_along_left (faint : IsFaint extra norm wave overlap) (left right : G → ℂ)
    (character : AddChar G ℂ) : size (meeting extra (along left character) right) ≤
      ‖transform left character‖ / Fintype.card G * (norm * size right) := by
  have value : meeting extra (along left character) right = fun answer =>
      (transform left character / Fintype.card G * conj (character answer)) *
        meeting extra 1 (fun c => right c * character c) answer := by
    funext answer
    simp only [meeting, mul_sum]
    refine sum_congr rfl fun x _ => ?_
    have one := character_mul_conj character answer
    rw [along, character_sub, Pi.one_apply]
    linear_combination -(extra (x, answer - x) : ℂ) * (transform left character /
      Fintype.card G * conj (character x) * right (answer - x)) * one
  rw [value, size_mul_of_norm (value := ‖transform left character‖ / Fintype.card G)
    (by positivity) fun answer => by
      rw [norm_mul, norm_div, Complex.norm_natCast, norm_conj_character, mul_one]]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  exact (faint.right _).trans_eq (by rw [size_mul_character])

/-- The right function along a character. -/
lemma meeting_along_right (faint : IsFaint extra norm wave overlap) (left right : G → ℂ)
    (character : AddChar G ℂ) : size (meeting extra left (along right character)) ≤
      ‖transform right character‖ / Fintype.card G * (norm * size left) := by
  have value : meeting extra left (along right character) = fun answer =>
      (transform right character / Fintype.card G * conj (character answer)) *
        meeting extra (fun x => left x * character x) 1 answer := by
    funext answer
    simp only [meeting, mul_sum]
    refine sum_congr rfl fun x _ => ?_
    rw [along, character_sub, map_mul, Complex.conj_conj, Pi.one_apply]
    ring
  rw [value, size_mul_of_norm (value := ‖transform right character‖ / Fintype.card G)
    (by positivity) fun answer => by
      rw [norm_mul, norm_div, Complex.norm_natCast, norm_conj_character, mul_one]]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  exact (faint.left _).trans_eq (by rw [size_mul_character])

/-- Both functions along one character get nothing out of balanced weights. -/
lemma meeting_along_same (balanced : IsBalanced extra) (left right : G → ℂ)
    (character : AddChar G ℂ) (answer : G) :
    meeting extra (along left character) (along right character) answer = 0 := by
  have term : ∀ x, (extra (x, answer - x) : ℂ) *
      (along left character x * along right character (answer - x)) = extra (x, answer - x) *
        (transform left character / Fintype.card G * (transform right character /
          Fintype.card G) * conj (character answer)) := fun x => by
    have one := character_mul_conj character x
    rw [along, along, character_sub, map_mul, Complex.conj_conj]
    linear_combination (extra (x, answer - x) : ℂ) * (transform left character / Fintype.card G *
      (transform right character / Fintype.card G) * conj (character answer)) * one
  rw [meeting, sum_congr rfl fun x _ => term x, ← sum_mul, ← Complex.ofReal_sum,
    balanced.2.2 answer]
  simp

/-- One function along a character and the other along the opposite one. -/
lemma meeting_along_opposite (faint : IsFaint extra norm wave overlap) (left right : G → ℂ)
    {character : AddChar G ℂ} (double_ne : character + character ≠ 0) :
    size (meeting extra (along left character) (along right (-character))) ≤
      ‖transform left character‖ / Fintype.card G *
        (‖transform right (-character)‖ / Fintype.card G) * (wave * √(Fintype.card G : ℝ)) := by
  have value : meeting extra (along left character) (along right (-character)) = fun answer =>
      (transform left character / Fintype.card G * (transform right (-character) /
        Fintype.card G) * character answer) *
          meeting extra (-(character + character) : AddChar G ℂ) 1 answer := by
    funext answer
    simp only [meeting, mul_sum]
    refine sum_congr rfl fun x _ => ?_
    rw [along, along, AddChar.neg_apply, AddChar.neg_apply, AddChar.map_neg_eq_conj,
      AddChar.map_neg_eq_conj, Complex.conj_conj, character_sub, AddChar.add_apply, map_mul,
      Pi.one_apply]
    ring
  rw [value, size_mul_of_norm (value := ‖transform left character‖ / Fintype.card G *
    (‖transform right (-character)‖ / Fintype.card G)) (by positivity) fun answer => by
      rw [norm_mul, norm_mul, norm_div, norm_div, Complex.norm_natCast, AddChar.norm_apply,
        mul_one]]
  exact mul_le_mul_of_nonneg_left (faint.answer_wave _ (neg_ne_zero.mpr double_ne))
    (by positivity)

end Transformer.TwoBases.TablePrice
