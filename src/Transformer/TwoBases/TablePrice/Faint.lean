module

public import Transformer.TwoBases.TablePrice.Along
public import Transformer.TwoBases.TablePrice.Real

/-!
# Extra weights of the pairs that a unit hardly sees

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
The pairs get the weight `mean - extra pair`, with extra weights that are balanced over the lines
(`IsBalanced`).

* `meeting weight left right`: what two functions give the pairs with each answer, weighed.
* `IsFaint extra norm wave overlap`: seven bounds on what two functions, one function or one
  character get out of the extra weights. They are all about matrices of `|G|` rows and columns, and
  for a recorded split they are proved in `SplitFaint.lean`.
* `pairing_const_left`, `pairing_const_right`, `pairing_character`: balanced extra weights see
  nothing of a constant and of a character of the answer.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- What two functions give the pairs with one answer, each pair with its weight. -/
def meeting (weight : G × G → ℝ) (left right : G → ℂ) (answer : G) : ℂ :=
  ∑ x, weight (x, answer - x) * (left x * right (answer - x))

/-- **Extra weights that a unit hardly sees.** `norm` bounds what two functions get out of the
matrix of the extra weights, read by `x` and `c`, by `x` and the answer, or by `c` and the answer.
`wave` bounds what a character gets out of it, for each row on the mean. `overlap` bounds what two
functions give the answers together. -/
structure IsFaint (extra : G × G → ℝ) (norm wave overlap : ℝ) : Prop where
  /-- By `x` and `c`. -/
  pairs : ∀ left right : G → ℂ,
    ‖weighedPairing extra left right 1‖ ≤ norm * (size left * size right)
  /-- By `x` and the answer. -/
  left : ∀ left : G → ℂ, size (meeting extra left 1) ≤ norm * size left
  /-- By `c` and the answer. -/
  right : ∀ right : G → ℂ, size (meeting extra 1 right) ≤ norm * size right
  /-- A character of `x`, for each `c`. -/
  left_wave : ∀ character : AddChar G ℂ, character ≠ 0 →
    size (fun c => ∑ x, (extra (x, c) : ℂ) * character x) ≤ wave * √(Fintype.card G : ℝ)
  /-- A character of `c`, for each `x`. -/
  right_wave : ∀ character : AddChar G ℂ, character ≠ 0 →
    size (fun x => ∑ c, (extra (x, c) : ℂ) * character c) ≤ wave * √(Fintype.card G : ℝ)
  /-- A character of `x`, for each answer. -/
  answer_wave : ∀ character : AddChar G ℂ, character ≠ 0 →
    size (meeting extra character 1) ≤ wave * √(Fintype.card G : ℝ)
  /-- Two functions, for each answer. -/
  both : ∀ left right : G → ℂ,
    size (meeting extra left right) ≤ overlap * (size left * size right)

/-- A unit whose output has mean zero sees the meeting less its mean. -/
lemma norm_pairing_centered_le (weight : G × G → ℝ) (left right out : G → ℂ) :
    ‖weighedPairing weight left right (centered out)‖ ≤
      size (centered (meeting weight left right)) * size out := by
  have card_ne : (Fintype.card G : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have moved : weighedPairing weight left right (centered out) =
      ∑ answer, centered (meeting weight left right) answer * out answer := by
    rw [weighedPairing_eq_sum]
    change ∑ answer, meeting weight left right answer * centered out answer = _
    simp only [centered, mul_sub, sub_mul, sum_sub_distrib, ← sum_mul, ← mul_sum]
    ring
  have h := Transformer.Grokking.FlatSpectrum.norm_sum_star_mul_le univ
    (fun answer => star (centered (meeting weight left right) answer)) out
  simp only [star_star, norm_star] at h
  rw [moved]
  exact h

/-! ## Sums and multiples of functions -/

omit [AddCommGroup G] in
lemma size_add_le (first second : G → ℂ) :
    size (fun x => first x + second x) ≤ size first + size second := by
  have h := norm_add_le (WithLp.toLp 2 first : EuclideanSpace ℂ G) (WithLp.toLp 2 second)
  simpa only [EuclideanSpace.norm_eq, size, WithLp.ofLp_add, Pi.add_apply] using h

omit [AddCommGroup G] in
/-- A function times numbers of one absolute value. -/
lemma size_mul_of_norm {factor : G → ℂ} {value : ℝ} (value_nonneg : 0 ≤ value)
    (norm_eq : ∀ x, ‖factor x‖ = value) (function : G → ℂ) :
    size (fun x => factor x * function x) = value * size function := by
  simp only [size, norm_mul, norm_eq, mul_pow, ← mul_sum]
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq value_nonneg]

lemma size_mul_character (function : G → ℂ) (character : AddChar G ℂ) :
    size (fun x => function x * character x) = size function := by
  simp only [size, norm_mul, AddChar.norm_apply, mul_one]

lemma meeting_add_left (weight : G × G → ℝ) (first second right : G → ℂ) (answer : G) :
    meeting weight (fun x => first x + second x) right answer =
      meeting weight first right answer + meeting weight second right answer := by
  simp only [meeting, ← sum_add_distrib]
  exact sum_congr rfl fun x _ => by ring

lemma meeting_add_right (weight : G × G → ℝ) (left first second : G → ℂ) (answer : G) :
    meeting weight left (fun x => first x + second x) answer =
      meeting weight left first answer + meeting weight left second answer := by
  simp only [meeting, ← sum_add_distrib]
  exact sum_congr rfl fun x _ => by ring

omit [AddCommGroup G] in
/-- A function over its size has size one. -/
lemma size_unit {function : G → ℂ} (positive : 0 < size function) :
    size (fun x => (((size function)⁻¹ : ℝ) : ℂ) * function x) = 1 := by
  rw [size_mul_of_norm (value := (size function)⁻¹) (inv_pos.mpr positive).le fun _ => by
    rw [Complex.norm_real, Real.norm_of_nonneg (inv_pos.mpr positive).le],
    inv_mul_cancel₀ positive.ne']

/-- A character at a difference. -/
lemma character_sub (character : AddChar G ℂ) (x y : G) :
    character (x - y) = character x * conj (character y) := by
  rw [sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]

lemma character_mul_conj (character : AddChar G ℂ) (x : G) :
    character x * conj (character x) = 1 := by
  rw [Complex.mul_conj', AddChar.norm_apply, Complex.ofReal_one, one_pow]

omit [Fintype G] in
lemma norm_conj_character [Finite G] (character : AddChar G ℂ) (x : G) :
    ‖conj (character x)‖ = 1 := by
  rw [RCLike.norm_conj, AddChar.norm_apply]

/-! ## Balanced weights and constants -/

variable {extra : G × G → ℝ}

lemma pairing_add_left (weight : G × G → ℝ) (first second right out : G → ℂ) :
    weighedPairing weight (fun x => first x + second x) right out =
      weighedPairing weight first right out + weighedPairing weight second right out := by
  simp only [weighedPairing, ← sum_add_distrib]
  exact sum_congr rfl fun x _ => by ring

lemma pairing_add_right (weight : G × G → ℝ) (left first second out : G → ℂ) :
    weighedPairing weight left (fun x => first x + second x) out =
      weighedPairing weight left first out + weighedPairing weight left second out := by
  simp only [weighedPairing, ← sum_add_distrib]
  exact sum_congr rfl fun x _ => by ring

lemma pairing_const_left (balanced : IsBalanced extra) (value : ℂ) (right : G → ℂ) :
    weighedPairing extra (fun _ => value) right 1 = 0 := by
  rw [weighedPairing, Fintype.sum_prod_type_right]
  refine sum_eq_zero fun c _ => ?_
  simp only [Pi.one_apply, mul_one, ← sum_mul, ← Complex.ofReal_sum, balanced.1 c]
  simp

lemma pairing_const_right (balanced : IsBalanced extra) (left : G → ℂ) (value : ℂ) :
    weighedPairing extra left (fun _ => value) 1 = 0 := by
  rw [weighedPairing, Fintype.sum_prod_type]
  refine sum_eq_zero fun x _ => ?_
  simp only [Pi.one_apply, mul_one, ← sum_mul, ← Complex.ofReal_sum, balanced.2.1 x]
  simp

/-- A character of `x + c` gets nothing out of balanced weights. -/
lemma pairing_character (balanced : IsBalanced extra) (character : AddChar G ℂ) :
    weighedPairing extra character character 1 = 0 := by
  rw [weighedPairing_eq_sum]
  refine sum_eq_zero fun answer _ => ?_
  have term : ∀ x, (extra (x, answer - x) : ℂ) * (character x * character (answer - x)) =
      extra (x, answer - x) * character answer := fun x => by
    rw [← AddChar.map_add_eq_mul, add_sub_cancel]
  simp only [term, ← sum_mul, ← Complex.ofReal_sum, balanced.2.2 answer]
  simp

end Transformer.TwoBases.TablePrice
