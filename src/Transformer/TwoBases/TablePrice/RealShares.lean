module

public import Transformer.TwoBases.TablePrice.WavePart

/-!
# A real unit against weighed pairs, character by character

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
The pairs have the weight `mean - extra pair`.

* `transform_meeting`: the transform of a meeting is the pairing of the two functions times the
  character.
* `size_centered_meeting_sq_le`: so the square of what a unit gives the answers is a sum over the
  characters, and one more term for the extra weights alone.
* `size_meeting_le`: that term, for real functions near one character.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **The transform of a meeting.** -/
lemma transform_meeting (weight : G × G → ℝ) (left right : G → ℂ) (character : AddChar G ℂ) :
    transform (meeting weight left right) character =
      weighedPairing weight (fun x => left x * character x) (fun c => right c * character c) 1 := by
  rw [transform, weighedPairing_eq_sum]
  refine sum_congr rfl fun answer _ => ?_
  rw [Pi.one_apply, mul_one, meeting, sum_mul]
  refine sum_congr rfl fun x _ => ?_
  have h : character answer = character x * character (answer - x) := by
    rw [← AddChar.map_add_eq_mul, add_sub_cancel]
  rw [h]
  ring

/-- With one weight on all pairs the pairing falls apart. -/
lemma pairing_sub_const (mean : ℝ) (extra : G × G → ℝ) (left right : G → ℂ)
    (character : AddChar G ℂ) :
    weighedPairing (fun pair => mean - extra pair) (fun x => left x * character x)
        (fun c => right c * character c) 1 =
      mean * (transform left character * transform right character) -
        weighedPairing extra (fun x => left x * character x)
          (fun c => right c * character c) 1 := by
  rw [transform, transform, sum_mul_sum, weighedPairing, weighedPairing, Fintype.sum_prod_type,
    Fintype.sum_prod_type, mul_sum, ← sum_sub_distrib]
  refine sum_congr rfl fun x _ => ?_
  rw [mul_sum, ← sum_sub_distrib]
  refine sum_congr rfl fun c _ => ?_
  rw [Pi.one_apply]
  push_cast
  ring

/-- The share that two functions have of a character together. -/
noncomputable def share (left right : G → ℂ) (character : AddChar G ℂ) : ℝ :=
  ‖transform left character‖ * ‖transform right character‖ / Fintype.card G

lemma share_nonneg (left right : G → ℂ) (character : AddChar G ℂ) :
    0 ≤ share left right character := by
  unfold share
  positivity

/-- What two functions times a character get out of the extra weights. -/
noncomputable def extraPairing (extra : G × G → ℝ) (left right : G → ℂ)
    (character : AddChar G ℂ) : ℝ :=
  ‖weighedPairing extra (fun x => left x * character x) (fun c => right c * character c) 1‖

open Classical in
/-- **What a unit gives the answers, character by character.** -/
theorem size_centered_meeting_sq_le {mean : ℝ} (mean_nonneg : 0 ≤ mean) (extra : G × G → ℝ)
    (left right : G → ℂ) :
    size (centered (meeting (fun pair => mean - extra pair) left right)) ^ 2 ≤
      ∑ character ∈ univ.erase (0 : AddChar G ℂ), (mean ^ 2 * Fintype.card G *
          share left right character ^ 2 +
        2 * mean * (share left right character * extraPairing extra left right character)) +
        size (meeting extra left right) ^ 2 := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  set whole := meeting (fun pair => mean - extra pair) left right with whole_def
  have parseval := sum_norm_sq_transform (centered whole)
  have rest := sum_norm_sq_transform (meeting extra left right)
  have trivial : ‖transform (centered whole) 0‖ ^ 2 = 0 := by
    rw [transform_centered_zero]
    simp
  have same : ∀ character ∈ univ.erase (0 : AddChar G ℂ),
      ‖transform (centered whole) character‖ ^ 2 ≤ Fintype.card G * (mean ^ 2 * Fintype.card G *
          share left right character ^ 2 +
        2 * mean * (share left right character * extraPairing extra left right character)) +
          ‖transform (meeting extra left right) character‖ ^ 2 := fun character member => by
    have nontrivial := ne_of_mem_erase member
    have value : transform (centered whole) character =
        mean * (transform left character * transform right character) -
          weighedPairing extra (fun x => left x * character x)
            (fun c => right c * character c) 1 := by
      rw [← pairing_sub_const, ← transform_meeting, ← whole_def]
      simp only [transform, centered, sub_mul, sum_sub_distrib, ← mul_sum]
      rw [AddChar.sum_eq_zero_iff_ne_zero.mpr nontrivial, mul_zero, sub_zero]
    have product : Fintype.card G * share left right character =
        ‖transform left character‖ * ‖transform right character‖ := by
      rw [share]
      field_simp
    have triangle : ‖transform (centered whole) character‖ ≤
        mean * (Fintype.card G * share left right character) +
          extraPairing extra left right character := by
      rw [value, product]
      refine (norm_sub_le _ _).trans_eq ?_
      rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_of_nonneg mean_nonneg, extraPairing]
    refine (pow_le_pow_left₀ (norm_nonneg _) triangle 2).trans_eq ?_
    rw [transform_meeting, ← extraPairing]
    ring
  have total : (Fintype.card G : ℝ) * size (centered whole) ^ 2 ≤
      Fintype.card G * (∑ character ∈ univ.erase (0 : AddChar G ℂ), (mean ^ 2 * Fintype.card G *
          share left right character ^ 2 +
        2 * mean * (share left right character * extraPairing extra left right character)) +
        size (meeting extra left right) ^ 2) := by
    rw [← parseval, ← add_sum_erase _ _ (mem_univ (0 : AddChar G ℂ)), trivial, zero_add, mul_add,
      ← rest, mul_sum]
    refine (sum_le_sum same).trans ?_
    rw [sum_add_distrib]
    exact add_le_add le_rfl (sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _)
  exact le_of_mul_le_mul_left total card_pos

variable {extra : G × G → ℝ} {norm wave overlap : ℝ}

/-- **What two real functions near one character get out of the extra weights.** -/
theorem size_meeting_le (balanced : IsBalanced extra) (faint : IsFaint extra norm wave overlap)
    {left right : G → ℂ} (left_real : ∀ x, (left x).im = 0) (right_real : ∀ x, (right x).im = 0)
    {character : AddChar G ℂ} (other : -character ≠ character)
    (double_ne : character + character ≠ 0) :
    size (meeting extra left right) ≤
      2 * (‖transform left character‖ / Fintype.card G *
        (‖transform right character‖ / Fintype.card G) * (wave * √(Fintype.card G : ℝ))) +
      2 * (‖transform left character‖ / Fintype.card G * (norm * size (beside right character))) +
      2 * (‖transform right character‖ / Fintype.card G * (norm * size (beside left character))) +
      overlap * (size (beside left character) * size (beside right character)) := by
  have opposite_double : -character + -character ≠ 0 := by
    rw [← neg_add]
    exact neg_ne_zero.mpr double_ne
  have left_neg : ‖transform left (-character)‖ = ‖transform left character‖ := by
    rw [transform_neg_of_real left_real, RCLike.norm_conj]
  have right_neg : ‖transform right (-character)‖ = ‖transform right character‖ := by
    rw [transform_neg_of_real right_real, RCLike.norm_conj]
  have first := meeting_along_opposite faint left right double_ne
  have second := meeting_along_opposite faint left right opposite_double
  rw [neg_neg, left_neg] at second
  rw [right_neg] at first
  have third := meeting_along_left faint left (beside right character) character
  have fourth := meeting_along_left faint left (beside right character) (-character)
  rw [left_neg] at fourth
  have fifth := meeting_along_right faint (beside left character) right character
  have sixth := meeting_along_right faint (beside left character) right (-character)
  rw [right_neg] at sixth
  have last := faint.both (beside left character) (beside right character)
  have split : meeting extra left right = fun answer =>
      ((((((meeting extra (along left character) (along right (-character)) answer +
        meeting extra (along left (-character)) (along right character) answer) +
        meeting extra (along left character) (beside right character) answer) +
        meeting extra (along left (-character)) (beside right character) answer) +
        meeting extra (beside left character) (along right character) answer) +
        meeting extra (beside left character) (along right (-character)) answer) +
        meeting extra (beside left character) (beside right character) answer) := by
    funext answer
    have left_split : left = fun x => (along left character x + along left (-character) x) +
        beside left character x := funext fun x => eq_add_beside left other x
    have right_split : right = fun x => (along right character x + along right (-character) x) +
        beside right character x := funext fun x => eq_add_beside right other x
    conv_lhs => rw [left_split, right_split]
    rw [meeting_add_left, meeting_add_left, meeting_add_right, meeting_add_right,
      meeting_add_right, meeting_add_right, meeting_add_right, meeting_add_right,
      meeting_along_same balanced, meeting_along_same balanced]
    ring
  rw [split]
  refine (size_add_le _ _).trans ?_
  refine (add_le_add ((size_add_le _ _).trans (add_le_add ((size_add_le _ _).trans (add_le_add
    ((size_add_le _ _).trans (add_le_add ((size_add_le _ _).trans (add_le_add
      ((size_add_le _ _).trans (add_le_add first second)) third)) fourth)) fifth)) sixth))
        last).trans ?_
  linarith

end Transformer.TwoBases.TablePrice
