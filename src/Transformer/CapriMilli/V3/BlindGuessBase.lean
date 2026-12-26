module

public import Transformer.CapriMilli.V3.BlindGuessScores

/-!
# What the checkpoint with the standstill's answers says of each candidate

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for `guessPoint` of
`BlindGuess`: bounds of its scores `baseScore`.

* `baseScore_zero`: when `a = 0` the number `c` leads every other candidate by `89 / 10` or more.
* `baseScore_nonzero`, `marks_le`: when `a ≠ 0` the score of `c` is `-3 / 2`, and that of the others
  `0`, both but for marks of at most `6 / 10000`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Capri (rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open TwoBases.Standstill

attribute [local instance] fact97

variable {activationBound : ℝ}

lemma erased_sq : erased ^ 2 = 98 := by
  have scale := writeScale_sq trainedShape
  have layers : ((trainedShape.layers : ℕ) : ℝ) = 4 := by norm_num [trainedShape]
  have passes : ((trainedShape.passes : ℕ) : ℝ) = 1 := by norm_num [trainedShape]
  rw [layers, passes] at scale
  have positive := writeScale_pos trainedShape
  rw [erased, div_pow, div_eq_iff (by positivity)]
  linarith

lemma eraser_pos (bound_pos : 0 < activationBound) : 0 < eraser activationBound := by
  have unit := boundedSilu_pos bound_pos one_pos
  have scale := writeScale_pos trainedShape
  have root : 0 < rowEps / (1 - erased ^ 2 / 128) :=
    div_pos rowEps_pos (by rw [erased_sq]; norm_num)
  unfold eraser
  unfold erased at root ⊢
  positivity

/-- **When `a ≠ 0` block `1` takes `erased` from the channel of `c`, and nothing else.** -/
lemma eraseWrite_nonzero (bound_pos : 0 < activationBound) (summand candidate : ZMod 97) :
    eraseWrite activationBound (fun number => (if number = summand then 1 else 0) - 0)
      (guessChannels (.inl candidate)) = if candidate = summand then -erased else 0 := by
  have single : (Sum.elim (fun number => boundedSilu activationBound
      ((if number = summand then 1 else 0) - 0) * -eraser activationBound) 0 : GuessPlace → ℝ) =
        Pi.single (.inl summand) (-(√(rowEps / (1 - erased ^ 2 / 128)) * erased)) := by
    have unit := (boundedSilu_pos bound_pos one_pos).ne'
    funext place
    rcases place with number | mark
    · by_cases same : number = summand
      · subst same
        rw [Sum.elim_inl, ite_eq_left rfl, sub_zero, Pi.single_eq_same, eraser]
        field_simp
      · rw [Pi.single_eq_of_ne fun equal => same (Sum.inl_injective equal), Sum.elim_inl,
          ite_eq_right same, sub_zero, boundedSilu_zero, zero_mul]
    · rw [Pi.single_eq_of_ne Sum.inr_ne_inl, Sum.elim_inr, Pi.zero_apply]
  have room : 0 < 1 - erased ^ 2 / 128 := by rw [erased_sq]; norm_num
  have ratio : 0 < rowEps / (1 - erased ^ 2 / 128) := div_pos rowEps_pos room
  have back : squash rowEps 128 (√(rowEps / (1 - erased ^ 2 / 128)) * erased) = erased := by
    have radicand : rowEps + (√(rowEps / (1 - erased ^ 2 / 128)) * erased) ^ 2 / 128 =
        rowEps / (1 - erased ^ 2 / 128) := by
      rw [mul_pow, Real.sq_sqrt ratio.le, erased_sq]
      ring
    rw [squash, radicand, mul_div_cancel_left₀ _ (Real.sqrt_pos.2 ratio).ne']
  rw [eraseWrite, single, rmsNorm_single, card_channel_trained, spread_apply]
  push_cast
  rw [squash_neg, back]
  by_cases same : candidate = summand
  · rw [same, Pi.single_eq_same, ite_eq_left rfl]
  · rw [Pi.single_eq_of_ne fun equal => same (Sum.inl_injective equal), ite_eq_right same]

/-- **When `a = 0` block `1` lifts `c` at least as much as any other number.** -/
lemma eraseWrite_zero_le (bound_pos : 0 < activationBound) (summand candidate : ZMod 97) :
    eraseWrite activationBound (fun number => (if number = summand then 1 else 0) - 2)
        (guessChannels (.inl candidate)) ≤
      eraseWrite activationBound (fun number => (if number = summand then 1 else 0) - 2)
        (guessChannels (.inl summand)) := by
  have order := (boundedSilu_neg_one_le bound_pos).1
  have positive := eraser_pos bound_pos
  simp only [eraseWrite, Landscape.Neural.rmsNorm, spread_apply, Sum.elim_inl, ite_true]
  refine div_le_div_of_nonneg_right ?_ (Real.sqrt_nonneg _)
  by_cases same : candidate = summand
  · simp [same]
  · rw [ite_eq_right same, show (0 : ℝ) - 2 = -2 by norm_num,
      show (1 : ℝ) - 2 = -1 by norm_num]
    nlinarith

lemma tilt_mem (number : ZMod 97) : 0 < guessRow number (.inr .tilt) ∧
    guessRow number (.inr .tilt) ≤ 97 / 10000 := by
  have small : (number.val : ℝ) + 1 ≤ 97 := by exact_mod_cast ZMod.val_lt number
  have nonneg : (0 : ℝ) ≤ number.val := Nat.cast_nonneg _
  constructor <;> simp only [guessRow] <;> linarith

/-- What the marks add to a score is small. -/
lemma marks_le (summand candidate : ZMod 97) :
    -(1 / 5000) ≤ guessRow summand (.inr .flag) * guessRow candidate (.inr .flag) +
        guessRow summand (.inr .tilt) * guessRow candidate (.inr .tilt) +
          guessRow summand (.inr .one) * guessRow candidate (.inr .one) ∧
      guessRow summand (.inr .flag) * guessRow candidate (.inr .flag) +
        guessRow summand (.inr .tilt) * guessRow candidate (.inr .tilt) +
          guessRow summand (.inr .one) * guessRow candidate (.inr .one) ≤ 6 / 10000 ∧
      (candidate ≠ summand → guessRow summand (.inr .flag) * guessRow candidate (.inr .flag) +
        guessRow summand (.inr .tilt) * guessRow candidate (.inr .tilt) +
          guessRow summand (.inr .one) * guessRow candidate (.inr .one) ≤ 1 / 5000) := by
  obtain ⟨first_pos, first_le⟩ := tilt_mem summand
  obtain ⟨second_pos, second_le⟩ := tilt_mem candidate
  have product_pos := mul_pos first_pos second_pos
  have product_le := mul_le_mul first_le second_le second_pos.le (by norm_num)
  generalize guessRow summand (.inr .tilt) * guessRow candidate (.inr .tilt) = tilts at *
  refine ⟨?_, ?_, fun apart => ?_⟩
  · simp only [guessRow]
    split_ifs <;> linarith
  · simp only [guessRow]
    split_ifs <;> linarith
  · by_cases zero : summand = 0
    · have other : candidate ≠ 0 := fun same => apart (same.trans zero.symm)
      simp only [guessRow, zero, other, ite_true, ite_false]
      split_ifs <;> linarith
    · by_cases one : summand = 1
      · have other : candidate ≠ 1 := fun same => apart (same.trans one.symm)
        simp only [guessRow, zero, other, ite_false]
        split_ifs <;> linarith
      · simp only [guessRow, zero, one, ite_false]
        split_ifs <;> linarith

/-- **When `a = 0` the number `c` leads by `89 / 10` or more.** -/
lemma baseScore_zero (bound_pos : 0 < activationBound) {summand candidate : ZMod 97}
    (other : candidate ≠ summand) : baseScore activationBound 0 summand candidate + 89 / 10 ≤
      baseScore activationBound 0 summand summand := by
  have lifted := mul_le_mul_of_nonneg_left (eraseWrite_zero_le bound_pos summand candidate)
    (writeScale_pos trainedShape).le
  have above := (marks_le summand candidate).2.1
  have below := (marks_le summand summand).1
  simp only [baseScore, other, ite_true, ite_false]
  linarith

/-- When `a ≠ 0` the score of `c` is negative, and those of the others are nearly `0`. -/
lemma baseScore_nonzero (bound_pos : 0 < activationBound) {numerator : ZMod 97}
    (nonzero : numerator ≠ 0) (summand candidate : ZMod 97) :
    baseScore activationBound numerator summand candidate =
      (if candidate = summand then -(3 / 2) else 0) +
        (guessRow summand (.inr .flag) * guessRow candidate (.inr .flag) +
          guessRow summand (.inr .tilt) * guessRow candidate (.inr .tilt) +
            guessRow summand (.inr .one) * guessRow candidate (.inr .one)) := by
  have scale := (writeScale_pos trainedShape).ne'
  have whole : writeScale trainedShape * erased = 7 / 2 := by
    rw [erased]
    field_simp
  simp only [baseScore, nonzero, ite_false, eraseWrite_nonzero bound_pos]
  split_ifs
  · linear_combination -3 * whole
  · ring

end Transformer.CapriMilli.V3
