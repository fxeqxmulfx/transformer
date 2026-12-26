module

public import Transformer.CapriMilli.V3.BlindGuessAnswers

/-!
# How much the checkpoint believes in the answer `1`

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, for the checkpoint of
`BlindGuess`. `BlindLossCurve` needs two bounds for the questions with `c = 0`:

* `shareOfOne_le`: the checkpoint gives the candidate `1` at most the probability `1 / 96`.
* `bend_le`, `sum_bend_neg`: so what a higher score of `1` costs where `1` is wrong is less than
  what it gains where `1` is right.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open TwoBases.Standstill

attribute [local instance] fact97

variable {activationBound : ℝ}

/-- The probability that the checkpoint gives the candidate `1`, for `c = 0`. -/
noncomputable def shareOfOne (activationBound : ℝ) (numerator : ZMod 97) : ℝ :=
  Real.exp (baseScore activationBound numerator 0 1) /
    ∑ other, Real.exp (baseScore activationBound numerator 0 other)

/-- It is at most `1 / 96`: for `a = 0` the number `0` leads, and otherwise `1` has the least score
of the 96 numbers that are not `0`. -/
lemma shareOfOne_le (bound_pos : 0 < activationBound) (numerator : ZMod 97) :
    shareOfOne activationBound numerator ≤ 1 / 96 := by
  have one_ne : (1 : ZMod 97) ≠ 0 := by decide
  have total_pos : 0 < ∑ other, Real.exp (baseScore activationBound numerator 0 other) :=
    sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty
  rw [shareOfOne, div_le_div_iff₀ total_pos (by norm_num), one_mul]
  by_cases zero : numerator = 0
  · subst zero
    have leads := baseScore_zero bound_pos one_ne
    have large : (96 : ℝ) ≤ Real.exp (89 / 10) := by
      have power : Real.exp (89 / 10) ≥ Real.exp 1 ^ 8 := by
        rw [← Real.exp_natCast_mul]
        exact Real.exp_le_exp.2 (by norm_num)
      refine le_trans ?_ power
      exact le_trans (by norm_num : (96 : ℝ) ≤ 2 ^ 8)
        (pow_le_pow_left₀ (by norm_num) (by linarith [Real.add_one_le_exp 1]) 8)
    calc _ ≤ Real.exp (baseScore activationBound 0 0 1) * Real.exp (89 / 10) :=
          mul_le_mul_of_nonneg_left large (Real.exp_pos _).le
      _ = Real.exp (baseScore activationBound 0 0 1 + 89 / 10) := (Real.exp_add _ _).symm
      _ ≤ Real.exp (baseScore activationBound 0 0 0) := Real.exp_le_exp.2 leads
      _ ≤ _ := single_le_sum (f := fun other => Real.exp (baseScore activationBound 0 0 other))
          (fun _ _ => (Real.exp_pos _).le) (mem_univ 0)
  · have least (other : ZMod 97) (member : other ∈ univ.erase (0 : ZMod 97)) :
        Real.exp (baseScore activationBound numerator 0 1) ≤
          Real.exp (baseScore activationBound numerator 0 other) := by
      have nonzero := ne_of_mem_erase member
      have order : (1 : ℝ) ≤ other.val := by
        exact_mod_cast Nat.one_le_iff_ne_zero.2 fun none =>
          nonzero ((ZMod.val_eq_zero other).1 none)
      have first : ((1 : ZMod 97).val : ℝ) = 1 := by
        rw [show (1 : ZMod 97).val = 1 by decide, Nat.cast_one]
      refine Real.exp_le_exp.2 ?_
      rw [baseScore_nonzero bound_pos zero, baseScore_nonzero bound_pos zero, ite_eq_right one_ne,
        ite_eq_right nonzero]
      have tilts := mul_le_mul_of_nonneg_left (show guessRow 1 (.inr .tilt) ≤
        guessRow other (.inr .tilt) by simp only [guessRow, first]; linarith)
          (tilt_mem 0).1.le
      simp only [guessRow, one_ne, nonzero, one_ne.symm, ite_false, zero_mul, add_zero] at tilts ⊢
      linarith
    have each := card_nsmul_le_sum (univ.erase (0 : ZMod 97)) _ _ least
    rw [nsmul_eq_mul, card_others] at each
    rw [mul_comm]
    exact each.trans (sum_le_univ_sum_of_nonneg fun _ => (Real.exp_pos _).le)

/-- The bend of the loss, question by question, is at most this, and it adds up to less than `0`. -/
lemma sum_bend_neg : ∑ question : Question, (if question.2 = 0 then (1 : ℝ) else 0) *
    ((isOne question.1.1 + isOne (question.1.2 : ZMod 97)) / 96 -
      (4 - 1 / 48) * (isOne question.1.1 * isOne (question.1.2 : ZMod 97))) < 0 := by
  have first : ∑ number : ZMod 97, isOne number = 1 := by simp [isOne]
  have second : ∑ number : (ZMod 97)ˣ, isOne (number : ZMod 97) = 1 := by
    simp [isOne, Units.val_eq_one]
  have third : ∑ number : ZMod 97, (if number = 0 then (1 : ℝ) else 0) = 1 := by simp
  have row (numerator : ZMod 97) : ∑ denominator : (ZMod 97)ˣ, ((isOne numerator +
      isOne (denominator : ZMod 97)) / 96 - (4 - 1 / 48) * (isOne numerator *
        isOne (denominator : ZMod 97))) =
      (96 * isOne numerator + 1) / 96 - (4 - 1 / 48) * isOne numerator := by
    rw [sum_sub_distrib, ← sum_div, sum_add_distrib, second, ← mul_sum, ← mul_sum, second,
      sum_const, card_univ, card_units, nsmul_eq_mul]
    push_cast
    ring
  rw [sum_question]
  simp only [← sum_mul, third, one_mul, row]
  rw [sum_sub_distrib, ← sum_div, sum_add_distrib, ← mul_sum, ← mul_sum, first, sum_const,
    card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

/-- For `c = 0` the loss of a question bends by at most the term of `sum_bend_neg`. -/
lemma bend_le (bound_pos : 0 < activationBound) {question : Question} (zero : question.2 = 0) :
    (isOne question.1.1 + isOne (question.1.2 : ZMod 97)) ^ 2 *
        (shareOfOne activationBound question.1.1 - isOne (answer question)) ≤
      (isOne question.1.1 + isOne (question.1.2 : ZMod 97)) / 96 -
        (4 - 1 / 48) * (isOne question.1.1 * isOne (question.1.2 : ZMod 97)) := by
  have share := shareOfOne_le bound_pos question.1.1
  have right_nonneg : 0 ≤ isOne (answer question) := by
    unfold isOne
    split_ifs <;> norm_num
  by_cases first : question.1.1 = 1 <;> by_cases second : (question.1.2 : ZMod 97) = 1
  · have right : isOne (answer question) = 1 := by simp [isOne, answer, zero, first, second]
    rw [right]
    simp only [isOne, first, second, ite_true] at share ⊢
    linarith
  all_goals
    simp only [isOne, first, second, ite_true, ite_false] at right_nonneg share ⊢
    linarith

end Transformer.CapriMilli.V3
