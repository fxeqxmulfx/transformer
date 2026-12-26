module

public import Transformer.TwoBases.Standstill.Defs

/-!
# The score of the standstill is the best without one of the three numbers

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, and
`experiments/capri_milli_v3/README.md`: "the answer is c when a = 0, and guesses one of the 96 other
answers elsewhere: 1/97 + 96/97 · 1/96 = 2/97".

A reply is any choice of an answer for each question. Of the 903,264 questions

* a reply that does not read `a`, and one that does not read `c`, answers exactly 9,312 right, which
  is 1/97, whatever it says (`card_right_without_numerator`, `card_right_without_summand`);
* a reply that does not read `b` answers at most 18,624 right, which is 2/97
  (`card_right_without_denominator_le`), and it answers so many exactly if it says `c` for `a = 0`
  and never says `c` for `a ≠ 0` (`card_right_without_denominator_eq_iff`);
* an answer drawn from the probabilities `guess` is right with the probability 2/97 in the mean
  (`mean_guess_answer`).

Every reply here leaves one number unread. Scores that add up what each two of the three numbers
tell can have many more right answers (`exists_ranks_half_near_floor` in `Ranking`).
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question Pair answer card_question card_pair
  fact97)

attribute [local instance] fact97

/-- The number of right answers is the sum of the labels at the replies. -/
lemma card_right_eq_sum (reply : Question → ZMod 97) :
    (#{question | reply question = answer question} : ℝ) =
      ∑ question, label question (reply question) := by
  exact (sum_boole _ _).symm

/-- **Without `c` a reply is right on 1/97 of the questions**, whatever it says of `a` and `b`. -/
theorem card_right_without_summand (reply : Pair → ZMod 97) :
    #{question : Question | reply question.1 = answer question} = 9312 := by
  have count := card_right_eq_sum fun question => reply question.1
  rw [Fintype.sum_prod_type] at count
  simp only [sum_label_summand, sum_const, card_univ, card_pair, nsmul_eq_mul, mul_one] at count
  exact_mod_cast count

/-- **Without `a` a reply is right on 1/97 of the questions**, whatever it says of `b` and `c`. -/
theorem card_right_without_numerator (reply : (ZMod 97)ˣ → ZMod 97 → ZMod 97) :
    #{question : Question | reply question.1.2 question.2 = answer question} = 9312 := by
  have count := card_right_eq_sum fun question => reply question.1.2 question.2
  have rows (denominator : (ZMod 97)ˣ) : ∑ numerator : ZMod 97, ∑ summand,
      label ((numerator, denominator), summand) (reply denominator summand) = 97 := by
    rw [sum_comm, sum_congr rfl fun summand _ => sum_label_numerator denominator
      summand _, sum_const, card_univ, ZMod.card]
    norm_num
  rw [sum_question, sum_comm, sum_congr rfl fun denominator _ => rows denominator, sum_const,
    card_univ, card_units] at count
  exact_mod_cast count.trans (by norm_num : 96 • (97 : ℝ) = 9312)

/-- The right answers of a reply that does not read `b`, for one `a` and one `c`. -/
lemma card_right_without_denominator (reply : ZMod 97 → ZMod 97 → ZMod 97) :
    (#{question : Question | reply question.1.1 question.2 = answer question} : ℝ) =
      ∑ numerator, ∑ summand,
        96 * guess ((numerator, 1), summand) (reply numerator summand) := by
  refine (card_right_eq_sum fun question : Question => reply question.1.1 question.2).trans ?_
  rw [sum_question]
  refine sum_congr rfl fun numerator _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun summand _ =>
    sum_label_denominator numerator summand (reply numerator summand)

/-- What a reply can have right for one `a` and `c`: all 96 questions when `a = 0`, and one of the
96 otherwise. -/
lemma guess_le (numerator summand candidate : ZMod 97) :
    96 * guess ((numerator, 1), summand) candidate ≤ if numerator = 0 then 96 else 1 := by
  by_cases zero : numerator = 0 <;> by_cases same : candidate = summand <;>
    simp [guess, zero, same]

lemma sum_guess_bound : ∑ numerator : ZMod 97, ∑ _summand : ZMod 97,
    (if numerator = 0 then (96 : ℝ) else 1) = 18624 := by
  simp only [sum_const, card_univ, ZMod.card, nsmul_eq_mul]
  rw [← mul_sum, ← add_sum_erase univ _ (mem_univ (0 : ZMod 97)), ite_eq_left rfl,
    sum_congr rfl fun numerator member => ite_eq_right (ne_of_mem_erase member), sum_const,
    card_erase_of_mem (mem_univ _), card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

/-- **Without `b` a reply is right on at most 2/97 of the questions**: 18,624 of 903,264. -/
theorem card_right_without_denominator_le (reply : ZMod 97 → ZMod 97 → ZMod 97) :
    #{question : Question | reply question.1.1 question.2 = answer question} ≤ 18624 := by
  have count := card_right_without_denominator reply
  have bound := sum_le_sum fun numerator (_ : numerator ∈ univ) =>
    sum_le_sum fun summand (_ : summand ∈ univ) =>
      guess_le numerator summand (reply numerator summand)
  rw [sum_guess_bound, ← count] at bound
  exact_mod_cast bound

/-- **The best replies without `b` are those of the standstill**: `c` when `a = 0`, and anything but
`c` otherwise. -/
theorem card_right_without_denominator_eq_iff (reply : ZMod 97 → ZMod 97 → ZMod 97) :
    #{question : Question | reply question.1.1 question.2 = answer question} = 18624 ↔
      ∀ numerator summand, reply numerator summand = summand ↔ numerator = 0 := by
  have count := card_right_without_denominator reply
  have each (numerator summand : ZMod 97) :
      96 * guess ((numerator, 1), summand) (reply numerator summand) =
        (if numerator = 0 then 96 else 1) ↔
          (reply numerator summand = summand ↔ numerator = 0) := by
    by_cases zero : numerator = 0 <;> by_cases same : reply numerator summand = summand <;>
      simp [guess, zero, same]
  have reached : (#{question : Question | reply question.1.1 question.2 = answer question} : ℝ) =
      18624 ↔ ∀ numerator summand, 96 * guess ((numerator, 1), summand)
        (reply numerator summand) = if numerator = 0 then 96 else 1 := by
    rw [count, ← sum_guess_bound, sum_eq_sum_iff_of_le fun numerator _ =>
      sum_le_sum fun summand _ => guess_le numerator summand _]
    simp only [mem_univ, true_implies]
    refine forall_congr' fun numerator => ?_
    rw [sum_eq_sum_iff_of_le fun summand _ => guess_le numerator summand _]
    simp only [mem_univ, true_implies]
  rw [← Nat.cast_inj (R := ℝ), Nat.cast_ofNat, reached]
  exact forall₂_congr fun numerator summand => each numerator summand

/-- The answer of the standstill: `c` when `a = 0`, and `c + 1` otherwise. -/
example : #{question : Question | (if question.1.1 = 0 then question.2 else question.2 + 1) =
    answer question} = 18624 :=
  (card_right_without_denominator_eq_iff fun numerator summand =>
    if numerator = 0 then summand else summand + 1).2 fun numerator summand => by
      by_cases zero : numerator = 0 <;> simp [zero]

/-- **An answer drawn from the guess is right with the probability 2/97 in the mean.** -/
theorem mean_guess_answer :
    (∑ question, guess question (answer question)) / Fintype.card Question = 2 / 97 := by
  have single (question : Question) : guess question (answer question) =
      if question.1.1 = 0 then 1 else 1 / 96 := by
    by_cases zero : question.1.1 = 0
    · simp [guess, answer, zero]
    · have other : answer question ≠ question.2 := by simp [answer, zero]
      simp [guess, zero, other]
  rw [sum_congr rfl fun question _ => single question, sum_by_numerator, card_question]
  norm_num

end Transformer.TwoBases.Standstill
