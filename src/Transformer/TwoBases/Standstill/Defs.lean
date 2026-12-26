module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs

/-!
# What `a / b + c` looks like to a network that never uses `a`, `b` and `c` together

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*. The score stays near 2/97,
which is what `q = c` for `a = 0` and a guess elsewhere gives.

* `guess`: the probabilities of that answer. For `a = 0` it is `c`, and for `a ≠ 0` it is each of
  the 96 numbers other than `c` with the probability `1 / 96`. This is the mean of the right answers
  over `b` (`guess_eq_mean`), so it is all that `a` and `c` tell.
* `missed`: the labels without the guess. It is a table of `a`, `b`, `c` and the candidate, and it
  adds up to `0` over each of the four, with the other three held (`sum_missed_denominator` and the
  three that follow). So no two of the three numbers show anything of it.

`Signal` measures what some scores hold of `missed`.

All 903,264 questions count alike here. A random half of them has these sums only nearly.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question answer fact97)

attribute [local instance] fact97

/-- The label: `1` at the right answer and `0` elsewhere. -/
def label (question : Question) (candidate : ZMod 97) : ℝ :=
  if candidate = answer question then 1 else 0

/-- **The answer of the standstill**, as probabilities: `c` when `a = 0`, and otherwise each of the
96 other numbers alike. -/
noncomputable def guess (question : Question) (candidate : ZMod 97) : ℝ :=
  if question.1.1 = 0 then if candidate = question.2 then 1 else 0
  else if candidate = question.2 then 0 else 1 / 96

/-- What the guess misses of the labels. -/
noncomputable def missed (question : Question) (candidate : ZMod 97) : ℝ :=
  label question candidate - guess question candidate

lemma card_units : Fintype.card (ZMod 97)ˣ = 96 := by
  rw [ZMod.card_units_eq_totient, Nat.totient_prime (by decide)]

/-- One number and 96 others. -/
lemma sum_ite_card (place : ZMod 97) (value other : ℝ) :
    ∑ candidate, (if candidate = place then value else other) = value + 96 * other := by
  rw [← add_sum_erase univ _ (mem_univ place), ite_eq_left rfl,
    sum_congr rfl fun candidate member => ite_eq_right (ne_of_mem_erase member), sum_const,
    card_erase_of_mem (mem_univ _), card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

/-- Over the candidates the labels of a question add up to `1`. -/
lemma sum_label_candidate (question : Question) : ∑ candidate, label question candidate = 1 := by
  simp [label]

/-- Over `c` every candidate is right once. -/
lemma sum_label_summand (pair : Pair) (candidate : ZMod 97) :
    ∑ summand, label (pair, summand) candidate = 1 := by
  have only (summand : ZMod 97) : candidate = pair.1 / (pair.2 : ZMod 97) + summand ↔
      summand = candidate - pair.1 / (pair.2 : ZMod 97) := by
    rw [eq_sub_iff_add_eq, add_comm, eq_comm]
  simp [label, answer, only]

/-- Over `a` every candidate is right once. -/
lemma sum_label_numerator (denominator : (ZMod 97)ˣ) (summand candidate : ZMod 97) :
    ∑ numerator, label ((numerator, denominator), summand) candidate = 1 := by
  have only (numerator : ZMod 97) : candidate = numerator / (denominator : ZMod 97) + summand ↔
      numerator = (candidate - summand) * denominator := by
    rw [← sub_eq_iff_eq_add, eq_div_iff denominator.ne_zero, eq_comm]
  simp [label, answer, only]

/-- Over `b` a candidate is right 96 times what the guess says. -/
lemma sum_label_denominator (numerator summand candidate : ZMod 97) :
    ∑ denominator, label ((numerator, denominator), summand) candidate =
      96 * guess ((numerator, 1), summand) candidate := by
  by_cases zero : numerator = 0
  · subst zero
    by_cases same : candidate = summand <;>
      simp [label, guess, answer, same, card_units, -ZMod.card_units_eq_totient]
  by_cases same : candidate = summand
  · subst same
    simp [label, guess, answer, zero]
  · have difference : candidate - summand ≠ 0 := sub_ne_zero.2 same
    have only (denominator : (ZMod 97)ˣ) : candidate =
        numerator / (denominator : ZMod 97) + summand ↔
        denominator = Units.mk0 (numerator / (candidate - summand))
          (div_ne_zero zero difference) := by
      rw [Units.ext_iff, Units.val_mk0, eq_div_iff difference, ← sub_eq_iff_eq_add,
        eq_div_iff denominator.ne_zero, mul_comm]
    simp [label, guess, answer, zero, same, only]

/-- **The guess is the mean of the right answers over `b`**, so it is what `a` and `c` tell. -/
theorem guess_eq_mean (question : Question) (candidate : ZMod 97) :
    guess question candidate =
      (∑ denominator, label ((question.1.1, denominator), question.2) candidate) / 96 := by
  rw [sum_label_denominator, mul_div_cancel_left₀ _ (by norm_num)]
  rfl

/-- With `a = 0` the guess is right. -/
lemma missed_of_zero {question : Question} (zero : question.1.1 = 0) (candidate : ZMod 97) :
    missed question candidate = 0 := by
  simp [missed, label, guess, answer, zero]

/-- What the guess misses, summed over `b`. -/
lemma sum_missed_denominator (numerator summand candidate : ZMod 97) :
    ∑ denominator, missed ((numerator, denominator), summand) candidate = 0 := by
  have same (denominator : (ZMod 97)ˣ) : guess ((numerator, denominator), summand) candidate =
      guess ((numerator, 1), summand) candidate := rfl
  simp only [missed, sum_sub_distrib, sum_label_denominator, same, sum_const, card_univ, card_units,
    nsmul_eq_mul]
  norm_num

/-- What the guess misses, summed over the candidates. -/
lemma sum_missed_candidate (question : Question) :
    ∑ candidate, missed question candidate = 0 := by
  by_cases zero : question.1.1 = 0
  · simp [missed_of_zero zero]
  · simp only [missed, sum_sub_distrib, sum_label_candidate, guess, zero, ite_false, sum_ite_card]
    norm_num

/-- What the guess misses, summed over `c`. -/
lemma sum_missed_summand (pair : Pair) (candidate : ZMod 97) :
    ∑ summand, missed (pair, summand) candidate = 0 := by
  by_cases zero : pair.1 = 0
  · exact sum_eq_zero fun summand _ => missed_of_zero zero candidate
  · simp only [missed, sum_sub_distrib, sum_label_summand, guess, zero, ite_false,
      eq_comm (a := candidate), sum_ite_card]
    norm_num

/-- What the guess misses, summed over `a`. -/
lemma sum_missed_numerator (denominator : (ZMod 97)ˣ) (summand candidate : ZMod 97) :
    ∑ numerator, missed ((numerator, denominator), summand) candidate = 0 := by
  by_cases same : candidate = summand <;>
    simp only [missed, sum_sub_distrib, sum_label_numerator, guess, same, ite_true, ite_false,
      sum_ite_card] <;> norm_num

lemma sum_question {M : Type*} [AddCommMonoid M] (function : Question → M) :
    ∑ question, function question =
      ∑ numerator, ∑ denominator, ∑ summand, function ((numerator, denominator), summand) := by
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type]

/-- A value that hangs on whether `a = 0`, summed over the questions: 9,312 with `a = 0`, and 96
times as many without. -/
lemma sum_by_numerator (value other : ℝ) :
    ∑ question : Question, (if question.1.1 = 0 then value else other) =
      9312 * value + 893952 * other := by
  have inner (numerator : ZMod 97) : ∑ _denominator : (ZMod 97)ˣ, ∑ _summand : ZMod 97,
      (if numerator = 0 then value else other) =
        if numerator = 0 then 9312 * value else 9312 * other := by
    rw [sum_const, sum_const, card_univ, card_univ, card_units, ZMod.card,
      nsmul_eq_mul, nsmul_eq_mul]
    split_ifs <;> norm_num <;> ring
  rw [sum_question, sum_congr rfl fun numerator _ => inner numerator, sum_ite_card]
  ring

end Transformer.TwoBases.Standstill
