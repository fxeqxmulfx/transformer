module

public import Transformer.TwoBases.Standstill.Defs

/-!
# Scores that never use `a`, `b` and `c` together hold nothing of what the guess misses

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A: "The
answer hangs on `a`, `b` and `c` together".

* `LacksJointUse`: the scores are a sum of a function of `(a, b)`, one of `(a, c)` and one of
  `(b, c)`, where the last may also see whether `a = 0`. No function in the sum has all three
  numbers. The class does not lack the quotient: any function of `a / b` and the candidate is in it,
  and `Ranking` makes use of one. What it lacks is a function in which the quotient meets `c`.
* `signal`: how much of `missed`, which is what the guess of the standstill misses, some scores
  hold.
* `signal_eq_zero`: it is `0` for all scores of the class.

The probabilities of such a network are not a sum of this kind: the softmax multiplies them. So the
statements that follow are about the loss, in which the scores of the right answers stand as a sum.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question fact97)

attribute [local instance] fact97

/-- How much of what the guess misses some scores hold. -/
noncomputable def signal (scores : Question → ZMod 97 → ℝ) : ℝ :=
  ∑ question, ∑ candidate, missed question candidate * scores question candidate

/-- **The scores never use `a`, `b` and `c` together**: they are a sum of a function of `(a, b)`,
one of `(a, c)` and one of `(b, c)`, each with the candidate. The last one may also see whether `a`
is `0`, but not which other number it is. -/
def LacksJointUse (scores : Question → ZMod 97 → ℝ) : Prop :=
  ∃ (first : ZMod 97 → (ZMod 97)ˣ → ZMod 97 → ℝ) (second : ZMod 97 → ZMod 97 → ZMod 97 → ℝ)
    (third : Bool → (ZMod 97)ˣ → ZMod 97 → ZMod 97 → ℝ), ∀ question candidate,
      scores question candidate = first question.1.1 question.1.2 candidate +
        second question.1.1 question.2 candidate +
          third (decide (question.1.1 = 0)) question.1.2 question.2 candidate

/-- What two scores hold together. -/
lemma signal_add (first second : Question → ZMod 97 → ℝ) :
    signal (fun question candidate => first question candidate + second question candidate) =
      signal first + signal second := by
  simp only [signal, mul_add, sum_add_distrib]

/-- A factor of the scores is a factor of what they hold. -/
lemma signal_const_mul (factor : ℝ) (scores : Question → ZMod 97 → ℝ) :
    signal (fun question candidate => factor * scores question candidate) =
      factor * signal scores := by
  simp only [signal, mul_sum, mul_left_comm]

/-- A number for each question, the same for all candidates, holds nothing. -/
lemma signal_of_question (value : Question → ℝ) :
    signal (fun question _ => value question) = 0 := by
  refine sum_eq_zero fun question _ => ?_
  rw [← sum_mul, sum_missed_candidate, zero_mul]

/-- **Scores that never use `a`, `b` and `c` together hold nothing of what the guess misses.** -/
theorem signal_eq_zero {scores : Question → ZMod 97 → ℝ} (lacks : LacksJointUse scores) :
    signal scores = 0 := by
  obtain ⟨first, second, third, holds⟩ := lacks
  have one : ∑ numerator, ∑ denominator, ∑ summand, ∑ candidate,
      missed ((numerator, denominator), summand) candidate * first numerator denominator candidate =
        0 := by
    refine sum_eq_zero fun numerator _ => sum_eq_zero fun denominator _ => ?_
    rw [sum_comm]
    refine sum_eq_zero fun candidate _ => ?_
    rw [← sum_mul, sum_missed_summand, zero_mul]
  have two : ∑ numerator, ∑ denominator, ∑ summand, ∑ candidate,
      missed ((numerator, denominator), summand) candidate * second numerator summand candidate =
        0 := by
    refine sum_eq_zero fun numerator _ => ?_
    rw [sum_comm]
    refine sum_eq_zero fun summand _ => ?_
    rw [sum_comm]
    refine sum_eq_zero fun candidate _ => ?_
    rw [← sum_mul, sum_missed_denominator, zero_mul]
  have three : ∑ numerator, ∑ denominator, ∑ summand, ∑ candidate,
      missed ((numerator, denominator), summand) candidate *
        third false denominator summand candidate = 0 := by
    rw [sum_comm]
    refine sum_eq_zero fun denominator _ => ?_
    rw [sum_comm]
    refine sum_eq_zero fun summand _ => ?_
    rw [sum_comm]
    refine sum_eq_zero fun candidate _ => ?_
    rw [← sum_mul, sum_missed_numerator, zero_mul]
  have term (question : Question) (candidate : ZMod 97) :
      missed question candidate * scores question candidate =
        missed question candidate * first question.1.1 question.1.2 candidate +
          missed question candidate * second question.1.1 question.2 candidate +
            missed question candidate * third false question.1.2 question.2 candidate := by
    by_cases zero : question.1.1 = 0
    · rw [missed_of_zero zero]
      ring
    · rw [holds, decide_eq_false zero]
      ring
  have row (question : Question) : ∑ candidate, missed question candidate *
      scores question candidate =
      ∑ candidate, missed question candidate * first question.1.1 question.1.2 candidate +
        ∑ candidate, missed question candidate * second question.1.1 question.2 candidate +
          ∑ candidate, missed question candidate *
            third false question.1.2 question.2 candidate := by
    rw [← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun candidate _ => term question candidate
  rw [signal, sum_congr rfl fun question _ => row question, sum_add_distrib, sum_add_distrib,
    sum_question, sum_question, sum_question, one, two, three, add_zero, add_zero]

/-- The guess itself never uses `a`, `b` and `c` together. -/
lemma lacksJointUse_guess : LacksJointUse guess :=
  ⟨0, fun numerator summand => guess ((numerator, 1), summand), 0, fun question candidate => by
    simp [guess]⟩

example : signal guess = 0 := signal_eq_zero lacksJointUse_guess

end Transformer.TwoBases.Standstill
