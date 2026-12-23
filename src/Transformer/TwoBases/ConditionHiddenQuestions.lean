module

public import Transformer.TwoBases.ConditionHidden
public import Transformer.TwoBases.ConditionPairs

/-!
# The questions of a pair that no seen question has

Source: `experiments/capri_milli_v3/README.md`, § *Pairs never met in training*: "`--hide-pairs
500` keeps all 48,000 triples of 500 pairs out of training";
`experiments/capri_milli_mixed/README.md`, § *What the scores are made of*. The inequalities are
not in those files.

`ConditionHidden` for the questions `(a, b, c)`, with the mean of the scores over the 96 questions
of a pair for the table (`pairMean`). The scores of a question may depend on `a` and `b` beyond the
pair: if all 96 are right, so is their mean (`rightOn_pairMean`).

* `exists_hidden_question_wrong`: if the table lifts the answers of the seen pairs, on the mean, by
  the clock's value at the answer times `|hidden| / |seen|` or more, some question of a hidden pair
  is wrong.
* `seenLift_lt_of_hidden_right`: turned around, if every question of every hidden pair is right,
  the lift is below that part of the clock.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset
open Grokking.FlatSpectrum (DivisionSum.Question DivisionSum.answer)

variable {scores : DivisionSum.Question → ZMod 97 → ℝ} {seen : Finset (ZMod 97 × ZMod 97)}

/-- If all 96 questions of a pair are right, the mean of their scores is right on the pair. -/
theorem rightOn_pairMean {quotient summand : ZMod 97} (right : ∀ denominator,
      RightAt DivisionSum.answer scores (pairQuestion quotient summand denominator)) :
    RightOn (pairMean scores) quotient summand := by
  intro candidate wrong
  refine div_lt_div_of_pos_right (sum_lt_sum_of_nonempty univ_nonempty fun denominator _ => ?_)
    (by norm_num)
  have differs : candidate ≠ DivisionSum.answer (pairQuestion quotient summand denominator) :=
    (answer_pairQuestion quotient summand denominator).symm ▸ wrong
  simpa only [answer_pairQuestion] using right denominator candidate differs

/-- **Some question of a hidden pair is wrong** when the table of the pairs lifts the seen answers,
on the mean over the seen pairs, by the clock's value at the answer times `|hidden| / |seen|` or
more. The scores of each question sum to 0; `centredScores` makes them so and changes no answer. -/
theorem exists_hidden_question_wrong (hidden : seenᶜ.Nonempty) (nonempty : seen.Nonempty)
    (centred : ∀ question, ∑ candidate, scores question candidate = 0)
    (lifted : clockMean DivisionSum.answer scores 0 * (seenᶜ.card / seen.card) ≤
      seenLift (pairMean scores) seen) :
    ∃ question, (quotientOf question, question.2) ∉ seen ∧
      ¬ RightAt DivisionSum.answer scores question := by
  have : Fact (1 < 97) := ⟨by decide⟩
  have clock := clockMean_eq_clockPart (scores := scores) 0 0 0
  rw [sub_self, sub_self] at clock
  rw [clock] at lifted
  obtain ⟨⟨quotient, summand⟩, outside, not_right⟩ := exists_hidden_not_rightOn hidden nonempty
    (fun first second => by
      simp only [pairMean, ← sum_div]
      rw [sum_comm]
      simp [centred]) lifted
  by_contra! right
  refine not_right (rightOn_pairMean fun denominator => right _ ?_)
  rwa [quotientOf_pairQuestion]

/-- **What right hidden answers ask of the table.** If every question of every hidden pair is
right, the table lifts the seen answers by less than the clock's value at the answer times
`|hidden| / |seen|`. -/
theorem seenLift_lt_of_hidden_right (hidden : seenᶜ.Nonempty) (nonempty : seen.Nonempty)
    (centred : ∀ question, ∑ candidate, scores question candidate = 0)
    (right : ∀ question, (quotientOf question, question.2) ∉ seen →
      RightAt DivisionSum.answer scores question) :
    seenLift (pairMean scores) seen <
      clockMean DivisionSum.answer scores 0 * (seenᶜ.card / seen.card) := by
  by_contra! lifted
  obtain ⟨question, outside, wrong⟩ :=
    exists_hidden_question_wrong hidden nonempty centred lifted
  exact wrong (right question outside)

/-! The witnesses, with one hidden pair `(0, 0)`: the scores of the table `silentAt`, which knows
nothing of it, and the clock that is 96 at the answer and −1 elsewhere. -/

example := exists_hidden_question_wrong (scores := fun question => silentAt (quotientOf question)
  question.2) hidden_origin seen_origin (fun question => sum_silentAt _ _) (by
    have table : pairMean (fun question => silentAt (quotientOf question) question.2) =
        silentAt := by
      funext quotient summand candidate
      simp only [pairMean, quotientOf_pairQuestion]
      simp [pairQuestion, totient97]
    have clock := clockMean_eq_clockPart
      (scores := fun question => silentAt (quotientOf question) question.2) 0 0 0
    rw [sub_self, sub_self, table] at clock
    rw [clock, table]
    exact seenLift_silentAt.le)

/-- The clock that is 96 at the answer and −1 elsewhere. -/
def centredSpike (question : DivisionSum.Question) (candidate : ZMod 97) : ℝ :=
  97 * answerClock (candidate - DivisionSum.answer question) - 1

lemma rightAt_centredSpike (question : DivisionSum.Question) :
    RightAt DivisionSum.answer centredSpike question := fun candidate wrong => by
  simp [centredSpike, answerClock, sub_ne_zero.mpr wrong]

example := rightOn_pairMean (scores := centredSpike) (quotient := 3) (summand := 4)
  fun _ => rightAt_centredSpike _

example := seenLift_lt_of_hidden_right (scores := centredSpike) hidden_origin seen_origin
  (fun _ => sum_answerClock _) fun question _ => rightAt_centredSpike question

end Transformer.TwoBases
