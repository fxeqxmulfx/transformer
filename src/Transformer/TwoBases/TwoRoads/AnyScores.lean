module

public import Transformer.TwoBases.TwoRoads.Defs

/-!
# With enough units each road can write any scores

Source: `experiments/capri_milli_convergence/tracks/roads.md`, the common road. A tool of the closed
examples in `BesideLearnt` and `PriceReal`.

* `writeScores scores` has 9,312 units of the common road, one for each pair `(a, b)`. Its two rows
  read that pair alone and its table has the wanted scores (`commonScores_writeScores`).
* `writeScoresOther scores` has 903,264 units of the other road, one for each question. Its table
  and its row of `c` read that question alone, and its row of the candidate has the wanted scores
  (`otherScores_writeScoresOther`).

These are no cheap ways and none that a run takes, but they show that weights with given scores
exist.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)

attribute [local instance] fact97

/-- The weights of the common road that write some given scores, with a unit for each division. -/
noncomputable def writeScores (scores : Scores) : CommonWeights Pair :=
  WithLp.toLp 2 fun
    | (pair, .inl numerator) => if pair.1 = numerator then 1 else 0
    | (pair, .inr (.inl denominator)) => if pair.2 = denominator then 1 else 0
    | (pair, .inr (.inr place)) => scores ((pair, place.1), place.2)

/-- **They write them.** -/
theorem commonScores_writeScores (scores : Scores) :
    commonScores (writeScores scores) = scores := by
  ext ⟨⟨⟨numerator, denominator⟩, summand⟩, candidate⟩
  rw [commonScores_apply]
  change ∑ pair : Pair, (if pair.1 = numerator then (1 : ℝ) else 0) *
    (if pair.2 = denominator then 1 else 0) * scores ((pair, summand), candidate) = _
  rw [sum_eq_single (numerator, denominator)]
  · simp
  · intro pair _ other
    by_cases one : pair.1 = numerator
    · have two : pair.2 ≠ denominator := fun two => other (Prod.ext one two)
      simp [two]
    · simp [one]
  · exact fun absent => absurd (mem_univ _) absent

/-- The weights of the other road that write some given scores, with a unit for each question. -/
noncomputable def writeScoresOther (scores : Scores) : OtherWeights Question :=
  WithLp.toLp 2 fun
    | (question, .inl pair) => if question.1 = pair then 1 else 0
    | (question, .inr (.inl summand)) => if question.2 = summand then 1 else 0
    | (question, .inr (.inr candidate)) => scores (question, candidate)

/-- **They write them.** -/
theorem otherScores_writeScoresOther (scores : Scores) :
    otherScores (writeScoresOther scores) = scores := by
  ext ⟨⟨pair, summand⟩, candidate⟩
  rw [otherScores_apply]
  change ∑ question : Question, (if question.1 = pair then (1 : ℝ) else 0) *
    (if question.2 = summand then 1 else 0) * scores (question, candidate) = _
  rw [sum_eq_single (pair, summand)]
  · simp
  · intro question _ other
    by_cases one : question.1 = pair
    · have two : question.2 ≠ summand := fun two => other (Prod.ext one two)
      simp [two]
    · simp [one]
  · exact fun absent => absurd (mem_univ _) absent

end Transformer.TwoBases.TwoRoads
