module

public import Transformer.CapriMilli.V3.Division
public import Transformer.Grokking.Convex.ConvexChannel.LearnedBilinear.Identification.Quantitative
public import Transformer.TwoBases.ConditionErrors
public import Transformer.TwoBases.ConditionHiddenQuestions

/-!
# Capri-Milli v3 on `a / b + c`: right answers by its clock, its rest and its seen loss

Source: `experiments/capri_milli_v3/capri_milli_v3.cu` for the network and its loss,
`experiments/capri_milli_mixed/README.md` for the clock of the scores. The statements are not in
those files; they are `TwoBases.Condition*` for the scores of the network at any weights.

For any weights, trained or not, one of two things holds:

* `right_or_gap_le`: every one of the 903,264 questions is right, or the clock's gap at some
  distance is at most the spread of the rest, the most that it gives a candidate over or under the
  answer.
* `right_or_loss_ge`: every question is right, or the loss `L` over the `|S|` seen questions of `N`
  and the spread `r` have `(e ^ (|S| L) − 1) e ^ (min (2, N / |S|) r) ≥ 1`. For the half split of
  the recorded runs the constant of `r` is 2.
* `clock_right_or_wrong`: the clock is right, or some question is wrong.
* `hidden_wrong_or_lift_lt`: with some pairs `(a / b, c)` hidden, some question of a hidden pair is
  wrong, or the table of the pairs lifts the seen answers by less than the clock's value at the
  answer times `|hidden| / |seen|`.

**What is and is not known.** The clock, the rest and the lift can be computed for given weights
from the scores of all the questions, so none of it is cheaper than counting the answers. No
weights are shown here to have a gap above the spread: the first two are conditions, and no proof
that training meets them. They are enough and not needed: scores can answer everything with a gap
far below the largest rest (`exists_right_large_rest`). The checkpoint with a zero table does not
meet them: its scores are 0, and it answers nothing (`not_rightAt_of_table_eq_zero`). A run that
ends with one wrong answer has a gap of at most the spread, and a loss and a spread whose product
above is at least 1.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Token)
open Finset
open Grokking.Convex.ConvexChannel.LearnedBilinear.Identification (margin_of_crossEntropy_le)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (crossEntropy_pos)
open TwoBases

variable {shape : Shape}

/-- The scores of the network: the logit of each residue at the position of `c`. -/
noncomputable def questionScores (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) (candidate : ZMod 97) : ℝ :=
  questionLogits activationBound weights question (residueToken candidate)

/-- A question is right when its answer has the largest logit of all the classes, strictly. -/
theorem rightAt_questionScores {activationBound : ℝ} {weights : Weights (divisionShape shape)}
    {question : Question} : RightAt answer (questionScores activationBound weights) question ↔
      ∀ token, token ≠ residueToken (answer question) →
        questionLogits activationBound weights question token <
          questionLogits activationBound weights question (residueToken (answer question)) := by
  have onto : Function.Surjective (residueToken : ZMod 97 → Token (divisionShape shape).toShape) :=
    fun token => ⟨(token.val : ℕ), Fin.ext (ZMod.val_cast_of_lt token.isLt)⟩
  rw [onto.forall]
  exact forall_congr' fun candidate => imp_congr_left residueToken_injective.ne_iff.symm

/-- The spread of the rest: the most that the rest of a candidate differs from that of the answer,
over all questions and candidates. It is at most twice the largest rest, and a number added to all
the scores of a question does not change it. -/
noncomputable def restSpread (activationBound : ℝ) (weights : Weights (divisionShape shape)) : ℝ :=
  ⨆ place : Question × ZMod 97,
    |clockRest answer (questionScores activationBound weights) place.1 place.2 -
      clockRest answer (questionScores activationBound weights) place.1 (answer place.1)|

theorem abs_sub_le_restSpread (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) (candidate : ZMod 97) :
    |clockRest answer (questionScores activationBound weights) question candidate -
      clockRest answer (questionScores activationBound weights) question (answer question)| ≤
        restSpread activationBound weights :=
  le_ciSup (f := fun place : Question × ZMod 97 =>
    |clockRest answer (questionScores activationBound weights) place.1 place.2 -
      clockRest answer (questionScores activationBound weights) place.1 (answer place.1)|)
    (Set.finite_range _).bddAbove (question, candidate)

/-- **Every question is right, or the clock's gap is at most the spread of the rest.** -/
theorem right_or_gap_le (activationBound : ℝ) (weights : Weights (divisionShape shape)) :
    (∀ question, RightAt answer (questionScores activationBound weights) question) ∨
      ∃ distance, distance ≠ 0 ∧
        clockMean answer (questionScores activationBound weights) 0 -
            clockMean answer (questionScores activationBound weights) distance ≤
          restSpread activationBound weights := by
  refine or_iff_not_imp_right.mpr fun small question => ?_
  push Not at small
  exact right_of_rest_sub_lt (fun candidate => (le_abs_self _).trans
    (abs_sub_le_restSpread activationBound weights question candidate)) small

/-- **The clock is right, or some question is wrong.** -/
theorem clock_right_or_wrong (activationBound : ℝ) (weights : Weights (divisionShape shape)) :
    (∀ distance, distance ≠ 0 →
      clockMean answer (questionScores activationBound weights) distance <
        clockMean answer (questionScores activationBound weights) 0) ∨
      ∃ question, ¬ RightAt answer (questionScores activationBound weights) question := by
  by_cases right : ∀ question, RightAt answer (questionScores activationBound weights) question
  · exact .inl fun _ => clockMean_lt_of_right right
  · exact .inr (not_forall.mp right)

/-- **Every question is right, or the seen loss or the rest is large.** With the loss `L` over the
`|S|` seen questions and the spread `r` of the rest, a wrong answer anywhere needs
`(e ^ (|S| L) − 1) e ^ (min (2, N / |S|) r) ≥ 1`. -/
theorem right_or_loss_ge (activationBound : ℝ) {seen : Finset Question} (nonempty : seen.Nonempty)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    (∀ question, RightAt answer
      (questionScores activationBound (WithLp.ofLp parameters)) question) ∨
      1 ≤ (Real.exp (seen.card * meanLoss activationBound seen parameters) - 1) *
        Real.exp (seenConstant seen / 2 * restSpread activationBound (WithLp.ofLp parameters)) := by
  rw [or_iff_not_imp_right, not_le]
  intro enough
  set total := seen.card * meanLoss activationBound seen parameters with total_eq
  have each : ∀ question ∈ seen,
      questionLoss activationBound (WithLp.ofLp parameters) question ≤ total := by
    intro question mem
    rw [total_eq, meanLoss_eq,
      mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr nonempty.card_ne_zero : (seen.card : ℝ) ≠ 0)]
    exact single_le_sum (fun other _ => questionLoss_nonneg _ _ other) mem
  have positive : 0 < Real.exp total - 1 := by
    obtain ⟨question, mem⟩ := nonempty
    have other : residueToken (answer question + 1) ≠
        (residueToken (answer question) : Token (divisionShape shape).toShape) :=
      residueToken_injective.ne (by simp [show (1 : ZMod 97) ≠ 0 by decide])
    have loss := (crossEntropy_pos
      (questionLogits activationBound (WithLp.ofLp parameters) question) _ _ other).trans_le
        (each question mem)
    linarith [Real.add_one_lt_exp loss.ne']
  refine right_of_seen_margin (margin := -Real.log (Real.exp total - 1)) nonempty
    (delta := restSpread activationBound (WithLp.ofLp parameters) / 2) (fun question candidate =>
      (abs_sub_le_restSpread activationBound _ question candidate).trans_eq (by ring))
    (fun question mem candidate wrong => ?_) ?_
  · have differs : (residueToken candidate : Token (divisionShape shape).toShape) ≠
        residueToken (answer question) := residueToken_injective.ne wrong
    refine margin_of_crossEntropy_le
      (questionLogits activationBound (WithLp.ofLp parameters) question) _ _ _ differs
      ((each question mem).trans_eq ?_)
    rw [neg_neg, Real.exp_log positive, add_sub_cancel, Real.log_exp]
  · have log_lt := Real.log_neg (mul_pos positive (Real.exp_pos _)) enough
    rw [Real.log_mul positive.ne' (Real.exp_pos _).ne', Real.log_exp] at log_lt
    linarith

/-- **Some question of a hidden pair is wrong, or the table lifts the seen answers by little**: by
less than the clock's value at the answer times `|hidden| / |seen|`, on the mean over the seen
pairs `(a / b, c)`. The scores are taken less their mean over the 97 classes, question by
question. -/
theorem hidden_wrong_or_lift_lt (activationBound : ℝ) (weights : Weights (divisionShape shape))
    {seen : Finset (ZMod 97 × ZMod 97)} (hidden : seenᶜ.Nonempty) (nonempty : seen.Nonempty) :
    (∃ question, (quotientOf question, question.2) ∉ seen ∧
      ¬ RightAt answer (questionScores activationBound weights) question) ∨
      seenLift (pairMean (centredScores (questionScores activationBound weights))) seen <
        clockMean answer (centredScores (questionScores activationBound weights)) 0 *
          (seenᶜ.card / seen.card) := by
  by_cases right : ∀ question, (quotientOf question, question.2) ∉ seen →
      RightAt answer (questionScores activationBound weights) question
  · exact .inr (seenLift_lt_of_hidden_right hidden nonempty (sum_centredScores _)
      fun question outside => rightAt_centredScores.mpr (right question outside))
  · push Not at right
    exact .inl right

/-- A checkpoint with a zero table answers no question: all its scores are 0. -/
theorem not_rightAt_of_table_eq_zero (activationBound : ℝ) {weights : Weights (divisionShape shape)}
    (zero_table : ∀ token channel, weights (.table token channel) = 0) (question : Question) :
    ¬ RightAt answer (questionScores activationBound weights) question := by
  intro right
  have beaten := right (answer question + 1) (by simp [show (1 : ZMod 97) ≠ 0 by decide])
  simp only [questionScores, questionLogits, logits_of_table_eq_zero activationBound zero_table,
    Pi.zero_apply, lt_irrefl] at beaten

/-! The witnesses, at the trained shape. -/

example := right_or_loss_ge (shape := trainedShape) 6 (singleton_nonempty ((0, 1), 0)) 0

example (weights : Weights trainedShape) :=
  hidden_wrong_or_lift_lt (shape := trainedShape) 6 weights hidden_origin seen_origin

example (question : Question) := not_rightAt_of_table_eq_zero (shape := trainedShape) 6
  (weights := 0) (fun _ _ => rfl) question

end Transformer.CapriMilli.V3
