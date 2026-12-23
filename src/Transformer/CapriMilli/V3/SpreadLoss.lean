module

public import Transformer.CapriMilli.V3.SpreadCells

/-!
# The spread condition in terms of the training loss

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, whose loss is the mean
cross-entropy of the seen triples, and `experiments/capri_milli_v3/README.md`, the second task. The
theorems are not in the source.

A small loss of a triple is a large margin over every wrong residue:
`log (1 + exp (-margin)) ≤ loss` (`log_one_add_exp_neg_margin_le`). So the loss of the seen triples
and one number, the largest distance `D` of a row from the row of a seen triple of its cell, are
enough for right answers: it suffices that the losses are below `log (1 + exp (-2 √width D))`
(`answersRight_of_questionLoss_lt`). For the mean loss of `n` seen triples the bound is `n` times
smaller, since one triple may carry the whole loss (`answersRight_of_meanLoss_lt`).

At `D = 0` the bound on a loss is `log 2`. At width `128` it is about `exp (-22.6 D)` for larger
`D`. Both the loss and `D` can be computed on given weights; the loss alone says nothing about `D`,
nor about the unseen triples. The runs of the README with 500 hidden pairs show the limit of this:
a cell without a seen triple is not covered.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Token rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (crossEntropy sum_exp_pos)

variable {shape : Shape} {activationBound : ℝ} {weights : Weights (divisionShape shape)}

/-- **The loss of a triple bounds its margins**: `log (1 + exp (-margin)) ≤ loss`. -/
theorem log_one_add_exp_neg_margin_le (question : Question) {wrong : ZMod 97}
    (different : wrong ≠ answer question) :
    Real.log (1 + Real.exp (-margin activationBound weights question wrong)) ≤
      questionLoss activationBound weights question := by
  set scores := questionLogits activationBound weights question
  have distinct : (residueToken (answer question) : Token (divisionShape shape).toShape) ≠
      residueToken wrong := residueToken_injective.ne different.symm
  have two : Real.exp (scores (residueToken (answer question))) +
      Real.exp (scores (residueToken wrong)) ≤ ∑ token, Real.exp (scores token) := by
    rw [← Finset.sum_pair (f := fun token => Real.exp (scores token)) distinct]
    exact Finset.sum_le_univ_sum_of_nonneg fun token => (Real.exp_pos _).le
  have factor : 1 + Real.exp (-margin activationBound weights question wrong) =
      (Real.exp (scores (residueToken (answer question))) +
        Real.exp (scores (residueToken wrong))) /
          Real.exp (scores (residueToken (answer question))) := by
    rw [add_div, div_self (Real.exp_pos _).ne', ← Real.exp_sub, margin, neg_sub]
  rw [factor, Real.log_div (by positivity) (Real.exp_pos _).ne', Real.log_exp]
  exact sub_le_sub_right (Real.log_le_log (by positivity) two) _

/-- A loss below `log (1 + exp (-bound))` puts every margin above `bound`. -/
theorem lt_margin_of_questionLoss_lt {question : Question} {bound : ℝ}
    (small : questionLoss activationBound weights question < Real.log (1 + Real.exp (-bound)))
    {wrong : ZMod 97} (different : wrong ≠ answer question) :
    bound < margin activationBound weights question wrong := by
  have below := (log_one_add_exp_neg_margin_le (activationBound := activationBound)
    (weights := weights) question different).trans_lt small
  have order := (Real.log_lt_log_iff (by positivity) (by positivity)).1 below
  exact neg_lt_neg_iff.1 (Real.exp_lt_exp.1 (lt_of_add_lt_add_left order))

/-- **A small loss of the seen triples and a small spread give right answers.** If every triple of a
set lies within `distance` of a seen triple of its cell, and the loss of that seen triple is below
`log (1 + exp (-2 √width distance))`, every triple of the set is answered right. -/
theorem answersRight_of_questionLoss_lt {seen questions : Set Question} {distance : ℝ}
    (near : ∀ question ∈ questions, ∃ known ∈ seen, cell known = cell question ∧
      ‖readoutRow activationBound weights known - readoutRow activationBound weights question‖ ≤
        distance ∧ questionLoss activationBound weights known <
          Real.log (1 + Real.exp (-(distance * (2 * √(divisionShape shape).width))))) :
    ∀ question ∈ questions, AnswersRight activationBound weights question := by
  intro question member
  obtain ⟨known, _, same, close, small⟩ := near question member
  exact answersRight_of_lt_margin same fun wrong different =>
    (mul_le_mul_of_nonneg_right close (by positivity)).trans_lt
      (lt_margin_of_questionLoss_lt small different)

/-- One seen triple has at most the whole loss. -/
theorem questionLoss_le_card_mul_meanLoss {seen : Finset Question}
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))} {question : Question}
    (member : question ∈ seen) :
    questionLoss activationBound (WithLp.ofLp parameters) question ≤
      seen.card * meanLoss activationBound seen parameters := by
  have count : (seen.card : ℝ) ≠ 0 := by exact_mod_cast (Finset.card_pos.2 ⟨question, member⟩).ne'
  rw [meanLoss_eq, mul_div_cancel₀ _ count]
  exact Finset.single_le_sum (fun other _ => questionLoss_nonneg activationBound _ other) member

/-- **The same for the training loss.** `distance` bounds, in every cell, the distance of each row
to the row of a seen triple. If the training loss is below
`log (1 + exp (-2 √width distance)) / n` for `n` seen triples, every triple of the set is answered
right; with all triples for the set these are `903264` right answers. -/
theorem answersRight_of_meanLoss_lt {seen : Finset Question} {questions : Set Question}
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))} {distance : ℝ}
    (near : ∀ question ∈ questions, ∃ known ∈ seen, cell known = cell question ∧
      ‖readoutRow activationBound (WithLp.ofLp parameters) known -
        readoutRow activationBound (WithLp.ofLp parameters) question‖ ≤ distance)
    (small : seen.card * meanLoss activationBound seen parameters <
      Real.log (1 + Real.exp (-(distance * (2 * √(divisionShape shape).width))))) :
    ∀ question ∈ questions, AnswersRight activationBound (WithLp.ofLp parameters) question :=
  answersRight_of_questionLoss_lt (seen := (seen : Set Question)) fun question member => by
    obtain ⟨known, known_mem, same, close⟩ := near question member
    exact ⟨known, known_mem, same, close,
      (questionLoss_le_card_mul_meanLoss known_mem).trans_lt small⟩

/-! The witnesses: the weights that copy `c` have a loss below `log 2` on the triple `(0, 1, 5)`. -/

theorem questionLoss_copy_lt : questionLoss (shape := trainedShape) 6 copyWeights ((0, 1), 5) <
    Real.log 2 := by
  have large : 96 ≤ tableHeight 1 ^ 2 := by
    rw [tableHeight, div_pow, Real.sq_sqrt (by norm_num [rowEps]), rowEps]
    norm_num
  have scores (token : Token trainedShape.toShape) :
      questionLogits (shape := trainedShape) 6 copyWeights ((0, 1), 5) token =
        if token = residueToken (shape := trainedShape) 5 then tableHeight 1 ^ 2 else 0 := by
    rw [questionLogits_eq_inner, copyWeights, readoutRow_probe 6 1 (.inl rfl)]
    exact inner_answerRow_probe 1 0 _ _
  have value : answer ((0, 1), 5) = 5 := answer_of_numerator_eq_zero rfl
  have total : ∑ token : Token trainedShape.toShape, Real.exp (if token =
      residueToken (shape := trainedShape) 5 then tableHeight 1 ^ 2 else 0) =
        Real.exp (tableHeight 1 ^ 2) + 96 := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (residueToken (shape := trainedShape) 5)),
      ite_eq_left rfl, Finset.sum_congr rfl fun token member => by
        rw [ite_eq_right (Finset.ne_of_mem_erase member), Real.exp_zero]]
    rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ,
      Fintype.card_fin]
    norm_num
  rw [questionLoss, crossEntropy, value, scores, ite_eq_left rfl]
  simp only [scores]
  rw [total, sub_lt_iff_lt_add, ← Real.log_exp (tableHeight 1 ^ 2), ← Real.log_mul two_ne_zero
    (Real.exp_pos _).ne', Real.log_exp]
  refine Real.log_lt_log (by positivity) ?_
  linarith [Real.add_one_le_exp (tableHeight 1 ^ 2)]

example (weights : Weights trainedShape) := log_one_add_exp_neg_margin_le (shape := trainedShape)
  (activationBound := 6) (weights := weights) ((0, 1), 5) (wrong := 3)
    (by rw [answer_of_numerator_eq_zero rfl]; decide)

example {wrong : ZMod 97} (different : wrong ≠ answer ((0, 1), 5)) :
    0 < margin (shape := trainedShape) 6 copyWeights ((0, 1), 5) wrong :=
  lt_margin_of_questionLoss_lt (by simpa [one_add_one_eq_two] using questionLoss_copy_lt) different

example := questionLoss_le_card_mul_meanLoss (shape := trainedShape) (activationBound := 6)
  (parameters := WithLp.toLp 2 copyWeights) (Finset.mem_singleton_self ((0, 1), 5))

example : ∀ question ∈ ({((0, -1), 5)} : Set Question),
    AnswersRight (shape := trainedShape) 6 copyWeights question :=
  answersRight_of_questionLoss_lt (seen := {((0, 1), 5)}) (distance := 0) fun question member => by
    rw [Set.mem_singleton_iff.1 member]
    refine ⟨_, rfl, cell_zero_eq 5 1 (-1), ?_, ?_⟩
    · rw [copyWeights, readoutRow_probe 6 1 (.inl rfl), readoutRow_probe 6 1 (.inl rfl), sub_self,
        norm_zero]
    · simpa [one_add_one_eq_two] using questionLoss_copy_lt

example := answersRight_of_meanLoss_lt (shape := trainedShape) (activationBound := 6)
  (parameters := WithLp.toLp 2 copyWeights) (seen := {((0, 1), 5)}) (questions := {((0, -1), 5)})
  (distance := 0) (fun question member => by
      rw [Set.mem_singleton_iff.1 member]
      refine ⟨_, Finset.mem_singleton_self _, cell_zero_eq 5 1 (-1), ?_⟩
      rw [copyWeights, readoutRow_probe 6 1 (.inl rfl), readoutRow_probe 6 1 (.inl rfl), sub_self,
        norm_zero])
    (by simpa [one_add_one_eq_two, meanLoss_eq] using questionLoss_copy_lt)

end Transformer.CapriMilli.V3
