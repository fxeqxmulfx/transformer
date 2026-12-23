module

public import Transformer.CapriMilli.V3.SpreadCells

/-!
# How far the spread condition is necessary

Source: `experiments/capri_milli_v3/README.md`, the second task: its runs at rate `0.01` end with
`16.1%`, `1.7%` and `14.3%` of the held-out half answered (`bounded-silu`, seeds `0` to `2`), its
run at rate `0.003` with `99.992%`. The network is that of
`experiments/capri_milli_v3/capri_milli_v3.cu`. The theorems are not in the source.

* If the triples of a cell share the readout's row, one right triple is equivalent to all right
  (`answersRight_iff_of_readoutRow_eq`).
* If one triple of a cell is answered right and another is not, their rows are apart by at least a
  margin divided by its gap, and by more than that margin divided by `2 √width`
  (`exists_margin_le_spread`). So weights that answer the seen triples of a cell and not an
  unseen one have a large spread there, whatever they are. This is a statement about each wrong
  triple whose cell has a right one; it does not say which of the recorded runs answered their seen
  half.
* The bound by norms cannot be improved from the table and the seen row alone
  (`closedBall_right_iff`): around a row with margins `m` against gaps `g` all rows within the
  distance `r` are read right exactly when `r ‖g‖ < m` for every wrong residue. The rows of the ball
  need not be rows that the network produces.

Right answers everywhere do not bound the distance of the rows itself: by the exact form,
`answersRight_iff_of_cell_eq`, they bound only its components along the gaps of the table.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open scoped RealInnerProductSpace

variable {shape : Shape} {activationBound : ℝ} {weights : Weights (divisionShape shape)}
  {first second : Question}

/-- **When the triples of a cell share the row, one right answer is all.** -/
theorem answersRight_iff_of_readoutRow_eq (same : cell first = cell second)
    (shared : readoutRow activationBound weights first =
      readoutRow activationBound weights second) :
    AnswersRight activationBound weights first ↔ AnswersRight activationBound weights second := by
  rw [answersRight_iff_of_cell_eq same, shared, sub_self]
  simp only [inner_zero_left, AnswersRight]

/-- **A wrong triple next to a right one is far from it.** If one triple of a cell is answered right
and another is not, there is a wrong residue whose margin at the first, divided by the length of the
gap in the table, is at most the distance of the two rows; and that margin divided by `2 √width` is
strictly below the distance. -/
theorem exists_margin_le_spread (same : cell first = cell second)
    (right : AnswersRight activationBound weights first)
    (not_right : ¬ AnswersRight activationBound weights second) :
    ∃ wrong, wrong ≠ answer first ∧ 0 < margin activationBound weights first wrong ∧
      margin activationBound weights first wrong / ‖answerGap weights first wrong‖ ≤
        ‖readoutRow activationBound weights first - readoutRow activationBound weights second‖ ∧
      margin activationBound weights first wrong / (2 * √(divisionShape shape).width) <
        ‖readoutRow activationBound weights first - readoutRow activationBound weights second‖ := by
  have large := mt (answersRight_of_spread same) not_right
  push Not at large
  obtain ⟨wrong, different, large⟩ := large
  have positive := right wrong different
  have gap_pos : 0 < ‖answerGap weights first wrong‖ :=
    pos_of_mul_pos_right (positive.trans_le large) (norm_nonneg _)
  have quotient := (div_le_iff₀ gap_pos).2 large
  exact ⟨wrong, different, positive, quotient, (div_lt_div_of_pos_left positive gap_pos
    (norm_answerGap_lt weights first wrong)).trans_le quotient⟩

/-- **The norm bound is best possible.** All points within the distance `radius ≥ 0` of a point have
a positive inner product with each of the given gaps exactly when `radius` times the length of each
gap is below the inner product at the centre. For the readout's row `h` and the gaps
`e_answer - e_wrong` the inner products are the margins. -/
theorem closedBall_right_iff {Space Residue : Type*} [NormedAddCommGroup Space]
    [InnerProductSpace ℝ Space] (centre : Space) (gap : Residue → Space) {radius : ℝ}
    (radius_nonneg : 0 ≤ radius) :
    (∀ point ∈ Metric.closedBall centre radius, ∀ wrong, 0 < ⟪point, gap wrong⟫) ↔
      ∀ wrong, radius * ‖gap wrong‖ < ⟪centre, gap wrong⟫ := by
  refine ⟨fun right wrong => ?_, fun small point near wrong => ?_⟩
  · rcases eq_or_ne (gap wrong) 0 with zero | nonzero
    · have positive := right centre (Metric.mem_closedBall_self radius_nonneg) wrong
      rw [zero, inner_zero_right] at positive
      exact absurd positive (lt_irrefl 0)
    · have length_pos := norm_pos_iff.2 nonzero
      have edge := right (centre - (radius / ‖gap wrong‖) • gap wrong) (by
        rw [Metric.mem_closedBall, dist_eq_norm, sub_sub_cancel_left, norm_neg, norm_smul,
          Real.norm_eq_abs, abs_of_nonneg (by positivity), div_mul_cancel₀ _ length_pos.ne']) wrong
      rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq, pow_two, ← mul_assoc,
        div_mul_cancel₀ _ length_pos.ne'] at edge
      linarith
  · rw [Metric.mem_closedBall', dist_eq_norm] at near
    have move := (real_inner_le_norm (centre - point) (gap wrong)).trans
      (mul_le_mul_of_nonneg_right near (norm_nonneg _))
    rw [inner_sub_left] at move
    linarith [small wrong]

/-- `closedBall_right_iff` for the network: the rows within `radius` of the row of a triple are all
read right exactly when `radius` times each gap is below the margin. -/
theorem closedBall_readoutRow_iff (question : Question) {radius : ℝ} (radius_nonneg : 0 ≤ radius) :
    (∀ row ∈ Metric.closedBall (readoutRow activationBound weights question) radius,
      ∀ wrong : {wrong // wrong ≠ answer question}, 0 < ⟪row, answerGap weights question wrong⟫) ↔
      ∀ wrong : {wrong // wrong ≠ answer question},
        radius * ‖answerGap weights question wrong‖ <
          margin activationBound weights question wrong := by
  simp only [margin_eq_inner]
  exact closedBall_right_iff _ (fun wrong : {wrong // wrong ≠ answer question} =>
    answerGap weights question wrong) radius_nonneg

/-! The witnesses: the weights that copy `c` give the triples `(0, b, 5)` one row, and the weights
that read `b` again answer `(0, 1, 5)` right and `(0, 2, 5)` wrong. -/

example : AnswersRight (shape := trainedShape) 6 copyWeights ((0, 1), 5) ↔
    AnswersRight (shape := trainedShape) 6 copyWeights ((0, -1), 5) :=
  answersRight_iff_of_readoutRow_eq (cell_zero_eq 5 1 (-1)) (by
    rw [copyWeights, readoutRow_probe 6 1 (.inl rfl), readoutRow_probe 6 1 (.inl rfl)])

example := exists_margin_le_spread (cell_zero_eq 5 1 unitTwo) (answersRight_rereading 6)
  (not_answersRight_rereading 6)

example := closedBall_right_iff (1 : ℝ) (fun _ : Unit => (1 : ℝ)) (zero_le_one' ℝ)

example (weights : Weights trainedShape) (question : Question) := closedBall_readoutRow_iff
  (shape := trainedShape) (activationBound := 6) (weights := weights) question (zero_le_one' ℝ)

end Transformer.CapriMilli.V3
