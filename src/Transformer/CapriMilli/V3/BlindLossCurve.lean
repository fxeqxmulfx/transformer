module

public import Transformer.CapriMilli.V3.BlindSecondOrder
public import Transformer.CapriMilli.V3.BlindShare

/-!
# At a standstill of Capri-Milli v3 the training loss bends down

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A, for the
checkpoint of `BlindGuess` and the direction of `BlindSecondOrder`.

There the loss on the true labels falls below the loss with labels drawn from the guess with the
square of the move. This would tell little if the second loss rose as fast. It does not:

* `tendsto_meanLoss_curve`: the training loss itself falls by `fall · size ^ 2`, with `fall > 0`.
  So along this direction its slope is `0` and its second derivative negative.
* `exists_standstill_second_order`: all that is proved of this checkpoint, in one statement.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Finset Topology
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (crossEntropy)
open TwoBases.Standstill

attribute [local instance] fact97

variable {activationBound : ℝ}

/-- The slope of the cross-entropy when the score of `1` begins to rise. -/
lemma hasDerivAt_crossEntropy_one (base : ZMod 97 → ℝ) (right : ZMod 97) :
    HasDerivAt (fun rise => crossEntropy (fun other => base other + rise * isOne other) right)
      (Real.exp (base 1) / ∑ other, Real.exp (base other) - isOne right) 0 := by
  have line (other : ZMod 97) :
      HasDerivAt (fun rise => base other + rise * isOne other) (isOne other) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (isOne other)).const_add (base other)
  have total := HasDerivAt.fun_sum fun other (_ : other ∈ univ) => (line other).exp
  have nonzero : ∑ other, Real.exp (base other + 0 * isOne other) ≠ 0 :=
    (sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty).ne'
  refine ((total.log nonzero).fun_sub (line right)).congr_deriv ?_
  simp [isOne]

/-- A function follows a small move by its slope. -/
lemma tendsto_sub_div_sq {function move : ℝ → ℝ} {slope rate : ℝ}
    (derivative : HasDerivAt function slope 0)
    (grows : Tendsto (fun size => move size / size ^ 2) (𝓝[≠] 0) (𝓝 rate)) :
    Tendsto (fun size => (function (move size) - function 0) / size ^ 2) (𝓝[≠] 0)
      (𝓝 (rate * slope)) := by
  have small : Tendsto move (𝓝[≠] 0) (𝓝 0) := by
    have square : Tendsto (fun size : ℝ => size ^ 2) (𝓝[≠] 0) (𝓝 0) := by
      have whole : Continuous fun size : ℝ => size ^ 2 := by fun_prop
      simpa using (whole.tendsto 0).mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
    have both := grows.mul square
    rw [mul_zero] at both
    refine both.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with size other
    exact div_mul_cancel₀ _ (pow_ne_zero 2 other)
  have slopes := (continuousAt_dslope_same.2 derivative.differentiableAt).tendsto.comp small
  rw [dslope_same, derivative.deriv] at slopes
  refine (grows.mul slopes).congr fun size => ?_
  have split := sub_smul_dslope function 0 (move size)
  rw [sub_zero, smul_eq_mul] at split
  rw [Function.comp_apply, ← split]
  ring

/-- **The training loss bends down.** Along `guessDirection` it falls by `fall · size ^ 2`, up to
smaller terms, with `fall > 0`. -/
theorem tendsto_meanLoss_curve (bound_pos : 0 < activationBound) : ∃ fall > 0,
    Tendsto (fun size : ℝ => (meanLoss (shape := trainedShape) activationBound univ
        (guessPoint activationBound + size • guessDirection) -
      meanLoss (shape := trainedShape) activationBound univ (guessPoint activationBound)) /
        size ^ 2) (𝓝[≠] 0) (𝓝 (-fall)) := by
  obtain ⟨rate, rate_pos, grows⟩ := tendsto_carriedWrite bound_pos
  have factor_pos : 0 < writeScale trainedShape / 100 := div_pos (writeScale_pos _) (by norm_num)
  set factor := writeScale trainedShape / 100
  set count : Question → ℝ := fun question =>
    isOne question.1.1 + isOne (question.1.2 : ZMod 97) + isOne question.2 with count_eq
  set move : Question → ℝ → ℝ := fun question size => factor *
    carriedWrite activationBound (if question.2 = 0 then 2 else 0) (size * count question)
    with move_eq
  set speed : Question → ℝ := fun question =>
    if question.2 = 0 then factor * (rate * count question ^ 2) else 0 with speed_eq
  have moves (question : Question) :
      Tendsto (fun size => move question size / size ^ 2) (𝓝[≠] 0) (𝓝 (speed question)) := by
    by_cases zero : question.2 = 0
    · simp only [move_eq, speed_eq, zero, ite_true, mul_div_assoc]
      exact (tendsto_carriedWrite_mul grows _).const_mul _
    · simp only [move_eq, speed_eq, zero, ite_false, carriedWrite_closed, mul_zero, zero_div]
      exact tendsto_const_nhds
  set row : Question → ℝ → ℝ := fun question rise => crossEntropy (fun other =>
    baseScore activationBound question.1.1 question.2 other + rise * isOne other)
      (answer question) with row_eq
  have loss (size : ℝ) : meanLoss (shape := trainedShape) activationBound univ
      (guessPoint activationBound + size • guessDirection) =
        (∑ question, row question (move question size)) / 903264 := by
    rw [meanLoss_univ_eq, taskLoss, Landscape.Neural.meanCrossEntropy, card_univ,
      Grokking.FlatSpectrum.DivisionSum.card_question]
    refine congrArg₂ _ (sum_congr rfl fun question _ => ?_) (by norm_num)
    refine congrArg (crossEntropy · (answer question)) (funext fun other => ?_)
    have scores := residueScores_guess activationBound size question other
    rw [guessWeights] at scores
    rw [scores, move_eq]
    simp only [guessRow, isOne, count_eq, factor]
    split_ifs <;> ring
  set share : Question → ℝ := fun question =>
    Real.exp (baseScore activationBound question.1.1 question.2 1) /
      ∑ other, Real.exp (baseScore activationBound question.1.1 question.2 other) with share_eq
  have limit : Tendsto (fun size : ℝ => (∑ question, (row question (move question size) -
      row question 0) / size ^ 2) / 903264) (𝓝[≠] 0) (𝓝 ((∑ question, speed question *
        (share question - isOne (answer question))) / 903264)) :=
    (tendsto_finsetSum _ fun question _ => tendsto_sub_div_sq
      (hasDerivAt_crossEntropy_one _ _) (moves question)).div_const _
  have still (question : Question) : move question 0 = 0 := by
    simp only [move_eq, zero_mul, carriedWrite_zero, mul_zero]
  have negative : ∑ question, speed question * (share question - isOne (answer question)) < 0 := by
    refine (sum_le_sum fun question _ => ?_).trans_lt
      ((mul_sum _ _ _).symm.trans_lt (mul_neg_of_pos_of_neg (mul_pos factor_pos rate_pos)
        sum_bend_neg))
    by_cases zero : question.2 = 0
    · have none : isOne 0 = 0 := by rw [isOne, ite_eq_right (by decide)]
      have bends := mul_le_mul_of_nonneg_left (bend_le bound_pos zero)
        (mul_pos factor_pos rate_pos).le
      simp only [speed_eq, share_eq, count_eq, zero, none, ite_true, add_zero, one_mul]
      refine le_of_eq_of_le ?_ bends
      rw [shareOfOne]
      ring
    · simp only [speed_eq, zero, ite_false, zero_mul, mul_zero, le_refl]
  refine ⟨-((∑ question, speed question * (share question - isOne (answer question))) / 903264),
    neg_pos.2 (div_neg_of_neg_of_pos negative (by norm_num)), ?_⟩
  rw [neg_neg]
  refine limit.congr fun size => ?_
  have start := loss 0
  rw [zero_smul, add_zero] at start
  simp only [still] at start
  rw [loss, start, ← sum_div, sum_sub_distrib]
  ring

open scoped Classical in
/-- **At a checkpoint with the answers of the standstill the second derivative is the first that
feels the right answers.** At the recorded shape there are a checkpoint and a direction with this:

* the attentions read of a number only whether it is `0`, so the gradient of the loss is that of the
  loss with labels drawn from the guess (`gradient_meanLoss_of_onlyZeroRead`);
* 18,624 answers are right, 2/97 of all, and the loss is below `96 / 97 · log 96 + 1 / 200`;
* after a small move of `size` the training loss is less than the loss with labels drawn from the
  guess by nearly `gain · size ^ 2`, and less than it was before the move by nearly
  `fall · size ^ 2`, both with a positive factor.

The checkpoint and the direction are made by hand. It is not said that the gradient is `0` there, so
the checkpoint is not said to be a saddle, and nothing says that training goes this way or how long
it takes. The square holds for small moves only: RMSNorm bounds what block `0` can write. -/
theorem exists_standstill_second_order (bound_pos : 0 < activationBound) :
    ∃ point direction : EuclideanSpace ℝ (Coordinate trainedShape),
      OnlyZeroRead (shape := trainedShape) (WithLp.ofLp point) ∧
      #{question | LargestLogit (shape := trainedShape) activationBound (WithLp.ofLp point)
        question} = 18624 ∧
      meanLoss (shape := trainedShape) activationBound univ point <
        96 / 97 * Real.log 96 + 1 / 200 ∧
      (∃ gain > 0, Tendsto (fun size : ℝ =>
        (guessedMeanLoss (shape := trainedShape) activationBound (point + size • direction) -
          meanLoss (shape := trainedShape) activationBound univ (point + size • direction)) /
            size ^ 2) (𝓝[≠] 0) (𝓝 gain)) ∧
      ∃ fall > 0, Tendsto (fun size : ℝ =>
        (meanLoss (shape := trainedShape) activationBound univ (point + size • direction) -
          meanLoss (shape := trainedShape) activationBound univ point) / size ^ 2)
            (𝓝[≠] 0) (𝓝 (-fall)) :=
  ⟨guessPoint activationBound, guessDirection, guessPoint_reads activationBound,
    card_largestLogit_guessPoint bound_pos, meanLoss_guessPoint_lt bound_pos,
    exists_guessedMeanLoss_sub_meanLoss bound_pos, tendsto_meanLoss_curve bound_pos⟩

example := tendsto_meanLoss_curve (activationBound := 6) (by norm_num)

example := exists_standstill_second_order (activationBound := 6) (by norm_num)

end Transformer.CapriMilli.V3
