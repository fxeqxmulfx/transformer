module

public import Transformer.TwoBases.SelfFound.JointCostExcess
public import Transformer.TwoBases.SelfFound.JointRateProbe
public import Transformer.TwoBases.SelfFound.JointRateSeen

/-!
# The error on one question and its slope

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. There every step sees the error on
all `903264` questions. A batch sees that on a few of them.

* `questionError weights question`: half the squared error at one question. All of them add up to
  `jointError` (`sum_questionError`).
* `questionSlope weights question`: its gradient. `inner_gradient_eq_sum`: the gradient of the loss
  is the sum of all of them and the weight decay times the weights.
* `norm_questionSlope_sq_le`: the square of the slope at a question is at most `12 * mean ^ 5` times
  the error there, where `mean` is a sixth of the sum of the squared stretches of the six tables. So
  where the errors are small the slopes of single questions are small too.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- Half the squared error against the plain labels at one question. -/
noncomputable def questionError (weights : AllWeights k l) (question : Question) : ℝ :=
  1 / 2 * ∑ candidate : ZMod 97,
    ‖jointScores weights question candidate - if candidate = answer question then 1 else 0‖ ^ 2

lemma questionError_nonneg (weights : AllWeights k l) (question : Question) :
    0 ≤ questionError weights question := by
  unfold questionError
  positivity

lemma sum_questionError (weights : AllWeights k l) :
    ∑ question, questionError weights question = jointError weights :=
  (mul_sum _ _ _).symm

/-- One of finitely many numbers that are not negative is at most their sum. -/
lemma le_univ_sum {index : Type*} [Fintype index] {value : index → ℝ} (nonneg : ∀ i, 0 ≤ value i)
    (one : index) : value one ≤ ∑ i, value i :=
  single_le_sum (fun i _ => nonneg i) (mem_univ one)

lemma questionError_le (weights : AllWeights k l) (question : Question) :
    questionError weights question ≤ jointError weights := by
  rw [← sum_questionError]
  exact le_univ_sum (questionError_nonneg weights) question

/-- The gradient of the error at one question. -/
noncomputable def questionSlope (weights : AllWeights k l) (question : Question) : AllWeights k l :=
  gradient (fun weights => questionError weights question) weights

lemma contDiff_questionError (question : Question) :
    ContDiff ℝ 1 fun weights : AllWeights k l => questionError weights question :=
  contDiff_const.mul (ContDiff.sum fun candidate _ =>
    (((contDiff_jointScores question candidate).of_le (by norm_num)).sub contDiff_const).norm_sq ℝ)

/-- The gradient of a function along a direction is its derivative along the line. -/
lemma inner_gradient_eq_deriv {loss : AllWeights k l → ℝ} {weights : AllWeights k l}
    (differentiable : DifferentiableAt ℝ loss weights) (direction : AllWeights k l) :
    inner ℝ (gradient loss weights) direction =
      deriv (fun time : ℝ => loss (weights + time • direction)) 0 := by
  have move : HasDerivAt (fun time : ℝ => weights + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add weights
  exact (HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) differentiable.hasGradientAt.hasFDerivAt move
    (by simp)).deriv.symm

/-- The slope at one question along a direction. -/
theorem inner_questionSlope (weights direction : AllWeights k l) (question : Question) :
    inner ℝ (questionSlope weights question) direction =
      ∑ candidate, inner ℝ (scoreGap weights question.1 (question.2, candidate))
        (scoreSpeed weights direction question.1 (question.2, candidate)) := by
  have move (candidate : ZMod 97) :
      HasDerivAt (fun time : ℝ => jointScores (weights + time • direction) question candidate)
        (scoreSpeed weights direction question.1 (question.2, candidate)) 0 := by
    simp only [jointScores_line]
    rw [scoreSpeed, Matrix.sum_apply, ← sum_first]
    exact hasDerivAt_polynomial (fun changed => mixedScores (exchange weights direction changed)
      question.1 (question.2, candidate)) card 0
  rw [questionSlope, inner_gradient_eq_deriv
    ((contDiff_questionError question).differentiable one_ne_zero weights)]
  refine ((HasDerivAt.fun_sum (u := (univ : Finset (ZMod 97))) fun candidate _ =>
    ((move candidate).sub_const (if candidate = answer question then 1 else 0)).norm_sq).const_mul
      (1 / 2 : ℝ)).deriv.trans ?_
  simp only [zero_smul, add_zero, scoreGap_apply, ← mul_sum]
  ring

lemma sum_inner_questionSlope (weights direction : AllWeights k l) :
    ∑ question, inner ℝ (questionSlope weights question) direction =
      ∑ pair, ∑ rest,
        inner ℝ (scoreGap weights pair rest) (scoreSpeed weights direction pair rest) := by
  rw [← sum_entries fun pair rest => inner ℝ (scoreGap weights pair rest)
    (scoreSpeed weights direction pair rest)]
  exact sum_congr rfl fun question _ => inner_questionSlope weights direction question

lemma inner_gradient_jointLoss (decay : ℝ) (weights direction : AllWeights k l) :
    inner ℝ (gradient (jointLoss decay) weights) direction =
      ∑ pair, ∑ rest, inner ℝ (scoreGap weights pair rest)
        (scoreSpeed weights direction pair rest) + decay * inner ℝ weights direction :=
  (inner_gradient_eq_deriv ((analyticOnNhd_jointLoss decay) weights
    (Set.mem_univ _)).differentiableAt direction).trans (deriv_jointLoss decay weights direction)


/-- **The gradient of the loss is the sum of the slopes at all questions** and the weight decay, in
every direction. -/
theorem inner_gradient_eq_sum (decay : ℝ) (weights direction : AllWeights k l) :
    inner ℝ (gradient (jointLoss decay) weights) direction =
      ∑ question, inner ℝ (questionSlope weights question) direction +
        decay * inner ℝ weights direction := by
  rw [inner_gradient_jointLoss, sum_inner_questionSlope]

/-- How fast the scores change along a line, from any six numbers as in `bend_le_of_sizes`. -/
lemma scoreSpeed_sq_le (weights direction : AllWeights k l) {sizes : Fin 6 → ℝ}
    (sizes_nonneg : ∀ slot, 0 ≤ sizes slot)
    (within : ∀ changed : Finset (Fin 6), changed.Nonempty →
      frobeniusSq (mixedScores (exchange weights direction changed)) ≤
        (∏ slot, mixedSizes sizes (tableSizes direction) changed slot) ^ 2) :
    frobeniusSq (scoreSpeed weights direction) ≤
      6 * ((∑ slot, sizes slot ^ 2) / 6) ^ 5 * ‖direction‖ ^ 2 := by
  rw [← sum_tableSizes_sq]
  exact (frobeniusSq_sum_le _ (fun changed _ => mixedSizes_nonneg sizes_nonneg direction changed)
    fun changed member => within changed (card_ne_zero.mp
      ((mem_filter.mp member).2.trans_ne one_ne_zero))).trans
        (first_order_le sizes (tableSizes direction))

/-- **The slope at a question is small where its error is.** -/
theorem norm_questionSlope_sq_le [DecidableEq k] [DecidableEq l] (weights : AllWeights k l)
    (question : Question) : ‖questionSlope weights question‖ ^ 2 ≤
      12 * meanStretch weights ^ 5 * questionError weights question := by
  set slope := questionSlope weights question with slope_eq
  have mean_nonneg := meanStretch_nonneg weights
  have error_nonneg := questionError_nonneg weights question
  have speed : ∑ candidate, ‖scoreSpeed weights slope question.1 (question.2, candidate)‖ ^ 2 ≤
      6 * meanStretch weights ^ 5 * ‖slope‖ ^ 2 := by
    refine le_trans ?_ (scoreSpeed_sq_le weights slope (stretches_nonneg weights)
      fun _ some => frobeniusSq_mixedScores_le weights slope some)
    rw [frobeniusSq, ← sum_entries fun pair rest => ‖scoreSpeed weights slope pair rest‖ ^ 2]
    exact le_univ_sum (value := fun question : Question => ∑ candidate,
      ‖scoreSpeed weights slope question.1 (question.2, candidate)‖ ^ 2)
      (fun _ => sum_nonneg fun _ _ => sq_nonneg _) question
  have gap : ∑ candidate, ‖scoreGap weights question.1 (question.2, candidate)‖ ^ 2 =
      2 * questionError weights question := by
    simp only [questionError, scoreGap_apply]
    ring
  have own : ‖slope‖ ^ 2 ≤ ∑ candidate, ‖scoreGap weights question.1 (question.2, candidate)‖ *
      ‖scoreSpeed weights slope question.1 (question.2, candidate)‖ := by
    rw [← real_inner_self_eq_norm_sq, slope_eq, inner_questionSlope]
    exact sum_le_sum fun candidate _ => real_inner_le_norm _ _
  have product : (‖slope‖ ^ 2) ^ 2 ≤ 2 * questionError weights question *
      (6 * meanStretch weights ^ 5 * ‖slope‖ ^ 2) := by
    refine (pow_le_pow_left₀ (sq_nonneg _) own 2).trans ((sum_mul_sq_le_sq_mul_sq _ _ _).trans ?_)
    rw [gap]
    gcongr
  rcases (sq_nonneg ‖slope‖).eq_or_lt with zero | positive
  · rw [← zero]
    positivity
  · refine le_of_mul_le_mul_right ?_ positive
    linarith

/-- The network whose weights are all `1`, and a question. -/
example := norm_questionSlope_sq_le (k := Fin 97) (l := Fin 97) (WithLp.toLp 2 fun _ => 1)
  ((5, 1), 3)

end Transformer.TwoBases.SelfFound
