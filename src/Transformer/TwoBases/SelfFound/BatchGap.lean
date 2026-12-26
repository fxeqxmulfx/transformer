module

public import Transformer.TwoBases.SelfFound.BatchLevel
public import Transformer.TwoBases.SelfFound.BatchSlope

/-!
# The slope that a batch of questions sees

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, for the batches.

* `batchSlope decay weights batch`: the slopes at the questions of the batch, times the number
  `903264` of all questions over that of the batch, and the weight decay. It is the gradient of the
  loss in the mean over all batches.
* `questionGap`: how far the slope at one question, times `903264`, is from the sum of all slopes.
  Its mean is `0` (`sum_inner_questionGap`).
* `slopeBound mean error = √(12 * mean ^ 5 * error)`: no slope at one question is larger, where
  `mean` bounds the mean squared stretch of the six tables and `error` the error.
  `expect_questionGap_sq_le`: the noise of one question is at most `903264` times its square. So the
  noise goes to `0` with the error, and a network that fits the labels has none.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped BigOperators
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ}

lemma card_question : Fintype.card Question = 903264 := by
  simp only [Fintype.card_prod, ZMod.card, ZMod.card_units_eq_totient,
    Nat.totient_prime (by norm_num : Nat.Prime 97)]

/-- **The slope that a batch sees**, as an estimate of the gradient of the loss on all questions. -/
noncomputable def batchSlope (decay : ℝ) (weights : AllWeights k l) (batch : Fin count → Question) :
    AllWeights k l :=
  (903264 / count : ℝ) • ∑ window, questionSlope weights (batch window) + decay • weights

/-- What the slope at one question, times the number of all questions, has beside the sum of all
slopes. -/
noncomputable def questionGap (decay : ℝ) (weights : AllWeights k l) (question : Question) :
    AllWeights k l :=
  (903264 : ℝ) • questionSlope weights question -
    (gradient (jointLoss decay) weights - decay • weights)

/-- The gaps of all questions are `0` in the mean, in every direction. -/
lemma sum_inner_questionGap (decay : ℝ) (weights direction : AllWeights k l) :
    ∑ question, inner ℝ (questionGap decay weights question) direction = 0 := by
  simp only [questionGap, inner_sub_left, real_inner_smul_left, inner_gradient_eq_sum,
    add_sub_cancel_right, sum_sub_distrib, ← mul_sum, sum_const, card_univ, card_question]
  rw [nsmul_eq_mul]
  push_cast
  ring

/-- The slope that a batch sees is the gradient and the mean of the gaps. -/
lemma batchSlope_eq (count_pos : 0 < count) (decay : ℝ) (weights : AllWeights k l)
    (batch : Fin count → Question) : batchSlope decay weights batch =
      batchMeanOf (gradient (jointLoss decay) weights) (questionGap decay weights) batch := by
  have count_ne : (count : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr count_pos.ne'
  simp only [batchMeanOf, questionGap, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin,
    ← smul_sum, batchSlope, smul_sub]
  rw [← Nat.cast_smul_eq_nsmul ℝ, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, smul_smul, smul_smul,
    inv_mul_cancel₀ count_ne, one_smul, one_smul, inv_mul_eq_div]
  abel

/-- No slope at one question is larger than this. -/
noncomputable def slopeBound (mean error : ℝ) : ℝ := √(12 * mean ^ 5 * error)

section Bounds

variable [DecidableEq k] [DecidableEq l] {weights : AllWeights k l} {mean error : ℝ}
  (stretched : meanStretch weights ≤ mean) (errs : jointError weights ≤ error)

include stretched errs

lemma norm_questionSlope_le (question : Question) :
    ‖questionSlope weights question‖ ≤ slopeBound mean error := by
  refine Real.le_sqrt_of_sq_le ((norm_questionSlope_sq_le weights question).trans ?_)
  have := (meanStretch_nonneg weights).trans stretched
  have := meanStretch_nonneg weights
  have := questionError_nonneg weights question
  have := (questionError_le weights question).trans errs
  gcongr

lemma norm_sum_questionSlope_le (decay : ℝ) :
    ‖gradient (jointLoss decay) weights - decay • weights‖ ≤ 903264 * slopeBound mean error := by
  set whole := gradient (jointLoss decay) weights - decay • weights with whole_eq
  have own : ‖whole‖ * ‖whole‖ ≤ 903264 * slopeBound mean error * ‖whole‖ := by
    rw [← real_inner_self_eq_norm_mul_norm]
    nth_rewrite 1 [whole_eq]
    rw [inner_sub_left, inner_gradient_eq_sum, real_inner_smul_left, add_sub_cancel_right]
    refine (sum_le_card_nsmul univ _ (slopeBound mean error * ‖whole‖)
      fun question _ => ?_).trans ?_
    · exact (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right
        (norm_questionSlope_le stretched errs question) (norm_nonneg _))
    · rw [card_univ, card_question, nsmul_eq_mul]
      push_cast
      linarith
  rcases (norm_nonneg whole).eq_or_lt with zero | positive
  · rw [← zero]
    exact mul_nonneg (by norm_num) (Real.sqrt_nonneg _)
  · exact le_of_mul_le_mul_right own positive

lemma norm_questionGap_le (decay : ℝ) (question : Question) :
    ‖questionGap decay weights question‖ ≤ 2 * 903264 * slopeBound mean error := by
  refine (norm_sub_le _ _).trans ?_
  rw [norm_smul, Real.norm_of_nonneg (by norm_num)]
  linarith [norm_questionSlope_le stretched errs question,
    norm_sum_questionSlope_le stretched errs decay]

omit stretched errs [DecidableEq k] [DecidableEq l] in
/-- The noise of one question is at most `903264` times the sum of the squared slopes. -/
lemma expect_questionGap_sq_le_sum (decay : ℝ) :
    𝔼 question, ‖questionGap decay weights question‖ ^ 2 ≤
      903264 * ∑ question, ‖questionSlope weights question‖ ^ 2 := by
  set whole := gradient (jointLoss decay) weights - decay • weights with whole_eq
  have expand (question : Question) : ‖questionGap decay weights question‖ ^ 2 =
      903264 ^ 2 * ‖questionSlope weights question‖ ^ 2 - ‖whole‖ ^ 2 -
        2 * inner ℝ (questionGap decay weights question) whole := by
    have split : (903264 : ℝ) • questionSlope weights question =
        questionGap decay weights question + whole := (sub_add_cancel _ _).symm
    have square := congrArg (fun vector => ‖vector‖ ^ 2) split
    simp only [norm_smul, mul_pow, norm_add_sq_real] at square
    rw [Real.norm_of_nonneg (by norm_num)] at square
    linarith
  rw [Fintype.expect_eq_sum_div_card, card_question, div_le_iff₀ (by norm_num)]
  simp only [expand, sum_sub_distrib, ← mul_sum, sum_inner_questionGap]
  have : 0 ≤ ∑ _question : Question, ‖whole‖ ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  push_cast
  linarith

/-- **The noise of one question** is at most `903264` times the square of `slopeBound`. -/
theorem expect_questionGap_sq_le (decay : ℝ) :
    𝔼 question, ‖questionGap decay weights question‖ ^ 2 ≤
      903264 * slopeBound mean error ^ 2 := by
  have mean_nonneg := meanStretch_nonneg weights
  have error_nonneg := jointError_nonneg weights
  refine (expect_questionGap_sq_le_sum decay).trans (mul_le_mul_of_nonneg_left ?_ (by norm_num))
  have larger := mean_nonneg.trans stretched
  rw [slopeBound, Real.sq_sqrt (mul_nonneg (by positivity) (error_nonneg.trans errs))]
  calc _ ≤ ∑ question, 12 * meanStretch weights ^ 5 * questionError weights question :=
        sum_le_sum fun question _ => norm_questionSlope_sq_le weights question
    _ = 12 * meanStretch weights ^ 5 * jointError weights := by rw [← mul_sum, sum_questionError]
    _ ≤ _ := by gcongr

/-- The slope that a batch sees is not larger than that of the steepest question and the decay. -/
lemma norm_batchSlope_le (count_pos : 0 < count) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (batch : Fin count → Question) : ‖batchSlope decay weights batch‖ ≤
      903264 * slopeBound mean error + decay * ‖weights‖ := by
  have count_pos' : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  refine (norm_add_le _ _).trans (add_le_add ?_ (by
    rw [norm_smul, Real.norm_of_nonneg decay_nonneg]))
  rw [norm_smul, Real.norm_of_nonneg (by positivity)]
  have sums := norm_sum_le_of_le univ fun window (_ : window ∈ univ) =>
    norm_questionSlope_le stretched errs (batch window)
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at sums
  refine (mul_le_mul_of_nonneg_left sums (by positivity)).trans_eq ?_
  field_simp

end Bounds

/-- The network whose weights are all `1`, and a batch of four times the same question. -/
example := norm_batchSlope_le (k := Fin 97) (l := Fin 97) (weights := WithLp.toLp 2 fun _ => 1)
  le_rfl le_rfl (by norm_num : 0 < 4) (decay := 1 / 100) (by norm_num) fun _ => ((5, 1), 3)

example := expect_questionGap_sq_le (k := Fin 97) (l := Fin 97)
  (weights := WithLp.toLp 2 fun _ => 1) le_rfl le_rfl (1 / 100)

end Transformer.TwoBases.SelfFound
