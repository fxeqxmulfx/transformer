module

public import Transformer.TwoBases.SelfFound.BatchGap
public import Transformer.Landscape.SaddleAvoidance.RiseStep
public import Transformer.TwoBases.SelfFound.JointWatch

/-!
# How far the loss of both layers rises when batches are drawn

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, for the batches.

`batchStep decay rates` takes at step `time` the rate `rates time` times the slope that the batch
sees (`batchSlope`). This is gradient descent on batches, without moments.

* `steepest decay mean error upper`: no slope that a batch sees, and no gap of a question, is larger
  where the loss is at most `upper`, the mean squared stretch of the tables at most `mean` and the
  error at most `error`.
* `isSteady_batchStep`: with rates of at most `most`, where `most * bend * count ≤ 1` and
  `2 * most * steepest ^ 2` is at most the room between `level` and `upper`, every step from a loss
  of at most `level` is steady.
* `drawn_run_stays_low`: so the loss stays at most `level` for a number of steps, up to a small
  probability.

`BatchStaysRight` has the numbers near the floor of the loss, where all answers are right.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ}

/-- **Gradient descent on drawn batches**, with weight decay and a rate for every step. -/
noncomputable def batchStep (decay : ℝ) (rates : ℕ → ℝ) (time : ℕ) (weights : AllWeights k l)
    (batch : Fin count → Question) : AllWeights k l :=
  weights - rates time • batchSlope decay weights batch

/-- A bound of every slope that a batch can see, and of every gap. -/
noncomputable def steepest (decay mean error upper : ℝ) : ℝ :=
  2 * 903264 * slopeBound mean error + √(2 * decay * upper)

/-- A bound of the noise of one question. -/
noncomputable def noiseBound (mean error : ℝ) : ℝ := 903264 * slopeBound mean error ^ 2

/-- What `most` leaves to the exponent for each unit of the loss. -/
noncomputable def sharpness (count : ℕ) (most steep : ℝ) : ℝ := count / (2 * most * steep ^ 2)

section Steady

variable {decay level upper mean error bend most : ℝ}

lemma steepest_pos (decay_pos : 0 < decay) (upper_pos : 0 < upper) :
    0 < steepest decay mean error upper :=
  add_pos_of_nonneg_of_pos (mul_nonneg (by norm_num) (Real.sqrt_nonneg _))
    (Real.sqrt_pos.mpr (by positivity))

/-- The noise of one question beside the largest slope of a batch: all questions add up to a slope
that is as many times as large, but to a mean square only once. -/
lemma noiseBound_le_steepest (decay mean error upper : ℝ) :
    4 * 903264 * noiseBound mean error ≤ steepest decay mean error upper ^ 2 := by
  have slope_nonneg : 0 ≤ slopeBound mean error := Real.sqrt_nonneg _
  have base : 2 * 903264 * slopeBound mean error ≤ steepest decay mean error upper :=
    le_add_of_nonneg_right (Real.sqrt_nonneg _)
  refine le_trans (le_of_eq ?_) (pow_le_pow_left₀ (mul_nonneg (by norm_num) slope_nonneg) base 2)
  unfold noiseBound
  ring

/-- **A step with a drawn batch is steady** where the loss is at most `level`. -/
theorem isSteady_batchStep (decay_pos : 0 < decay) (count_pos : 0 < count) (upper_pos : 0 < upper)
    (bends : BendsAtMost (jointLoss decay : AllWeights k l → ℝ) upper bend) (bend_pos : 0 < bend)
    (bounds : ∀ weights : AllWeights k l, jointLoss decay weights ≤ upper →
      jointError weights ≤ error ∧ ∃ (_ : DecidableEq k) (_ : DecidableEq l),
        meanStretch weights ≤ mean)
    (most_pos : 0 < most) (slow : most * bend * count ≤ 1)
    (room : 2 * most * steepest decay mean error upper ^ 2 ≤ upper - level)
    {rates : ℕ → ℝ} {time : ℕ} (rate_nonneg : 0 ≤ rates time) (rate_le : rates time ≤ most)
    {weights : AllWeights k l} (low : jointLoss decay weights ≤ level) :
    IsSteady (count := count) (jointLoss decay) (sharpness count most (steepest decay mean error
      upper)) (bend * rates time ^ 2 * noiseBound mean error / count) weights
        (batchStep decay rates time weights) := by
  set steep := steepest decay mean error upper with steep_eq
  set rate := rates time
  have steep_pos : 0 < steep := steepest_pos decay_pos upper_pos
  have count_pos' : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  have count_ge : (1 : ℝ) ≤ count := Nat.one_le_cast.mpr count_pos
  have below : jointLoss decay weights ≤ upper := by
    have : 0 ≤ 2 * most * steep ^ 2 := by positivity
    linarith
  obtain ⟨errs, _, _, stretched⟩ := bounds weights below
  have slope_nonneg : 0 ≤ slopeBound mean error := Real.sqrt_nonneg _
  have decayed : decay * ‖weights‖ ≤ √(2 * decay * upper) := by
    refine Real.le_sqrt_of_sq_le ?_
    have error_nonneg := jointError_nonneg weights
    have below' : jointError weights + decay / 2 * ‖weights‖ ^ 2 ≤ upper := below
    nlinarith [mul_le_mul_of_nonneg_left (show decay / 2 * ‖weights‖ ^ 2 ≤ upper by linarith)
      decay_pos.le]
  have seen (batch : Fin count → Question) : ‖batchSlope decay weights batch‖ ≤ steep := by
    refine (norm_batchSlope_le stretched errs count_pos decay_pos.le batch).trans ?_
    rw [steep_eq, steepest]
    linarith
  have whole : ‖gradient (jointLoss decay) weights‖ ≤ steep := by
    have h := norm_add_le (gradient (jointLoss decay) weights - decay • weights) (decay • weights)
    rw [sub_add_cancel, norm_smul, Real.norm_of_nonneg decay_pos.le] at h
    refine h.trans ?_
    rw [steep_eq, steepest]
    linarith [norm_sum_questionSlope_le stretched errs decay]
  have gaps (question : Question) : ‖questionGap decay weights question‖ ≤ steep := by
    refine (norm_questionGap_le stretched errs decay question).trans ?_
    rw [steep_eq, steepest]
    linarith [Real.sqrt_nonneg (2 * decay * upper)]
  have noise_nonneg : 0 ≤ noiseBound mean error := by
    unfold noiseBound
    positivity
  have noise_le : 4 * noiseBound mean error ≤ steep ^ 2 := by
    linarith [noiseBound_le_steepest decay mean error upper]
  have sharp_nonneg : 0 ≤ sharpness count most steep := by
    unfold sharpness
    positivity
  have sharp_mul : sharpness count most steep * most * steep ^ 2 = count / 2 := by
    unfold sharpness
    field_simp
  have sharp_rate : sharpness count most steep * rate * steep ^ 2 ≤ count / 2 := by
    rw [← sharp_mul]
    gcongr
  have product_nonneg : 0 ≤ sharpness count most steep * rate := mul_nonneg sharp_nonneg rate_nonneg
  refine isSteady_of_bend (whole := gradient (jointLoss decay) weights)
    (gap := questionGap decay weights) (rate := rate) (reach := steep)
    (sum_inner_questionGap decay weights) count_pos rate_nonneg bend_pos.le sharp_nonneg gaps
    (expect_questionGap_sq_le stretched errs decay) ?_ ?_ ?_ ?_ fun batch => ?_
  · calc rate * bend ≤ most * bend := by gcongr
      _ ≤ most * bend * count := le_mul_of_one_le_right (by positivity) count_ge
      _ ≤ 1 := slow
  · unfold noiseBound at noise_le
    nlinarith [mul_le_mul_of_nonneg_left noise_le product_nonneg]
  · have pair : ‖gradient (jointLoss decay) weights‖ * steep ≤ steep ^ 2 := by
      rw [sq]
      gcongr
    nlinarith [mul_le_mul_of_nonneg_left pair product_nonneg]
  · calc sharpness count most steep * bend * rate ^ 2 * steep ^ 2 =
          sharpness count most steep * rate * steep ^ 2 * (rate * bend) := by ring
      _ ≤ count / 2 * (most * bend) := by gcongr
      _ ≤ 1 := by linarith
  · have h := add_le_of_level (change := -(rate • batchSlope decay weights batch))
      (analyticOnNhd_jointLoss decay).contDiff bends bend_pos below (by
        have size : ‖-(rate • batchSlope decay weights batch)‖ ≤ most * steep := by
          rw [norm_neg, norm_smul, Real.norm_of_nonneg rate_nonneg]
          exact mul_le_mul rate_le (seen batch) (norm_nonneg _) most_pos.le
        have first : inner ℝ (gradient (jointLoss decay) weights)
            (-(rate • batchSlope decay weights batch)) ≤ steep * (most * steep) :=
          (real_inner_le_norm _ _).trans (mul_le_mul whole size (norm_nonneg _) steep_pos.le)
        have second : bend / 2 * ‖-(rate • batchSlope decay weights batch)‖ ^ 2 ≤
            most * steep ^ 2 / 2 := by
          have fast : most * bend ≤ 1 :=
            (le_mul_of_one_le_right (by positivity) count_ge).trans slow
          calc _ ≤ bend / 2 * (most * steep) ^ 2 := by gcongr
            _ = most * bend * (most * steep ^ 2 / 2) := by ring
            _ ≤ 1 * (most * steep ^ 2 / 2) := by gcongr
            _ = _ := one_mul _
        have : 0 ≤ most * steep ^ 2 := by positivity
        nlinarith)
    rw [inner_neg_right, real_inner_smul_right, norm_neg, norm_smul,
      Real.norm_of_nonneg rate_nonneg, ← sub_eq_add_neg] at h
    rw [← batchSlope_eq count_pos, batchStep]
    refine h.trans (le_of_eq ?_)
    ring

end Steady

end Transformer.TwoBases.SelfFound
