module

public import Transformer.TwoBases.SelfFound.BatchStaysRight

/-!
# The bounds near the floor of the loss, in numbers

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

The bend, the slopes and the noise of `BatchStaysRight` for a loss of at most `1 / 5` above
`lossFloor` at the weight decay `1 / 100`. `BatchStaysNumbers` puts them into the theorems.

* `lateBend_le`, `lateSteep_sq_le`, `noiseBound_le`: the bend is at most `34 * 10 ^ 6`, the squared
  slope that a batch can see at most `464 * 10 ^ 17`, the noise of one question at most
  `12839 * 10 ^ 9`.
* `rate_and_time_fit`: for batches of `2048` the rate `10 ^ (-21)` and the time `200` are allowed.
* `exponent_ge`, `numbers_fit`: the same for the theorem on the sum of the squared rates.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

lemma lateMean_le : lateMean (1 / 100) (1 / 5) ≤ 224 / 10 := by
  have one : √(2 * (1 / 5) / (1 / 100)) ≤ 6325 / 1000 :=
    Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  have two : √(6 * cheapestSquare) ≤ 5247 / 1000 :=
    Real.sqrt_le_iff.mpr ⟨by norm_num, by linarith [cheapestSquare_mem.2]⟩
  calc _ ≤ (6325 / 1000 + 5247 / 1000 : ℝ) ^ 2 / 6 := by unfold lateMean; gcongr
    _ ≤ 224 / 10 := by norm_num

lemma lateError_le : lateError (1 / 100) (1 / 5) ≤ 21 / 100 := by
  have one : √(2 * (1 / 5)) ≤ 6325 / 10000 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  calc _ ≤ (6325 / 10000 + 1 / 100 : ℝ) ^ 2 / 2 := by unfold lateError; gcongr
    _ ≤ 21 / 100 := by norm_num

lemma lateMean_nonneg (decay excess : ℝ) : 0 ≤ lateMean decay excess := by
  unfold lateMean
  positivity

lemma lateBend_le : lateBend (1 / 100) (1 / 5) ≤ 34 * 10 ^ 6 := by
  have bend : lateBend (1 / 100) (1 / 5) ≤ bendOf (224 / 10) (21 / 100) (1 / 100) :=
    bendOf_mono (lateMean_nonneg _ _) lateMean_le lateError_le
  have root : √(2 * (21 / 100) : ℝ) ≤ 65 / 100 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
  refine bend.trans ?_
  unfold bendOf
  nlinarith

lemma slopeBound_le : slopeBound (lateMean (1 / 100) (1 / 5)) (lateError (1 / 100) (1 / 5)) ≤
    3770 := by
  have mean_nonneg := lateMean_nonneg (1 / 100) (1 / 5)
  have error_nonneg : 0 ≤ lateError (1 / 100) (1 / 5) := by unfold lateError; positivity
  refine Real.sqrt_le_iff.mpr ⟨by norm_num, ?_⟩
  calc _ ≤ 12 * (224 / 10 : ℝ) ^ 5 * (21 / 100) := by
        gcongr
        exacts [lateMean_le, lateError_le]
    _ ≤ 3770 ^ 2 := by norm_num

lemma lateSteep_le : lateSteep (1 / 100) (1 / 5) ≤ 6811 * 10 ^ 6 := by
  have floor : lossFloor (1 / 100) + 1 / 5 ≤ 14 := by
    unfold lossFloor
    linarith [cheapestSquare_mem.2]
  have root : √(2 * (1 / 100) * (lossFloor (1 / 100) + 1 / 5)) ≤ 1 :=
    Real.sqrt_le_iff.mpr ⟨by norm_num, by linarith⟩
  unfold lateSteep steepest
  linarith [slopeBound_le]

lemma lateSteep_sq_le : lateSteep (1 / 100) (1 / 5) ^ 2 ≤ 464 * 10 ^ 17 :=
  (pow_le_pow_left₀ (steepest_pos (by norm_num) (late_floor_pos (by norm_num) (by norm_num)
    (by norm_num))).le lateSteep_le 2).trans (by norm_num)

lemma noiseBound_le :
    noiseBound (lateMean (1 / 100) (1 / 5)) (lateError (1 / 100) (1 / 5)) ≤ 12839 * 10 ^ 9 := by
  have square := pow_le_pow_left₀ (Real.sqrt_nonneg _) slopeBound_le 2
  unfold noiseBound
  unfold slopeBound at square ⊢
  linarith

/-- What the exponent of `drawn_run_stays_right` is with these numbers, where the squared rates add
up to at most `2 / 10 ^ 19`. -/
lemma exponent_ge {start : AllWeights k l}
    (low : jointLoss (1 / 100) start ≤ lossFloor (1 / 100) + 1 / 100) :
    1000 ≤ sharpness 2048 (1 / 10 ^ 21) (lateSteep (1 / 100) (1 / 5)) *
      (lossFloor (1 / 100) + 1 / 10 - jointLoss (1 / 100) start - lateBend (1 / 100) (1 / 5) *
        noiseBound (lateMean (1 / 100) (1 / 5)) (lateError (1 / 100) (1 / 5)) / (2048 : ℕ) *
          (2 / 10 ^ 19)) := by
  have steep_pos : 0 < lateSteep (1 / 100) (1 / 5) :=
    steepest_pos (by norm_num) (late_floor_pos (by norm_num) (by norm_num) (by norm_num))
  have cost : lateBend (1 / 100) (1 / 5) * noiseBound (lateMean (1 / 100) (1 / 5))
      (lateError (1 / 100) (1 / 5)) / (2048 : ℕ) * (2 / 10 ^ 19) ≤ 43 / 1000 := by
    have product := mul_le_mul lateBend_le noiseBound_le (noiseBound_nonneg _ _) (by norm_num)
    push_cast
    linarith
  have sharp : 22000 ≤ sharpness 2048 (1 / 10 ^ 21) (lateSteep (1 / 100) (1 / 5)) := by
    unfold sharpness
    rw [le_div_iff₀ (by positivity)]
    push_cast
    linarith [lateSteep_sq_le]
  calc (1000 : ℝ) ≤ 22000 * (47 / 1000) := by norm_num
    _ ≤ _ := by
        gcongr
        linarith

/-- The other hypotheses of `drawn_run_stays_right` with these numbers. -/
lemma numbers_fit : lossFloor (1 / 100) + 1 / 5 ≤ 1164 ∧
    lossFloor (1 / 100) + 1 / 10 < rightLevel (1 / 100) ∧
    1 / 10 ^ 21 * lateBend (1 / 100) (1 / 5) * (2048 : ℕ) ≤ 1 ∧
    2 * (1 / 10 ^ 21) * lateSteep (1 / 100) (1 / 5) ^ 2 ≤
      lossFloor (1 / 100) + 1 / 5 - (lossFloor (1 / 100) + 1 / 10) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold lossFloor
    linarith [cheapestSquare_mem.2]
  · unfold lossFloor rightLevel
    linarith
  · push_cast
    linarith [lateBend_le]
  · linarith [lateSteep_sq_le]

/-- The hypotheses of `drawn_run_right_for_a_time` with these numbers. -/
lemma rate_and_time_fit : 1 / 10 ^ 21 ≤ lateDrawnRate 2048 (1 / 100) (1 / 5) (95 / 1000) ∧
    200 ≤ lateDrawnTime 2048 (1 / 100) (1 / 5) := by
  have bend_pos := lateBend_pos (decay := 1 / 100) (by norm_num) (1 / 5)
  have steep_pos : 0 < lateSteep (1 / 100) (1 / 5) :=
    steepest_pos (by norm_num) (late_floor_pos (by norm_num) (by norm_num) (by norm_num))
  refine ⟨le_min ?_ ?_, ?_⟩
  · rw [le_div_iff₀ (by positivity)]
    push_cast
    linarith [lateBend_le]
  · rw [le_div_iff₀ (by positivity)]
    linarith [lateSteep_sq_le]
  · rw [lateDrawnTime, batchTime, le_div_iff₀ bend_pos]
    push_cast
    linarith [lateBend_le]

end Transformer.TwoBases.SelfFound
