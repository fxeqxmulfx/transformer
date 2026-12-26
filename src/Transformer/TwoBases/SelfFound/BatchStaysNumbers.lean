module

public import Transformer.TwoBases.SelfFound.BatchStaysRight

/-!
# Right answers and drawn batches, with numbers

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, for the batches of `2048` windows.

`stays_right_with_batches_of_2048`: at the weight decay `1 / 100`, from a loss of at most `1 / 100`
above `lossFloor`, with rates of at most `10 ^ (-21)`, all answers are right at each of
`2 * 10 ^ 23` steps with probability at least `1 - exp (-1000)`.
`stays_right_ever_with_batches_of_2048` has this for all steps together, if the rates fall like
`1 / (time + 1)`. The sum of such rates has no bound, but it grows like a logarithm only.

**How small this rate is.** The rates of the recorded runs of the transformer are `10 ^ 19` times
larger. The number of steps makes up for it: the rates add up to `200`, twice the time in which the
weight decay alone takes a weight down by the factor `e`. So the statement is not about a run that
stands still. But no training has so many steps. The rate is small because the numbers are for the
worst network with such a loss: each of the `903264` questions is given the largest slope that the
loss allows to a single one.

**What this does not say**: anything about AdamW, about rounding, or about the transformer. And it
starts where all answers are right already.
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

/-- **With batches of `2048` windows**, the weight decay `1 / 100` and rates of at most
`10 ^ (-21)`, from any network with a loss of at most `1 / 100` above `lossFloor`: with probability
at least `1 - exp (-1000)` all `903264` answers are right at each of the first `2 * 10 ^ 23` steps.

**What it does not say**: that a rate which anybody would take has this property. -/
theorem stays_right_with_batches_of_2048 {start : AllWeights k l}
    (low : jointLoss (1 / 100) start ≤ lossFloor (1 / 100) + 1 / 100) {rates : ℕ → ℝ} {last : ℕ}
    (last_le : last ≤ 2 * 10 ^ 23)
    (rates_mem : ∀ time < last, 0 ≤ rates time ∧ rates time ≤ 1 / 10 ^ 21) :
    1 - ENNReal.ofReal (Real.exp (-1000)) ≤ drawsLaw Question 2048 {draws | ∀ time ≤ last,
      ∀ question, PicksFirst (drawnRun (batchStep (1 / 100) rates) start draws time) question
        (answer question)} := by
  have squares : ∑ time ∈ range last, rates time ^ 2 ≤ 2 / 10 ^ 19 := by
    calc _ ≤ ∑ _time ∈ range last, (1 / 10 ^ 21 : ℝ) ^ 2 := sum_le_sum fun time member => by
          have := rates_mem time (mem_range.mp member)
          exact pow_le_pow_left₀ this.1 this.2 2
      _ = last * (1 / 10 ^ 21 : ℝ) ^ 2 := by rw [sum_const, card_range, nsmul_eq_mul]
      _ ≤ (2 * 10 ^ 23 : ℕ) * (1 / 10 ^ 21 : ℝ) ^ 2 := by gcongr
      _ = _ := by push_cast; norm_num
  obtain ⟨medium, below, slow, room⟩ := numbers_fit
  exact (tsub_le_tsub_left (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr
    (neg_le_neg_iff.mpr (exponent_ge low)))) 1).trans (drawn_run_stays_right (by norm_num)
      (by norm_num) (by norm_num) medium below (by norm_num) (by norm_num) slow room rates_mem
        squares start)

/-- **For ever**: when the rate of step `time` is at most `10 ^ (-21) / (time + 1)`, all answers are
right at every step, with probability at least `1 - exp (-1000)`. -/
theorem stays_right_ever_with_batches_of_2048 {start : AllWeights k l}
    (low : jointLoss (1 / 100) start ≤ lossFloor (1 / 100) + 1 / 100) {rates : ℕ → ℝ}
    (rates_mem : ∀ time : ℕ, 0 ≤ rates time ∧ rates time ≤ 1 / 10 ^ 21 / (time + 1)) :
    1 - ENNReal.ofReal (Real.exp (-1000)) ≤ drawsLaw Question 2048 {draws | ∀ time question,
      PicksFirst (drawnRun (batchStep (1 / 100) rates) start draws time) question
        (answer question)} := by
  have each (last : ℕ) : ∑ time ∈ range last, rates time ^ 2 ≤
      2 / 10 ^ 42 * (1 - 1 / ((last : ℝ) + 1)) := by
    induction last with
    | zero => norm_num
    | succ last previous =>
      rw [sum_range_succ]
      have square := pow_le_pow_left₀ (rates_mem last).1 (rates_mem last).2 2
      have telescope : (1 / 10 ^ 21 / ((last : ℝ) + 1)) ^ 2 ≤
          2 / 10 ^ 42 * (1 / ((last : ℝ) + 1) - 1 / ((last : ℝ) + 1 + 1)) := by
        have positive : (0 : ℝ) < last + 1 := by positivity
        rw [div_sub_div _ _ positive.ne' (by positivity), div_pow, div_mul_div_comm,
          div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith [Nat.cast_nonneg (α := ℝ) last]
      push_cast
      linarith
  have squares (last : ℕ) : ∑ time ∈ range last, rates time ^ 2 ≤ 2 / 10 ^ 19 := by
    have : (0 : ℝ) ≤ 1 / ((last : ℝ) + 1) := by positivity
    linarith [each last]
  obtain ⟨medium, below, slow, room⟩ := numbers_fit
  have small (time : ℕ) : (1 : ℝ) / 10 ^ 21 / (time + 1) ≤ 1 / 10 ^ 21 :=
    div_le_self (by positivity) (by linarith [Nat.cast_nonneg (α := ℝ) time])
  exact (tsub_le_tsub_left (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr
    (neg_le_neg_iff.mpr (exponent_ge low)))) 1).trans (drawn_run_stays_right_ever (by norm_num)
      (by norm_num) (by norm_num) medium below (by norm_num) (by norm_num) slow room
        (fun time => ⟨(rates_mem time).1, (rates_mem time).2.trans (small time)⟩) squares start)

/-- Such starts exist, so the two theorems speak of some runs. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), 1 - ENNReal.ofReal (Real.exp (-1000)) ≤
    drawsLaw Question 2048 {draws | ∀ time ≤ 2 * 10 ^ 23, ∀ question,
      PicksFirst (drawnRun (batchStep (1 / 100) fun _ => 1 / 10 ^ 21) start draws time) question
        (answer question)} := by
  obtain ⟨start, low⟩ := exists_low_start
  exact ⟨start, stays_right_with_batches_of_2048 low le_rfl fun _ _ => ⟨by norm_num, le_rfl⟩⟩

example : ∃ start : AllWeights (Fin 97) (Fin 97), 1 - ENNReal.ofReal (Real.exp (-1000)) ≤
    drawsLaw Question 2048 {draws | ∀ time question, PicksFirst (drawnRun (batchStep (1 / 100)
      fun time => 1 / 10 ^ 21 / (time + 1)) start draws time) question (answer question)} := by
  obtain ⟨start, low⟩ := exists_low_start
  exact ⟨start, stays_right_ever_with_batches_of_2048 low fun _ => ⟨by positivity, le_rfl⟩⟩

end Transformer.TwoBases.SelfFound
