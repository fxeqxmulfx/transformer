module

public import Transformer.TwoBases.SelfFound.BatchStaysTime

/-!
# Right answers and drawn batches

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `triple_windows` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for how batches are drawn: with replacement, from the
seen half of the questions. The recorded runs of `experiments/capri_milli_mixed` draw `2048` windows
for an update in this way. Here the batches are drawn from all `903264` questions, for the loss is
over all of them.

* `drawn_run_stays_right`: from a loss below `level < rightLevel decay` gradient descent on drawn
  batches keeps all answers right for a number of steps, up to a small probability. The bend and the
  noise come from `lateBend` and from how far `upper` is above `lossFloor`.
* `drawn_run_stays_right_ever`: for ever, if the squared rates have a finite sum.
* `drawn_run_right_for_a_time`: with rates of at most `lateDrawnRate` that add up to at most
  `lateDrawnTime`, with probability at least `1 - exp (-count / 2)`.

`BatchStaysNumbers` puts in the numbers `2048` and `1 / 100` of the recorded runs. The rates are
then below `10 ^ (-20)`.

**What this does not say**: anything about AdamW, about rounding, or about the transformer. And it
starts where all answers are right already.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- The bound of the mean squared stretch of the tables where the loss is at most `excess` above
`lossFloor`, as in `lateBend`. -/
noncomputable def lateMean (decay excess : ℝ) : ℝ :=
  (√(2 * excess / decay) + √(6 * cheapestSquare)) ^ 2 / 6

/-- The bound of the error there. -/
noncomputable def lateError (decay excess : ℝ) : ℝ := (√(2 * excess) + decay) ^ 2 / 2

/-- The bound of the slopes that a batch can see there. -/
noncomputable def lateSteep (decay excess : ℝ) : ℝ :=
  steepest decay (lateMean decay excess) (lateError decay excess) (lossFloor decay + excess)

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ} {decay excess level most budget : ℝ}

/-- No network with a loss of at most `excess` above `lossFloor` is outside these bounds. -/
lemma late_bounds (decay_pos : 0 < decay) (decay_le : decay ≤ 3 / 4) (excess_pos : 0 < excess)
    (medium : lossFloor decay + excess ≤ 1164) (weights : AllWeights k l)
    (low : jointLoss decay weights ≤ lossFloor decay + excess) :
    jointError weights ≤ lateError decay excess ∧
      ∃ (_ : DecidableEq k) (_ : DecidableEq l), meanStretch weights ≤ lateMean decay excess := by
  classical
  have small : jointError weights ≤ 1164 := by
    have : 0 ≤ decay / 2 * ‖weights‖ ^ 2 := by positivity
    have low' : jointError weights + decay / 2 * ‖weights‖ ^ 2 ≤ _ := low
    linarith
  refine ⟨?_, inferInstance, inferInstance,
    meanStretch_le_of_excess decay_pos decay_le excess_pos small low⟩
  have h := pow_le_pow_left₀ (Real.sqrt_nonneg _)
    (error_le_of_excess decay_pos.le decay_le small low) 2
  rw [Real.sq_sqrt (by linarith [jointError_nonneg weights])] at h
  unfold lateError
  linarith

lemma late_floor_pos (decay_pos : 0 < decay) (decay_le : decay ≤ 3 / 4) (excess_pos : 0 < excess) :
    0 < lossFloor decay + excess := by
  have := mul_nonneg decay_pos.le (show 0 ≤ 291 * cheapestSquare - decay / 8 by
    linarith [cheapestSquare_mem.1])
  unfold lossFloor
  linarith

/-- **All answers stay right for a number of steps with drawn batches**, up to a small probability.
The `level` is below `rightLevel` and has some room to `lossFloor decay + excess`. The rates are
small beside the bend and this room, and their squares add up to at most `budget`.

**What it does not say**: that a run gets below `rightLevel`, or that a rate in use is this small.
-/
theorem drawn_run_stays_right (decay_pos : 0 < decay) (decay_le : decay ≤ 2 / 3)
    (excess_pos : 0 < excess) (medium : lossFloor decay + excess ≤ 1164)
    (below : level < rightLevel decay) (count_pos : 0 < count) (most_pos : 0 < most)
    (slow : most * lateBend decay excess * count ≤ 1)
    (room : 2 * most * lateSteep decay excess ^ 2 ≤ lossFloor decay + excess - level)
    {rates : ℕ → ℝ} {last : ℕ} (rates_mem : ∀ time < last, 0 ≤ rates time ∧ rates time ≤ most)
    (squares : ∑ time ∈ range last, rates time ^ 2 ≤ budget) (start : AllWeights k l) :
    1 - ENNReal.ofReal (Real.exp (-(sharpness count most (lateSteep decay excess) *
        (level - jointLoss decay start - lateBend decay excess *
          noiseBound (lateMean decay excess) (lateError decay excess) / count * budget)))) ≤
      drawsLaw Question count {draws | ∀ time ≤ last, ∀ question,
        PicksFirst (drawnRun (batchStep decay rates) start draws time) question
          (answer question)} :=
  (drawn_run_stays_low decay_pos count_pos (late_floor_pos decay_pos (by linarith) excess_pos)
    (bendsAtMost_lateBend decay_pos (by linarith) excess_pos medium) (lateBend_pos decay_pos _)
    (late_bounds decay_pos (by linarith) excess_pos medium) most_pos slow room rates_mem squares
      start).trans (measure_mono fun _ low time early =>
        picksFirst_of_lt_rightLevel decay_pos.le decay_le ((low time early).trans_lt below))

/-- **All answers stay right for ever**, up to a small probability, if the squared rates of all
steps add up to at most `budget`. The other hypotheses are those of `drawn_run_stays_right`. At
a constant rate they do not. -/
theorem drawn_run_stays_right_ever (decay_pos : 0 < decay) (decay_le : decay ≤ 2 / 3)
    (excess_pos : 0 < excess) (medium : lossFloor decay + excess ≤ 1164)
    (below : level < rightLevel decay) (count_pos : 0 < count) (most_pos : 0 < most)
    (slow : most * lateBend decay excess * count ≤ 1)
    (room : 2 * most * lateSteep decay excess ^ 2 ≤ lossFloor decay + excess - level)
    {rates : ℕ → ℝ} (rates_mem : ∀ time, 0 ≤ rates time ∧ rates time ≤ most)
    (squares : ∀ last, ∑ time ∈ range last, rates time ^ 2 ≤ budget) (start : AllWeights k l) :
    1 - ENNReal.ofReal (Real.exp (-(sharpness count most (lateSteep decay excess) *
        (level - jointLoss decay start - lateBend decay excess *
          noiseBound (lateMean decay excess) (lateError decay excess) / count * budget)))) ≤
      drawsLaw Question count {draws | ∀ time, ∀ question,
        PicksFirst (drawnRun (batchStep decay rates) start draws time) question
          (answer question)} :=
  (drawn_run_stays_low_ever decay_pos count_pos (late_floor_pos decay_pos (by linarith) excess_pos)
    (bendsAtMost_lateBend decay_pos (by linarith) excess_pos medium) (lateBend_pos decay_pos _)
    (late_bounds decay_pos (by linarith) excess_pos medium) most_pos slow room rates_mem squares
      start).trans (measure_mono fun _ low time =>
        picksFirst_of_lt_rightLevel decay_pos.le decay_le ((low time).trans_lt below))

/-- **A rate for batches near the floor of the loss.** -/
noncomputable def lateDrawnRate (count : ℕ) (decay excess rise : ℝ) : ℝ :=
  batchRate count (lateBend decay excess) (lateSteep decay excess) rise

/-- **For how long the answers stay right there**, as a bound of the sum of the rates. -/
noncomputable def lateDrawnTime (count : ℕ) (decay excess : ℝ) : ℝ :=
  batchTime count (lateBend decay excess)

/-- **All answers stay right for some time with drawn batches and small rates**, with probability at
least `1 - exp (-count / 2)`. The loss at the start is more than `rise` below `rightLevel`, and
`2 * rise` or more below `lossFloor decay + excess`. No rate is above `lateDrawnRate`, and all of
them add up to at most `lateDrawnTime`.

**What it does not say**: that a run gets there, or that a rate in use is this small. -/
theorem drawn_run_right_for_a_time (decay_pos : 0 < decay) (decay_le : decay ≤ 2 / 3)
    (excess_pos : 0 < excess) (medium : lossFloor decay + excess ≤ 1164) (count_pos : 0 < count)
    {rise : ℝ} (rise_pos : 0 < rise) {start : AllWeights k l}
    (inside : jointLoss decay start + 2 * rise ≤ lossFloor decay + excess)
    (below : jointLoss decay start + rise < rightLevel decay) {rates : ℕ → ℝ} {last : ℕ}
    (rates_mem : ∀ time < last,
      0 ≤ rates time ∧ rates time ≤ lateDrawnRate count decay excess rise)
    (short : ∑ time ∈ range last, rates time ≤ lateDrawnTime count decay excess) :
    1 - ENNReal.ofReal (Real.exp (-(count / 2))) ≤ drawsLaw Question count {draws | ∀ time ≤ last,
      ∀ question, PicksFirst (drawnRun (batchStep decay rates) start draws time) question
        (answer question)} :=
  (drawn_run_for_a_time decay_pos count_pos (late_floor_pos decay_pos (by linarith) excess_pos)
    (bendsAtMost_lateBend decay_pos (by linarith) excess_pos medium) (lateBend_pos decay_pos _)
    (late_bounds decay_pos (by linarith) excess_pos medium) rise_pos inside rates_mem short).trans
      (measure_mono fun _ low time early =>
        picksFirst_of_lt_rightLevel decay_pos.le decay_le ((low time early).trans_lt below))

/-- **In steps**: the first `3613056 * count ^ 2` steps with rates of at most `lateDrawnRate` are
within `lateDrawnTime`. -/
lemma sum_rates_le_lateDrawnTime (decay_pos : 0 < decay) (count_pos : 0 < count) {rise : ℝ}
    {rates : ℕ → ℝ} {last : ℕ} (last_le : last ≤ 3613056 * count ^ 2)
    (rates_le : ∀ time < last, rates time ≤ lateDrawnRate count decay excess rise) :
    ∑ time ∈ range last, rates time ≤ lateDrawnTime count decay excess :=
  sum_rates_le_batchTime count_pos (lateBend_pos decay_pos _) last_le rates_le

/-- Batches of `2048` questions for `15 * 10 ^ 12` steps, at the weight decay `1 / 100`, from a
network with a loss of at most `1 / 100` above the floor. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), 1 - ENNReal.ofReal (Real.exp (-1024)) ≤
    drawsLaw Question 2048 {draws | ∀ time ≤ 15 * 10 ^ 12, ∀ question, PicksFirst (drawnRun
      (batchStep (1 / 100) fun _ => lateDrawnRate 2048 (1 / 100) (1 / 5) (9 / 100)) start draws
        time) question (answer question)} := by
  obtain ⟨start, low⟩ := exists_low_start
  have h := drawn_run_right_for_a_time (count := 2048) (decay := 1 / 100) (excess := 1 / 5)
    (rise := 9 / 100) (rates := fun _ => lateDrawnRate 2048 (1 / 100) (1 / 5) (9 / 100))
    (last := 15 * 10 ^ 12) (start := start) (by norm_num) (by norm_num) (by norm_num)
    (by unfold lossFloor; linarith [cheapestSquare_mem.2]) (by norm_num) (by norm_num)
    (by linarith) (by unfold rightLevel; unfold lossFloor at low; linarith)
    (fun _ _ => ⟨(batchRate_pos (by norm_num) (lateBend_pos (by norm_num) _) (steepest_pos
      (by norm_num) (late_floor_pos (by norm_num) (by norm_num) (by norm_num)))
        (by norm_num)).le, le_rfl⟩) (sum_rates_le_lateDrawnTime (by norm_num) (by norm_num)
          (by norm_num) fun _ _ => le_rfl)
  rw [show -(((2048 : ℕ) : ℝ) / 2) = -1024 by norm_num] at h
  exact ⟨start, h⟩

end Transformer.TwoBases.SelfFound
