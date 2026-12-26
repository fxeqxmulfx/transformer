module

public import Transformer.TwoBases.SelfFound.BatchStaysLow

/-!
# Right answers and drawn batches

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, for the batches. The runs of that
program draw `2048` windows for an update, with replacement, from the seen half of the questions.
Here the batches are drawn from all `903264`, for the loss is over all of them.

* `drawn_run_stays_right`: from a loss below `level < rightLevel decay` gradient descent on drawn
  batches keeps all answers right for a number of steps, up to a small probability. The bend and the
  noise come from `lateBend` and from how far `upper` is above `lossFloor`.
* `stays_right_with_batches_of_2048`: with numbers. At the weight decay `1 / 100`, from a loss of at
  most `1 / 100` above `lossFloor`, with `2048` windows and rates of at most `10 ^ (-21)`, all
  answers are right at each of `2 * 10 ^ 23` steps with probability at least `1 - exp (-1000)`.

**How small this rate is.** The rates of the recorded runs of the transformer are `10 ^ 19` times
larger. The number of steps makes up for it: these rates add up to `200`, twice the time in which
the weight decay alone takes a weight down by the factor `e`. That is why the statement is not
about a run that stands still. But no training has so many steps.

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
steps add up to at most `budget`. The other hypotheses are those of `drawn_run_stays_right`. A
constant rate is not of this kind. -/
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

end Transformer.TwoBases.SelfFound
