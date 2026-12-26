module

public import Transformer.TwoBases.SelfFound.BatchStays

/-!
# The probability that the loss of both layers stays low when batches are drawn

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, for the batches. The conditions
on the rates are those of `isSteady_batchStep` in `BatchStays`.

* `drawn_run_stays_low`: gradient descent on drawn batches keeps the loss at most `level` at every
  step up to `last`, up to the probability
  `exp (-sharpness * (level - loss start - bend * noiseBound / count * budget))`, where `budget`
  bounds the sum of the squared rates.
* `drawn_run_stays_low_ever`: the same at all steps together, if the squared rates of all steps add
  up to at most `budget`. At a constant rate they do not. If its product with `decay` is
  below `2`, the loss then gets above every level below `903263 / 2` for almost all sequences of
  batches (`ae_drawn_run_returns` in `BatchReturns`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- Every single unit is an event. -/
instance measurableSingletonClass_units : MeasurableSingletonClass (ZMod 97)ˣ :=
  ⟨fun unit => ⟨{unit.val}, measurableSet_singleton _, by
    ext other
    simp [Units.ext_iff]⟩⟩

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ}
  {decay level upper mean error bend most budget : ℝ}

lemma noiseBound_nonneg (mean error : ℝ) : 0 ≤ noiseBound mean error := by
  unfold noiseBound
  positivity

/-- The costs of some steps, from the sum of their squared rates. -/
lemma sum_cost_le {rates : ℕ → ℝ} (bend_nonneg : 0 ≤ bend) {last : ℕ}
    (squares : ∑ time ∈ range last, rates time ^ 2 ≤ budget) :
    ∑ time ∈ range last, bend * rates time ^ 2 * noiseBound mean error / count ≤
      bend * noiseBound mean error / count * budget := by
  have := noiseBound_nonneg mean error
  calc _ = bend * noiseBound mean error / count * ∑ time ∈ range last, rates time ^ 2 := by
        rw [mul_sum]
        exact sum_congr rfl fun time _ => by ring
    _ ≤ _ := by gcongr

/-- **The loss stays low for a number of steps with drawn batches**, up to a small probability.
Below `upper` the loss bends at most by `bend`, the tables stretch at most by `mean` and the error
is at most `error`. No rate is above `most`, and that is small beside `bend` and the room between
`level` and `upper`. The squared rates up to the step `last` add up to at most `budget`.

**What it does not say**: that the loss falls. And the numbers are for the worst network with such a
loss, so they ask for far smaller rates than a training has. -/
theorem drawn_run_stays_low (decay_pos : 0 < decay) (count_pos : 0 < count) (upper_pos : 0 < upper)
    (bends : BendsAtMost (jointLoss decay : AllWeights k l → ℝ) upper bend) (bend_pos : 0 < bend)
    (bounds : ∀ weights : AllWeights k l, jointLoss decay weights ≤ upper →
      jointError weights ≤ error ∧ ∃ (_ : DecidableEq k) (_ : DecidableEq l),
        meanStretch weights ≤ mean)
    (most_pos : 0 < most) (slow : most * bend * count ≤ 1)
    (room : 2 * most * steepest decay mean error upper ^ 2 ≤ upper - level)
    {rates : ℕ → ℝ} {last : ℕ} (rates_mem : ∀ time < last, 0 ≤ rates time ∧ rates time ≤ most)
    (squares : ∑ time ∈ range last, rates time ^ 2 ≤ budget) (start : AllWeights k l) :
    1 - ENNReal.ofReal (Real.exp (-(sharpness count most (steepest decay mean error upper) *
        (level - jointLoss decay start - bend * noiseBound mean error / count * budget)))) ≤
      drawsLaw Question count {draws | ∀ time ≤ last,
        jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤ level} := by
  have sharp_nonneg : 0 ≤ sharpness count most (steepest decay mean error upper) := by
    unfold sharpness
    positivity
  have leaves := leaves_level_le (name := Question) (count := count) (level := level)
    (step := batchStep decay rates) start sharp_nonneg (last := last)
    (cost := fun time => bend * rates time ^ 2 * noiseBound mean error / count)
    (fun time _ => by
      have := noiseBound_nonneg mean error
      positivity)
    fun time early weights low => isSteady_batchStep decay_pos count_pos upper_pos bends bend_pos
      bounds most_pos slow room (rates_mem time early).1 (rates_mem time early).2 low
  have complement : {draws : ℕ → Fin count → Question | ∀ time ≤ last,
      jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤ level} =
        (LeavesBy (batchStep decay rates) start {here | jointLoss decay here ≤ level} last)ᶜ := by
    ext draws
    simp [LeavesBy]
  rw [complement, prob_compl_eq_one_sub (measurableSet_leavesBy _ _ _ _)]
  refine tsub_le_tsub_left (leaves.trans (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr ?_))) 1
  have := mul_le_mul_of_nonneg_left (sum_cost_le (count := count) (mean := mean) (error := error)
    bend_pos.le squares) sharp_nonneg
  linarith

/-- **The loss stays low for ever**, up to a small probability, when the squared rates of all steps
add up to at most `budget`. The other hypotheses are those of `drawn_run_stays_low`. -/
theorem drawn_run_stays_low_ever (decay_pos : 0 < decay) (count_pos : 0 < count)
    (upper_pos : 0 < upper) (bends : BendsAtMost (jointLoss decay : AllWeights k l → ℝ) upper bend)
    (bend_pos : 0 < bend) (bounds : ∀ weights : AllWeights k l, jointLoss decay weights ≤ upper →
      jointError weights ≤ error ∧ ∃ (_ : DecidableEq k) (_ : DecidableEq l),
        meanStretch weights ≤ mean)
    (most_pos : 0 < most) (slow : most * bend * count ≤ 1)
    (room : 2 * most * steepest decay mean error upper ^ 2 ≤ upper - level)
    {rates : ℕ → ℝ} (rates_mem : ∀ time, 0 ≤ rates time ∧ rates time ≤ most)
    (squares : ∀ last, ∑ time ∈ range last, rates time ^ 2 ≤ budget) (start : AllWeights k l) :
    1 - ENNReal.ofReal (Real.exp (-(sharpness count most (steepest decay mean error upper) *
        (level - jointLoss decay start - bend * noiseBound mean error / count * budget)))) ≤
      drawsLaw Question count {draws | ∀ time,
        jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤ level} := by
  have every : {draws : ℕ → Fin count → Question | ∀ time,
      jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤ level} =
        ⋂ last, {draws | ∀ time ≤ last,
          jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤ level} := by
    ext draws
    simp only [Set.mem_ofPred_eq, Set.mem_iInter]
    exact ⟨fun low last time _ => low time, fun low time => low time time le_rfl⟩
  have falls : Antitone fun last => {draws : ℕ → Fin count → Question | ∀ time ≤ last,
      jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤ level} :=
    fun first second order draws low time early => low time (early.trans order)
  have measurable (last : ℕ) : MeasurableSet {draws : ℕ → Fin count → Question | ∀ time ≤ last,
      jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤ level} := by
    convert (measurableSet_leavesBy (batchStep decay rates) start
      {here | jointLoss decay here ≤ level} last).compl using 1
    ext draws
    simp [LeavesBy]
  rw [every]
  exact ge_of_tendsto' (tendsto_measure_iInter_atTop
    (fun last => (measurable last).nullMeasurableSet) falls ⟨0, measure_ne_top _ _⟩)
      fun last => drawn_run_stays_low decay_pos count_pos upper_pos bends bend_pos bounds most_pos
        slow room (fun time _ => rates_mem time) (squares last) start

end Transformer.TwoBases.SelfFound
