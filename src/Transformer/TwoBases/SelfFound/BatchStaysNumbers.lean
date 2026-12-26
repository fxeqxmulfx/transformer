module

public import Transformer.TwoBases.SelfFound.BatchStaysBounds

/-!
# Right answers and drawn batches, with numbers

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. The recorded runs of
`experiments/capri_milli_mixed` draw `2048` windows for an update and have the weight decay
`1 / 100`; `triple_windows` of `experiments/capri_milli_v2/capri_milli_v2.cu` says how they draw.

* `stays_right_with_batches_of_2048`: at the weight decay `1 / 100`, from a loss of at most
  `1 / 100` above `lossFloor`, with rates of at most `10 ^ (-21)`, all answers are right at each of
  `2 * 10 ^ 23` steps with probability at least `1 - exp (-1000)`.
* `stays_right_ever_with_batches_of_2048`: for all steps together, if the rates start with
  `10 ^ (-21)`, stay near it for about `10 ^ 23` steps and then fall like `100 / time`. The sum of
  such rates has no bound, and that of their squares has one.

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
  obtain ⟨rate_fits, time_fits⟩ := rate_and_time_fit
  have short : ∑ time ∈ range last, rates time ≤ 200 := by
    calc _ ≤ ∑ _time ∈ range last, (1 / 10 ^ 21 : ℝ) := sum_le_sum fun time member =>
          (rates_mem time (mem_range.mp member)).2
      _ = last * (1 / 10 ^ 21 : ℝ) := by rw [sum_const, card_range, nsmul_eq_mul]
      _ ≤ (2 * 10 ^ 23 : ℕ) * (1 / 10 ^ 21 : ℝ) := by gcongr
      _ = _ := by push_cast; norm_num
  refine (tsub_le_tsub_left (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr ?_)) 1).trans
    (drawn_run_right_for_a_time (count := 2048) (excess := 1 / 5) (rise := 95 / 1000) (by norm_num)
      (by norm_num) (by norm_num) numbers_fit.1 (by norm_num) (by norm_num) (by linarith)
        (by unfold rightLevel; unfold lossFloor at low; linarith) (fun time early =>
          ⟨(rates_mem time early).1, (rates_mem time early).2.trans rate_fits⟩)
            (short.trans time_fits))
  norm_num

/-- **For ever**: when the rate of step `time` is at most `100 / (10 ^ 23 + time)`, all answers are
right at every step, with probability at least `1 - exp (-1000)`. The first `10 ^ 23` of these rates
are between `10 ^ (-21)` and its half, and the sum of all has no bound, so the run need not stand
still. -/
theorem stays_right_ever_with_batches_of_2048 {start : AllWeights k l}
    (low : jointLoss (1 / 100) start ≤ lossFloor (1 / 100) + 1 / 100) {rates : ℕ → ℝ}
    (rates_mem : ∀ time : ℕ, 0 ≤ rates time ∧ rates time ≤ 100 / (10 ^ 23 + time)) :
    1 - ENNReal.ofReal (Real.exp (-1000)) ≤ drawsLaw Question 2048 {draws | ∀ time question,
      PicksFirst (drawnRun (batchStep (1 / 100) rates) start draws time) question
        (answer question)} := by
  have each (last : ℕ) : ∑ time ∈ range last, rates time ^ 2 ≤
      10 ^ 4 * (1 / (10 ^ 23 - 1) - 1 / (10 ^ 23 - 1 + (last : ℝ))) := by
    induction last with
    | zero => simp
    | succ last previous =>
      rw [sum_range_succ]
      have square := pow_le_pow_left₀ (rates_mem last).1 (rates_mem last).2 2
      have telescope : (100 / (10 ^ 23 + (last : ℝ))) ^ 2 ≤ 10 ^ 4 *
          (1 / (10 ^ 23 - 1 + (last : ℝ)) - 1 / (10 ^ 23 - 1 + ((last : ℝ) + 1))) := by
        have last_nonneg : (0 : ℝ) ≤ last := last.cast_nonneg
        have before : (0 : ℝ) < 10 ^ 23 - 1 + last := by linarith
        have same : (10 ^ 23 - 1 + ((last : ℝ) + 1)) = 10 ^ 23 + last := by ring
        rw [same, div_sub_div _ _ before.ne' (by positivity), div_pow, mul_div_assoc',
          div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith
      push_cast
      linarith
  have squares (last : ℕ) : ∑ time ∈ range last, rates time ^ 2 ≤ 2 / 10 ^ 19 := by
    have : (0 : ℝ) ≤ 1 / (10 ^ 23 - 1 + (last : ℝ)) :=
      one_div_nonneg.mpr (add_nonneg (by norm_num) last.cast_nonneg)
    refine (each last).trans ?_
    calc _ ≤ 10 ^ 4 * (1 / (10 ^ 23 - 1 : ℝ)) := by linarith
      _ ≤ _ := by norm_num
  obtain ⟨medium, below, slow, room⟩ := numbers_fit
  have small (time : ℕ) : (100 : ℝ) / (10 ^ 23 + time) ≤ 1 / 10 ^ 21 := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    linarith [time.cast_nonneg (α := ℝ)]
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
      fun time => 100 / (10 ^ 23 + time)) start draws time) question (answer question)} := by
  obtain ⟨start, low⟩ := exists_low_start
  exact ⟨start, stays_right_ever_with_batches_of_2048 low fun _ => ⟨by positivity, le_rfl⟩⟩

end Transformer.TwoBases.SelfFound
