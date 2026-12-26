module

public import Transformer.TwoBases.AdaptiveStandstill.Threshold

/-!
# The law of a mode once the size of the weights is at rest

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. At a constant
rate the size of the weights comes to rest (`TwoBases.IsSize.tendsto_rest` in `WeightSize`). From
there on the share of the mode follows a law in which the rate and the decay stand only as their
product, and the batch only in the clearness.

* `IsModeRun.share_grows_rest`: that law.
* `IsModeRun.abs_restGrowth_le`: its factor and its kick, for a signal of at most `most` and a root
  that holds at least the noise of the batch.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} {past : Filtration ℕ space}
  {bound rate decay spread most finish : ℝ} {batch : ℕ} {size : ℕ → ℝ}
  {noise signal root along : ℕ → Ω → ℝ}

namespace IsModeRun

variable (run : IsModeRun μ past bound noise (fun _ => rate) decay spread batch signal root size along)
  (rate_pos : 0 < rate) (decay_pos : 0 < decay) (product_lt : rate * decay < 1)
  (rest : size 0 = restSize rate decay)

include run rate_pos decay_pos product_lt rest

omit run rest in
lemma restSize_pos : 0 < restSize rate decay :=
  div_pos rate_pos (restTurn_pos (mul_pos rate_pos decay_pos) product_lt)

/-- The size of the weights stays at rest. -/
lemma size_rest (time : ℕ) : size time = restSize rate decay := by
  have product_pos := mul_pos rate_pos decay_pos
  have turn_pos := restTurn_pos product_pos product_lt
  induction time with
  | zero => exact rest
  | succ time equal =>
    have positive := restSize_pos rate_pos decay_pos product_lt
    rw [run.size_succ (rest ▸ positive) fun _ => product_lt, equal, restSize,
      div_div_cancel₀ rate_pos.ne', stretch_rest product_pos product_lt, mul_one]

/-- At rest the share follows the law with the rate and the decay in their product only. -/
theorem share_grows_rest : IsNoisyGrowth μ past bound noise
    (fun time ω => restGrowth (rate * decay) (signal time ω / root time ω))
    (fun time ω => restTurn (rate * decay) * (spread / √batch / root time ω)) (share size along) := by
  have product_pos := mul_pos rate_pos decay_pos
  have law := run.share_grows (rest ▸ restSize_pos rate_pos decay_pos product_lt) fun _ => product_lt
  simp only [run.size_rest rate_pos decay_pos product_lt rest, restSize,
    div_div_cancel₀ rate_pos.ne', shareGrowth_rest product_pos product_lt,
    shareKick_rest product_pos product_lt] at law
  exact law

variable [IsProbabilityMeasure μ] (batch_pos : 0 < batch) (spread_pos : 0 < spread)
  (signal_le : ∀ time, ∀ ω ∈ stays (share size along) finish time, |signal time ω| ≤ most)
  (root_ge : ∀ time, ∀ ω ∈ stays (share size along) finish time, spread / √batch ≤ root time ω)

include batch_pos spread_pos signal_le root_ge

omit run rest rate_pos decay_pos in
/-- While the run stays, the growth is at most that of the largest signal, and the kick at most the
turn. -/
lemma abs_restGrowth_le (product_pos : 0 < rate * decay) {time : ℕ} {ω : Ω}
    (member : ω ∈ stays (share size along) finish time) :
    |restGrowth (rate * decay) (signal time ω / root time ω)| ≤
        restGrowth (rate * decay) (clearness most spread batch) ∧
      |restTurn (rate * decay) * (spread / √batch / root time ω)| ≤ restTurn (rate * decay) := by
  have turn_pos := restTurn_pos product_pos product_lt
  have pull := abs_pull_le spread_pos batch_pos (signal_le time ω member) (root_ge time ω member)
  have noise_pos : 0 < spread / √(batch : ℝ) :=
    div_pos spread_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))
  have root_pos := noise_pos.trans_le (root_ge time ω member)
  constructor
  · rw [restGrowth, restGrowth]
    refine (abs_add_le _ _).trans ?_
    rw [abs_of_pos (by linarith : 0 < 1 - rate * decay), abs_mul, abs_of_pos turn_pos]
    gcongr
  · rw [abs_of_pos (mul_pos turn_pos (div_pos noise_pos root_pos))]
    exact mul_le_of_le_one_right turn_pos.le
      ((div_le_one root_pos).2 (root_ge time ω member))

end IsModeRun

end Transformer.TwoBases.AdaptiveStandstill
