module

public import Transformer.TwoBases.AdaptiveStandstill.Threshold

/-!
# The law of a mode once the size of the weights is at rest

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. At a constant
rate the size of the weights comes to rest (`TwoBases.IsSize.tendsto_rest` in `WeightSize`). From
there on the share of the mode follows a law in which the rate and the decay stand only as their
product, and the batch only in the clearness.

* `IsModeRun.share_grows_rest`: that law.
* `IsModeRun.abs_restGrowth_le`, `IsModeRun.abs_restKick_le`: its factor and its kick, for a signal of
  at most `most` and a root that never falls below `low` times the noise of the batch. A root equal to
  that noise has `low = 1`. A running mean of squares swings around it, so it has a `low` below `1`.
* `IsModeRun.restGrowth_ge`, `IsModeRun.le_restKick`: the factor and the kick at least, for a signal
  of at least `least` and a root of at most `full` times the noise.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- The kick of the share at an update at rest, for a root equal to the noise of the batch. -/
noncomputable def restKick (wear product : ℝ) : ℝ := (1 - wear) * restTurn product

lemma restKick_pos {wear product : ℝ} (wear_lt : wear < 1) (product_pos : 0 < product)
    (product_lt : product < 1) : 0 < restKick wear product :=
  mul_pos (sub_pos.2 wear_lt) (restTurn_pos product_pos product_lt)

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} {past : Filtration ℕ space}
  {bound rate decay wear spread least most low full finish : ℝ} {batch : ℕ} {size : ℕ → ℝ}
  {noise signal root along : ℕ → Ω → ℝ} {time : ℕ} {ω : Ω}

namespace IsModeRun

section Law

variable (run : IsModeRun μ past bound noise (fun _ => rate) decay (fun _ => wear) spread batch signal
    root size along)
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
    (fun time ω => restGrowth wear (rate * decay) (signal time ω / root time ω))
    (fun time ω => restKick wear (rate * decay) * (spread / √batch / root time ω))
    (share size along) := by
  have product_pos := mul_pos rate_pos decay_pos
  have law := run.share_grows (rest ▸ restSize_pos rate_pos decay_pos product_lt) fun _ => product_lt
  simp only [run.size_rest rate_pos decay_pos product_lt rest, restSize,
    div_div_cancel₀ rate_pos.ne', shareGrowth_rest product_pos product_lt,
    shareKick_rest product_pos product_lt, ← mul_assoc (1 - wear)] at law
  exact law

end Law

section Bounds

variable (product_pos : 0 < rate * decay) (product_lt : rate * decay < 1) (wear_lt : wear < 1)
  (batch_pos : 0 < batch) (spread_pos : 0 < spread) (low_pos : 0 < low)
  (root_ge : low * (spread / √batch) ≤ root time ω)

include product_pos product_lt wear_lt batch_pos spread_pos low_pos root_ge

/-- The factor is at most that of the largest signal over the smallest root. -/
lemma abs_restGrowth_le (signal_le : |signal time ω| ≤ most) :
    |restGrowth wear (rate * decay) (signal time ω / root time ω)| ≤
      restGrowth wear (rate * decay) (clearness most spread batch / low) := by
  have turn_pos := restTurn_pos product_pos product_lt
  have pull := abs_pull_le spread_pos batch_pos low_pos signal_le root_ge
  rw [restGrowth, restGrowth, abs_mul, abs_of_pos (sub_pos.2 wear_lt)]
  refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans ?_) (sub_pos.2 wear_lt).le
  rw [abs_of_pos (by linarith : 0 < 1 - rate * decay), abs_mul, abs_of_pos turn_pos]
  gcongr

/-- The kick is at most that under the smallest root. -/
lemma abs_restKick_le : |restKick wear (rate * decay) * (spread / √batch / root time ω)| ≤
    restKick wear (rate * decay) / low := by
  have kick_pos := restKick_pos wear_lt product_pos product_lt
  have noise_pos : 0 < spread / √(batch : ℝ) :=
    div_pos spread_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))
  have root_pos := (mul_pos low_pos noise_pos).trans_le root_ge
  rw [abs_of_pos (mul_pos kick_pos (div_pos noise_pos root_pos)), div_eq_mul_inv _ low]
  refine mul_le_mul_of_nonneg_left ?_ kick_pos.le
  rw [div_le_iff₀ root_pos, inv_mul_eq_div, le_div_iff₀ low_pos, mul_comm]
  exact root_ge

variable (root_le : root time ω ≤ full * (spread / √batch))

include root_le

/-- The factor is at least that of the smallest signal over the largest root. -/
lemma restGrowth_ge (least_nonneg : 0 ≤ least) (least_le : least ≤ signal time ω) :
    restGrowth wear (rate * decay) (clearness least spread batch / full) ≤
      restGrowth wear (rate * decay) (signal time ω / root time ω) := by
  have turn_pos := restTurn_pos product_pos product_lt
  have noise_pos : 0 < spread / √(batch : ℝ) :=
    div_pos spread_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))
  have root_pos := (mul_pos low_pos noise_pos).trans_le root_ge
  have pull : clearness least spread batch / full ≤ signal time ω / root time ω := by
    refine le_trans (le_of_eq ?_) (div_le_div₀ (least_nonneg.trans least_le) least_le root_pos
      root_le)
    rw [clearness, mul_comm full, ← div_div, div_div_eq_mul_div]
  have left := sub_pos.2 wear_lt
  rw [restGrowth, restGrowth]
  gcongr

omit product_pos product_lt wear_lt in
/-- If the largest root is at most `√2` times the smallest, the square of the kick is at least half of
its largest. -/
lemma le_restKick (narrow : full ^ 2 ≤ 2 * low ^ 2) : (restKick wear (rate * decay) / low) ^ 2 ≤
    2 * (restKick wear (rate * decay) * (spread / √batch / root time ω)) ^ 2 := by
  have noise_pos : 0 < spread / √(batch : ℝ) :=
    div_pos spread_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))
  have root_pos := (mul_pos low_pos noise_pos).trans_le root_ge
  have ratio : 1 / low ^ 2 ≤ 2 * (spread / √batch / root time ω) ^ 2 := by
    rw [div_pow, ← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity), one_mul]
    calc root time ω ^ 2 ≤ (full * (spread / √batch)) ^ 2 := pow_le_pow_left₀ root_pos.le root_le 2
      _ = full ^ 2 * (spread / √batch) ^ 2 := mul_pow _ _ _
      _ ≤ 2 * low ^ 2 * (spread / √batch) ^ 2 := by gcongr
      _ = _ := by ring
  rw [div_pow, mul_pow, div_eq_mul_one_div]
  nlinarith [sq_nonneg (restKick wear (rate * decay)), mul_le_mul_of_nonneg_left ratio
    (sq_nonneg (restKick wear (rate * decay)))]

end Bounds

end IsModeRun

end Transformer.TwoBases.AdaptiveStandstill
