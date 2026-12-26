module

public import Transformer.TwoBases.AdaptiveStandstill.Model

/-!
# When the factor of the share is above 1: a threshold in the rate, the decay and the batch

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. All here is
algebra about one factor. That a run follows it is `IsModeRun.share_grows` and `Rest`.

* `one_lt_shareGrowth_iff`: in the law of `Model` without added wear the factor of the share is above
  `1` if and only if the step beside the weights is below about twice the pull.
* `shareGrowth_sq_le`: whatever the step is, the square of the factor is at most `1 + pull ^ 2`.
* Once the size of the weights is at rest, the step beside them is `restTurn (rate * decay)`, about
  `√(2 * rate * decay)`. Then the rate and the decay count only as their product:
  `one_lt_restGrowth_iff`, `restGrowth_lt_one_iff`: if the root is the noise of the batch, the factor
  is above `1` if and only if `(rate * decay + wear / (1 - wear)) ^ 2 / (rate * decay * (2 - rate * decay))`
  is below `batch * (signal / spread) ^ 2`. Without added wear this is
  `rate * decay / (2 - rate * decay)`, by `threshold_of_no_wear`.
* `restGrowth_eq_heat`: without added wear, at one *heat* `rate * decay / batch` the factor is above
  `1` by a number that goes as `rate * decay`, up to the `2 - rate * decay` under the root. So `k`
  times the batch with `k` times the decay makes the logarithm of the way `k` times faster.

Below the threshold the share does not die out: it rests at a finite size (`RestSquare`).
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

/-- If the root is at least `low` times the noise of the batch, the pull is at most the clearness over
`low`. -/
lemma abs_pull_le {signal most spread root low : ℝ} {batch : ℕ} (spread_pos : 0 < spread)
    (batch_pos : 0 < batch) (low_pos : 0 < low) (signal_le : |signal| ≤ most)
    (root_ge : low * (spread / √batch) ≤ root) :
    |signal / root| ≤ clearness most spread batch / low := by
  have noise_pos : 0 < spread / √(batch : ℝ) :=
    div_pos spread_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))
  have least_pos : 0 < low * (spread / √(batch : ℝ)) := mul_pos low_pos noise_pos
  rw [abs_div, abs_of_pos (least_pos.trans_le root_ge)]
  refine (div_le_div₀ ((abs_nonneg _).trans signal_le) signal_le least_pos root_ge).trans_eq ?_
  rw [clearness, mul_comm low, ← div_div, div_div_eq_mul_div]

section Step

variable {shrink turn pull : ℝ}

/-- **The factor is above `1` if and only if the step beside the weights is small beside the pull**:
below `2 * shrink * pull / (1 - pull ^ 2)`. -/
theorem one_lt_shareGrowth_iff (shrink_pos : 0 < shrink) (turn_pos : 0 < turn)
    (pull_nonneg : 0 ≤ pull) :
    1 < shareGrowth shrink turn pull ↔ turn * (1 - pull ^ 2) < 2 * shrink * pull := by
  rw [shareGrowth, one_lt_div (stretch_pos turn shrink_pos), stretch,
    Real.sqrt_lt' (by positivity)]
  constructor <;> intro bound
  · refine lt_of_mul_lt_mul_left ?_ turn_pos.le
    linarith
  · have scaled := mul_lt_mul_of_pos_left bound turn_pos
    linarith

/-- **No step makes the square of the factor larger than `1 + pull ^ 2`.** -/
theorem shareGrowth_sq_le (shrink_pos : 0 < shrink) (turn pull : ℝ) :
    shareGrowth shrink turn pull ^ 2 ≤ 1 + pull ^ 2 := by
  have positive : 0 < shrink ^ 2 + turn ^ 2 := by positivity
  rw [shareGrowth, stretch, div_pow, Real.sq_sqrt positive.le, div_le_iff₀ positive]
  nlinarith [sq_nonneg (shrink * pull - turn)]

end Step

/-! ### At rest -/

/-- The step beside the weights once their size is at rest, for the product of rate and decay. -/
noncomputable def restTurn (product : ℝ) : ℝ := √(1 - (1 - product) ^ 2)

/-- The root mean square of the weights at rest. -/
noncomputable def restSize (rate decay : ℝ) : ℝ := rate / restTurn (rate * decay)

/-- The factor of the share at an update at rest. -/
noncomputable def restGrowth (wear product pull : ℝ) : ℝ :=
  (1 - wear) * (1 - product + pull * restTurn product)

/-- What the factor leaves of `1` has the sign of what the pull leaves of the loss. -/
lemma restGrowth_sub_one {wear : ℝ} (wear_lt : wear < 1) (product pull : ℝ) : restGrowth wear product pull - 1 =
    (1 - wear) * (pull * restTurn product - (product + wear / (1 - wear))) := by
  have left : 1 - wear ≠ 0 := by linarith
  rw [restGrowth]
  field_simp
  ring

section Rest

variable {wear product pull : ℝ} (product_pos : 0 < product) (product_lt : product < 1)

include product_pos product_lt

lemma restTurn_sq : restTurn product ^ 2 = product * (2 - product) := by
  rw [restTurn, Real.sq_sqrt (by nlinarith)]
  ring

lemma restTurn_pos : 0 < restTurn product := Real.sqrt_pos.2 (by nlinarith)

/-- At rest an update does not change the size of the weights. -/
lemma stretch_rest : stretch (1 - product) (restTurn product) = 1 := by
  rw [stretch, restTurn_sq product_pos product_lt, Real.sqrt_eq_one]
  ring

lemma shareGrowth_rest (wear pull : ℝ) :
    (1 - wear) * shareGrowth (1 - product) (restTurn product) pull = restGrowth wear product pull := by
  rw [shareGrowth, stretch_rest product_pos product_lt, div_one, restGrowth, mul_comm pull]

lemma shareKick_rest (quiet : ℝ) :
    shareKick (1 - product) (restTurn product) quiet = restTurn product * quiet := by
  rw [shareKick, stretch_rest product_pos product_lt, div_one]

lemma lt_pull_mul_restTurn_iff {loss : ℝ} (loss_nonneg : 0 ≤ loss) (pull_nonneg : 0 ≤ pull) :
    loss < pull * restTurn product ↔ loss ^ 2 / (product * (2 - product)) < pull ^ 2 := by
  have turn_pos := restTurn_pos product_pos product_lt
  rw [← sq_lt_sq₀ loss_nonneg (mul_nonneg pull_nonneg turn_pos.le), mul_pow,
    restTurn_sq product_pos product_lt, div_lt_iff₀ (mul_pos product_pos (by linarith))]

lemma pull_mul_restTurn_lt_iff {loss : ℝ} (loss_nonneg : 0 ≤ loss) (pull_nonneg : 0 ≤ pull) :
    pull * restTurn product < loss ↔ pull ^ 2 < loss ^ 2 / (product * (2 - product)) := by
  have turn_pos := restTurn_pos product_pos product_lt
  rw [← sq_lt_sq₀ (mul_nonneg pull_nonneg turn_pos.le) loss_nonneg, mul_pow,
    restTurn_sq product_pos product_lt, lt_div_iff₀ (mul_pos product_pos (by linarith))]

/-- The threshold when the size of the weights alone wears the share down. -/
lemma threshold_of_no_wear : (product + 0 / (1 - 0)) ^ 2 / (product * (2 - product)) =
    product / (2 - product) := by
  have left : 2 - product ≠ 0 := by linarith
  field_simp
  ring

end Rest

section Recipe

variable {rate decay wear signal spread : ℝ} {batch : ℕ} (product_pos : 0 < rate * decay)
  (product_lt : rate * decay < 1) (signal_nonneg : 0 ≤ signal) (spread_pos : 0 < spread)

include product_pos product_lt signal_nonneg spread_pos

/-- **Above the threshold the factor of the share is above `1`**, and only there: at rest, with the
root equal to the noise of the batch. -/
theorem one_lt_restGrowth_iff (wear_nonneg : 0 ≤ wear) (wear_lt : wear < 1) :
    1 < restGrowth wear (rate * decay) (clearness signal spread batch) ↔
      (rate * decay + wear / (1 - wear)) ^ 2 / (rate * decay * (2 - rate * decay)) <
        batch * (signal / spread) ^ 2 := by
  have left : 0 < 1 - wear := by linarith
  rw [← clearness_sq, ← lt_pull_mul_restTurn_iff product_pos product_lt
    (add_nonneg product_pos.le (div_nonneg wear_nonneg left.le))
    (clearness_nonneg signal_nonneg spread_pos batch), ← sub_pos,
    restGrowth_sub_one wear_lt, mul_pos_iff_of_pos_left left, sub_pos]

/-- **Below the threshold it is below `1`**, and only there. -/
theorem restGrowth_lt_one_iff (wear_nonneg : 0 ≤ wear) (wear_lt : wear < 1) :
    restGrowth wear (rate * decay) (clearness signal spread batch) < 1 ↔
      batch * (signal / spread) ^ 2 <
        (rate * decay + wear / (1 - wear)) ^ 2 / (rate * decay * (2 - rate * decay)) := by
  have left : 0 < 1 - wear := by linarith
  rw [← clearness_sq, ← pull_mul_restTurn_lt_iff product_pos product_lt
    (add_nonneg product_pos.le (div_nonneg wear_nonneg left.le))
    (clearness_nonneg signal_nonneg spread_pos batch), ← sub_neg,
    restGrowth_sub_one wear_lt, ← neg_pos, ← mul_neg, mul_pos_iff_of_pos_left left, neg_pos, sub_neg]

/-- **At one heat `rate * decay / batch` the growth goes as `rate * decay`**, but for the
`2 - rate * decay` under the root. -/
theorem restGrowth_eq_heat (batch_pos : 0 < batch) :
    restGrowth 0 (rate * decay) (clearness signal spread batch) = 1 + rate * decay *
      (signal / spread * √((2 - rate * decay) / (rate * decay / batch)) - 1) := by
  have count_pos : (0 : ℝ) < batch := Nat.cast_pos.2 batch_pos
  have pulled : clearness signal spread batch * restTurn (rate * decay) =
      rate * decay * (signal / spread * √((2 - rate * decay) / (rate * decay / batch))) := by
    have root_nonneg := Real.sqrt_nonneg ((2 - rate * decay) / (rate * decay / batch))
    have ratio_nonneg : 0 ≤ (2 - rate * decay) / (rate * decay / batch) :=
      div_nonneg (by linarith) (by positivity)
    refine (sq_eq_sq₀ (mul_nonneg (clearness_nonneg signal_nonneg spread_pos batch)
      (restTurn_pos product_pos product_lt).le) (by positivity)).1 ?_
    rw [mul_pow, mul_pow (rate * decay), mul_pow (signal / spread), clearness_sq,
      restTurn_sq product_pos product_lt, Real.sq_sqrt ratio_nonneg]
    field_simp
  rw [restGrowth, pulled]
  ring

end Recipe

end Transformer.TwoBases.AdaptiveStandstill
