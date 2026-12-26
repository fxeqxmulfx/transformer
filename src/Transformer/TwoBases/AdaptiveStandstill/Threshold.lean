module

public import Transformer.TwoBases.AdaptiveStandstill.Model

/-!
# When a mode grows under AdamW: a threshold in the rate, the decay and the batch

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. `clearness`
is the signal of a mode over the noise of one batch, `signal * √batch / spread`. It goes with the
root of the batch.

* `one_lt_shareGrowth_iff`: in the law of `Model` a mode grows if and only if the step beside the
  weights is below about twice the clearness.
* `shareGrowth_sq_le`: whatever the step is, the square of the share grows by at most the factor
  `1 + clearness ^ 2`.
* Once the size of the weights is at rest, the step beside them is `restTurn (rate * decay)`, about
  `√(2 * rate * decay)`. Then the rate and the decay count only as their product:
  `one_lt_restGrowth_iff`, `restGrowth_lt_one_iff`: the mode grows if and only if
  `rate * decay / (2 - rate * decay) < batch * (signal / spread) ^ 2`, and it shrinks if and only if
  the opposite holds.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

/-- The signal of the mode over the noise of one batch. -/
noncomputable def clearness (signal spread : ℝ) (batch : ℕ) : ℝ := signal * √batch / spread

lemma clearness_nonneg {signal spread : ℝ} (signal_nonneg : 0 ≤ signal) (spread_pos : 0 < spread)
    (batch : ℕ) : 0 ≤ clearness signal spread batch :=
  div_nonneg (mul_nonneg signal_nonneg (Real.sqrt_nonneg _)) spread_pos.le

lemma clearness_sq (signal spread : ℝ) (batch : ℕ) :
    clearness signal spread batch ^ 2 = batch * (signal / spread) ^ 2 := by
  rw [clearness, div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), div_pow]
  ring

/-- If the root holds the noise of the batch at least, the pull is at most the clearness. -/
lemma abs_pull_le {signal most spread root : ℝ} {batch : ℕ} (spread_pos : 0 < spread)
    (batch_pos : 0 < batch) (signal_le : |signal| ≤ most) (root_ge : spread / √batch ≤ root) :
    |signal / root| ≤ clearness most spread batch := by
  have noise_pos : 0 < spread / √(batch : ℝ) :=
    div_pos spread_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))
  rw [abs_div, abs_of_pos (noise_pos.trans_le root_ge)]
  refine (div_le_div₀ ((abs_nonneg _).trans signal_le) signal_le noise_pos root_ge).trans_eq ?_
  rw [clearness, div_div_eq_mul_div]

section Step

variable {shrink turn pull : ℝ}

/-- **The mode grows if and only if the step beside the weights is small beside the pull**: below
`2 * shrink * pull / (1 - pull ^ 2)`. -/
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

/-- **No step lets the square of the share grow by more than the factor `1 + pull ^ 2`.** -/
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
noncomputable def restGrowth (product pull : ℝ) : ℝ := 1 - product + pull * restTurn product

section Rest

variable {product pull : ℝ} (product_pos : 0 < product) (product_lt : product < 1)

include product_pos product_lt

lemma restTurn_sq : restTurn product ^ 2 = product * (2 - product) := by
  rw [restTurn, Real.sq_sqrt (by nlinarith)]
  ring

lemma restTurn_pos : 0 < restTurn product := Real.sqrt_pos.2 (by nlinarith)

omit product_pos in
lemma restTurn_lt_one : restTurn product < 1 := by
  rw [restTurn, Real.sqrt_lt' one_pos]
  nlinarith [sq_nonneg (1 - product), mul_pos (sub_pos.2 product_lt) (sub_pos.2 product_lt)]

/-- At rest an update does not change the size of the weights. -/
lemma stretch_rest : stretch (1 - product) (restTurn product) = 1 := by
  rw [stretch, restTurn_sq product_pos product_lt, Real.sqrt_eq_one]
  ring

lemma shareGrowth_rest (pull : ℝ) :
    shareGrowth (1 - product) (restTurn product) pull = restGrowth product pull := by
  rw [shareGrowth, stretch_rest product_pos product_lt, div_one, restGrowth, mul_comm pull]

lemma shareKick_rest (quiet : ℝ) :
    shareKick (1 - product) (restTurn product) quiet = restTurn product * quiet := by
  rw [shareKick, stretch_rest product_pos product_lt, div_one]

/-- The sign of what the pull and the decay leave of the growth. -/
lemma pull_mul_restTurn_lt_iff (pull_nonneg : 0 ≤ pull) :
    pull * restTurn product < product ↔ pull ^ 2 < product / (2 - product) := by
  have turn_pos := restTurn_pos product_pos product_lt
  rw [← sq_lt_sq₀ (mul_nonneg pull_nonneg turn_pos.le) product_pos.le, mul_pow,
    restTurn_sq product_pos product_lt, lt_div_iff₀ (by linarith), sq product, ← mul_assoc,
    mul_right_comm, mul_lt_mul_iff_left₀ product_pos]

lemma lt_pull_mul_restTurn_iff (pull_nonneg : 0 ≤ pull) :
    product < pull * restTurn product ↔ product / (2 - product) < pull ^ 2 := by
  have turn_pos := restTurn_pos product_pos product_lt
  rw [← sq_lt_sq₀ product_pos.le (mul_nonneg pull_nonneg turn_pos.le), mul_pow,
    restTurn_sq product_pos product_lt, div_lt_iff₀ (by linarith), sq product, ← mul_assoc,
    mul_right_comm, mul_lt_mul_iff_left₀ product_pos]

end Rest

section Recipe

variable {rate decay signal spread : ℝ} {batch : ℕ} (product_pos : 0 < rate * decay)
  (product_lt : rate * decay < 1) (signal_nonneg : 0 ≤ signal) (spread_pos : 0 < spread)

include product_pos product_lt signal_nonneg spread_pos

/-- **Above the threshold a mode grows**: at rest, if and only if the product of rate and decay is
small beside the batch times the square of signal over noise. -/
theorem one_lt_restGrowth_iff : 1 < restGrowth (rate * decay) (clearness signal spread batch) ↔
    rate * decay / (2 - rate * decay) < batch * (signal / spread) ^ 2 := by
  rw [← clearness_sq, ← lt_pull_mul_restTurn_iff product_pos product_lt
    (clearness_nonneg signal_nonneg spread_pos batch), restGrowth]
  constructor <;> intro bound <;> linarith

/-- **Below the threshold it shrinks**: with the opposite inequality. -/
theorem restGrowth_lt_one_iff : restGrowth (rate * decay) (clearness signal spread batch) < 1 ↔
    batch * (signal / spread) ^ 2 < rate * decay / (2 - rate * decay) := by
  rw [← clearness_sq, ← pull_mul_restTurn_lt_iff product_pos product_lt
    (clearness_nonneg signal_nonneg spread_pos batch), restGrowth]
  constructor <;> intro bound <;> linarith

end Recipe

end Transformer.TwoBases.AdaptiveStandstill
