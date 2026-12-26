module

public import Transformer.TwoBases.AdaptiveStandstill.Leave
public import Transformer.TwoBases.AdaptiveStandstill.Never
public import Transformer.TwoBases.AdaptiveStandstill.Rest
public import Transformer.TwoBases.AdaptiveStandstill.Wait

/-!
# How long a mode waits under AdamW, and when it hardly ever grows

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The model is
`IsModeRun`, at a constant rate and with weights whose size is at rest. The mode is *left* when its
share reaches `finish`. With `growth = restGrowth (rate * decay) clearness`, which is about
`1 + clearness * √(2 * rate * decay) - rate * decay`:

* `standstill_lasts`: for `growth > 1` the probability to have left by an update is at most
  `growth ^ (2 * time)` times the mean square of the start over that of `finish`, so the standstill
  lasts about `log (finish / start) / log growth` updates at least.
* `standstill_ends`: if the signal keeps at least the clearness of a `growth > 1`, the mean time to
  leave is at most `8 / 7 * (log (reach ^ 2 / seed) + 9) / (growth ^ 2 - 1)`, from every start.
* `standstill_stays`: for `growth < 1` the time to leave is at least exponential in the square of
  `finish`. By `restGrowth_lt_one_iff` this is the case for
  `batch * (signal / spread) ^ 2 < rate * decay / (2 - rate * decay)`.

**What they do not say.** They are about one mode in the model, not about a network. The signal
of a network is not computed here, nor is it shown that it stays between two bounds. And the
model has one root for the mode, fixed by the past, where AdamW has one for each weight that also
holds the slope of the update itself.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound flatness tail rate decay spread least most full finish : ℝ}
  {batch : ℕ} {size : ℕ → ℝ} {noise signal root along : ℕ → Ω → ℝ}

namespace IsModeRun

variable (run : IsModeRun μ past bound noise (fun _ => rate) decay spread batch signal root size along)
  (rate_pos : 0 < rate) (decay_pos : 0 < decay) (product_lt : rate * decay < 1)
  (rest : size 0 = restSize rate decay) (batch_pos : 0 < batch) (spread_pos : 0 < spread)
  (signal_le : ∀ time, ∀ ω ∈ stays (share size along) finish time, |signal time ω| ≤ most)
  (root_ge : ∀ time, ∀ ω ∈ stays (share size along) finish time, spread / √batch ≤ root time ω)

include run rate_pos decay_pos product_lt rest batch_pos spread_pos signal_le root_ge

/-- **The standstill lasts.** For a signal of at most `most` and a root of the second moment that
holds at least the noise of the batch, the probability to have left by an update is at most
`growth ^ (2 * time) * (start ^ 2 + seed) / (finish ^ 2 + seed)`. Here `growth` is the factor of the
share for the largest signal, `start ^ 2` the mean square at the start, and `seed` what the noise
gives. It holds however large the draws of the noise are. -/
theorem standstill_lasts (finish_pos : 0 < finish)
    (grows : 1 < restGrowth (rate * decay) (clearness most spread batch))
    (start_square : Integrable (fun ω => share size along 0 ω ^ 2) μ) (time : ℕ) :
    let growth := restGrowth (rate * decay) (clearness most spread batch)
    let seed := restTurn (rate * decay) ^ 2 / (growth ^ 2 - 1)
    μ.real (stays (share size along) finish time)ᶜ ≤
      (growth ^ 2) ^ time * ((∫ ω, share size along 0 ω ^ 2 ∂μ + seed) / (finish ^ 2 + seed)) := by
  intro growth seed
  have product_pos := mul_pos rate_pos decay_pos
  have law := run.share_grows_rest rate_pos decay_pos product_lt rest
  have gain_gt : 1 < growth ^ 2 := one_lt_pow₀ grows two_ne_zero
  have bounds := fun time ω (member : ω ∈ stays (share size along) finish time) =>
    abs_restGrowth_le product_lt batch_pos spread_pos signal_le root_ge product_pos member
  refine law.left_le finish_pos gain_gt.le (div_nonneg (sq_nonneg _) (by linarith)) start_square
    (fun time ω member => ?_) (fun time ω member => ?_) time
  · rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (bounds time ω member).1 2
  · rw [← sq_abs, mul_div_cancel₀ _ (by linarith : growth ^ 2 - 1 ≠ 0)]
    exact pow_le_pow_left₀ (abs_nonneg _) (bounds time ω member).2 2

/-- **Below the threshold the standstill hardly ever ends.** If the largest signal gives a factor
below `1`, the probability to have left by an update is at most the number of updates times
`exp (- exponent * finish ^ 2)`, times `e` or `exp (exponent * start ^ 2)`, whichever is larger. The
exponent is `(1 - growth ^ 2) / (4 * (turn * tail) ^ 2)`. -/
theorem standstill_stays {start : ℝ} (tails : HasTail μ past tail noise) (tail_pos : 0 < tail)
    (most_nonneg : 0 ≤ most)
    (shrinks : restGrowth (rate * decay) (clearness most spread batch) < 1)
    (start_le : ∀ ω, |share size along 0 ω| ≤ start) (start_lt : start < finish) (time : ℕ) :
    let exponent := restRate (restGrowth (rate * decay) (clearness most spread batch))
      (restTurn (rate * decay)) tail
    μ.real (stays (share size along) finish time)ᶜ ≤
      time * (Real.exp (max 1 (exponent * start ^ 2)) * Real.exp (-(exponent * finish ^ 2))) := by
  intro exponent
  have product_pos := mul_pos rate_pos decay_pos
  have turn_pos := restTurn_pos product_pos product_lt
  have law := run.share_grows_rest rate_pos decay_pos product_lt rest
  have bounds := fun time ω (member : ω ∈ stays (share size along) finish time) =>
    abs_restGrowth_le product_lt batch_pos spread_pos signal_le root_ge product_pos member
  have growth_nonneg : 0 ≤ restGrowth (rate * decay) (clearness most spread batch) :=
    add_nonneg (by linarith)
      (mul_nonneg (clearness_nonneg most_nonneg spread_pos batch) turn_pos.le)
  exact law.left_le_of_shrinks tails tail_pos growth_nonneg shrinks turn_pos start_le start_lt
    (fun time ω member => (bounds time ω member).1) (fun time ω member => (bounds time ω member).2)
    time

/-- **Above the threshold the standstill ends**, from every start. Let the signal be at least
`least` and the root at most `full` times the noise of the batch, `full ^ 2 ≤ 2`, while the run
stays. If `growth`, the factor of the share for the clearness of `least` over `full`, is above `1`,
the probabilities to have stayed up to an update add up to at most
`8 / 7 * (log ((seed + reach ^ 2) / (seed + near ^ 2)) + 9) / (growth ^ 2 - 1)`. This is a bound for
the mean number of updates to leave. The start is between `near` and `finish`, and near `0` is
allowed. The growth has to be small, also beside the flatness of the noise. -/
theorem standstill_ends {near : ℝ} (flat : HasFlatness μ past flatness noise)
    (flatness_nonneg : 0 ≤ flatness) (least_nonneg : 0 ≤ least) (full_pos : 0 < full)
    (full_sq : full ^ 2 ≤ 2)
    (least_le : ∀ time, ∀ ω ∈ stays (share size along) finish time, least ≤ signal time ω)
    (root_le : ∀ time, ∀ ω ∈ stays (share size along) finish time,
      root time ω ≤ full * (spread / √batch))
    (grows : 1 < restGrowth (rate * decay) (clearness least spread batch / full))
    (slow : restGrowth (rate * decay) (clearness most spread batch) ^ 2 - 1 ≤ 1 / 200)
    (calm : (restGrowth (rate * decay) (clearness least spread batch / full) ^ 2 - 1) * flatness ≤
      1 / 200)
    (near_nonneg : 0 ≤ near) (near_le : ∀ ω, near ≤ |share size along 0 ω|)
    (start_lt : ∀ ω, |share size along 0 ω| < finish) (count : ℕ) :
    let growth := restGrowth (rate * decay) (clearness least spread batch / full)
    let seed := 5 * restTurn (rate * decay) ^ 2 / (growth ^ 2 - 1)
    let reach := 201 / 200 * finish + restTurn (rate * decay) * bound
    ∑ time ∈ Finset.range count, μ.real (stays (share size along) finish time) ≤
      8 / 7 * (Real.log ((seed + reach ^ 2) / (seed + near ^ 2)) + 9) / (growth ^ 2 - 1) := by
  intro growth seed reach
  have product_pos := mul_pos rate_pos decay_pos
  have turn_pos := restTurn_pos product_pos product_lt
  have noise_pos : 0 < spread / √(batch : ℝ) :=
    div_pos spread_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))
  have law := run.share_grows_rest rate_pos decay_pos product_lt rest
  have bounds := fun time ω (member : ω ∈ stays (share size along) finish time) =>
    abs_restGrowth_le product_lt batch_pos spread_pos signal_le root_ge product_pos member
  have excess_pos : 0 < growth ^ 2 - 1 := sub_pos.2 (one_lt_pow₀ grows two_ne_zero)
  refine law.sum_stays_le excess_pos turn_pos flat flatness_nonneg calm near_nonneg near_le start_lt
    le_rfl (fun time ω member => ?_) (fun time ω member => ?_) (fun time ω member => ?_)
      (fun time ω member => ?_) count
  · -- The growth is at least that of the smallest signal under the largest root.
    have root_pos := noise_pos.trans_le (root_ge time ω member)
    have pull : clearness least spread batch / full ≤ signal time ω / root time ω := by
      refine le_trans (le_of_eq ?_) (div_le_div₀ (least_nonneg.trans (least_le time ω member))
        (least_le time ω member) root_pos (root_le time ω member))
      rw [clearness]
      field_simp
    have growth_le : growth ≤ restGrowth (rate * decay) (signal time ω / root time ω) := by
      change restGrowth _ _ ≤ _
      rw [restGrowth, restGrowth]
      gcongr
    have squares := pow_le_pow_left₀ (zero_le_one.trans grows.le) growth_le 2
    linarith
  · refine le_trans ?_ slow
    rw [← sq_abs (restGrowth _ (signal time ω / root time ω))]
    linarith [pow_le_pow_left₀ (abs_nonneg _) (bounds time ω member).1 2]
  · rw [← sq_abs (restTurn _ * _)]
    exact pow_le_pow_left₀ (abs_nonneg _) (bounds time ω member).2 2
  · have root_pos := noise_pos.trans_le (root_ge time ω member)
    have ratio : 1 ≤ 2 * (spread / √batch / root time ω) ^ 2 := by
      rw [div_pow, ← mul_div_assoc, one_le_div (by positivity)]
      calc root time ω ^ 2 ≤ (full * (spread / √batch)) ^ 2 :=
            pow_le_pow_left₀ root_pos.le (root_le time ω member) 2
        _ = full ^ 2 * (spread / √batch) ^ 2 := mul_pow _ _ _
        _ ≤ 2 * (spread / √batch) ^ 2 := by gcongr
    rw [mul_pow]
    nlinarith [sq_nonneg (restTurn (rate * decay)), mul_le_mul_of_nonneg_left ratio
      (sq_nonneg (restTurn (rate * decay)))]

end IsModeRun

end Transformer.TwoBases.AdaptiveStandstill
