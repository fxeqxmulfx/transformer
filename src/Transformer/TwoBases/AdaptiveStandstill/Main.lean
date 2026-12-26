module

public import Transformer.TwoBases.AdaptiveStandstill.Leave
public import Transformer.TwoBases.AdaptiveStandstill.Never
public import Transformer.TwoBases.AdaptiveStandstill.Rest
public import Transformer.TwoBases.AdaptiveStandstill.Wait

/-!
# How long a mode waits under AdamW, above and below the threshold

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The model is
`IsModeRun`, at a constant rate and with weights whose size is at rest. The mode is *left* when its
share reaches `finish`. The root of the second moment never falls below `low` times the noise of the
batch while the run stays; a running mean of squares swings around that noise, so `low` is below `1`
for it. `growth` is the factor `restGrowth` of the share.

* `standstill_lasts`: if the largest signal over the smallest root has a `growth` above `1`, the
  probability to have left by an update is at most `growth ^ (2 * time)` times the mean square of the
  start over that of `finish`. So most runs wait for about `log (finish / start) / log growth`
  updates at least.
* `standstill_ends`: if the smallest signal over the largest root still has a `growth` above `1`, the
  mean time to leave is at most `8 / 7 * (log (reach ^ 2 / seed) + 9) / (growth ^ 2 - 1)`, from every
  start.
* `standstill_stays`: if the largest signal over the smallest root has a `growth` below `1`, the
  probability to have left by an update is at most the number of updates times
  `2 * exp (- (finish - start) ^ 2 / (2 * rest))`, with `rest` the mean square at which the noise
  holds the share. This says something only if `finish` is several times `√rest`.

**What they do not say.** They are about one mode in the model, not about a network. The signal of a
network is not computed here, nor is it shown that it stays between two bounds. The root is one
number for the mode, fixed by the past, where AdamW has one for each weight that also holds the slope
of the update itself. A run whose root falls below `low` times the noise is not covered.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound flatness limit tail rate decay wear spread least most low full
    finish : ℝ} {batch : ℕ} {size : ℕ → ℝ} {noise signal root along : ℕ → Ω → ℝ}

namespace IsModeRun

variable (run : IsModeRun μ past bound noise (fun _ => rate) decay (fun _ => wear) spread batch signal
    root size along)
  (rate_pos : 0 < rate) (decay_pos : 0 < decay) (product_lt : rate * decay < 1) (wear_lt : wear < 1)
  (rest : size 0 = restSize rate decay) (batch_pos : 0 < batch) (spread_pos : 0 < spread)
  (low_pos : 0 < low)
  (signal_le : ∀ time, ∀ ω ∈ stays (share size along) finish time, |signal time ω| ≤ most)
  (root_ge : ∀ time, ∀ ω ∈ stays (share size along) finish time,
    low * (spread / √batch) ≤ root time ω)

include run rate_pos decay_pos product_lt wear_lt rest batch_pos spread_pos low_pos signal_le root_ge

/-- **The standstill lasts.** Let the signal be at most `most` and the root at least `low` times the
noise of the batch while the run stays. The probability to have left by an update is at most
`growth ^ (2 * time) * (start ^ 2 + seed) / (finish ^ 2 + seed)`. Here `growth` is the factor of the
share for the largest signal over the smallest root, `start ^ 2` the mean square at the start, and
`seed` what the noise gives. It holds however large the draws of the noise are. -/
theorem standstill_lasts (finish_pos : 0 < finish)
    (grows : 1 < restGrowth wear (rate * decay) (clearness most spread batch / low))
    (start_square : Integrable (fun ω => share size along 0 ω ^ 2) μ) (time : ℕ) :
    let growth := restGrowth wear (rate * decay) (clearness most spread batch / low)
    let seed := (restKick wear (rate * decay) / low) ^ 2 / (growth ^ 2 - 1)
    μ.real (stays (share size along) finish time)ᶜ ≤
      (growth ^ 2) ^ time * ((∫ ω, share size along 0 ω ^ 2 ∂μ + seed) / (finish ^ 2 + seed)) := by
  intro growth seed
  have product_pos := mul_pos rate_pos decay_pos
  have law := run.share_grows_rest rate_pos decay_pos product_lt rest
  have gain_gt : 1 < growth ^ 2 := one_lt_pow₀ grows two_ne_zero
  refine law.left_le finish_pos gain_gt.le (div_nonneg (sq_nonneg _) (by linarith)) start_square
    (fun time ω member => ?_) (fun time ω member => ?_) time
  · rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (abs_restGrowth_le product_pos product_lt wear_lt batch_pos
      spread_pos low_pos (root_ge time ω member) (signal_le time ω member)) 2
  · rw [← sq_abs, mul_div_cancel₀ _ (by linarith : growth ^ 2 - 1 ≠ 0)]
    exact pow_le_pow_left₀ (abs_nonneg _) (abs_restKick_le product_pos product_lt wear_lt batch_pos
      spread_pos low_pos (root_ge time ω member)) 2

/-- **Below the threshold a run seldom leaves early.** If the largest signal over the smallest root
gives a factor below `1`, the probability to have left by an update is at most the number of updates
times `2 * exp (- (finish - start) ^ 2 / (2 * rest))`. Here `rest` is the mean square at which such a
factor and the noise hold the share, times `tail ^ 2`. The bound is below `1` only while
`(finish - start) ^ 2` is more than `2 * log (2 * time)` times `rest`. The tail of the noise is needed
only for slopes up to `limit`, so that of a large batch is nearly `1` (`hasTail_batchNoise`). -/
theorem standstill_stays {start : ℝ} (tails : HasTail μ past limit tail noise) (tail_pos : 0 < tail)
    (most_nonneg : 0 ≤ most)
    (shrinks : restGrowth wear (rate * decay) (clearness most spread batch / low) < 1)
    (start_le : ∀ ω, |share size along 0 ω| ≤ start) (start_lt : start < finish)
    (limit_ge : (finish - start) / restSquare
      (restGrowth wear (rate * decay) (clearness most spread batch / low))
        (restKick wear (rate * decay) / low) tail * (restKick wear (rate * decay) / low) ≤ limit)
    (time : ℕ) :
    let rest := restSquare (restGrowth wear (rate * decay) (clearness most spread batch / low))
      (restKick wear (rate * decay) / low) tail
    μ.real (stays (share size along) finish time)ᶜ ≤
      time * (2 * Real.exp (-((finish - start) ^ 2 / (2 * rest)))) := by
  have product_pos := mul_pos rate_pos decay_pos
  have kick_pos := div_pos (restKick_pos wear_lt product_pos product_lt) low_pos
  have law := run.share_grows_rest rate_pos decay_pos product_lt rest
  have growth_nonneg :
      0 ≤ restGrowth wear (rate * decay) (clearness most spread batch / low) :=
    mul_nonneg (sub_pos.2 wear_lt).le (add_nonneg (by linarith) (mul_nonneg
      (div_nonneg (clearness_nonneg most_nonneg spread_pos batch) low_pos.le)
        (restTurn_pos product_pos product_lt).le))
  exact law.left_le_of_shrinks tails growth_nonneg shrinks kick_pos.le start_le start_lt
    (fun time ω member => abs_restGrowth_le product_pos product_lt wear_lt batch_pos spread_pos
      low_pos (root_ge time ω member) (signal_le time ω member))
    (fun time ω member => abs_restKick_le product_pos product_lt wear_lt batch_pos spread_pos low_pos
      (root_ge time ω member)) (mul_pos kick_pos tail_pos) limit_ge time

/-- **Above the threshold the standstill ends**, from every start. Let the signal be at least `least`
and the root at most `full` times the noise of the batch, `full ^ 2 ≤ 2 * low ^ 2`, while the run
stays. If `growth`, the factor of the share for the smallest signal over the largest root, is above
`1`, the probabilities to have stayed up to an update add up to at most
`8 / 7 * (log ((seed + reach ^ 2) / (seed + near ^ 2)) + 9) / (growth ^ 2 - 1)`. This is a bound for
the mean number of updates to leave. The start is between `near` and `finish`, and near `0` is
allowed. The growth has to be small, also beside the flatness of the noise. -/
theorem standstill_ends {near : ℝ} (flat : HasFlatness μ past flatness noise)
    (flatness_nonneg : 0 ≤ flatness) (least_nonneg : 0 ≤ least) (narrow : full ^ 2 ≤ 2 * low ^ 2)
    (least_le : ∀ time, ∀ ω ∈ stays (share size along) finish time, least ≤ signal time ω)
    (root_le : ∀ time, ∀ ω ∈ stays (share size along) finish time,
      root time ω ≤ full * (spread / √batch))
    (grows : 1 < restGrowth wear (rate * decay) (clearness least spread batch / full))
    (slow : restGrowth wear (rate * decay) (clearness most spread batch / low) ^ 2 - 1 ≤ 1 / 200)
    (calm : (restGrowth wear (rate * decay) (clearness least spread batch / full) ^ 2 - 1) *
      flatness ≤ 1 / 200)
    (near_nonneg : 0 ≤ near) (near_le : ∀ ω, near ≤ |share size along 0 ω|)
    (start_lt : ∀ ω, |share size along 0 ω| < finish) (count : ℕ) :
    let growth := restGrowth wear (rate * decay) (clearness least spread batch / full)
    let seed := 5 * (restKick wear (rate * decay) / low) ^ 2 / (growth ^ 2 - 1)
    let reach := 201 / 200 * finish + restKick wear (rate * decay) / low * bound
    ∑ time ∈ Finset.range count, μ.real (stays (share size along) finish time) ≤
      8 / 7 * (Real.log ((seed + reach ^ 2) / (seed + near ^ 2)) + 9) / (growth ^ 2 - 1) := by
  intro growth seed reach
  have product_pos := mul_pos rate_pos decay_pos
  have law := run.share_grows_rest rate_pos decay_pos product_lt rest
  refine law.sum_stays_le (sub_pos.2 (one_lt_pow₀ grows two_ne_zero))
    (div_pos (restKick_pos wear_lt product_pos product_lt) low_pos) flat flatness_nonneg calm
      near_nonneg near_le start_lt le_rfl (fun time ω member => ?_) (fun time ω member => ?_)
        (fun time ω member => ?_) (fun time ω member => ?_) count
  · have larger := restGrowth_ge product_pos product_lt wear_lt batch_pos spread_pos low_pos
      (root_ge time ω member) (root_le time ω member) least_nonneg (least_le time ω member)
    linarith [pow_le_pow_left₀ (zero_le_one.trans grows.le) larger 2]
  · refine le_trans ?_ slow
    have smaller := abs_restGrowth_le product_pos product_lt wear_lt batch_pos spread_pos low_pos
      (root_ge time ω member) (signal_le time ω member)
    rw [← sq_abs (restGrowth _ _ (signal time ω / root time ω))]
    linarith [pow_le_pow_left₀ (abs_nonneg _) smaller 2]
  · rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (abs_restKick_le product_pos product_lt wear_lt batch_pos
      spread_pos low_pos (root_ge time ω member)) 2
  · exact le_restKick batch_pos spread_pos low_pos (root_ge time ω member) (root_le time ω member)
      narrow

end IsModeRun

end Transformer.TwoBases.AdaptiveStandstill
