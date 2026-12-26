module

public import Transformer.TwoBases.AdaptiveStandstill.Main

/-!
# A mode of higher order has a hill in front of it

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. A
product of several small layers bends the loss down only at a higher order: its signal is
`steep * |share / √weights| ^ power`, and `power` is the order of the saddle less 2. Near the start
such a mode has almost no signal, so with any decay it shrinks there.

* `IsModeRun.high_order_stays`: up to a share `finish` at which the clearness is still below the
  threshold, the time to pass is at least exponential in the square of `finish`, for every power and
  every steepness that keep it below.
* `lt_threshold_of_small`: for `power ≠ 0` there is always such a share: every threshold is above the
  signal of all shares that are small enough.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- The signal of a mode of the order `power + 2`. -/
noncomputable def orderSignal (steep weights : ℝ) (power : ℕ) (share : ℝ) : ℝ :=
  steep * (|share| / √weights) ^ power

lemma abs_orderSignal_le {steep weights share finish : ℝ} (steep_nonneg : 0 ≤ steep) (power : ℕ)
    (small : |share| ≤ finish) :
    |orderSignal steep weights power share| ≤ orderSignal steep weights power finish := by
  rw [orderSignal, orderSignal, abs_of_nonneg (by positivity)]
  gcongr steep * (?_ / √weights) ^ power
  exact small.trans (le_abs_self finish)

/-- **Near the start the signal of a higher order is below every threshold.** -/
theorem lt_threshold_of_small (steep weights : ℝ) {power : ℕ} (power_ne : power ≠ 0)
    {threshold : ℝ} (threshold_pos : 0 < threshold) :
    ∃ finish > 0, orderSignal steep weights power finish < threshold := by
  have continuous : Continuous (orderSignal steep weights power) := by
    unfold orderSignal
    fun_prop
  have near : ∀ᶠ share in nhds (0 : ℝ), orderSignal steep weights power share < threshold :=
    continuous.continuousAt.eventually (gt_mem_nhds (by
      rw [orderSignal, abs_zero, zero_div, zero_pow power_ne, mul_zero]
      exact threshold_pos))
  obtain ⟨finish, below, positive⟩ :=
    ((near.filter_mono nhdsWithin_le_nhds).and self_mem_nhdsWithin :
      ∀ᶠ share in nhdsWithin (0 : ℝ) (Set.Ioi 0), _ ∧ _).exists
  exact ⟨finish, positive, below⟩

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound tail rate decay spread steep weights finish start : ℝ}
  {batch power : ℕ} {size : ℕ → ℝ} {noise root along : ℕ → Ω → ℝ}

/-- **The hill in front of a mode of higher order.** `standstill_stays` for its signal: if the share
`finish` is still below the threshold, the probability to have passed it by an update is at most
the number of updates times `exp (- exponent * finish ^ 2)`, times `e` or
`exp (exponent * start ^ 2)`. -/
theorem IsModeRun.high_order_stays
    (run : IsModeRun μ past bound noise (fun _ => rate) decay spread batch
      (fun time ω => orderSignal steep weights power (share size along time ω)) root size along)
    (rate_pos : 0 < rate) (decay_pos : 0 < decay) (product_lt : rate * decay < 1)
    (rest : size 0 = restSize rate decay) (batch_pos : 0 < batch) (spread_pos : 0 < spread)
    (steep_nonneg : 0 ≤ steep)
    (root_ge : ∀ time, ∀ ω ∈ stays (share size along) finish time, spread / √batch ≤ root time ω)
    (tails : HasTail μ past tail noise) (tail_pos : 0 < tail)
    (shrinks : restGrowth (rate * decay)
      (clearness (orderSignal steep weights power finish) spread batch) < 1)
    (start_le : ∀ ω, |share size along 0 ω| ≤ start) (start_lt : start < finish) (time : ℕ) :
    let exponent := restRate (restGrowth (rate * decay)
      (clearness (orderSignal steep weights power finish) spread batch))
        (restTurn (rate * decay)) tail
    μ.real (stays (share size along) finish time)ᶜ ≤
      time * (Real.exp (max 1 (exponent * start ^ 2)) * Real.exp (-(exponent * finish ^ 2))) :=
  run.standstill_stays rate_pos decay_pos product_lt rest batch_pos spread_pos
    (fun _ _ member => abs_orderSignal_le steep_nonneg power (abs_lt_of_mem_stays member).le) root_ge
      tails tail_pos (by rw [orderSignal]; positivity) shrinks start_le start_lt time

end Transformer.TwoBases.AdaptiveStandstill
