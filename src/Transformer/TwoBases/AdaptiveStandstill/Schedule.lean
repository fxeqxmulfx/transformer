module

public import Transformer.TwoBases.AdaptiveStandstill.Threshold
public import Transformer.TwoBases.AdaptiveStandstill.Wait

/-!
# Every schedule needs a number of windows

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. The
bounds of `Main` are for a constant rate. Here the rate may change from update to update in any way,
with a warmup and a cooldown, and the decay may be any number.

* `IsModeRun.any_schedule_lasts`: the square of the share still grows by at most the factor
  `1 + clearness ^ 2` an update.
* `IsModeRun.windows_needed`: so, up to a logarithm, a mode is not left before the batches have shown
  `(spread / signal) ^ 2` windows. A larger batch needs fewer updates, but no rate, no decay and no
  batch gets by with fewer windows than this bound.

The logarithm depends on `largest`, the largest step beside the weights after it, and the bound says
nothing once `largest` is far above the clearness times `finish`: then a single step can bring the
share far up by its noise alone.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound decay spread most largest finish : ℝ} {batch : ℕ}
  {rate size : ℕ → ℝ} {noise signal root along : ℕ → Ω → ℝ}

namespace IsModeRun

variable (run : IsModeRun μ past bound noise rate decay spread batch signal root size along)
  (size_start : 0 < size 0) (rate_nonneg : ∀ time, 0 ≤ rate time)
  (shrinks : ∀ time, rate time * decay < 1) (batch_pos : 0 < batch) (spread_pos : 0 < spread)
  (most_pos : 0 < most) (finish_pos : 0 < finish)
  (signal_le : ∀ time, ∀ ω ∈ stays (share size along) finish time, |signal time ω| ≤ most)
  (root_ge : ∀ time, ∀ ω ∈ stays (share size along) finish time, spread / √batch ≤ root time ω)
  (step_le : ∀ time, rate time ≤ largest * size (time + 1))
  (start_square : Integrable (fun ω => share size along 0 ω ^ 2) μ)

omit [IsProbabilityMeasure μ] in
include run in
/-- A step is never longer than the weights after it, so `largest = 1` always holds. -/
lemma rate_le (time : ℕ) : rate time ≤ size (time + 1) := by
  rw [run.size_step]
  exact Real.le_sqrt_of_sq_le (le_add_of_nonneg_left (sq_nonneg _))

include run size_start rate_nonneg shrinks batch_pos spread_pos most_pos finish_pos signal_le root_ge
  step_le start_square

/-- **Whatever the schedule is, the standstill lasts.** Let each step be at most `largest` times the
weights after it. Then the probability to have left by an update is at most
`(1 + clearness ^ 2) ^ time * (start ^ 2 + seed) / (finish ^ 2 + seed)`, with the clearness of the
largest signal and `seed = (largest / clearness) ^ 2`. -/
theorem any_schedule_lasts (time : ℕ) :
    let seed := (largest / clearness most spread batch) ^ 2
    μ.real (stays (share size along) finish time)ᶜ ≤ (1 + clearness most spread batch ^ 2) ^ time *
      ((∫ ω, share size along 0 ω ^ 2 ∂μ + seed) / (finish ^ 2 + seed)) := by
  intro seed
  have clear_pos : 0 < clearness most spread batch :=
    div_pos (mul_pos most_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))) spread_pos
  refine (run.share_grows size_start shrinks).left_le finish_pos
    (le_add_of_nonneg_right (sq_nonneg _)) (sq_nonneg _) start_square (fun time ω member => ?_)
      (fun time ω member => ?_) time
  · have pull := abs_pull_le spread_pos batch_pos (signal_le time ω member) (root_ge time ω member)
    refine (shareGrowth_sq_le (sub_pos.2 (shrinks time)) _ _).trans ?_
    rw [← sq_abs (signal time ω / _)]
    gcongr
  · have positive := run.size_pos size_start shrinks time
    have next_pos := run.size_pos size_start shrinks (time + 1)
    have noise_pos : 0 < spread / √(batch : ℝ) :=
      div_pos spread_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))
    have root_pos := noise_pos.trans_le (root_ge time ω member)
    have quiet_le : spread / √batch / root time ω ≤ 1 :=
      (div_le_one root_pos).2 (root_ge time ω member)
    have quiet_nonneg : 0 ≤ spread / √batch / root time ω := (div_pos noise_pos root_pos).le
    have kick : shareKick (1 - rate time * decay) (rate time / size time)
        (spread / √batch / root time ω) =
          rate time / size (time + 1) * (spread / √batch / root time ω) := by
      have stretched := stretch_pos (rate time / size time) (sub_pos.2 (shrinks time))
      rw [shareKick, run.size_succ size_start shrinks]
      field_simp
    have step : rate time / size (time + 1) ≤ largest := (div_le_iff₀ next_pos).2 (step_le time)
    have step_nonneg : 0 ≤ rate time / size (time + 1) := div_nonneg (rate_nonneg time) next_pos.le
    have form : (1 + clearness most spread batch ^ 2 - 1) * seed = largest ^ 2 := by
      change _ * (largest / clearness most spread batch) ^ 2 = _
      field_simp
      ring
    rw [kick, form]
    refine pow_le_pow_left₀ (mul_nonneg step_nonneg quiet_nonneg) ?_ 2
    exact (mul_le_of_le_one_right step_nonneg quiet_le).trans step

/-- **The windows that every schedule needs.** As long as the windows that were seen, times the
square of signal over noise, are at most
`log (chance * (finish ^ 2 + seed) / (start ^ 2 + seed))`, the probability to have left is at most
`chance`. -/
theorem windows_needed {chance : ℝ} (chance_pos : 0 < chance) (largest_pos : 0 < largest) {time : ℕ}
    (early : ((time * batch : ℕ) : ℝ) * (most / spread) ^ 2 ≤
      Real.log (chance * (finish ^ 2 + (largest / clearness most spread batch) ^ 2) /
        (∫ ω, share size along 0 ω ^ 2 ∂μ + (largest / clearness most spread batch) ^ 2))) :
    μ.real (stays (share size along) finish time)ᶜ ≤ chance := by
  have clear_pos : 0 < clearness most spread batch :=
    div_pos (mul_pos most_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))) spread_pos
  have seed_pos : 0 < (largest / clearness most spread batch) ^ 2 := by positivity
  have start_nonneg : 0 ≤ ∫ ω, share size along 0 ω ^ 2 ∂μ := integral_nonneg fun _ => sq_nonneg _
  refine (run.any_schedule_lasts size_start rate_nonneg shrinks batch_pos spread_pos most_pos
    finish_pos signal_le root_ge step_le start_square time).trans ?_
  have power : (1 + clearness most spread batch ^ 2) ^ time ≤
      chance * (finish ^ 2 + (largest / clearness most spread batch) ^ 2) /
        (∫ ω, share size along 0 ω ^ 2 ∂μ + (largest / clearness most spread batch) ^ 2) := by
    rw [← Real.log_le_log_iff (by positivity) (by positivity), Real.log_pow]
    refine le_trans ?_ early
    rw [Nat.cast_mul, mul_assoc, ← clearness_sq]
    refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
    linarith [Real.log_le_sub_one_of_pos
      (by positivity : 0 < 1 + clearness most spread batch ^ 2)]
  refine (mul_le_mul_of_nonneg_right power (by positivity)).trans_eq ?_
  field_simp

end IsModeRun

end Transformer.TwoBases.AdaptiveStandstill
