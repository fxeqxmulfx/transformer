module

public import Transformer.TwoBases.AdaptiveStandstill.Threshold
public import Transformer.TwoBases.AdaptiveStandstill.Wait

/-!
# How many windows a mode needs under any schedule

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *What it foretells*. The
bounds of `Main` are for a constant rate. Here the rate may change from update to update in any way,
with a warmup and a cooldown, the decay may be any number, and the wear any between `0` and `1`.

* `IsModeRun.any_schedule_lasts`: the square of the share still grows by at most the factor
  `1 + (clearness / low) ^ 2` an update.
* `IsModeRun.windows_needed`: so the probability to have left is at most `chance` as long as the
  windows seen, times `(signal / spread) ^ 2`, are at most `low ^ 2` times a logarithm.

**Where this says nothing.** The logarithm is `log (chance * (finish ^ 2 + seed) / (start ^ 2 + seed))`
with `seed = (largest / clearness) ^ 2`, and `largest` is the largest step beside the weights after it.
It is not positive when `largest` is above about `√(chance / (1 - chance)) * clearness * finish`: then
a single step can bring the share far up by its noise alone. The clearness goes with the root of the batch, so the
logarithm hangs on the batch too. `Warmup` has the recipe's schedule, where `largest` is `0.035`.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound decay spread most largest low finish : ℝ} {batch : ℕ}
  {rate wear size : ℕ → ℝ} {noise signal root along : ℕ → Ω → ℝ}

namespace IsModeRun

variable (run : IsModeRun μ past bound noise rate decay wear spread batch signal root size along)
  (size_start : 0 < size 0) (rate_nonneg : ∀ time, 0 ≤ rate time)
  (shrinks : ∀ time, rate time * decay < 1) (wear_mem : ∀ time, wear time ∈ Set.Icc 0 1)
  (batch_pos : 0 < batch) (spread_pos : 0 < spread) (most_pos : 0 < most) (low_pos : 0 < low)
  (finish_pos : 0 < finish)
  (signal_le : ∀ time, ∀ ω ∈ stays (share size along) finish time, |signal time ω| ≤ most)
  (root_ge : ∀ time, ∀ ω ∈ stays (share size along) finish time,
    low * (spread / √batch) ≤ root time ω)
  (step_le : ∀ time, rate time ≤ largest * size (time + 1))
  (start_square : Integrable (fun ω => share size along 0 ω ^ 2) μ)

omit [IsProbabilityMeasure μ] in
include run in
/-- A step is never longer than the weights after it, so `largest = 1` always holds. -/
lemma rate_le (time : ℕ) : rate time ≤ size (time + 1) := by
  rw [run.size_step]
  exact Real.le_sqrt_of_sq_le (le_add_of_nonneg_left (sq_nonneg _))

include run size_start rate_nonneg shrinks wear_mem batch_pos spread_pos most_pos low_pos finish_pos
  signal_le root_ge step_le start_square

/-- **A least time for every schedule.** Let each step be at most `largest` times the weights after it,
and the root at least `low` times the noise of the batch. Then the probability to have left by an
update is at most `(1 + (clearness / low) ^ 2) ^ time * (start ^ 2 + seed) / (finish ^ 2 + seed)`, with
the clearness of the largest signal and `seed = (largest / clearness) ^ 2`. -/
theorem any_schedule_lasts (time : ℕ) :
    let seed := (largest / clearness most spread batch) ^ 2
    μ.real (stays (share size along) finish time)ᶜ ≤
      (1 + (clearness most spread batch / low) ^ 2) ^ time *
        ((∫ ω, share size along 0 ω ^ 2 ∂μ + seed) / (finish ^ 2 + seed)) := by
  intro seed
  have clear_pos : 0 < clearness most spread batch :=
    div_pos (mul_pos most_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))) spread_pos
  have worn : ∀ {time : ℕ} {value : ℝ}, 0 ≤ value → ((1 - wear time) * value) ^ 2 ≤ value ^ 2 :=
    fun {time value} nonneg => pow_le_pow_left₀ (mul_nonneg (sub_nonneg.2 (wear_mem time).2) nonneg)
      (mul_le_of_le_one_left nonneg (sub_le_self _ (wear_mem time).1)) 2
  refine (run.share_grows size_start shrinks).left_le finish_pos
    (le_add_of_nonneg_right (sq_nonneg _)) (sq_nonneg _) start_square (fun time ω member => ?_)
      (fun time ω member => ?_) time
  · have pull := abs_pull_le spread_pos batch_pos low_pos (signal_le time ω member)
      (root_ge time ω member)
    have factor := (shareGrowth_sq_le (sub_pos.2 (shrinks time)) (rate time / size time)
      (signal time ω / root time ω)).trans (by rw [← sq_abs (signal time ω / _)]; gcongr :
        _ ≤ 1 + (clearness most spread batch / low) ^ 2)
    refine le_trans ?_ factor
    rw [← sq_abs, ← sq_abs (shareGrowth _ _ _), abs_mul,
      abs_of_nonneg (sub_nonneg.2 (wear_mem time).2)]
    exact worn (abs_nonneg _)
  · have positive := run.size_pos size_start shrinks time
    have next_pos := run.size_pos size_start shrinks (time + 1)
    have noise_pos : 0 < spread / √(batch : ℝ) :=
      div_pos spread_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))
    have root_pos := (mul_pos low_pos noise_pos).trans_le (root_ge time ω member)
    have quiet_le : spread / √batch / root time ω ≤ 1 / low := by
      rw [div_le_div_iff₀ root_pos low_pos, one_mul, mul_comm]
      exact root_ge time ω member
    have quiet_nonneg : 0 ≤ spread / √batch / root time ω := (div_pos noise_pos root_pos).le
    have kick : shareKick (1 - rate time * decay) (rate time / size time)
        (spread / √batch / root time ω) =
          rate time / size (time + 1) * (spread / √batch / root time ω) := by
      have stretched := stretch_pos (rate time / size time) (sub_pos.2 (shrinks time))
      rw [shareKick, run.size_succ size_start shrinks]
      field_simp
    have step : rate time / size (time + 1) ≤ largest := (div_le_iff₀ next_pos).2 (step_le time)
    have step_nonneg : 0 ≤ rate time / size (time + 1) := div_nonneg (rate_nonneg time) next_pos.le
    have form : (1 + (clearness most spread batch / low) ^ 2 - 1) * seed =
        (largest * (1 / low)) ^ 2 := by
      change _ * (largest / clearness most spread batch) ^ 2 = _
      field_simp
      ring
    rw [kick, form]
    exact (worn (mul_nonneg step_nonneg quiet_nonneg)).trans (pow_le_pow_left₀
      (mul_nonneg step_nonneg quiet_nonneg)
        (mul_le_mul step quiet_le quiet_nonneg (step_nonneg.trans step)) 2)

/-- **The windows that a mode needs.** The probability to have left is at most `chance`, as long as
the windows that were seen, times the square of signal over noise, are at most `low ^ 2` times
`log (chance * (finish ^ 2 + seed) / (start ^ 2 + seed))`. Where this logarithm is not positive the
theorem says nothing. -/
theorem windows_needed {chance : ℝ} (chance_pos : 0 < chance) (largest_pos : 0 < largest) {time : ℕ}
    (early : ((time * batch : ℕ) : ℝ) * (most / spread) ^ 2 ≤ low ^ 2 *
      Real.log (chance * (finish ^ 2 + (largest / clearness most spread batch) ^ 2) /
        (∫ ω, share size along 0 ω ^ 2 ∂μ + (largest / clearness most spread batch) ^ 2))) :
    μ.real (stays (share size along) finish time)ᶜ ≤ chance := by
  have clear_pos : 0 < clearness most spread batch :=
    div_pos (mul_pos most_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos))) spread_pos
  have seed_pos : 0 < (largest / clearness most spread batch) ^ 2 := by positivity
  have start_nonneg : 0 ≤ ∫ ω, share size along 0 ω ^ 2 ∂μ := integral_nonneg fun _ => sq_nonneg _
  refine (run.any_schedule_lasts size_start rate_nonneg shrinks wear_mem batch_pos spread_pos most_pos
    low_pos finish_pos signal_le root_ge step_le start_square time).trans ?_
  have power : (1 + (clearness most spread batch / low) ^ 2) ^ time ≤
      chance * (finish ^ 2 + (largest / clearness most spread batch) ^ 2) /
        (∫ ω, share size along 0 ω ^ 2 ∂μ + (largest / clearness most spread batch) ^ 2) := by
    rw [← Real.log_le_log_iff (by positivity) (by positivity), Real.log_pow]
    refine le_trans ?_ ((div_le_iff₀' (by positivity : 0 < low ^ 2)).2 early)
    rw [Nat.cast_mul, mul_assoc, ← clearness_sq, mul_div_assoc, ← div_pow]
    refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
    linarith [Real.log_le_sub_one_of_pos
      (by positivity : 0 < 1 + (clearness most spread batch / low) ^ 2)]
  refine (mul_le_mul_of_nonneg_right power (by positivity)).trans_eq ?_
  field_simp

end IsModeRun

end Transformer.TwoBases.AdaptiveStandstill
