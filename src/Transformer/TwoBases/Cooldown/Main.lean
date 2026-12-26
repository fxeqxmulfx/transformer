module

public import Transformer.TwoBases.Cooldown.Seldom
public import Transformer.TwoBases.Cooldown.Start

/-!
# What a falling rate does to AdamW near a minimum

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *What is proved*. The runs are those
of `Bowl`: a bowl that need not be a parabola, a root that may swing, and any fresh and bounded noise of
the batches. The rates are those of the recipe's cooldown (`cooling`).

* `IsBowlRun.rest_le_mean_sq`: if the mean square of the distance from the minimum begins at the rest of the
  first rate or above, then after every update it is at least
  `lowKick ^ 2 * rate / (2 * highPull)`. So a spread below that needs a lower rate.
* `IsBowlRun.mean_sq_le_rest`: if it begins at most at
  `highKick ^ 2 * rate / (lowPull * (1 - lowPull * peak))` for the first rate, which is about twice a rest,
  it is at most this number for the next rate as long as `length ^ 2 ≤ lowPull * peak * left ^ 3`, with
  `left` updates to come.
* `IsBowlRun.mean_sq_end_le`, `IsBowlRun.le_mean_sq_end`: whatever the start, the mean square after the
  last update is of the size that belongs to the rate `stall` updates before the end. The upper bound has
  one more term, the share `exp (-(lowPull * peak * (length - 1)))` of the mean square of the start.

**The two sides do not meet.** With one pull and one kick they are a factor `2 / (1 - pull * peak)` apart
up to `left` updates before the end, and a factor of `25` at the end, where the recursion of `Spread` gives
about `0.8` times the number between them. A range of kicks widens this by the square of their ratio. A
range of pulls widens it by the ratio during the cooldown, and at the end by its power `5 / 3`, since
each side has a stall of its own.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open MeasureTheory AdaptiveStandstill

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound start decay spread peak : ℝ} {batch length : ℕ}
  {noise bend root place : ℕ → Ω → ℝ} {lowPull highPull lowKick highKick : ℝ}

namespace IsBowlRun

variable
  (run : IsBowlRun μ past bound noise (cooling peak length) decay spread batch bend root place)
  (start_le : ∀ ω, |place 0 ω| ≤ start) (peak_pos : 0 < peak) (lowPull_pos : 0 < lowPull)
  (highPull_pos : 0 < highPull) (no_overshoot : peak * highPull ≤ 1) (lowKick_nonneg : 0 ≤ lowKick)
  (pull_mem : ∀ time ω, lowPull ≤ decay + bend time ω / root time ω ∧
    decay + bend time ω / root time ω ≤ highPull)
  (kick_mem : ∀ time ω, lowKick ≤ spread / √batch / root time ω ∧
    spread / √batch / root time ω ≤ highKick)

include run start_le peak_pos no_overshoot lowKick_nonneg pull_mem kick_mem highPull_pos

lemma cooling_mean_sq_mem (time : ℕ) :
    meanSquare (cooling peak length) highPull lowKick (∫ ω, place 0 ω ^ 2 ∂μ) time ≤
        ∫ ω, place time ω ^ 2 ∂μ ∧
      ∫ ω, place time ω ^ 2 ∂μ ≤
        meanSquare (cooling peak length) lowPull highKick (∫ ω, place 0 ω ^ 2 ∂μ) time :=
  run.mean_sq_mem start_le (cooling_nonneg peak_pos.le length) (fun time =>
    (mul_le_mul_of_nonneg_right (cooling_le_peak peak_pos.le length time) highPull_pos.le).trans
      no_overshoot) lowKick_nonneg pull_mem kick_mem time

/-- **The spread is never below that of the rate.** For the smallest kick and the strongest pull:
if the mean square begins at the rest of the first rate or above, then after every update of the cooldown
it is at least the rest of the rate of this update. A run that begins below may stay below for a while. -/
theorem rest_le_mean_sq (start_ge : lowKick ^ 2 * cooling peak length 0 / (2 * highPull) ≤
    ∫ ω, place 0 ω ^ 2 ∂μ) (time : ℕ) :
    lowKick ^ 2 * cooling peak length time / (2 * highPull) ≤ ∫ ω, place (time + 1) ω ^ 2 ∂μ :=
  (rest_le_meanSquare highPull_pos (cooling_nonneg peak_pos.le length)
    (cooling_antitone peak_pos.le length) start_ge time).trans (run.cooling_mean_sq_mem start_le
      peak_pos highPull_pos no_overshoot lowKick_nonneg pull_mem kick_mem (time + 1)).1

include lowPull_pos

/-- **The spread follows the rate until the updates left are few.** For the largest kick and
the weakest pull: let the mean square begin at most at the rest of the first rate times
`2 / (1 - lowPull * peak)`, and let `left` be a number of last updates in the last quarter with
`length ^ 2 ≤ lowPull * peak * left ^ 3`. Then up to `left` updates before the end it is at most the rest
of the next rate times this factor. -/
theorem mean_sq_le_rest {left : ℕ} (small : lowPull * peak < 1) (length_pos : 0 < length)
    (late : 4 * left ≤ length) (enough : (length : ℝ) ^ 2 ≤ lowPull * peak * left ^ 3)
    (start_below : ∫ ω, place 0 ω ^ 2 ∂μ ≤
      highKick ^ 2 * cooling peak length 0 / (lowPull * (1 - lowPull * peak))) {time : ℕ}
    (before : time + left ≤ length) :
    ∫ ω, place time ω ^ 2 ∂μ ≤
      highKick ^ 2 * cooling peak length time / (lowPull * (1 - lowPull * peak)) := by
  refine (run.cooling_mean_sq_mem start_le peak_pos highPull_pos no_overshoot lowKick_nonneg pull_mem
    kick_mem time).2.trans ?_
  have followed := meanSquare_le_of_slow (rate := cooling peak length) (kick := highKick) (slack := 1)
    (most := lowPull * peak) (last := length - left) lowPull_pos
    (fun time => by
      rw [mul_comm lowPull]
      exact mul_le_mul_of_nonneg_right (cooling_le_peak peak_pos.le _ _) lowPull_pos.le)
    (by linarith)
    (fun time before => cooling_slow peak_pos one_pos lowPull_pos length_pos late
      (by simpa using enough) (by lia))
    (start_below.trans_eq (by ring)) (by lia : time ≤ length - left)
  exact followed.trans_eq (by ring)

/-- **What is left at the end, from above, whatever the start**: at most five times the number of `Stall`,
for the largest kick and the weakest pull, `stall ^ 3 * (lowPull * peak) = length ^ 2`, and the share
`exp (-(lowPull * peak * (length - 1)))` of the mean square of the start. An update may take at most the
share `3 / 10` away by the weakest pull, and `stall` is at least `100` and at most a fifth of the
cooldown. -/
theorem mean_sq_end_le {stall : ℝ} (small : lowPull * peak ≤ 3 / 10) (stall_ge : 100 ≤ stall)
    (stall_le : 5 * stall ≤ length) (cube : stall ^ 3 * (lowPull * peak) = length ^ 2) :
    ∫ ω, place length ω ^ 2 ∂μ ≤ 5 * (highKick ^ 2 * peak * (stall / length) ^ 2 / lowPull) +
      Real.exp (-(lowPull * peak * (length - 1))) * ∫ ω, place 0 ω ^ 2 ∂μ :=
  (run.cooling_mean_sq_mem start_le peak_pos highPull_pos no_overshoot lowKick_nonneg pull_mem
    kick_mem length).2.trans (meanSquare_end_le_add_start peak_pos lowPull_pos small stall_ge stall_le
      cube (integral_nonneg fun _ => sq_nonneg _))

omit lowPull_pos in
/-- **And from below, whatever the start**: at least a fifth of the number of `Stall` for the smallest
kick and the strongest pull, `stall ^ 3 * (highPull * peak) = length ^ 2`. So the spread does not vanish,
though the rate of the last update is `0`. -/
theorem le_mean_sq_end {stall : ℝ} (stall_ge : 100 ≤ stall) (stall_le : 5 * stall ≤ length)
    (cube : stall ^ 3 * (highPull * peak) = length ^ 2) :
    1 / 5 * (lowKick ^ 2 * peak * (stall / length) ^ 2 / highPull) ≤ ∫ ω, place length ω ^ 2 ∂μ :=
  (le_meanSquare_end_of_nonneg peak_pos highPull_pos (by linarith) stall_ge stall_le cube
    (integral_nonneg fun _ => sq_nonneg _)).trans (run.cooling_mean_sq_mem start_le peak_pos highPull_pos
      no_overshoot lowKick_nonneg pull_mem kick_mem length).1

end IsBowlRun

end Transformer.TwoBases.Cooldown
