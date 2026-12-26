module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Analysis.Complex.Basic

/-!
# The mean square of a place under a rate that falls

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The model*. Every update takes the
share `rate * pull` of the distance from the minimum away and adds `rate * kick` times a fresh noise
of the mean square `1`. `meanSquare` is the mean square of the distance under these updates; `Bowl`
has the runs.

At a constant rate it rests near `kick ^ 2 * rate / (2 * pull)`. Under a rate that falls:

* `rest_le_meanSquare`: if it begins at the rest of the first rate or above, it is never below the rest of
  the rate of the last update. So a lower rate is needed for a smaller spread.
* `meanSquare_le_of_slow`: if it begins at most a little above the rest of the first rate, it is at most a
  little above that of the next rate as long as an update lowers the rate by at most the share
  `slack * pull * rate`. So a rate that falls slowly enough is all that is needed.
* `le_meanSquare_of_sum`, `meanSquare_le_add_sum`: whatever the rates are, what the rates that are
  left can still take away and add.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Finset

/-- The mean square of the distance from the minimum, after each update: the update `time + 1` has the
rate `rate time`. -/
noncomputable def meanSquare (rate : ℕ → ℝ) (pull kick start : ℝ) : ℕ → ℝ
  | 0 => start
  | time + 1 => (1 - rate time * pull) ^ 2 * meanSquare rate pull kick start time +
      (rate time * kick) ^ 2

variable {rate : ℕ → ℝ} {pull kick start : ℝ}

lemma meanSquare_nonneg (start_nonneg : 0 ≤ start) (time : ℕ) :
    0 ≤ meanSquare rate pull kick start time := by
  induction time with
  | zero => exact start_nonneg
  | succ time before =>
    rw [meanSquare]
    positivity

lemma meanSquare_pos (start_pos : 0 < start) (left : ∀ time, rate time * pull ≠ 1) (time : ℕ) :
    0 < meanSquare rate pull kick start time := by
  induction time with
  | zero => exact start_pos
  | succ time before =>
    rw [meanSquare]
    have := sub_ne_zero.2 (left time).symm
    positivity

/-- The updates after `first` go on from the mean square after it. -/
lemma meanSquare_add (first time : ℕ) : meanSquare rate pull kick start (first + time) =
    meanSquare (fun later => rate (first + later)) pull kick
      (meanSquare rate pull kick start first) time := by
  induction time with
  | zero => rfl
  | succ time before => rw [← add_assoc, meanSquare, meanSquare, before]

/-- **At a constant rate it stays at its rest**, `kick ^ 2 * rate / (pull * (2 - rate * pull))`. -/
lemma meanSquare_const {steady : ℝ} (pull_ne : pull ≠ 0) (room : steady * pull ≠ 2) (time : ℕ) :
    meanSquare (fun _ => steady) pull kick (kick ^ 2 * steady / (pull * (2 - steady * pull))) time =
      kick ^ 2 * steady / (pull * (2 - steady * pull)) := by
  have spare : 2 - steady * pull ≠ 0 := sub_ne_zero.2 room.symm
  induction time with
  | zero => rfl
  | succ time before =>
    rw [meanSquare, before]
    field_simp
    ring

/-- A stronger pull and a smaller kick make it smaller, as long as no update overshoots. -/
lemma meanSquare_mono {lowPull highPull lowKick highKick lowStart highStart : ℝ}
    (rate_nonneg : ∀ time, 0 ≤ rate time) (pull_le : lowPull ≤ highPull)
    (no_overshoot : ∀ time, rate time * highPull ≤ 1) (lowKick_nonneg : 0 ≤ lowKick)
    (kick_le : lowKick ≤ highKick) (lowStart_nonneg : 0 ≤ lowStart) (start_le : lowStart ≤ highStart)
    (time : ℕ) : meanSquare rate highPull lowKick lowStart time ≤
      meanSquare rate lowPull highKick highStart time := by
  induction time with
  | zero => exact start_le
  | succ time before =>
    have pulled := mul_le_mul_of_nonneg_left pull_le (rate_nonneg time)
    have kicked := mul_le_mul_of_nonneg_left kick_le (rate_nonneg time)
    rw [meanSquare, meanSquare]
    exact add_le_add (mul_le_mul (pow_le_pow_left₀ (by linarith [no_overshoot time]) (by linarith) 2)
      before (meanSquare_nonneg lowStart_nonneg time) (sq_nonneg _))
      (pow_le_pow_left₀ (mul_nonneg (rate_nonneg time) lowKick_nonneg) kicked 2)

/-- One update from at least the rest of its rate ends there again. -/
lemma rest_le_next {now value : ℝ} (pull_pos : 0 < pull) (now_nonneg : 0 ≤ now)
    (above : kick ^ 2 * now / (2 * pull) ≤ value) :
    kick ^ 2 * now / (2 * pull) ≤ (1 - now * pull) ^ 2 * value + (now * kick) ^ 2 := by
  have scaled := mul_le_mul_of_nonneg_left above (sq_nonneg (1 - now * pull))
  have extra : 0 ≤ kick ^ 2 * now ^ 3 * pull / 2 := by positivity
  have form : (1 - now * pull) ^ 2 * (kick ^ 2 * now / (2 * pull)) + (now * kick) ^ 2 =
      kick ^ 2 * now / (2 * pull) + kick ^ 2 * now ^ 3 * pull / 2 := by
    field_simp
    ring
  linarith

/-- **The spread is never below that of the rate.** If the rates never rise and the mean square begins
at the rest of the first rate or above, then after every update it is at least the rest of the rate of
this update. -/
theorem rest_le_meanSquare (pull_pos : 0 < pull) (rate_nonneg : ∀ time, 0 ≤ rate time)
    (falls : Antitone rate) (start_ge : kick ^ 2 * rate 0 / (2 * pull) ≤ start) (time : ℕ) :
    kick ^ 2 * rate time / (2 * pull) ≤ meanSquare rate pull kick start (time + 1) := by
  have before : kick ^ 2 * rate time / (2 * pull) ≤ meanSquare rate pull kick start time := by
    induction time with
    | zero => exact start_ge
    | succ time previous =>
      refine le_trans ?_ (rest_le_next pull_pos (rate_nonneg time) previous)
      have lower := falls time.le_succ
      gcongr
  exact rest_le_next pull_pos (rate_nonneg time) before

/-- **The spread follows a rate that falls slowly.** Let every update before `last` lower the rate by
at most `slack * pull * rate ^ 2`. If the mean square begins at most at
`kick ^ 2 * rate 0 / (pull * (2 - slack - most))`, with `most` a bound of `rate * pull`, then it is at
most that number for the rate of the next update, up to `last`. With `slack` and `most` near `0` this
is the rest of the rate. -/
theorem meanSquare_le_of_slow {slack most : ℝ} {last : ℕ} (pull_pos : 0 < pull)
    (rate_le : ∀ time, rate time * pull ≤ most)
    (room : slack + most < 2)
    (slow : ∀ time < last, rate time - rate (time + 1) ≤ slack * pull * rate time ^ 2)
    (start_le : start ≤ kick ^ 2 * rate 0 / (pull * (2 - slack - most))) {time : ℕ}
    (before : time ≤ last) :
    meanSquare rate pull kick start time ≤
      kick ^ 2 * rate time / (pull * (2 - slack - most)) := by
  have spare : 0 < 2 - slack - most := by linarith
  induction time with
  | zero => exact start_le
  | succ time previous =>
    have old := mul_le_mul_of_nonneg_left (previous (time.le_succ.trans before))
      (sq_nonneg (1 - rate time * pull))
    have next := slow time before
    rw [meanSquare, le_div_iff₀ (by positivity)]
    have cleared : ((1 - rate time * pull) ^ 2 * (kick ^ 2 * rate time / (pull * (2 - slack - most))) +
        (rate time * kick) ^ 2) * (pull * (2 - slack - most)) =
          kick ^ 2 * ((1 - rate time * pull) ^ 2 * rate time +
            rate time ^ 2 * (pull * (2 - slack - most))) := by
      field_simp
    have small : rate time ^ 2 * pull * (rate time * pull) ≤ rate time ^ 2 * pull * most :=
      mul_le_mul_of_nonneg_left (rate_le time) (by positivity)
    calc _ ≤ ((1 - rate time * pull) ^ 2 * (kick ^ 2 * rate time / (pull * (2 - slack - most))) +
        (rate time * kick) ^ 2) * (pull * (2 - slack - most)) := by gcongr
      _ = _ := cleared
      _ ≤ kick ^ 2 * rate (time + 1) := by
        refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg kick)
        linear_combination small + next

/-- **What the rates that are left can take away**: at most the share `2 * pull` times their sum. -/
theorem le_meanSquare_of_sum (pull_nonneg : 0 ≤ pull) (rate_nonneg : ∀ time, 0 ≤ rate time)
    (start_nonneg : 0 ≤ start) (time : ℕ) :
    (1 - 2 * pull * ∑ past ∈ range time, rate past) * start ≤
      meanSquare rate pull kick start time := by
  induction time with
  | zero => simp [meanSquare]
  | succ time before =>
    have nonneg := meanSquare_nonneg (rate := rate) (pull := pull) (kick := kick) start_nonneg time
    have taken := mul_nonneg (rate_nonneg time) pull_nonneg
    rw [sum_range_succ, meanSquare]
    have sums : 0 ≤ ∑ past ∈ range time, rate past := sum_nonneg fun past _ => rate_nonneg past
    rcases le_total (1 - 2 * pull * (∑ past ∈ range time, rate past + rate time)) 0 with low | high
    · exact (mul_nonpos_of_nonpos_of_nonneg low start_nonneg).trans (by positivity)
    · have below : 0 ≤ pull * ∑ past ∈ range time, rate past := mul_nonneg pull_nonneg sums
      have kept : 0 ≤ 1 - 2 * (rate time * pull) := by linarith
      have least := mul_le_mul_of_nonneg_left before kept
      nlinarith [mul_nonneg (mul_nonneg taken below) start_nonneg, sq_nonneg (rate time * kick),
        mul_nonneg (sq_nonneg (rate time * pull)) nonneg]

/-- **What the rates that are left can add**: at most `kick ^ 2` times the sum of their squares. -/
theorem meanSquare_le_add_sum (pull_nonneg : 0 ≤ pull) (rate_nonneg : ∀ time, 0 ≤ rate time)
    (small : ∀ time, rate time * pull ≤ 2) (start_nonneg : 0 ≤ start) (time : ℕ) :
    meanSquare rate pull kick start time ≤ start + kick ^ 2 * ∑ past ∈ range time, rate past ^ 2 := by
  induction time with
  | zero => simp [meanSquare]
  | succ time before =>
    have nonneg := meanSquare_nonneg (rate := rate) (pull := pull) (kick := kick) start_nonneg time
    have taken := mul_nonneg (rate_nonneg time) pull_nonneg
    have shrinks : (1 - rate time * pull) ^ 2 ≤ 1 := by nlinarith [small time]
    rw [sum_range_succ, meanSquare]
    nlinarith [mul_le_mul_of_nonneg_right shrinks nonneg]

end Transformer.TwoBases.Cooldown
