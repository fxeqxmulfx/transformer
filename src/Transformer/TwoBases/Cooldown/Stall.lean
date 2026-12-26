module

public import Transformer.TwoBases.Cooldown.LastRates

/-!
# The rate at which the spread stops to fall

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The end of the cooldown*. Let
`stall` be the number with `stall ^ 3 * (pull * peak) = length ^ 2`, for a cooldown of `length` updates
from the rate `peak` and a pull `pull`.

* `le_meanSquare_end_of_stall`, `meanSquare_end_le_of_stall`: if it begins between the rest of the first
  rate and about twice that, **the last mean square is between a quarter of and five times**
  `kick ^ 2 * peak * (stall / length) ^ 2 / pull`. So it is of the size that belongs to the rate `stall`
  updates before the end. The last rates, which go to `0`, do not count.
* `half_le_meanSquare_end`: **a cooldown that is too short does little**. If `pull * peak * length` is at
  most `3 / 10`, at least half of the mean square is still there at its end.

At one peak and one pull the number of the first point goes as `length ^ (-2 / 3)`: for a cooldown eight times
as long it is a quarter. `Start` has the bounds for every start.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Real

variable {peak pull kick start stall : ℝ} {length : ℕ}

/-- **From below.** The mean square may begin anywhere from the rest of the first rate on. `stall` is
asked to be at least `100`, so that rounding it does not matter, and at most a fifth of the cooldown. -/
theorem le_meanSquare_end_of_stall (peak_pos : 0 < peak) (pull_pos : 0 < pull)
    (stall_ge : 100 ≤ stall) (stall_le : 5 * stall ≤ length)
    (cube : stall ^ 3 * (pull * peak) = length ^ 2)
    (start_ge : kick ^ 2 * cooling peak length 0 / (2 * pull) ≤ start) :
    1 / 4 * (kick ^ 2 * peak * (stall / length) ^ 2 / pull) ≤
      meanSquare (cooling peak length) pull kick start length := by
  have stall_pos : 0 < stall := by linarith
  have cast_pos : (0 : ℝ) < length := by linarith
  have length_pos : 0 < length := by exact_mod_cast cast_pos
  have start_nonneg : 0 ≤ start := le_trans
    (div_nonneg (mul_nonneg (sq_nonneg _) (cooling_nonneg peak_pos.le _ _)) (by positivity)) start_ge
  have strength : 0 < pull * peak := mul_pos pull_pos peak_pos
  have square_low : 24672 / 10000 ≤ (π / 2) ^ 2 := by nlinarith [pi_gt_d4]
  have square_high : (π / 2) ^ 2 ≤ 24675 / 10000 := by nlinarith [pi_lt_d4, pi_pos]
  -- Five eighths of `stall`, rounded down.
  obtain ⟨left, at_most, at_least⟩ : ∃ left : ℕ, (left : ℝ) ≤ 5 / 8 * stall ∧
      615 / 1000 * stall ≤ left :=
    ⟨⌊5 / 8 * stall⌋₊, Nat.floor_le (by linarith), by
      linarith [Nat.lt_floor_add_one (5 / 8 * stall)]⟩
  have late : 4 * left ≤ length := by
    have : (4 * left : ℝ) ≤ length := by linarith
    exact_mod_cast this
  have share : pull * peak * left ^ 3 / length ^ 2 ≤ (5 / 8) ^ 3 := by
    rw [div_le_iff₀ (by positivity), ← cube]
    calc pull * peak * (left : ℝ) ^ 3 ≤ pull * peak * (5 / 8 * stall) ^ 3 := by gcongr
      _ = _ := by ring
  have share_nonneg : 0 ≤ pull * peak * left ^ 3 / (length : ℝ) ^ 2 := by positivity
  have taken : (π / 2) ^ 2 * (pull * peak * left ^ 3 / length ^ 2) ≤ 24675 / 10000 * (5 / 8) ^ 3 :=
    mul_le_mul square_high share share_nonneg (by norm_num)
  refine le_trans ?_ (le_meanSquare_end peak_pos pull_pos length_pos start_nonneg late
    (by linarith) start_ge)
  have ratio : (615 / 1000 * (stall / length)) ^ 2 ≤ (left / length : ℝ) ^ 2 := by
    rw [← mul_div_assoc]
    gcongr
  have inner : 24672 / 10000 * (615 / 1000 * (stall / length)) ^ 2 ≤
      (π / 2) ^ 2 * (left / length) ^ 2 := by gcongr
  have found : kick ^ 2 * peak * (stall / length) ^ 2 / pull * (438 / 1000) ≤
      kick ^ 2 * (94 / 100 * (peak * (π / 2) ^ 2 * (left / length) ^ 2)) / (2 * pull) := by
    rw [div_mul_eq_mul_div, div_le_div_iff₀ pull_pos (by positivity)]
    have scaled := mul_le_mul_of_nonneg_left inner (by positivity : 0 ≤ kick ^ 2 * peak * pull)
    have rest : 0 ≤ kick ^ 2 * peak * pull * (stall / length) ^ 2 := by positivity
    linear_combination 94 / 100 * scaled + 729573 / 625000000 * rest
  have nonneg : 0 ≤ kick ^ 2 * peak * (stall / length) ^ 2 / pull := by positivity
  calc 1 / 4 * (kick ^ 2 * peak * (stall / length) ^ 2 / pull)
      ≤ 59 / 100 * (kick ^ 2 * peak * (stall / length) ^ 2 / pull * (438 / 1000)) := by linarith
    _ ≤ _ := mul_le_mul (by linarith) found (by positivity) (by linarith)

/-- **From above.** The mean square may begin anywhere up to the rest of the first rate for the slack
`1`, which is about twice the rest. -/
theorem meanSquare_end_le_of_stall (peak_pos : 0 < peak) (pull_pos : 0 < pull)
    (small : pull * peak ≤ 3 / 10) (stall_ge : 100 ≤ stall) (stall_le : 5 * stall ≤ length)
    (cube : stall ^ 3 * (pull * peak) = length ^ 2) (start_nonneg : 0 ≤ start)
    (start_le : start ≤ kick ^ 2 * cooling peak length 0 / (pull * (1 - pull * peak))) :
    meanSquare (cooling peak length) pull kick start length ≤
      5 * (kick ^ 2 * peak * (stall / length) ^ 2 / pull) := by
  have stall_pos : 0 < stall := by linarith
  have cast_pos : (0 : ℝ) < length := by linarith
  have length_pos : 0 < length := by exact_mod_cast cast_pos
  have strength : 0 < pull * peak := mul_pos pull_pos peak_pos
  have square_high : (π / 2) ^ 2 ≤ 24675 / 10000 := by nlinarith [pi_lt_d4, pi_pos]
  -- `stall`, rounded up.
  obtain ⟨left, at_least, at_most⟩ : ∃ left : ℕ, stall ≤ left ∧ (left : ℝ) ≤ 101 / 100 * stall :=
    ⟨⌈stall⌉₊, Nat.le_ceil stall, by linarith [Nat.ceil_lt_add_one stall_pos.le]⟩
  have late : 4 * left ≤ length := by
    have : (4 * left : ℝ) ≤ length := by linarith
    exact_mod_cast this
  refine (meanSquare_end_le peak_pos pull_pos (by linarith) length_pos start_nonneg late ?_
    start_le).trans ?_
  · rw [← cube, mul_comm]
    gcongr
  have share : pull * peak * left ^ 3 / length ^ 2 ≤ (101 / 100) ^ 3 := by
    rw [div_le_iff₀ (by positivity), ← cube]
    calc pull * peak * (left : ℝ) ^ 3 ≤ pull * peak * (101 / 100 * stall) ^ 3 := by gcongr
      _ = _ := by ring
  have share_nonneg : 0 ≤ pull * peak * left ^ 3 / (length : ℝ) ^ 2 := by positivity
  have added : (π / 2) ^ 2 * (pull * peak * left ^ 3 / length ^ 2) ≤
      24675 / 10000 * (101 / 100) ^ 3 := mul_le_mul square_high share share_nonneg (by norm_num)
  have followed : 1 / (1 - pull * peak) ≤ 10 / 7 := by
    rw [div_le_div_iff₀ (by linarith) (by norm_num)]
    linarith
  have ratio : (left / length : ℝ) ^ 2 ≤ (101 / 100 * (stall / length)) ^ 2 := by
    rw [← mul_div_assoc]
    gcongr
  have inner : (π / 2) ^ 2 * (left / length) ^ 2 ≤
      24675 / 10000 * (101 / 100 * (stall / length)) ^ 2 := by gcongr
  have found : kick ^ 2 * (peak * (π / 2) ^ 2 * (left / length) ^ 2) / pull ≤
      kick ^ 2 * peak * (stall / length) ^ 2 / pull * (2518 / 1000) := by
    rw [div_mul_eq_mul_div]
    refine div_le_div_of_nonneg_right ?_ pull_pos.le
    have scaled := mul_le_mul_of_nonneg_left inner (by positivity : 0 ≤ kick ^ 2 * peak)
    have rest : 0 ≤ kick ^ 2 * peak * (stall / length) ^ 2 := by positivity
    linear_combination scaled + 3613 / 4000000 * rest
  have nonneg : 0 ≤ kick ^ 2 * peak * (stall / length) ^ 2 / pull := by positivity
  have room : 0 < 1 - pull * peak := by linarith
  calc _ ≤ kick ^ 2 * peak * (stall / length) ^ 2 / pull * (2518 / 1000) *
        (10 / 7 + 24675 / 10000 * (101 / 100) ^ 3 / 5) := by gcongr
    _ ≤ _ := by linarith

/-- **A cooldown that is too short for the pull does not lower the spread by much**: at least half of the
mean square stays, whatever it is at the start and whatever the kick is. The two theorems above speak of the
other side: `5 * stall ≤ length` says that `pull * peak * length` is at least `125`. They also ask for
`100 ≤ stall`, the upper one for `pull * peak ≤ 3 / 10`, and both for a start near the rest of the first
rate; `Start` does without the last. -/
theorem half_le_meanSquare_end (peak_nonneg : 0 ≤ peak) (pull_nonneg : 0 ≤ pull)
    (length_pos : 0 < length) (start_nonneg : 0 ≤ start) (short : pull * peak * length ≤ 3 / 10) :
    start / 2 ≤ meanSquare (cooling peak length) pull kick start length := by
  have cast_pos : (0 : ℝ) < length := by exact_mod_cast length_pos
  have square_high : (π / 2) ^ 2 ≤ 24675 / 10000 := by nlinarith [pi_lt_d4, pi_pos]
  refine le_trans ?_ (le_meanSquare_of_sum pull_nonneg (cooling_nonneg peak_nonneg length) start_nonneg
    length)
  have sums := sum_cooling_last (peak := peak) (fun rate => rate) (le_refl length)
  simp only [Nat.sub_self, zero_add] at sums
  rw [sums]
  have total := mul_le_mul_of_nonneg_left (sum_cosineRate_le peak_nonneg length length)
    (by positivity : 0 ≤ 2 * pull)
  have form : 2 * pull * (peak * (π / 2) ^ 2 / length ^ 2 * (length ^ 3 / 3)) =
      2 / 3 * ((π / 2) ^ 2 * (pull * peak * length)) := by
    field_simp
  have small : (π / 2) ^ 2 * (pull * peak * length) ≤ 24675 / 10000 * (3 / 10) :=
    mul_le_mul square_high short (by positivity) (by norm_num)
  rw [form] at total
  nlinarith

end Transformer.TwoBases.Cooldown
