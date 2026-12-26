module

public import Transformer.TwoBases.Cooldown.Stall

/-!
# The numbers of the recipe: how far the spread falls

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *With the numbers of the recipe*. The
ten seeds have the peak rate `0.01` and 441,047 updates, and the cooldown is the last 44,105 of them, from
update 396,943 on. The weights after 400,000 updates have had 3,058 of them. The pull is between `3 / 4`
and `30`.

* `recipe_rate_eq`: these are the rates of the program.
* `recipe_fall`: from the weights after 400,000 updates to the last ones the mean square falls by a
  factor between `4.6` and `3200`. The start may be anything between the rest of the first rate and about
  twice that. From the rest itself the recursion gives `30` for the pull `3 / 4` and `406` for `30`, so both
  bounds are loose.

The program `cooldown` reads pulls from the weights after 400,000 updates, 64 margins of each seed, by a
linear theory. In every seed the middle one is between `3 / 4` and `30`: they go from `1.3` to `12.4`. Not
all pulls are: about a tenth of those of seed 7 are above `32`, and a tenth of those of seed 0 below `0.76`.
That the network has such pulls is not proved, and the spreads of the same theory are too large.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Real

/-- **The rates of the program**: `scheduleRate` for 441,047 updates and the peak `0.01`, from the end of
the constant rate on. The update after 400,000 of them has the rate `cooling (1 / 100) 44105 3058`. -/
theorem recipe_rate_eq {time : ℕ} (within : time < 44105) :
    CapriMilli.V3.scheduleRate (1 / 100) (CapriMilli.V3.programWarmup 441047)
      (CapriMilli.V3.programCooldown 441047) 441047 (396942 + (time + 1)) =
        cooling (1 / 100) 44105 time := by
  have start : CapriMilli.V3.programCooldown 441047 = 396942 := rfl
  rw [start, scheduleRate_eq_cosineRate _ _ (by lia) (by lia), cooling]
  congr 1
  lia

/-- The rate of the update 400,000 is still 98% of the peak. -/
lemma le_cooling_file : 98 / 100 * (1 / 100) ≤ cooling (1 / 100) 44105 3057 := by
  have angle : π * ((44105 - (3057 + 1) : ℕ) : ℝ) / (2 * (44105 : ℕ)) = π / 2 - π * 3058 / 88210 := by
    push_cast [show (3057 + 1 : ℕ) ≤ 44105 by norm_num]
    ring
  rw [cooling, cosineRate, angle, sin_pi_div_two_sub]
  have small : π * 3058 / 88210 ≤ 109 / 1000 := by linarith [pi_lt_d4]
  have nonneg : 0 ≤ π * 3058 / 88210 := by positivity
  have low := one_sub_sq_div_two_le_cos (x := π * 3058 / 88210)
  have square := pow_le_pow_left₀ nonneg small 2
  have near : 99 / 100 ≤ cos (π * 3058 / 88210) := by linarith
  have := pow_le_pow_left₀ (by norm_num) near 2
  linarith

/-- The number of updates before the end at which the spread stops to fall. -/
lemma exists_recipe_stall {pull : ℝ} (pull_ge : 3 / 4 ≤ pull) (pull_le : pull ≤ 30) : ∃ stall : ℝ,
    stall ^ 3 * (pull * (1 / 100)) = (44105 : ℕ) ^ 2 ∧ 1864 ≤ stall ∧ stall ≤ 6379 := by
  have pull_pos : 0 < pull := by linarith
  set cube : ℝ := (44105 : ℕ) ^ 2 / (pull * (1 / 100)) with cube_def
  have cube_pos : 0 < cube := by positivity
  have power := rpow_inv_natCast_pow cube_pos.le three_ne_zero
  have nonneg := rpow_nonneg cube_pos.le ((3 : ℕ) : ℝ)⁻¹
  set stall := cube ^ ((3 : ℕ) : ℝ)⁻¹
  have form : stall ^ 3 * (pull * (1 / 100)) = (44105 : ℕ) ^ 2 := by
    rw [power, cube_def, div_mul_cancel₀ _ (by positivity)]
  refine ⟨stall, form, ?_, ?_⟩
  · by_contra! short
    have cubes := pow_le_pow_left₀ nonneg short.le 3
    have := mul_le_mul cubes pull_le pull_pos.le (by norm_num)
    norm_num at form this
    linarith
  · by_contra! long
    have cubes := pow_le_pow_left₀ (by norm_num) long.le 3
    have := mul_le_mul cubes pull_ge (by norm_num) (by positivity)
    norm_num at form this
    linarith

/-- **How far the spread falls between the last two weight files**, in the model: for a pull between `3 / 4`
and `30` the mean square after 3,058 updates of the cooldown is between `4.6` and `3200` times that after its
last. The start is between `kick ^ 2 * rate / (2 * pull)`, with the first rate of the cooldown, and this
number times `2 / (1 - pull / 100)`. -/
theorem recipe_fall {pull kick start : ℝ} (pull_ge : 3 / 4 ≤ pull) (pull_le : pull ≤ 30)
    (start_ge : kick ^ 2 * cooling (1 / 100) 44105 0 / (2 * pull) ≤ start)
    (start_le : start ≤ kick ^ 2 * cooling (1 / 100) 44105 0 / (pull * (1 - pull * (1 / 100)))) :
    let spread := meanSquare (cooling (1 / 100) 44105) pull kick start
    23 / 5 * spread 44105 ≤ spread 3058 ∧ spread 3058 ≤ 3200 * spread 44105 := by
  intro spread
  have pull_pos : 0 < pull := by linarith
  have peak_pos : (0 : ℝ) < 1 / 100 := by norm_num
  have start_nonneg : 0 ≤ start := le_trans (div_nonneg (mul_nonneg (sq_nonneg _)
    (cooling_nonneg peak_pos.le _ _)) (by positivity)) start_ge
  obtain ⟨stall, cube, stall_ge, stall_le⟩ := exists_recipe_stall pull_ge pull_le
  have length_ge : 5 * stall ≤ (44105 : ℕ) := by
    push_cast
    linarith
  -- The size of `(stall / length) ^ 2`, whose cube is `1 / (pull * peak * length) ^ 2`.
  set part := stall / (44105 : ℕ) with part_def
  have part_nonneg : 0 ≤ part := by positivity
  have part_ge : 42262 / 1000000 ≤ part := by
    rw [part_def, le_div_iff₀ (by positivity)]
    push_cast
    linarith
  have part_le : part ≤ 14464 / 100000 := by
    rw [part_def, div_le_iff₀ (by positivity)]
    push_cast
    linarith
  have square_ge := pow_le_pow_left₀ (by norm_num) part_ge 2
  have square_le := pow_le_pow_left₀ part_nonneg part_le 2
  have unit_nonneg : 0 ≤ kick ^ 2 / pull := by positivity
  constructor
  · have last := meanSquare_end_le_of_stall peak_pos pull_pos (by linarith) (by linarith) length_ge
      cube start_nonneg start_le
    have file := rest_le_meanSquare (kick := kick) pull_pos (cooling_nonneg peak_pos.le 44105)
      (cooling_antitone peak_pos.le 44105) start_ge 3057
    have rate_ge := mul_le_mul_of_nonneg_left le_cooling_file unit_nonneg
    have form : kick ^ 2 * cooling (1 / 100) 44105 3057 / (2 * pull) =
        kick ^ 2 / pull * cooling (1 / 100) 44105 3057 / 2 := by field_simp
    have whole : 5 * (kick ^ 2 * (1 / 100) * part ^ 2 / pull) =
        5 / 100 * (kick ^ 2 / pull * part ^ 2) := by ring
    have product := mul_le_mul_of_nonneg_left square_le unit_nonneg
    rw [whole] at last
    rw [form] at file
    change 23 / 5 * spread 44105 ≤ spread (3057 + 1)
    linarith
  · have last := le_meanSquare_end_of_stall (kick := kick) (start := start) peak_pos pull_pos
      (by linarith) length_ge cube start_ge
    have file := meanSquare_le_of_slow (rate := cooling (1 / 100) 44105) (kick := kick) (slack := 1)
      (most := pull * (1 / 100)) (last := 44105 - 11026) pull_pos (fun time => by
        rw [mul_comm pull]
        exact mul_le_mul_of_nonneg_right (cooling_le_peak peak_pos.le _ _) pull_pos.le)
      (by linarith) (fun time before => cooling_slow (left := 11026) peak_pos one_pos pull_pos
        (by norm_num) (by norm_num) (by
          push_cast
          norm_num
          linarith) (by lia))
      (start_le.trans_eq (by ring)) (by norm_num : 3058 ≤ 44105 - 11026)
    have rate_le := cooling_le_peak peak_pos.le 44105 3058
    have weak : kick ^ 2 * cooling (1 / 100) 44105 3058 / (pull * (2 - 1 - pull * (1 / 100))) ≤
        kick ^ 2 / pull * (1 / 70) := by
      rw [div_mul_eq_mul_div, div_le_div_iff₀ (by
        have : 0 < 2 - 1 - pull * (1 / 100) := by linarith
        positivity) pull_pos]
      have room : 70 / 100 ≤ 2 - 1 - pull * (1 / 100) := by linarith
      calc kick ^ 2 * cooling (1 / 100) 44105 3058 * pull ≤ kick ^ 2 * (1 / 100) * pull := by gcongr
        _ = kick ^ 2 * (1 / 70) * (pull * (70 / 100)) := by ring
        _ ≤ _ := by gcongr
    have whole : 1 / 4 * (kick ^ 2 * (1 / 100) * part ^ 2 / pull) =
        1 / 400 * (kick ^ 2 / pull * part ^ 2) := by ring
    have product := mul_le_mul_of_nonneg_left square_ge unit_nonneg
    rw [whole] at last
    have := file.trans weak
    change spread 3058 ≤ 3200 * spread 44105
    linarith

end Transformer.TwoBases.Cooldown
