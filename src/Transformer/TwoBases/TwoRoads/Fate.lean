module

public import Transformer.TwoBases.TwoRoads.Size

/-!
# One size with a weight decay: it grows, or it dies

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the race of the two roads. A line of
a road moves by `size' = gain · size ^ 2 - size ^ 5 - decay · size` (`Lines`, `Size`).

* `path_grows`: from a start with `gain · start - start ^ 4 > decay` the size comes to the rest
  size, and what is missing falls at least exponentially.
* `path_dies`: from a start with `gain · start < decay` it falls to `0`, at least exponentially.

So the two are parted by a rim near `decay / gain`: the higher the gain, the lower the rim.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Set Filter Topology

/-- A quantity that falls at least at a rate in proportion to itself falls exponentially. -/
lemma le_exp_of_deriv_le {quantity slope : ℝ → ℝ} {rate : ℝ}
    (moves : ∀ time, 0 ≤ time → HasDerivAt quantity (slope time) time)
    (falls : ∀ time, 0 ≤ time → slope time ≤ -rate * quantity time) {time : ℝ}
    (time_nonneg : 0 ≤ time) : quantity time ≤ quantity 0 * Real.exp (-rate * time) := by
  have derivative (moment : ℝ) (nonneg : 0 ≤ moment) :
      HasDerivAt (fun moment => quantity moment * Real.exp (rate * moment))
        (slope moment * Real.exp (rate * moment) +
          quantity moment * (Real.exp (rate * moment) * rate)) moment := by
    have inner : HasDerivAt (fun moment => rate * moment) rate moment := by
      simpa using (hasDerivAt_id moment).const_mul rate
    exact (moves moment nonneg).mul inner.exp
  have lowers : AntitoneOn (fun moment => quantity moment * Real.exp (rate * moment)) (Ici 0) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0)
      (fun moment member => (derivative moment member).continuousAt.continuousWithinAt)
      (fun moment member => (derivative moment (interior_subset member)).hasDerivWithinAt)
      fun moment member => ?_
    have := mul_le_mul_of_nonneg_right (falls moment (interior_subset member))
      (Real.exp_pos (rate * moment)).le
    linarith
  have both := lowers (mem_Ici.2 le_rfl) (mem_Ici.2 time_nonneg) time_nonneg
  simp only [mul_zero, Real.exp_zero, mul_one] at both
  rw [neg_mul, Real.exp_neg, ← div_eq_mul_inv, le_div_iff₀ (Real.exp_pos _)]
  exact both

variable {gain decay start top : ℝ} {path : ℝ → ℝ}

/-- The pull less the decay, below the rest size: what is missing times a number that grows with the
size. -/
lemma pull_eq (rests : IsRestSize gain decay top) (size : ℝ) : gain * size - size ^ 4 - decay =
    (top - size) * (size ^ 3 + size ^ 2 * top + size * top ^ 2 + top ^ 3 - gain) := by
  rw [← rests.2.1]
  ring

/-- The least pace at which a line above the rim comes to its rest size. -/
def pace (gain start top : ℝ) : ℝ :=
  start * (start ^ 3 + start ^ 2 * top + start * top ^ 2 + top ^ 3 - gain)

lemma pace_pos (rests : IsRestSize gain decay top) (start_pos : 0 < start)
    (above : decay < gain * start - start ^ 4) : 0 < pace gain start top := by
  have product : 0 < (top - start) *
      (start ^ 3 + start ^ 2 * top + start * top ^ 2 + top ^ 3 - gain) := by
    rw [← pull_eq rests]
    linarith
  exact mul_pos start_pos ((mul_pos_iff_of_pos_left
    (sub_pos.2 (rests.lt_of_grows above))).1 product)

/-- **Above the rim a line grows to its rest size**, and what is missing falls exponentially. -/
theorem path_grows (rests : IsRestSize gain decay top) (start_pos : 0 < start)
    (above : decay < gain * start - start ^ 4)
    (moves : ∀ time, 0 ≤ time → HasDerivAt path (speed gain decay (path time)) time)
    (inside : ∀ time, 0 ≤ time → path time ≤ top) (begins : path 0 = start) {time : ℝ}
    (time_nonneg : 0 ≤ time) :
    top - path time ≤ (top - start) * Real.exp (-pace gain start top * time) := by
  have rises : 0 < speed gain decay start := by
    rw [speed_eq]
    exact mul_pos start_pos (by linarith)
  have bound := le_exp_of_deriv_le (quantity := fun moment => top - path moment)
    (slope := fun moment => -speed gain decay (path moment)) (rate := pace gain start top)
    (fun moment nonneg => (moves moment nonneg).const_sub top) (fun moment nonneg => ?_)
    time_nonneg
  · simpa only [begins] using bound
  have low := start_le_path moves begins rises nonneg
  have high := inside moment nonneg
  set size := path moment
  rw [speed_eq, pull_eq rests, pace]
  have more : start ^ 3 + start ^ 2 * top + start * top ^ 2 + top ^ 3 - gain ≤
      size ^ 3 + size ^ 2 * top + size * top ^ 2 + top ^ 3 - gain := by
    have one := pow_le_pow_left₀ start_pos.le low 3
    have two := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ start_pos.le low 2) rests.1.le
    have three := mul_le_mul_of_nonneg_right low (sq_nonneg top)
    linarith
  have positive : 0 ≤ start ^ 3 + start ^ 2 * top + start * top ^ 2 + top ^ 3 - gain :=
    ((mul_pos_iff_of_pos_left start_pos).1 (pace_pos rests start_pos above)).le
  have both := mul_le_mul low more positive (start_pos.le.trans low)
  have := mul_le_mul_of_nonneg_right both (sub_nonneg.2 high)
  linarith

/-- **Below the rim a line dies**, exponentially. -/
theorem path_dies (gain_nonneg : 0 ≤ gain) (start_pos : 0 < start) (below : gain * start < decay)
    (moves : ∀ time, 0 ≤ time → HasDerivAt path (speed gain decay (path time)) time)
    (inside : ∀ time, 0 ≤ time → 0 ≤ path time) (begins : path 0 = start) {time : ℝ}
    (time_nonneg : 0 ≤ time) :
    path time ≤ start * Real.exp (-(decay - gain * start) * time) := by
  have falls : speed gain decay start < 0 := by
    rw [speed_eq]
    exact mul_neg_of_pos_of_neg start_pos (by linarith [pow_pos start_pos 4])
  have bound := le_exp_of_deriv_le (quantity := path)
    (slope := fun moment => speed gain decay (path moment)) (rate := decay - gain * start)
    moves (fun moment nonneg => ?_) time_nonneg
  · simpa only [begins] using bound
  have high := path_le_start moves begins falls nonneg
  have low := inside moment nonneg
  rw [speed_eq, mul_comm]
  refine mul_le_mul_of_nonneg_right ?_ low
  linarith [mul_le_mul_of_nonneg_left high gain_nonneg, pow_nonneg low 4]

/-- What falls exponentially goes to `0`. -/
lemma tendsto_exp_zero (factor : ℝ) {rate : ℝ} (rate_pos : 0 < rate) :
    Tendsto (fun time => factor * Real.exp (-rate * time)) atTop (𝓝 0) := by
  have inner : Tendsto (fun time : ℝ => -rate * time) atTop atBot :=
    tendsto_id.const_mul_atTop_of_neg (neg_lt_zero.2 rate_pos)
  simpa using (Real.tendsto_exp_atBot.comp inner).const_mul factor

/-- Above the rim a line ends at the rest size. -/
theorem tendsto_path_grows (rests : IsRestSize gain decay top) (start_pos : 0 < start)
    (above : decay < gain * start - start ^ 4)
    (moves : ∀ time, 0 ≤ time → HasDerivAt path (speed gain decay (path time)) time)
    (inside : ∀ time, 0 ≤ time → path time ≤ top) (begins : path 0 = start) :
    Tendsto path atTop (𝓝 top) := by
  have missing : Tendsto (fun time => top - path time) atTop (𝓝 0) :=
    tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
      (tendsto_exp_zero (top - start) (pace_pos rests start_pos above))
      ((eventually_ge_atTop 0).mono fun time nonneg => sub_nonneg.2 (inside time nonneg))
      ((eventually_ge_atTop 0).mono fun time nonneg =>
        path_grows rests start_pos above moves inside begins nonneg)
  simpa using missing.const_sub top

/-- Below the rim a line ends at `0`. -/
theorem tendsto_path_dies (gain_nonneg : 0 ≤ gain) (start_pos : 0 < start)
    (below : gain * start < decay)
    (moves : ∀ time, 0 ≤ time → HasDerivAt path (speed gain decay (path time)) time)
    (inside : ∀ time, 0 ≤ time → 0 ≤ path time) (begins : path 0 = start) :
    Tendsto path atTop (𝓝 0) :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (tendsto_exp_zero start (sub_pos.2 below))
    ((eventually_ge_atTop 0).mono inside)
    ((eventually_ge_atTop 0).mono fun _ nonneg =>
      path_dies gain_nonneg start_pos below moves inside begins nonneg)

/-- With the gain `8` and the decay `7` the rim is at `1`: from `1 / 2` a line dies. -/
example : ∃ path : ℝ → ℝ, path 0 = 1 / 2 ∧ Tendsto path atTop (𝓝 0) := by
  obtain ⟨size, rests⟩ := exists_isRestSize (gain := 8) (decay := 7) (point := 13 / 10)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  obtain ⟨path, begins, moves⟩ := exists_path rests (start := 1 / 2) (by norm_num) (by
    by_contra above
    have := pow_lt_pow_left₀ (not_le.1 above) rests.1.le three_ne_zero
    linarith [rests.2.2])
  exact ⟨path, begins, tendsto_path_dies (by norm_num) (by norm_num) (by norm_num)
    (fun time _ => (moves time).1) (fun time _ => (moves time).2.1) begins⟩

/-- And from `6 / 5` it comes to its rest size. -/
example : ∃ (path : ℝ → ℝ) (size : ℝ), path 0 = 6 / 5 ∧ IsRestSize 8 7 size ∧
    Tendsto path atTop (𝓝 size) := by
  obtain ⟨size, rests⟩ := exists_isRestSize (gain := 8) (decay := 7) (point := 13 / 10)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have above : (7 : ℝ) < 8 * (6 / 5) - (6 / 5) ^ 4 := by norm_num
  obtain ⟨path, begins, moves⟩ := exists_path rests (start := 6 / 5) (by norm_num)
    (rests.lt_of_grows above).le
  exact ⟨path, size, begins, rests, tendsto_path_grows rests (by norm_num) above
    (fun time _ => (moves time).1) (fun time _ => (moves time).2.2) begins⟩

end Transformer.TwoBases.TwoRoads
