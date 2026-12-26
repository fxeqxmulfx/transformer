module

public import Mathlib.Analysis.Calculus.Deriv.Inverse
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Transformer.TwoBases.Standstill.Growth

/-!
# The way of one size out of a saddle

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*: the time to leave a saddle
from a start of size `s`. When all `power + 2` missing parts of a unit have the same size `x`, and
they hold a signal of `gain` for the size `1`, gradient flow gives
`x' = gain · x ^ (power + 1) - x ^ (2 · power + 3)` (`Ray`).

* `exists_path`: from every `start` below a `finish` with `finish ^ (power + 2) < gain` this
  equation has a solution that reaches `finish`.
* `path_time_le_power`, `path_time_le_log`: the time that it takes is at most
  `(1 / start ^ power - 1 / finish ^ power) / (power · (gain - finish ^ (power + 2)))` for
  `power ≥ 1`, and `log (finish / start) / (gain - finish ^ 2)` for `power = 0`.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Set Filter Topology

/-- An equation `x' = speed x` with a continuous speed between two positive bounds has a solution
for all time, and it passes every number. -/
lemma exists_flow_of_pos {speed : ℝ → ℝ} (continuous : Continuous speed) {least most : ℝ}
    (least_pos : 0 < least) (least_le : ∀ place, least ≤ speed place)
    (le_most : ∀ place, speed place ≤ most) (start : ℝ) :
    ∃ path : ℝ → ℝ, path 0 = start ∧ StrictMono path ∧ Function.Surjective path ∧
      ∀ time, HasDerivAt path (speed (path time)) time := by
  have speed_pos (place : ℝ) : 0 < speed place := least_pos.trans_le (least_le place)
  have most_pos : 0 < most := (speed_pos 0).trans_le (le_most 0)
  set clock := fun place => ∫ other in start..place, (speed other)⁻¹
  have inverse : Continuous fun place => (speed place)⁻¹ :=
    continuous.inv₀ fun place => (speed_pos place).ne'
  have ticks (place : ℝ) : HasDerivAt clock (speed place)⁻¹ place :=
    (inverse.integral_hasStrictDerivAt start place).hasDerivAt
  have rises : StrictMono clock := strictMono_of_deriv_pos fun place => by
    rw [(ticks place).deriv]
    exact inv_pos.2 (speed_pos place)
  have steep : Monotone fun place => clock place - most⁻¹ * place := by
    have moves (place : ℝ) : HasDerivAt (fun place => clock place - most⁻¹ * place)
        ((speed place)⁻¹ - most⁻¹) place := by
      simpa using (ticks place).fun_sub ((hasDerivAt_id place).const_mul most⁻¹)
    refine monotone_of_deriv_nonneg (fun place => (moves place).differentiableAt) fun place => ?_
    rw [(moves place).deriv, sub_nonneg]
    exact inv_anti₀ (speed_pos place) (le_most place)
  have clock_continuous : Continuous clock :=
    continuous_iff_continuousAt.2 fun place => (ticks place).continuousAt
  have onto : Function.Surjective clock := by
    refine clock_continuous.surjective ?_ ?_
    · refine tendsto_atTop_mono' atTop (f₁ := fun place => most⁻¹ * place + clock 0) ?_
        (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop (inv_pos.2 most_pos)))
      filter_upwards [eventually_ge_atTop 0] with place nonneg
      have := steep nonneg
      simp only [mul_zero, sub_zero] at this
      linarith
    · refine tendsto_atBot_mono' atBot (f₁ := fun place => most⁻¹ * place + clock 0) ?_
        (tendsto_atBot_add_const_right _ _ (tendsto_id.const_mul_atBot (inv_pos.2 most_pos)))
      filter_upwards [eventually_le_atBot 0] with place nonpos
      have := steep nonpos
      simp only [mul_zero, sub_zero] at this
      linarith
  set order := rises.orderIsoOfSurjective clock onto
  refine ⟨order.symm, ?_, order.symm.strictMono, order.symm.surjective, fun time => ?_⟩
  · rw [OrderIso.symm_apply_eq]
    exact intervalIntegral.integral_same.symm
  · have back := HasDerivAt.of_local_left_inverse (f := clock) (g := order.symm) (a := time)
      order.symm.continuous.continuousAt (ticks (order.symm time)) (inv_pos.2 (speed_pos _)).ne'
      (Eventually.of_forall fun moment => order.apply_symm_apply moment)
    rwa [inv_inv] at back

variable {gain start finish : ℝ} {power : ℕ}

/-- **The size reaches `finish`**, from any smaller `start > 0`, and grows all the way. -/
theorem exists_path (start_pos : 0 < start) (start_le : start ≤ finish)
    (below : finish ^ (power + 2) < gain) :
    ∃ (path : ℝ → ℝ) (duration : ℝ), 0 ≤ duration ∧ path 0 = start ∧ path duration = finish ∧
      ∀ time ∈ Icc 0 duration, start ≤ path time ∧ path time ≤ finish ∧
        HasDerivAt path (gain * path time ^ (power + 1) - path time ^ (2 * power + 3)) time := by
  have finish_pos := start_pos.trans_le start_le
  have gain_pos := (pow_pos finish_pos _).trans below
  set inside := fun place => max start (min finish place)
  have low (place : ℝ) : start ≤ inside place := le_max_left _ _
  have high (place : ℝ) : inside place ≤ finish := max_le start_le (min_le_left _ _)
  have speed_eq (size : ℝ) : gain * size ^ (power + 1) - size ^ (2 * power + 3) =
      size ^ (power + 1) * (gain - size ^ (power + 2)) := by ring
  obtain ⟨path, begins, rises, onto, moves⟩ := exists_flow_of_pos
    (speed := fun place => gain * inside place ^ (power + 1) - inside place ^ (2 * power + 3))
    (least := start ^ (power + 1) * (gain - finish ^ (power + 2)))
    (most := finish ^ (power + 1) * gain) (by fun_prop)
    (mul_pos (pow_pos start_pos _) (sub_pos.2 below)) (fun place => by
      rw [speed_eq]
      exact mul_le_mul (pow_le_pow_left₀ start_pos.le (low place) _)
        (sub_le_sub_left (pow_le_pow_left₀ (start_pos.le.trans (low place)) (high place) _) _)
        (sub_pos.2 below).le (pow_nonneg (start_pos.le.trans (low place)) _)) (fun place => by
      rw [speed_eq]
      refine mul_le_mul (pow_le_pow_left₀ (start_pos.le.trans (low place)) (high place) _)
        (sub_le_self _ (pow_nonneg (start_pos.le.trans (low place)) _)) (sub_nonneg.2 ?_)
        (pow_nonneg finish_pos.le _)
      exact (pow_le_pow_left₀ (start_pos.le.trans (low place)) (high place) _).trans below.le) start
  obtain ⟨duration, ends⟩ := onto finish
  refine ⟨path, duration, ?_, begins, ends, fun time member => ?_⟩
  · rw [← rises.le_iff_le, begins, ends]
    exact start_le
  · have least : start ≤ path time := begins ▸ rises.monotone member.1
    have most : path time ≤ finish := ends ▸ rises.monotone member.2
    refine ⟨least, most, ?_⟩
    have same : inside (path time) = path time := by
      rw [show inside (path time) = max start (min finish (path time)) from rfl, min_eq_right most,
        max_eq_right least]
    simpa only [same] using moves time

variable {path : ℝ → ℝ} {duration : ℝ}

/-- Up to `finish` the size grows at least as `gain - finish ^ (power + 2)` times its power. -/
lemma path_speed_ge (start_pos : 0 < start) {size : ℝ} (low : start ≤ size) (high : size ≤ finish) :
    (gain - finish ^ (power + 2)) * size ^ (power + 1) ≤
      gain * size ^ (power + 1) - size ^ (2 * power + 3) := by
  have size_pos := start_pos.trans_le low
  have wider : size ^ (power + 2) ≤ finish ^ (power + 2) := pow_le_pow_left₀ size_pos.le high _
  have := mul_le_mul_of_nonneg_right wider (pow_nonneg size_pos.le (power + 1))
  rw [show 2 * power + 3 = power + 2 + (power + 1) by ring, pow_add size (power + 2)]
  linarith

/-- **With three missing parts or more the way out takes at most a power of the start.** -/
theorem path_time_le_power (start_pos : 0 < start) (duration_nonneg : 0 ≤ duration)
    (begins : path 0 = start) (ends : path duration = finish)
    (moves : ∀ time ∈ Icc 0 duration, start ≤ path time ∧ path time ≤ finish ∧
      HasDerivAt path (gain * path time ^ (power + 1) - path time ^ (2 * power + 3)) time) :
    power * (gain - finish ^ (power + 2)) * duration ≤ (start ^ power)⁻¹ - (finish ^ power)⁻¹ := by
  have falls := inv_pow_le duration_nonneg
    (fun time member => start_pos.trans_le (moves time member).1)
    (fun time member => (moves time member).2.2) fun time member =>
      path_speed_ge start_pos (moves time member).1 (moves time member).2.1
  rw [begins, ends] at falls
  linarith

/-- **With two missing parts the way out takes at most a logarithm of the start.** -/
theorem path_time_le_log (start_pos : 0 < start) (duration_nonneg : 0 ≤ duration)
    (begins : path 0 = start) (ends : path duration = finish)
    (moves : ∀ time ∈ Icc 0 duration, start ≤ path time ∧ path time ≤ finish ∧
      HasDerivAt path (gain * path time ^ 1 - path time ^ 3) time) :
    (gain - finish ^ 2) * duration ≤ Real.log (finish / start) := by
  have rises := le_log duration_nonneg
    (fun time member => start_pos.trans_le (moves time member).1)
    (fun time member => (moves time member).2.2) fun time member => by
      simpa using path_speed_ge (power := 0) start_pos (moves time member).1 (moves time member).2.1
  have finish_pos : 0 < finish := by
    rw [← ends]
    exact start_pos.trans_le (moves duration (right_mem_Icc.2 duration_nonneg)).1
  rw [begins, ends] at rises
  rw [Real.log_div finish_pos.ne' start_pos.ne']
  linarith

/-! The witness: three missing parts of size `1 / 4` that grow to `1 / 2`, for the gain `1`. -/

example : ∃ (path : ℝ → ℝ) (duration : ℝ), path 0 = 1 / 4 ∧ path duration = 1 / 2 ∧
    7 / 8 * duration ≤ 2 := by
  obtain ⟨path, duration, nonneg, begins, ends, moves⟩ := exists_path (power := 1) (gain := 1)
    (start := 1 / 4) (finish := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
  have bound := path_time_le_power (by norm_num) nonneg begins ends moves
  norm_num at bound
  exact ⟨path, duration, begins, ends, by linarith⟩

example : ∃ (path : ℝ → ℝ) (duration : ℝ), path 0 = 1 / 4 ∧ path duration = 1 / 2 ∧
    3 / 4 * duration ≤ Real.log 2 := by
  obtain ⟨path, duration, nonneg, begins, ends, moves⟩ := exists_path (power := 0) (gain := 1)
    (start := 1 / 4) (finish := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
  have bound := path_time_le_log (by norm_num) nonneg begins ends moves
  norm_num at bound
  exact ⟨path, duration, begins, ends, by linarith⟩

end Transformer.TwoBases.Standstill
