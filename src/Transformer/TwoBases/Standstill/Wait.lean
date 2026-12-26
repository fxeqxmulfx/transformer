module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Transformer.TwoBases.Standstill.Growth

/-!
# The least time to leave a saddle

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*: the time to leave a saddle
from a start of size `s`. A size `x` with `x' ≤ gain · x ^ (power + 1)`, which is how a product of
`power + 2` parts drives each of them, takes

* `power_wait`: with `power ≥ 1` at least
  `(1 / start ^ power - 1 / finish ^ power) / (power · gain)` to grow from `start` to `finish`;
* `log_wait`: with `power = 0` at least `log (finish / start) / gain`.

Both are for the square `total` of the size, which has a derivative also where the size is `0`.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Set Filter Topology

variable {total slope : ℝ → ℝ} {gain duration start finish : ℝ} {power : ℕ}

/-- The root of a total with a little added to it: positive, and no faster than the total allows. -/
lemma root_moves (nonneg : ∀ time ∈ Icc 0 duration, 0 ≤ total time)
    (moves : ∀ time ∈ Icc 0 duration, HasDerivAt total (slope time) time) (gain_nonneg : 0 ≤ gain)
    (slow : ∀ time ∈ Icc 0 duration, slope time ≤ 2 * gain * √(total time) ^ (power + 2))
    {little : ℝ} (little_pos : 0 < little) :
    ∀ time ∈ Icc 0 duration, 0 < √(total time + little) ∧
      HasDerivAt (fun moment => √(total moment + little))
        (slope time / (2 * √(total time + little))) time ∧
      slope time / (2 * √(total time + little)) ≤
        gain * √(total time + little) ^ (power + 1) := by
  intro time member
  have inside : 0 < total time + little := add_pos_of_nonneg_of_pos (nonneg time member) little_pos
  have root_pos := Real.sqrt_pos.2 inside
  refine ⟨root_pos, ((moves time member).add_const little).sqrt inside.ne', ?_⟩
  rw [div_le_iff₀ (by positivity)]
  have wider : √(total time) ^ (power + 2) ≤ √(total time + little) ^ (power + 2) :=
    pow_le_pow_left₀ (Real.sqrt_nonneg _) (Real.sqrt_le_sqrt (by linarith)) _
  calc slope time ≤ 2 * gain * √(total time) ^ (power + 2) := slow time member
    _ ≤ 2 * gain * √(total time + little) ^ (power + 2) :=
      mul_le_mul_of_nonneg_left wider (by positivity)
    _ = _ := by ring

/-- **The wait at a saddle with three missing parts or more is a power of the start.** Let the
square `total` of a size grow no faster than `2 · gain · size ^ (power + 2)`, with `power ≥ 1`, from
at most `start ^ 2`. Up to the time `(1 / start ^ power - 1 / finish ^ power) / (power · gain)` the
size is at most `finish`. -/
theorem power_wait (power_pos : 0 < power) (nonneg : ∀ time ∈ Icc 0 duration, 0 ≤ total time)
    (moves : ∀ time ∈ Icc 0 duration, HasDerivAt total (slope time) time) (gain_nonneg : 0 ≤ gain)
    (slow : ∀ time ∈ Icc 0 duration, slope time ≤ 2 * gain * √(total time) ^ (power + 2))
    (start_pos : 0 < start) (finish_pos : 0 < finish) (begins : total 0 ≤ start ^ 2)
    (early : power * gain * duration ≤ (start ^ power)⁻¹ - (finish ^ power)⁻¹)
    (duration_nonneg : 0 ≤ duration) : total duration ≤ finish ^ 2 := by
  by_contra above
  rw [not_le] at above
  have bound (little : ℝ) (little_pos : 0 < little) :
      (√(start ^ 2 + little) ^ power)⁻¹ - power * gain * duration ≤
        (√(total duration) ^ power)⁻¹ := by
    have facts := root_moves nonneg moves gain_nonneg slow little_pos
    have falls := inv_pow_ge duration_nonneg (fun time member => (facts time member).1)
      (fun time member => (facts time member).2.1) fun time member => (facts time member).2.2
    have first : √(total 0 + little) ^ power ≤ √(start ^ 2 + little) ^ power :=
      pow_le_pow_left₀ (Real.sqrt_nonneg _) (Real.sqrt_le_sqrt (by linarith)) _
    have last : √(total duration) ^ power ≤ √(total duration + little) ^ power :=
      pow_le_pow_left₀ (Real.sqrt_nonneg _) (Real.sqrt_le_sqrt (by linarith)) _
    have first_pos := pow_pos (facts 0 (left_mem_Icc.2 duration_nonneg)).1 power
    have last_pos : 0 < √(total duration) ^ power :=
      pow_pos (Real.sqrt_pos.2 ((pow_pos finish_pos 2).trans above)) _
    linarith [inv_anti₀ first_pos first, inv_anti₀ last_pos last]
  have limit : Tendsto (fun little => (√(start ^ 2 + little) ^ power)⁻¹ - power * gain * duration)
      (𝓝[>] 0) (𝓝 ((√(start ^ 2 + 0) ^ power)⁻¹ - power * gain * duration)) := by
    refine Tendsto.mono_left ?_ nhdsWithin_le_nhds
    have root_ne : √(start ^ 2 + 0) ^ power ≠ 0 := by
      rw [add_zero, Real.sqrt_sq start_pos.le]
      positivity
    exact (((((continuous_const.add continuous_id).sqrt.pow power).tendsto 0).inv₀
      root_ne).sub_const _)
  have passed := le_of_tendsto limit (eventually_mem_nhdsWithin.mono fun little => bound little)
  rw [add_zero, Real.sqrt_sq start_pos.le] at passed
  have further : finish ^ power < √(total duration) ^ power :=
    pow_lt_pow_left₀ (Real.lt_sqrt_of_sq_lt above) finish_pos.le power_pos.ne'
  linarith [inv_strictAnti₀ (pow_pos finish_pos power) further]

/-- **The wait at a saddle with two missing parts is a logarithm of the start.** Let the square
`total` of a size grow no faster than `2 · gain · size ^ 2`, from at most `start ^ 2`. Up to the
time `log (finish / start) / gain` the size is at most `finish`. -/
theorem log_wait (nonneg : ∀ time ∈ Icc 0 duration, 0 ≤ total time)
    (moves : ∀ time ∈ Icc 0 duration, HasDerivAt total (slope time) time) (gain_nonneg : 0 ≤ gain)
    (slow : ∀ time ∈ Icc 0 duration, slope time ≤ 2 * gain * √(total time) ^ 2)
    (start_pos : 0 < start) (finish_pos : 0 < finish) (begins : total 0 ≤ start ^ 2)
    (early : gain * duration ≤ Real.log (finish / start)) (duration_nonneg : 0 ≤ duration) :
    total duration ≤ finish ^ 2 := by
  by_contra above
  rw [not_le] at above
  have bound (little : ℝ) (little_pos : 0 < little) :
      Real.log √(total duration) ≤ Real.log √(start ^ 2 + little) + gain * duration := by
    have facts := root_moves (power := 0) nonneg moves gain_nonneg slow little_pos
    have rises := log_le duration_nonneg (fun time member => (facts time member).1)
      (fun time member => (facts time member).2.1) fun time member => by
        simpa using (facts time member).2.2
    have first := Real.log_le_log (facts 0 (left_mem_Icc.2 duration_nonneg)).1
      (Real.sqrt_le_sqrt (add_le_add_left begins little))
    have last := Real.log_le_log (Real.sqrt_pos.2 ((pow_pos finish_pos 2).trans above))
      (Real.sqrt_le_sqrt (le_add_of_nonneg_right little_pos.le : total duration ≤ _ + little))
    linarith
  have limit : Tendsto (fun little => Real.log √(start ^ 2 + little) + gain * duration)
      (𝓝[>] 0) (𝓝 (Real.log √(start ^ 2 + 0) + gain * duration)) := by
    refine Tendsto.mono_left ?_ nhdsWithin_le_nhds
    have root_ne : √(start ^ 2 + 0) ≠ 0 := by
      rw [add_zero, Real.sqrt_sq start_pos.le]
      exact start_pos.ne'
    exact (((continuous_const.add continuous_id).sqrt.tendsto 0).log root_ne).add_const _
  have passed := ge_of_tendsto limit (eventually_mem_nhdsWithin.mono fun little => bound little)
  rw [add_zero, Real.sqrt_sq start_pos.le] at passed
  have further := Real.log_lt_log finish_pos (Real.lt_sqrt_of_sq_lt above)
  rw [Real.log_div finish_pos.ne' start_pos.ne'] at early
  linarith


example : (1 : ℝ) ≤ 2 ^ 2 :=
  power_wait (total := fun _ => 1) (slope := fun _ => 0)
    (gain := 1) (duration := 1 / 2) (start := 1)
    (power := 1) one_pos (fun _ _ => zero_le_one)
    (fun time _ => hasDerivAt_const time 1) zero_le_one
    (fun _ _ => by positivity) one_pos two_pos (by norm_num) (by norm_num) (by norm_num)

example : (1 : ℝ) ≤ Real.exp 1 ^ 2 :=
  log_wait (total := fun _ => 1) (slope := fun _ => 0) (gain := 1) (duration := 1) (start := 1)
    (fun _ _ => zero_le_one) (fun time _ => hasDerivAt_const time 1) zero_le_one
    (fun _ _ => by positivity) one_pos (Real.exp_pos 1) (by norm_num) (by simp) zero_le_one

end Transformer.TwoBases.Standstill
