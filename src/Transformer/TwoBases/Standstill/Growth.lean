module

public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# How long a size takes to grow by its own power

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*: the time to leave a saddle
from a start of size `s`. Near a saddle where `m` parts are missing the slope is a product of the
other `m - 1`, so a size `x` obeys `x' ≤ gain · x ^ (m - 1)`.

* `inv_pow_ge`, `inv_pow_le`: under `x' ≤ gain · x ^ (power + 1)` the number `1 / x ^ power` falls
  by at most `power · gain` in a unit of time, and under `≥` by at least as much.
* `log_le`, `le_log`: under `x' ≤ gain · x` the logarithm of `x` grows by at most `gain`, and under
  `≥` by at least as much.

`Wait` turns the first of each into a time that nothing near the saddle can beat.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Set Filter Topology

/-- Along a positive size with `x' ≤ gain · x ^ (power + 1)` the number `1 / x ^ power` falls no
faster than `power · gain`. -/
lemma inv_pow_ge {size slope : ℝ → ℝ} {gain duration : ℝ} {power : ℕ}
    (duration_nonneg : 0 ≤ duration) (positive : ∀ time ∈ Icc 0 duration, 0 < size time)
    (moves : ∀ time ∈ Icc 0 duration, HasDerivAt size (slope time) time)
    (slow : ∀ time ∈ Icc 0 duration, slope time ≤ gain * size time ^ (power + 1)) :
    (size 0 ^ power)⁻¹ - power * gain * duration ≤ (size duration ^ power)⁻¹ := by
  have derivative : ∀ time ∈ Icc 0 duration, HasDerivAt
      (fun moment => (size moment ^ power)⁻¹ + power * gain * moment)
      (-(power * size time ^ (power - 1) * slope time) / (size time ^ power) ^ 2 + power * gain)
      time := fun time member => by
    have inverse := ((moves time member).fun_pow power).fun_inv
      (pow_pos (positive time member) _).ne'
    exact inverse.fun_add (by simpa using (hasDerivAt_id time).const_mul (power * gain))
  have rises : MonotoneOn (fun moment => (size moment ^ power)⁻¹ + power * gain * moment)
      (Icc 0 duration) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ _)
      (fun time member => (derivative time member).continuousAt.continuousWithinAt)
      (fun time member => (derivative time (interior_subset member)).hasDerivWithinAt)
      fun time member => ?_
    have inside := interior_subset member
    have size_pos := positive time inside
    rcases power with _ | power
    · simp
    · have least := mul_le_mul_of_nonneg_left (slow time inside)
        (mul_nonneg (Nat.cast_nonneg (power + 1)) (pow_pos size_pos power).le :
          (0 : ℝ) ≤ ((power + 1 : ℕ) : ℝ) * size time ^ power)
      rw [neg_div, neg_add_eq_sub, sub_nonneg, div_le_iff₀ (by positivity), Nat.add_sub_cancel]
      calc _ ≤ _ := least
        _ = _ := by ring
  have both := rises (left_mem_Icc.2 duration_nonneg) (right_mem_Icc.2 duration_nonneg)
    duration_nonneg
  simp only [mul_zero, add_zero] at both
  linarith

/-- Along a positive size with `x' ≤ gain · x` the logarithm grows no faster than `gain`. -/
lemma log_le {size slope : ℝ → ℝ} {gain duration : ℝ} (duration_nonneg : 0 ≤ duration)
    (positive : ∀ time ∈ Icc 0 duration, 0 < size time)
    (moves : ∀ time ∈ Icc 0 duration, HasDerivAt size (slope time) time)
    (slow : ∀ time ∈ Icc 0 duration, slope time ≤ gain * size time) :
    Real.log (size duration) ≤ Real.log (size 0) + gain * duration := by
  have derivative : ∀ time ∈ Icc 0 duration, HasDerivAt
      (fun moment => gain * moment - Real.log (size moment)) (gain - slope time / size time) time :=
    fun time member => HasDerivAt.fun_sub (by simpa using (hasDerivAt_id time).const_mul gain)
      ((moves time member).log (positive time member).ne')
  have rises : MonotoneOn (fun moment => gain * moment - Real.log (size moment))
      (Icc 0 duration) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ _)
      (fun time member => (derivative time member).continuousAt.continuousWithinAt)
      (fun time member => (derivative time (interior_subset member)).hasDerivWithinAt)
      fun time member => ?_
    have inside := interior_subset member
    rw [sub_nonneg, div_le_iff₀ (positive time inside)]
    exact slow time inside
  have both := rises (left_mem_Icc.2 duration_nonneg) (right_mem_Icc.2 duration_nonneg)
    duration_nonneg
  simp only [mul_zero, zero_sub] at both
  linarith

/-- Along a positive size with `x' ≥ gain · x ^ (power + 1)` the number `1 / x ^ power` falls at
least as fast as `power · gain`. -/
lemma inv_pow_le {size slope : ℝ → ℝ} {gain duration : ℝ} {power : ℕ}
    (duration_nonneg : 0 ≤ duration) (positive : ∀ time ∈ Icc 0 duration, 0 < size time)
    (moves : ∀ time ∈ Icc 0 duration, HasDerivAt size (slope time) time)
    (fast : ∀ time ∈ Icc 0 duration, gain * size time ^ (power + 1) ≤ slope time) :
    (size duration ^ power)⁻¹ ≤ (size 0 ^ power)⁻¹ - power * gain * duration := by
  have derivative : ∀ time ∈ Icc 0 duration, HasDerivAt
      (fun moment => (size moment ^ power)⁻¹ + power * gain * moment)
      (-(power * size time ^ (power - 1) * slope time) / (size time ^ power) ^ 2 + power * gain)
      time := fun time member => by
    have inverse := ((moves time member).fun_pow power).fun_inv
      (pow_pos (positive time member) _).ne'
    exact inverse.fun_add (by simpa using (hasDerivAt_id time).const_mul (power * gain))
  have falls : AntitoneOn (fun moment => (size moment ^ power)⁻¹ + power * gain * moment)
      (Icc 0 duration) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc _ _)
      (fun time member => (derivative time member).continuousAt.continuousWithinAt)
      (fun time member => (derivative time (interior_subset member)).hasDerivWithinAt)
      fun time member => ?_
    have inside := interior_subset member
    have size_pos := positive time inside
    rcases power with _ | power
    · simp
    · have least := mul_le_mul_of_nonneg_left (fast time inside)
        (mul_nonneg (Nat.cast_nonneg (power + 1)) (pow_pos size_pos power).le :
          (0 : ℝ) ≤ ((power + 1 : ℕ) : ℝ) * size time ^ power)
      rw [neg_div, neg_add_eq_sub, sub_nonpos, le_div_iff₀ (by positivity), Nat.add_sub_cancel]
      calc _ = _ := by ring
        _ ≤ _ := least
  have both := falls (left_mem_Icc.2 duration_nonneg) (right_mem_Icc.2 duration_nonneg)
    duration_nonneg
  simp only [mul_zero, add_zero] at both
  linarith

/-- Along a positive size with `x' ≥ gain · x` the logarithm grows at least as fast as `gain`. -/
lemma le_log {size slope : ℝ → ℝ} {gain duration : ℝ} (duration_nonneg : 0 ≤ duration)
    (positive : ∀ time ∈ Icc 0 duration, 0 < size time)
    (moves : ∀ time ∈ Icc 0 duration, HasDerivAt size (slope time) time)
    (fast : ∀ time ∈ Icc 0 duration, gain * size time ≤ slope time) :
    Real.log (size 0) + gain * duration ≤ Real.log (size duration) := by
  have derivative : ∀ time ∈ Icc 0 duration, HasDerivAt
      (fun moment => gain * moment - Real.log (size moment)) (gain - slope time / size time) time :=
    fun time member => HasDerivAt.fun_sub (by simpa using (hasDerivAt_id time).const_mul gain)
      ((moves time member).log (positive time member).ne')
  have falls : AntitoneOn (fun moment => gain * moment - Real.log (size moment))
      (Icc 0 duration) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc _ _)
      (fun time member => (derivative time member).continuousAt.continuousWithinAt)
      (fun time member => (derivative time (interior_subset member)).hasDerivWithinAt)
      fun time member => ?_
    have inside := interior_subset member
    rw [sub_nonpos, le_div_iff₀ (positive time inside)]
    exact fast time inside
  have both := falls (left_mem_Icc.2 duration_nonneg) (right_mem_Icc.2 duration_nonneg)
    duration_nonneg
  simp only [mul_zero, zero_sub] at both
  linarith

example : Real.log (Real.exp 2) ≤ Real.log (Real.exp 0) + 1 * 2 :=
  log_le (slope := Real.exp) zero_le_two (fun time _ => Real.exp_pos time)
    (fun time _ => Real.hasDerivAt_exp time) fun _ _ => (one_mul _).ge

example : Real.log (Real.exp 0) + 1 * 2 ≤ Real.log (Real.exp 2) :=
  le_log (slope := Real.exp) zero_le_two (fun time _ => Real.exp_pos time)
    (fun time _ => Real.hasDerivAt_exp time) fun _ _ => (one_mul _).le

example : ((1 : ℝ) ^ 3)⁻¹ - (3 : ℕ) * 1 * 2 ≤ ((1 : ℝ) ^ 3)⁻¹ :=
  inv_pow_ge (size := fun _ => 1) (slope := fun _ => 0) zero_le_two (fun _ _ => one_pos)
    (fun time _ => hasDerivAt_const time 1) fun _ _ => by norm_num

example : ((1 : ℝ) ^ 3)⁻¹ ≤ ((1 : ℝ) ^ 3)⁻¹ - (3 : ℕ) * (-1) * 2 :=
  inv_pow_le (size := fun _ => 1) (slope := fun _ => 0) zero_le_two (fun _ _ => one_pos)
    (fun time _ => hasDerivAt_const time 1) fun _ _ => by norm_num

end Transformer.TwoBases.Standstill
