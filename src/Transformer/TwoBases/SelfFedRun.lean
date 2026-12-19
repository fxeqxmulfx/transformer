module

public import Transformer.TwoBases.SelfFed
public import Mathlib.Order.Hom.Set
public import Mathlib.Analysis.Calculus.Deriv.Inverse
public import Mathlib.Topology.Order.MonotoneContinuity

/-!
# A run of the clock that feeds itself, from every start

`SelfFed.lean` says how long the parts of a switch take if the balance of the clock and the table
grows by the clock's share. Here is such a run from every start: the odometer `x − e^(−x)` goes up
from `−∞` to `∞`, so it can be read backwards.

* `odometerIso`: the odometer as an order isomorphism of `ℝ`.
* `isPaced_selfFedRun`: `odometerIso⁻¹ (odometer start + gain · t)` is a run of the law.
-/

@[expose] public section

namespace Transformer.TwoBases

open Filter Set Topology

lemma strictMono_odometer : StrictMono odometer := fun _ _ h =>
  sub_lt_sub h (Real.exp_lt_exp.mpr (neg_lt_neg h))

lemma continuous_odometer : Continuous odometer :=
  continuous_id.sub (Real.continuous_exp.comp continuous_neg)

lemma surjective_odometer : Function.Surjective odometer := by
  refine continuous_odometer.surjective ?_ ?_
  · refine tendsto_atTop_mono' atTop ?_ (tendsto_atTop_add_const_right atTop (-1) tendsto_id)
    filter_upwards [eventually_ge_atTop 0] with balance hbalance
    have : Real.exp (-balance) ≤ 1 := Real.exp_le_one_iff.mpr (neg_nonpos.mpr hbalance)
    simp only [id, odometer]
    linarith
  · exact tendsto_atBot_mono (fun balance => sub_le_self _ (Real.exp_pos _).le) tendsto_id

/-- The odometer, read both ways. -/
noncomputable def odometerIso : ℝ ≃o ℝ :=
  strictMono_odometer.orderIsoOfSurjective odometer surjective_odometer

/-- The run of the law that starts from `start`, at pace 1. -/
noncomputable def selfFedRun (gain start t : ℝ) : ℝ := odometerIso.symm (odometer start + gain * t)

lemma selfFedRun_zero (gain start : ℝ) : selfFedRun gain start 0 = start := by
  rw [selfFedRun, mul_zero, add_zero]
  exact odometerIso.symm_apply_apply start

/-- **It is a run of the law.** -/
theorem isPaced_selfFedRun (gain start : ℝ) :
    IsPaced (selfFed gain) (fun _ => 1) (selfFedRun gain start) := fun t _ => by
  have hinverse : HasDerivAt odometerIso.symm (Real.sigmoid (selfFedRun gain start t))
      (odometer start + gain * t) := by
    have := HasDerivAt.of_local_left_inverse (a := odometer start + gain * t)
      odometerIso.symm.continuous.continuousAt (hasDerivAt_odometer _)
      (inv_ne_zero (Real.sigmoid_pos _).ne') (.of_forall odometerIso.apply_symm_apply)
    rwa [inv_inv] at this
  refine (hinverse.comp t ((hasDerivAt_const_mul gain).const_add (odometer start))).congr_deriv ?_
  rw [smul_eq_mul, one_mul, selfFed, mul_comm]

/-- From a tenth, the run is at a half at `(8 + log 9) / gain`. -/
lemma selfFedRun_tenth_to_half {gain : ℝ} (hgain : 0 < gain) :
    selfFedRun gain (balanceOf (1 / 10)) ((8 + Real.log 9) / gain) = balanceOf (1 / 2) := by
  refine odometerIso.symm_apply_eq.mpr ?_
  change _ = odometer _
  rw [mul_div_cancel₀ _ hgain.ne', odometer_balanceOf (by norm_num) (by norm_num),
    odometer_balanceOf (by norm_num) (by norm_num), balanceOf, balanceOf,
    show (1 / 10 : ℝ) / (1 - 1 / 10) = 9⁻¹ by norm_num, Real.log_inv]
  norm_num
  ring

/-- From a half, it is at nine tenths at `(8/9 + log 9) / gain`. -/
lemma selfFedRun_half_to_rest {gain : ℝ} (hgain : 0 < gain) :
    selfFedRun gain (balanceOf (1 / 2)) ((8 / 9 + Real.log 9) / gain) = balanceOf (9 / 10) := by
  refine odometerIso.symm_apply_eq.mpr ?_
  change _ = odometer _
  rw [mul_div_cancel₀ _ hgain.ne', odometer_balanceOf (by norm_num) (by norm_num),
    odometer_balanceOf (by norm_num) (by norm_num), balanceOf, balanceOf,
    show (9 / 10 : ℝ) / (1 - 9 / 10) = 9 by norm_num]
  norm_num
  ring

/-- At the gain 0.65 of seed 4, in thousands of updates. -/
example := wait_tenth_to_half (isPaced_selfFedRun (13 / 20) (balanceOf (1 / 10)))
  (fun t _ => hasDerivAt_id t) le_rfl (last := (8 + Real.log 9) / (13 / 20)) (by positivity)
  (selfFedRun_zero _ _) (selfFedRun_tenth_to_half (by norm_num))

example := wait_ge (isPaced_selfFedRun (13 / 20) (balanceOf (1 / 10)))
  (fun t _ => hasDerivAt_id t) le_rfl (last := (8 + Real.log 9) / (13 / 20)) (by positivity)
  (by norm_num) (by norm_num) (selfFedRun_zero _ _) (selfFedRun_tenth_to_half (by norm_num))


example := wait_half_to_rest (isPaced_selfFedRun (13 / 20) (balanceOf (1 / 2)))
  (fun t _ => hasDerivAt_id t) le_rfl (last := (8 / 9 + Real.log 9) / (13 / 20)) (by positivity)
  (selfFedRun_zero _ _) (selfFedRun_half_to_rest (by norm_num))

example := steady_wait (gain := 2) (balance := fun t => 2 * t) (pace := fun _ => 1)
  (fun t _ => (hasDerivAt_const_mul (2 : ℝ)).congr_deriv (by simp)) (fun t _ => hasDerivAt_id t)
  le_rfl (zero_le_one (α := ℝ))

end Transformer.TwoBases
