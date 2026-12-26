module

public import Transformer.TwoBases.Pace
public import Mathlib.Analysis.SpecialFunctions.Sigmoid
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

/-!
# Why the switch is sharp: the clock grows by its own share

Source: `experiments/capri_milli_mixed/README.md`, § *Why the switch is so sharp*. Let `balance` be
the logarithm of the clock's mean square over the table's, so that the clock's share of the two is
`Real.sigmoid balance`. Measured in seven runs from a share of 5% on, the balance does not grow at
one rate: to a factor of 2 it grows in proportion to that share, in the clock of `Pace.lean`. This
proportion is the assumption of this file, read off the runs, and what it comes from is not known. A
model that has it is in `SelfFedWallDrift.lean`, for a loss that holds the margin from above, parts
that are exponentials of their places, one pair, and one denominator for all weights. With a
denominator for each weight, as AdamW has it, the proportion is lost (`SelfFedOwn.lean`). It is no
law of the network's state: under 5% seed 4 goes three times as fast, and a share changed by hand
goes back.

* `IsPaced.odometer_eq`: then `odometer balance = balance − e^(−balance)` goes at a constant rate,
  for any pace.
* `wait_to_share`: from the share `start` to the share `target` it takes the time
  `(1/start + log odds) − (1/target + log odds)`, up to sign, over `gain`.
* `wait_tenth_to_half`, `wait_half_to_rest`: from a tenth to a half that is `8 + log 9 = 10.2`, and
  from a half to nine tenths `8/9 + log 9 = 3.1`, whatever came before.
* `wait_ge`: from the share `start` to a half it takes `1/start − 2` at least. So the wait is as
  long as one likes for a small start, while the end of the switch takes the same 3.1.
* `steady_wait`: at a constant rate the two waits are `log 9` both, and nothing is sharp.

`SelfFedRun.lean` has a run of the law from every start.
-/

@[expose] public section

namespace Transformer.TwoBases

open Filter Set Topology

/-- The rate of the balance: `gain` times the clock's share. -/
noncomputable def selfFed (gain balance : ℝ) : ℝ := gain * Real.sigmoid balance

/-- What goes at a constant rate when the balance feeds itself. -/
noncomputable def odometer (balance : ℝ) : ℝ := balance - Real.exp (-balance)

/-- The balance at which the clock has the share `share`. -/
noncomputable def balanceOf (share : ℝ) : ℝ := Real.log (share / (1 - share))

lemma sigmoid_balanceOf {share : ℝ} (hpos : 0 < share) (hlt : share < 1) :
    Real.sigmoid (balanceOf share) = share := by
  have hrest : 0 < 1 - share := sub_pos.mpr hlt
  rw [balanceOf, Real.sigmoid_def, Real.exp_neg, Real.exp_log (div_pos hpos hrest)]
  field_simp
  ring

lemma odometer_balanceOf {share : ℝ} (hpos : 0 < share) (hlt : share < 1) :
    odometer (balanceOf share) = balanceOf share - (1 / share - 1) := by
  have hrest : 0 < 1 - share := sub_pos.mpr hlt
  rw [odometer, balanceOf, Real.exp_neg, Real.exp_log (div_pos hpos hrest)]
  field_simp

lemma hasDerivAt_odometer (balance : ℝ) :
    HasDerivAt odometer (Real.sigmoid balance)⁻¹ balance :=
  ((hasDerivAt_id balance).sub (hasDerivAt_neg balance).exp).congr_deriv (by
    rw [Real.sigmoid_def, inv_inv]
    ring)

/-- **A wall that gets less steep as the table's share falls feeds the clock**: if its steepness is
the power `power` of that share, the drift `−(step² / 4) · wall' / wall` of `drift_atRest` along the
balance is `selfFed` with the gain `power · step² / 4`. -/
theorem drift_shareWall (power step balance : ℝ) :
    -(step ^ 2 / 4) * (deriv (fun balance => (1 - Real.sigmoid balance) ^ power) balance /
      (1 - Real.sigmoid balance) ^ power) = selfFed (power * step ^ 2 / 4) balance := by
  have hrest : 0 < 1 - Real.sigmoid balance := sub_pos.mpr (Real.sigmoid_lt_one balance)
  rw [((Real.hasDerivAt_sigmoid balance).const_sub 1 |>.rpow_const (.inl hrest.ne')).deriv,
    Real.rpow_sub_one hrest.ne', selfFed]
  have := (Real.rpow_pos_of_pos hrest power).ne'
  field_simp

section Law

variable {gain : ℝ} {pace elapsed balance : ℝ → ℝ}

/-- **The odometer goes at a constant rate** in the clock `elapsed` of the pace. -/
theorem IsPaced.odometer_eq (h : IsPaced (selfFed gain) pace balance)
    (helapsed : ∀ t, 0 ≤ t → HasDerivAt elapsed (pace t) t) {first last : ℝ} (hfirst : 0 ≤ first)
    (hlast : first ≤ last) :
    odometer (balance last) - odometer (balance first) = gain * (elapsed last - elapsed first) := by
  have hderiv : ∀ t, 0 ≤ t →
      HasDerivAt (fun t => odometer (balance t) - gain * elapsed t) 0 t := fun t ht => by
    refine (((hasDerivAt_odometer _).comp t (h t ht)).sub
      ((helapsed t ht).const_mul gain)).congr_deriv ?_
    rw [smul_eq_mul, selfFed]
    field_simp [(Real.sigmoid_pos (balance t)).ne']
    ring
  have := constant_of_has_deriv_right_zero
    (fun t ht => (hderiv t (hfirst.trans ht.1)).continuousAt.continuousWithinAt)
    (fun t ht => (hderiv t (hfirst.trans ht.1)).hasDerivWithinAt) last (right_mem_Icc.mpr hlast)
  linarith

/-- **The time between two shares** of the clock. -/
theorem wait_to_share (h : IsPaced (selfFed gain) pace balance)
    (helapsed : ∀ t, 0 ≤ t → HasDerivAt elapsed (pace t) t) {first last : ℝ} (hfirst : 0 ≤ first)
    (hlast : first ≤ last) {start target : ℝ} (hstart : 0 < start ∧ start < 1)
    (htarget : 0 < target ∧ target < 1) (hat : balance first = balanceOf start)
    (hthen : balance last = balanceOf target) :
    gain * (elapsed last - elapsed first) =
      (balanceOf target - balanceOf start) + (1 / start - 1 / target) := by
  rw [← h.odometer_eq helapsed hfirst hlast, hat, hthen, odometer_balanceOf hstart.1 hstart.2,
    odometer_balanceOf htarget.1 htarget.2]
  ring

/-- At a constant rate it is the difference of the balances alone. -/
theorem steady_wait (h : IsPaced (fun _ => gain) pace balance)
    (helapsed : ∀ t, 0 ≤ t → HasDerivAt elapsed (pace t) t) {first last : ℝ} (hfirst : 0 ≤ first)
    (hlast : first ≤ last) :
    gain * (elapsed last - elapsed first) = balance last - balance first := by
  have hderiv : ∀ t, 0 ≤ t → HasDerivAt (fun t => balance t - gain * elapsed t) 0 t :=
    fun t ht => ((h t ht).sub ((helapsed t ht).const_mul gain)).congr_deriv (by
      rw [smul_eq_mul]
      ring)
  have := constant_of_has_deriv_right_zero
    (fun t ht => (hderiv t (hfirst.trans ht.1)).continuousAt.continuousWithinAt)
    (fun t ht => (hderiv t (hfirst.trans ht.1)).hasDerivWithinAt) last (right_mem_Icc.mpr hlast)
  linarith

end Law

section Waits

variable {gain : ℝ} {pace elapsed balance : ℝ → ℝ} (h : IsPaced (selfFed gain) pace balance)
  (helapsed : ∀ t, 0 ≤ t → HasDerivAt elapsed (pace t) t) {first last : ℝ} (hfirst : 0 ≤ first)
  (hlast : first ≤ last)

include h helapsed hfirst hlast

/-- **From a tenth to a half**: `8 + log 9`. -/
theorem wait_tenth_to_half (hat : balance first = balanceOf (1 / 10))
    (hthen : balance last = balanceOf (1 / 2)) :
    gain * (elapsed last - elapsed first) = 8 + Real.log 9 := by
  rw [wait_to_share h helapsed hfirst hlast (by norm_num) (by norm_num) hat hthen, balanceOf,
    balanceOf, show (1 / 10 : ℝ) / (1 - 1 / 10) = 9⁻¹ by norm_num, Real.log_inv]
  norm_num
  ring

/-- **From a half to nine tenths**: `8/9 + log 9`. -/
theorem wait_half_to_rest (hat : balance first = balanceOf (1 / 2))
    (hthen : balance last = balanceOf (9 / 10)) :
    gain * (elapsed last - elapsed first) = 8 / 9 + Real.log 9 := by
  rw [wait_to_share h helapsed hfirst hlast (by norm_num) (by norm_num) hat hthen, balanceOf,
    balanceOf, show (9 / 10 : ℝ) / (1 - 9 / 10) = 9 by norm_num]
  norm_num
  ring

/-- **The wait for a half is as long as one likes** when the clock starts small. -/
theorem wait_ge {start : ℝ} (hstart : 0 < start) (hhalf : start ≤ 1 / 2)
    (hat : balance first = balanceOf start) (hthen : balance last = balanceOf (1 / 2)) :
    1 / start - 2 ≤ gain * (elapsed last - elapsed first) := by
  have hlow : balanceOf start ≤ 0 := Real.log_nonpos
    (div_nonneg hstart.le (by linarith)) ((div_le_one (by linarith)).mpr (by linarith))
  have hzero : balanceOf (1 / 2) = 0 := by norm_num [balanceOf]
  rw [wait_to_share h helapsed hfirst hlast ⟨hstart, by linarith⟩ (by norm_num) hat hthen, hzero]
  linarith [show (1 : ℝ) / (1 / 2) = 2 by norm_num]

end Waits

end Transformer.TwoBases
