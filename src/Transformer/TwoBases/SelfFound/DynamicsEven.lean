module

public import Transformer.TwoBases.SelfFound.DynamicsPlaces

/-!
# Even starts

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

An even start (`EvenStart`) has three functions of the same size at every place, and phases that
cancel there, so the product at each place is a real number `≥ 0`, the cube of the common size
(`product_eq_cube`). The flow keeps this (`flow_even`), and then the three roles have one common
rate (`flow_rate_even`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] {gain decay : ℝ} {curve : ℝ → RoleWeights mode}

/-- **An even start**: at every place the three functions have the same size, and the product of the
three is a real number `≥ 0`. -/
structure EvenStart (weights : RoleWeights mode) : Prop where
  /-- The three functions have the same size at every place. -/
  even : ∀ role place, ‖weights (role, place)‖ = ‖weights (0, place)‖
  /-- The phases at every place cancel, so the product is a real number `≥ 0`. -/
  aligned : ∀ place, (modeProduct weights place).im = 0 ∧ 0 ≤ (modeProduct weights place).re

omit [Fintype mode] in
/-- With equal sizes and phases that cancel, the product is the cube of the size. -/
lemma product_eq_cube {weights : RoleWeights mode} {place : mode}
    (even : ∀ role, ‖weights (role, place)‖ = ‖weights (0, place)‖)
    (aligned : (modeProduct weights place).im = 0 ∧ 0 ≤ (modeProduct weights place).re) :
    (modeProduct weights place).re = ‖weights (0, place)‖ ^ 3 := by
  have h : ‖modeProduct weights place‖ = ‖weights (0, place)‖ ^ 3 := by
    rw [modeProduct, norm_mul, norm_mul, even 1, even 2]
    ring
  rw [← h, ← Complex.abs_re_eq_norm.2 aligned.1, abs_of_nonneg aligned.2]

/-- Two places of sizes `1` and `1 / 2`: the running example of an even start with a leader. -/
lemma evenStart_example : EvenStart (WithLp.toLp 2 fun place =>
    if place.2 = 0 then 1 else 1 / 2 : RoleWeights (Fin 2)) where
  even role place := rfl
  aligned place := by fin_cases place <;> simp [modeProduct]

variable [DecidableEq mode]

/-- An even start keeps its three rates equal. -/
lemma flow_rate_even (start : EvenStart (curve 0))
    (solves : IsTrainingFlow (modeLoss gain decay) curve) {time : ℝ}
    (time_nonneg : 0 ≤ time) (role : Fin 3) :
    roleSquare (curve time) role = roleSquare (curve time) 0 ∧
      roleRate decay (curve time) role = roleRate decay (curve time) 0 := by
  have h : ∀ role, roleSquare (curve time) role = roleSquare (curve time) 0 := fun role => by
    have h1 := flow_sub_roleSquare time_nonneg (fun time htime => solves time htime.1) role 0
    have h2 : roleSquare (curve 0) role = roleSquare (curve 0) 0 := by
      simp only [roleSquare, start.even role]
    rw [h2, sub_self, zero_mul] at h1
    linarith
  refine ⟨h role, ?_⟩
  rw [roleRate, roleRate, h (role + 1), h (role + 2), h (0 + 1), h (0 + 2)]

/-- **An even start stays even.** -/
theorem flow_even (gain_nonneg : 0 ≤ gain) (start : EvenStart (curve 0))
    (solves : IsTrainingFlow (modeLoss gain decay) curve) {time : ℝ}
    (time_nonneg : 0 ≤ time) : EvenStart (curve time) := by
  have hrate := (continuous_roleRate (mode := mode) decay 0).comp_continuousOn
    (flow_continuousOn solves)
  refine ⟨fun role place => ?_, fun place => ?_⟩
  · have h := eq_mul_exp_of_hasDerivAt
      (value := fun time => ‖curve time (role, place)‖ ^ 2 - ‖curve time (0, place)‖ ^ 2)
      (rate := fun time => 2 * roleRate decay (curve time) 0)
      (continuousOn_const.mul hrate) (fun time htime => by
        refine ((flow_norm_sq_hasDerivAt (solves time htime) role place).sub
          (flow_norm_sq_hasDerivAt (solves time htime) 0 place)).congr_deriv ?_
        rw [(flow_rate_even start solves htime role).2]
        ring) time_nonneg
    simp only [start.even role place, sub_self, zero_mul] at h
    exact (pow_left_inj₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).1 (sub_eq_zero.1 h)
  · refine ⟨by rw [flow_product_im solves place time_nonneg, (start.aligned place).1, zero_mul], ?_⟩
    have h := mul_exp_le_of_hasDerivAt (value := fun time => (modeProduct (curve time) place).re)
      (rate := fun time => roleRate decay (curve time) 0 + roleRate decay (curve time) 1 +
        roleRate decay (curve time) 2)
      (slope := fun time => gain * (‖curve time (1, place)‖ ^ 2 * ‖curve time (2, place)‖ ^ 2 +
          ‖curve time (2, place)‖ ^ 2 * ‖curve time (0, place)‖ ^ 2 +
          ‖curve time (0, place)‖ ^ 2 * ‖curve time (1, place)‖ ^ 2) -
        (roleRate decay (curve time) 0 + roleRate decay (curve time) 1 +
          roleRate decay (curve time) 2) * (modeProduct (curve time) place).re)
      ((((continuous_roleRate decay 0).add (continuous_roleRate decay 1)).add
        (continuous_roleRate decay 2)).comp_continuousOn (flow_continuousOn solves))
      (fun time htime => by
        refine (Complex.reCLM.hasFDerivAt.comp_hasDerivAt time
          (flow_product_hasDerivAt (solves time htime) place)).congr_deriv ?_
        simp only [Complex.reCLM_apply, Complex.sub_re, Complex.ofReal_re, Complex.re_ofReal_mul])
      (fun time _ => by
        have := mul_nonneg gain_nonneg (show 0 ≤ ‖curve time (1, place)‖ ^ 2 *
          ‖curve time (2, place)‖ ^ 2 + ‖curve time (2, place)‖ ^ 2 * ‖curve time (0, place)‖ ^ 2 +
          ‖curve time (0, place)‖ ^ 2 * ‖curve time (1, place)‖ ^ 2 by positivity)
        linarith) time_nonneg
    exact (mul_nonneg (start.aligned place).2 (Real.exp_pos _).le).trans h

example := flow_even (mode := Fin 2) (gain := 4) (decay := 0) (by norm_num)
  (curve := fun _ => WithLp.toLp 2 fun _ => 1) ⟨fun _ _ => rfl, fun place => by simp [modeProduct]⟩
  (isTrainingFlow_const critical_even_pair) zero_le_one

end Transformer.TwoBases.SelfFound
