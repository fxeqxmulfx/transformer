module

public import Transformer.TwoBases.SelfFound.DynamicsFlow

/-!
# One place of a unit along the flow

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

* `mul_exp_le_of_hasDerivAt`, `eq_mul_exp_of_hasDerivAt`: a quantity that decays at a given rate.
* `flow_norm_sq_hasDerivAt`, `flow_product_hasDerivAt`: the squared size of a weight and the product
  of the three weights at a place, along the flow.
* `flow_product_im`: **the phases align.** The imaginary part of the product at every place is
  multiplied by the exponential of minus the sum of the three rates over time. This holds from every
  start, with no assumption on the sizes. The labels pull only on the real part.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory
open scoped Topology ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

/-- **A quantity that decays at most at a given rate** stays above its first value times the
exponential of the rate summed over time. -/
lemma mul_exp_le_of_hasDerivAt {value slope rate : ℝ → ℝ}
    (continuous : ContinuousOn rate (Set.Ici 0))
    (moves : ∀ time, 0 ≤ time → HasDerivAt value (slope time) time)
    (falls : ∀ time, 0 ≤ time → -(rate time * value time) ≤ slope time) {time : ℝ}
    (time_nonneg : 0 ≤ time) :
    value 0 * Real.exp (-∫ moment in (0 : ℝ)..time, rate moment) ≤ value time := by
  set kept : ℝ → ℝ := fun moment => rate (max moment 0) with hkept
  have hcontinuous : Continuous kept := continuous.comp_continuous
    (continuous_id.max continuous_const) fun moment => le_max_right _ _
  have hsum : ∀ moment, HasDerivAt (fun late => ∫ early in (0 : ℝ)..late, kept early)
      (kept moment) moment := fun moment =>
    intervalIntegral.integral_hasDerivAt_right (hcontinuous.intervalIntegrable _ _)
      (hcontinuous.stronglyMeasurableAtFilter _ _) hcontinuous.continuousAt
  have hderiv : ∀ moment, 0 ≤ moment → HasDerivAt (fun moment =>
      value moment * Real.exp (∫ early in (0 : ℝ)..moment, kept early))
      ((slope moment + rate moment * value moment) *
        Real.exp (∫ early in (0 : ℝ)..moment, kept early)) moment := fun moment hmoment => by
    refine ((moves moment hmoment).mul (hsum moment).exp).congr_deriv ?_
    simp only [hkept, max_eq_left hmoment]
    ring
  have h := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ))
    (fun point hpoint => (hderiv point hpoint).continuousAt.continuousWithinAt)
    (fun point hpoint => (hderiv point (interior_subset hpoint)).hasDerivWithinAt)
    (fun point hpoint => mul_nonneg (by linarith [falls point (interior_subset hpoint)])
      (Real.exp_pos _).le) Set.self_mem_Ici time_nonneg time_nonneg
  simp only [intervalIntegral.integral_same, Real.exp_zero, mul_one] at h
  have hsame : ∫ moment in (0 : ℝ)..time, rate moment = ∫ moment in (0 : ℝ)..time, kept moment := by
    refine intervalIntegral.integral_congr fun moment hmoment => ?_
    rw [Set.uIcc_of_le time_nonneg] at hmoment
    simp only [hkept, max_eq_left hmoment.1]
  rw [hsame, Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos _)]
  exact h

/-- **A quantity that decays at a given rate** is its first value times the exponential of the rate
summed over time. -/
lemma eq_mul_exp_of_hasDerivAt {value rate : ℝ → ℝ} (continuous : ContinuousOn rate (Set.Ici 0))
    (moves : ∀ time, 0 ≤ time → HasDerivAt value (-(rate time * value time)) time) {time : ℝ}
    (time_nonneg : 0 ≤ time) :
    value time = value 0 * Real.exp (-∫ moment in (0 : ℝ)..time, rate moment) := by
  have h1 := mul_exp_le_of_hasDerivAt continuous moves (fun _ _ => le_rfl) time_nonneg
  have h2 := mul_exp_le_of_hasDerivAt (value := fun time => -value time) continuous
    (fun time htime => (moves time htime).neg) (fun _ _ => by linarith) time_nonneg
  linarith

variable {mode : Type*} [Fintype mode] {gain decay : ℝ} {curve : ℝ → RoleWeights mode}

/-- The rates are continuous. -/
lemma continuous_roleRate (decay : ℝ) (role : Fin 3) :
    Continuous fun weights : RoleWeights mode => roleRate decay weights role :=
  ((continuous_roleSquare _).mul (continuous_roleSquare _)).add_const _

variable [DecidableEq mode]

/-- One weight along the flow. -/
lemma flow_place_hasDerivAt {time : ℝ}
    (solves : HasDerivAt curve (-gradient (modeLoss gain decay) (curve time)) time)
    (role : Fin 3) (place : mode) :
    HasDerivAt (fun time => curve time (role, place))
      (gain * conj (curve time (role + 1, place) * curve time (role + 2, place)) -
        roleRate decay (curve time) role * curve time (role, place)) time := by
  refine (flow_weight_hasDerivAt solves (role, place)).congr_deriv ?_
  rw [PiLp.neg_apply, gradient_modeLoss_apply]
  ring

/-- The squared size of one weight along the flow. -/
lemma flow_norm_sq_hasDerivAt {time : ℝ}
    (solves : HasDerivAt curve (-gradient (modeLoss gain decay) (curve time)) time)
    (role : Fin 3) (place : mode) :
    HasDerivAt (fun time => ‖curve time (role, place)‖ ^ 2)
      (2 * (gain * (modeProduct (curve time) place).re -
        roleRate decay (curve time) role * ‖curve time (role, place)‖ ^ 2)) time := by
  refine (hasDerivAt_norm_sq (flow_place_hasDerivAt solves role place)).congr_deriv ?_
  rw [modeProduct_eq (curve time) role place, Complex.sq_norm, Complex.normSq_apply]
  simp only [Complex.mul_re, Complex.mul_im, Complex.sub_re, Complex.sub_im, Complex.conj_re,
    Complex.conj_im, Complex.ofReal_re, Complex.ofReal_im]
  ring

/-- **The product at one place along the flow.** -/
lemma flow_product_hasDerivAt {time : ℝ}
    (solves : HasDerivAt curve (-gradient (modeLoss gain decay) (curve time)) time) (place : mode) :
    HasDerivAt (fun time => modeProduct (curve time) place)
      (((gain * (‖curve time (1, place)‖ ^ 2 * ‖curve time (2, place)‖ ^ 2 +
          ‖curve time (2, place)‖ ^ 2 * ‖curve time (0, place)‖ ^ 2 +
          ‖curve time (0, place)‖ ^ 2 * ‖curve time (1, place)‖ ^ 2) : ℝ) : ℂ) -
        ((roleRate decay (curve time) 0 + roleRate decay (curve time) 1 +
          roleRate decay (curve time) 2 : ℝ) : ℂ) * modeProduct (curve time) place) time := by
  have h0 := flow_place_hasDerivAt solves 0 place
  have h1 := flow_place_hasDerivAt solves 1 place
  have h2 := flow_place_hasDerivAt solves 2 place
  refine ((h0.mul h1).mul h2).congr_deriv ?_
  have h01 : (0 : Fin 3) + 1 = 1 := rfl
  have h02 : (0 : Fin 3) + 2 = 2 := rfl
  have h12 : (1 : Fin 3) + 1 = 2 := rfl
  have h13 : (1 : Fin 3) + 2 = 0 := rfl
  have h21 : (2 : Fin 3) + 1 = 0 := rfl
  have h22 : (2 : Fin 3) + 2 = 1 := rfl
  simp only [h01, h02, h12, h13, h21, h22, modeProduct, Pi.mul_apply]
  push_cast
  simp only [← Complex.mul_conj', map_mul]
  ring

omit [DecidableEq mode] in
/-- The flow is continuous. -/
lemma flow_continuousOn
    (solves : IsTrainingFlow (modeLoss gain decay) curve) :
    ContinuousOn curve (Set.Ici 0) := fun time htime =>
  (solves time htime).continuousAt.continuousWithinAt

/-- **The phases align**: the imaginary part of the product at a place dies out at the rate of the
three roles together, from every start. -/
theorem flow_product_im
    (solves : IsTrainingFlow (modeLoss gain decay) curve) (place : mode) {time : ℝ}
    (time_nonneg : 0 ≤ time) :
    (modeProduct (curve time) place).im = (modeProduct (curve 0) place).im *
      Real.exp (-∫ moment in (0 : ℝ)..time, (roleRate decay (curve moment) 0 +
        roleRate decay (curve moment) 1 + roleRate decay (curve moment) 2)) := by
  refine eq_mul_exp_of_hasDerivAt (value := fun time => (modeProduct (curve time) place).im)
    ((((continuous_roleRate decay 0).add (continuous_roleRate decay 1)).add
      (continuous_roleRate decay 2)).comp_continuousOn (flow_continuousOn solves))
    (fun time htime => ?_) time_nonneg
  refine (Complex.imCLM.hasFDerivAt.comp_hasDerivAt time
    (flow_product_hasDerivAt (solves time htime) place)).congr_deriv ?_
  simp only [Complex.imCLM_apply, Complex.sub_im, Complex.ofReal_im, Complex.im_ofReal_mul,
    Function.comp_apply, Pi.add_apply]
  ring

example := flow_product_im (isTrainingFlow_const critical_even_pair) 0 zero_le_one

end Transformer.TwoBases.SelfFound
