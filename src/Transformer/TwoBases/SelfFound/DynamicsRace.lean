module

public import Transformer.TwoBases.SelfFound.DynamicsEven
public import Transformer.TwoBases.SelfFound.DynamicsFlowExists

/-!
# The race between the places of a unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

From an even start (`DynamicsEven`) the size `s` at a place obeys `s' = gain · s² - rate · s`, with
one `rate` for all places. So `1 / s` obeys a linear equation, and the gap between two places grows
by an exponential (`race_exact`):
`1 / s_j(t) - 1 / s_k(t) = (1 / s_j(0) - 1 / s_k(0)) · exp (∫ rate)`.

What is assumed: the even start. Such starts have measure zero (`ae_not_evenStart` in
`DynamicsUnitRace`). `DynamicsFlowLimit` treats almost every start, without a formula for the race.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] [DecidableEq mode] {gain decay : ℝ}
  {curve : ℝ → RoleWeights mode}

/-- The size at one place of an even start grows by the labels and shrinks at the common rate. -/
lemma flow_size_hasDerivAt (gain_nonneg : 0 ≤ gain) (start : EvenStart (curve 0))
    (solves : IsTrainingFlow (modeLoss gain decay) curve) {time : ℝ}
    (time_nonneg : 0 ≤ time) (place : mode) :
    HasDerivAt (fun time => ‖curve time (0, place)‖ ^ 2)
      (2 * (gain * ‖curve time (0, place)‖ ^ 3 -
        roleRate decay (curve time) 0 * ‖curve time (0, place)‖ ^ 2)) time := by
  have h := flow_even gain_nonneg start solves time_nonneg
  rw [← product_eq_cube (fun role => h.even role place) (h.aligned place)]
  exact flow_norm_sq_hasDerivAt (solves time time_nonneg) 0 place

/-- A place that starts empty stays empty, and one that does not never empties. -/
lemma flow_size_pos_iff (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    (start : EvenStart (curve 0))
    (solves : IsTrainingFlow (modeLoss gain decay) curve) {time : ℝ}
    (time_nonneg : 0 ≤ time) (place : mode) :
    0 < ‖curve time (0, place)‖ ↔ 0 < ‖curve 0 (0, place)‖ := by
  have hrate := (continuous_roleRate (mode := mode) decay 0).comp_continuousOn
    (flow_continuousOn solves)
  have hsize : ContinuousOn (fun time => ‖curve time (0, place)‖) (Set.Ici 0) := fun time htime =>
    (flow_weight_hasDerivAt (solves time htime) (0, place)).continuousAt.norm.continuousWithinAt
  constructor
  · intro hpos
    by_contra hzero
    have hzero' : ‖curve 0 (0, place)‖ = 0 := le_antisymm (not_lt.1 hzero) (norm_nonneg _)
    have h := mul_exp_le_of_hasDerivAt (value := fun time => -‖curve time (0, place)‖ ^ 2)
      (rate := fun time => -(2 * gain * ‖curve time (0, place)‖))
      ((continuousOn_const.mul hsize).neg)
      (fun time htime => (flow_size_hasDerivAt gain_nonneg start solves htime place).neg)
      (fun time htime => by
        have := mul_nonneg (roleRate_nonneg decay_nonneg (curve time) 0)
          (sq_nonneg ‖curve time (0, place)‖)
        nlinarith) time_nonneg
    simp only [hzero'] at h
    norm_num at h
    rw [h] at hpos
    simp at hpos
  · intro hpos
    have h := mul_exp_le_of_hasDerivAt (value := fun time => ‖curve time (0, place)‖ ^ 2)
      (rate := fun time => 2 * roleRate decay (curve time) 0)
      (continuousOn_const.mul hrate)
      (fun time htime => flow_size_hasDerivAt gain_nonneg start solves htime place)
      (fun time _ => by
        have := mul_nonneg gain_nonneg (pow_nonneg (norm_nonneg (curve time (0, place))) 3)
        linarith) time_nonneg
    have h2 := (mul_pos (pow_pos hpos 2) (Real.exp_pos _)).trans_le h
    exact norm_pos_iff.2 fun hzero => by simp [hzero] at h2

/-- **The race, exactly**: from an even start the gap between two places, read in `1 / size`, grows
by the exponential of the common rate summed over time. -/
theorem race_exact (gain_nonneg : 0 ≤ gain) (decay_nonneg : 0 ≤ decay)
    (start : EvenStart (curve 0))
    (solves : IsTrainingFlow (modeLoss gain decay) curve) {time : ℝ}
    (time_nonneg : 0 ≤ time) {leader other : mode} (first : 0 < ‖curve 0 (0, leader)‖)
    (second : 0 < ‖curve 0 (0, other)‖) :
    1 / ‖curve time (0, other)‖ - 1 / ‖curve time (0, leader)‖ =
      (1 / ‖curve 0 (0, other)‖ - 1 / ‖curve 0 (0, leader)‖) *
        Real.exp (∫ moment in (0 : ℝ)..time, roleRate decay (curve moment) 0) := by
  have hrate := (continuous_roleRate (mode := mode) decay 0).comp_continuousOn
    (flow_continuousOn solves)
  have hinverse : ∀ place, 0 < ‖curve 0 (0, place)‖ → ∀ time, 0 ≤ time →
      HasDerivAt (fun time => 1 / ‖curve time (0, place)‖)
        (roleRate decay (curve time) 0 * (1 / ‖curve time (0, place)‖) - gain) time :=
    fun place hplace time htime => by
      have hpos := (flow_size_pos_iff gain_nonneg decay_nonneg start solves htime place).2 hplace
      have h1 := (flow_size_hasDerivAt gain_nonneg start solves htime place).sqrt
        (pow_pos hpos 2).ne'
      have h2 : HasDerivAt (fun time => ‖curve time (0, place)‖) _ time :=
        h1.congr_of_eventuallyEq (Eventually.of_forall fun moment =>
          (Real.sqrt_sq (norm_nonneg _)).symm)
      have h3 := h2.fun_inv hpos.ne'
      simp only [one_div]
      refine h3.congr_deriv ?_
      rw [Real.sqrt_sq (norm_nonneg _)]
      field_simp
      ring
  have h := eq_mul_exp_of_hasDerivAt
    (value := fun time => 1 / ‖curve time (0, other)‖ - 1 / ‖curve time (0, leader)‖)
    (rate := fun time => -roleRate decay (curve time) 0) hrate.neg (fun time htime => by
      refine ((hinverse other second time htime).sub
        (hinverse leader first time htime)).congr_deriv ?_
      ring) time_nonneg
  simpa only [intervalIntegral.integral_neg, neg_neg] using h

/-- There is a flow from the even start with sizes `1` and `1 / 2`, and the gap `1` between the two
grows by the exponential. -/
example : ∃ curve : ℝ → RoleWeights (Fin 2), IsTrainingFlow (modeLoss 1 0) curve ∧
    1 / ‖curve 1 (0, 1)‖ - 1 / ‖curve 1 (0, 0)‖ =
      (1 / ‖curve 0 (0, 1)‖ - 1 / ‖curve 0 (0, 0)‖) *
        Real.exp (∫ moment in (0 : ℝ)..1, roleRate 0 (curve moment) 0) := by
  obtain ⟨curve, hzero, hsolves⟩ := exists_flow (gain := 1) (decay := 0) one_pos.le le_rfl
    (WithLp.toLp 2 fun place => if place.2 = 0 then 1 else 1 / 2 : RoleWeights (Fin 2))
  refine ⟨curve, hsolves, race_exact one_pos.le le_rfl (hzero ▸ evenStart_example) hsolves
    zero_le_one ?_ ?_⟩ <;> rw [hzero] <;> simp

end Transformer.TwoBases.SelfFound
