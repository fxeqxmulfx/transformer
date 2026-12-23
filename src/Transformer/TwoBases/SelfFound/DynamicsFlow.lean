module

public import Transformer.TwoBases.SelfFound.DynamicsDrift

/-!
# The gradient flow of one unit, in coordinates

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`. The flow is the limit of gradient
descent for small rates: the weights move against the gradient at every moment (`IsTrainingFlow`).

* `flow_sub_roleSquare`: the difference of two squared sizes is multiplied by
  `exp (-2 · decay · t)`. Without decay it never changes.
* `flow_stays`: so the flow stays in a compact region.

`DynamicsFlowLimit` draws the conclusion that the flow converges, and to what.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory InnerProductSpace
open scoped Topology ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] {gain decay : ℝ} {curve : ℝ → RoleWeights mode}

/-- **The gradient flow of a loss**: at every time `≥ 0` the curve moves against the gradient. -/
def IsTrainingFlow {space : Type*} [NormedAddCommGroup space] [InnerProductSpace ℝ space]
    [CompleteSpace space] (loss : space → ℝ) (curve : ℝ → space) : Prop :=
  ∀ time, 0 ≤ time → HasDerivAt curve (-gradient loss (curve time)) time

/-- One weight along a curve of units. -/
lemma flow_weight_hasDerivAt {derivative : RoleWeights mode} {time : ℝ}
    (solves : HasDerivAt curve derivative time) (place : Fin 3 × mode) :
    HasDerivAt (fun time => curve time place) (derivative place) time :=
  (PiLp.proj 2 (fun _ => ℂ) place : RoleWeights mode →L[ℝ] ℂ).hasFDerivAt.comp_hasDerivAt time
    solves

/-- The squared size of one weight along a curve. -/
lemma hasDerivAt_norm_sq {path : ℝ → ℂ} {slope : ℂ} {time : ℝ}
    (moves : HasDerivAt path slope time) :
    HasDerivAt (fun time => ‖path time‖ ^ 2) (2 * (conj (path time) * slope).re) time := by
  have h := moves.norm_sq
  refine h.congr_deriv ?_
  rw [Complex.inner, mul_comm slope]

variable [DecidableEq mode]

/-- The squared size of one role along the flow. -/
lemma flow_roleSquare_hasDerivAt {time : ℝ}
    (solves : HasDerivAt curve (-gradient (modeLoss gain decay) (curve time)) time)
    (role : Fin 3) :
    HasDerivAt (fun time => roleSquare (curve time) role)
      (-2 * (roleSquare (curve time) 0 * roleSquare (curve time) 1 * roleSquare (curve time) 2 +
        decay * roleSquare (curve time) role -
          gain * (∑ place, modeProduct (curve time) place).re)) time := by
  have h := HasDerivAt.fun_sum fun (place : mode) (_ : place ∈ univ) =>
    hasDerivAt_norm_sq (flow_weight_hasDerivAt solves (role, place))
  refine h.congr_deriv ?_
  rw [← sum_weights_gradient (curve time) role, Finset.mul_sum]
  refine Finset.sum_congr rfl fun place _ => ?_
  rw [PiLp.neg_apply, mul_neg, Complex.neg_re]
  ring

/-- **The difference of two squared sizes along the flow** decays at twice the rate of the weight
decay, and stays without decay. -/
theorem flow_sub_roleSquare {early late : ℝ} (order : early ≤ late)
    (solves : ∀ time ∈ Set.Icc early late,
      HasDerivAt curve (-gradient (modeLoss gain decay) (curve time)) time)
    (role other : Fin 3) :
    roleSquare (curve late) role - roleSquare (curve late) other =
      (roleSquare (curve early) role - roleSquare (curve early) other) *
        Real.exp (-(2 * decay * (late - early))) := by
  have hderiv : ∀ time ∈ Set.Icc early late, HasDerivAt (fun time =>
      (roleSquare (curve time) role - roleSquare (curve time) other) *
        Real.exp (2 * decay * time)) 0 time := fun time htime => by
    have h1 := (flow_roleSquare_hasDerivAt (solves time htime) role).sub
      (flow_roleSquare_hasDerivAt (solves time htime) other)
    have h2 := ((hasDerivAt_id time).const_mul (2 * decay)).exp
    refine (h1.mul h2).congr_deriv ?_
    simp only [Pi.sub_apply, id]
    ring
  have h := constant_of_has_deriv_right_zero (a := early) (b := late)
    (fun point hpoint => (hderiv point hpoint).continuousAt.continuousWithinAt)
    (fun point hpoint => (hderiv point ⟨hpoint.1, hpoint.2.le⟩).hasDerivWithinAt) late
    ⟨order, le_rfl⟩
  rw [show -(2 * decay * (late - early)) = 2 * decay * early + -(2 * decay * late) by ring,
    Real.exp_add, ← mul_assoc, ← h, mul_assoc, ← Real.exp_add]
  simp

omit [DecidableEq mode] in
/-- **The loss falls along the flow.** -/
lemma flow_loss_le {early late : ℝ} (order : early ≤ late)
    (solves : ∀ time ∈ Set.Icc early late,
      HasDerivAt curve (-gradient (modeLoss gain decay) (curve time)) time) :
    modeLoss gain decay (curve late) ≤ modeLoss gain decay (curve early) := by
  have hderiv : ∀ time ∈ Set.Icc early late, HasDerivAt (fun time =>
      modeLoss gain decay (curve time)) (-‖gradient (modeLoss gain decay) (curve time)‖ ^ 2) time :=
    fun time htime => hasDerivAt_comp_gradientFlow (((analyticOnNhd_modeLoss gain decay).contDiff
      (n := 1)).differentiable one_ne_zero _) (solves time htime)
  exact antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc early late)
    (fun time htime => (hderiv time htime).continuousAt.continuousWithinAt)
    (fun time htime => (hderiv time (interior_subset htime)).hasDerivWithinAt)
    (fun _ _ => neg_nonpos.2 (sq_nonneg _)) ⟨le_rfl, order⟩ ⟨order, le_rfl⟩ order

omit [DecidableEq mode] in
/-- A unit at rest at a critical point follows the flow. -/
lemma isTrainingFlow_const {weights : RoleWeights mode}
    (critical : gradient (modeLoss gain decay) weights = 0) :
    IsTrainingFlow (modeLoss gain decay) fun _ => weights := fun time _ => by
  rw [critical, neg_zero]
  exact hasDerivAt_const time weights

example := flow_sub_roleSquare zero_le_one
  (fun time htime => isTrainingFlow_const critical_even_pair time htime.1) 0 1

/-- **The flow stays in a region of bounded loss and bounded differences of sizes.** -/
theorem flow_stays (decay_nonneg : 0 ≤ decay) {early late : ℝ} (order : early ≤ late)
    (solves : ∀ time ∈ Set.Icc early late,
      HasDerivAt curve (-gradient (modeLoss gain decay) (curve time)) time)
    {level width : ℝ} (start : curve early ∈ balancedRegion gain decay level width) :
    curve late ∈ balancedRegion gain decay level width := by
  refine ⟨(flow_loss_le order solves).trans start.1, fun role other => ?_⟩
  rw [flow_sub_roleSquare order solves role other, abs_mul, Real.abs_exp]
  refine (mul_le_of_le_one_right (abs_nonneg _) (Real.exp_le_one_iff.2 ?_)).trans
    (start.2 role other)
  have := mul_nonneg decay_nonneg (sub_nonneg.2 order)
  linarith

example := flow_stays le_rfl zero_le_one
  (fun time htime => isTrainingFlow_const critical_even_pair time htime.1)
  (level := modeLoss 4 0 (WithLp.toLp 2 fun _ => 1 : RoleWeights (Fin 2))) (width := 0)
  ⟨le_rfl, fun _ _ => by simp [roleSquare]⟩

end Transformer.TwoBases.SelfFound
