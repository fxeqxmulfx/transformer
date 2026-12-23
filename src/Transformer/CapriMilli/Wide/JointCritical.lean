module

public import Transformer.CapriMilli.Wide.JointRest
public import Transformer.Landscape.SaddleAvoidance.SecondOrder
public import Transformer.Landscape.SaddleAvoidance.SecondOrderCritical

/-!
# A much wider Capri-Milli, all weights trained together: rest and strict saddles

For a `C²` loss on a finite-dimensional space a point is a point of rest (`RestsAt`) exactly when it
is critical and not a strict saddle (`restsAt_iff`). One way, the loss plus a small multiple of the
squared distance has a positive definite Hessian there and so a local minimum. The other way, that
local minimum has no direction of negative curvature (`RestsAt.inner_nonneg`), for each multiple.

Source: `def:strict_saddle` of arXiv:1710.07406, in the form of `Landscape.SaddleAvoidance.Defs`.
-/

@[expose] public section

open Filter Topology
open Transformer.Landscape.SaddleAvoidance

namespace Transformer.CapriMilli.Wide

variable {weights : Type*} [NormedAddCommGroup weights] [InnerProductSpace ℝ weights]
  [FiniteDimensional ℝ weights] {loss : weights → ℝ} {point : weights}

/-- The gradient of a loss plus a multiple of the squared distance from a point. -/
theorem hasGradientAt_add_square (differentiable : Differentiable ℝ loss) (point : weights)
    (slack : ℝ) (other : weights) :
    HasGradientAt (fun other => loss other + slack * ‖other - point‖ ^ 2)
      (gradient loss other + (2 * slack) • (other - point)) other := by
  have bowl : HasFDerivAt (fun other : weights => slack * ‖other - point‖ ^ 2)
      (InnerProductSpace.toDual ℝ weights ((2 * slack) • (other - point))) other := by
    refine ((((hasFDerivAt_id other).sub_const point).norm_sq).const_mul slack).congr_fderiv ?_
    ext direction
    simp only [smul_apply, InnerProductSpace.toDual_apply_apply, inner_smul_left, smul_eq_mul, id,
      ContinuousLinearMap.comp_apply, innerSL_apply_apply, ContinuousLinearMap.id_apply,
      nsmul_eq_mul]
    simp
    ring
  have sum := (hasGradientAt_iff_hasFDerivAt.1 (differentiable other).hasGradientAt).add bowl
  rw [← map_add] at sum
  exact hasGradientAt_iff_hasFDerivAt.2 sum

/-- The Hessian of a loss plus a multiple of the squared distance, as a quadratic form. -/
theorem hasFDerivAt_gradient_add_square (smooth : ContDiff ℝ 2 loss) (point : weights)
    (slack : ℝ) :
    HasFDerivAt (gradient fun other => loss other + slack * ‖other - point‖ ^ 2)
      (fderiv ℝ (gradient loss) point + (2 * slack) • ContinuousLinearMap.id ℝ weights) point := by
  rw [funext fun other =>
    (hasGradientAt_add_square (smooth.differentiable (by norm_num)) point slack other).gradient]
  exact (((contDiff_gradient smooth).differentiable one_ne_zero) point).hasFDerivAt.add
    (((hasFDerivAt_id point).sub_const point).const_smul (2 * slack))

/-- **A critical point that is not a strict saddle is a point of rest**, for a `C²` loss. -/
theorem restsAt_of_not_isStrictSaddle (smooth : ContDiff ℝ 2 loss)
    (critical : gradient loss point = 0) (regular : ¬ IsStrictSaddle loss point) :
    RestsAt loss point := by
  intro slack slack_pos
  have total := hasGradientAt_add_square (smooth.differentiable (by norm_num)) point slack
  have least : IsLocalMin (fun other => loss other + slack * ‖other - point‖ ^ 2) point := by
    refine isLocalMin_of_mul_norm_sq_le_inner (c := 2 * slack)
      (fun other => (total other).differentiableAt)
      (hasFDerivAt_gradient_add_square smooth point slack)
      (by rw [(total point).gradient, critical, sub_self, smul_zero, add_zero]) (by positivity)
      fun direction => ?_
    have curvature : 0 ≤ inner ℝ (fderiv ℝ (gradient loss) point direction) direction :=
      not_lt.1 fun negative => regular (isStrictSaddle_of_inner_neg smooth critical negative)
    simp only [add_apply, smul_apply, ContinuousLinearMap.id_apply, inner_add_left,
      inner_smul_left, real_inner_self_eq_norm_sq]
    simpa using curvature
  filter_upwards [least] with other near
  simpa using near

/-- A point of rest is critical. -/
theorem RestsAt.gradient_eq_zero (rests : RestsAt loss point)
    (differentiable : DifferentiableAt ℝ loss point) : gradient loss point = 0 := by
  refine ext_inner_right ℝ fun direction => ?_
  rw [inner_zero_left]
  refine rests.deriv_eq_zero (direction := direction) ?_
  have line : HasDerivAt (fun time : ℝ => point + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add point
  have start : HasFDerivAt loss (InnerProductSpace.toDual ℝ weights (gradient loss point))
      (point + (0 : ℝ) • direction) := by
    rw [zero_smul, add_zero]
    exact hasGradientAt_iff_hasFDerivAt.1 differentiable.hasGradientAt
  exact start.comp_hasDerivAt 0 line

/-- **At a point of rest no direction has negative curvature.** -/
theorem RestsAt.inner_nonneg (rests : RestsAt loss point) (smooth : ContDiff ℝ 2 loss)
    (direction : weights) :
    0 ≤ inner ℝ (fderiv ℝ (gradient loss) point direction) direction := by
  refine le_of_forall_pos_le_add fun slack slack_pos => ?_
  set part := slack / (2 * (‖direction‖ ^ 2 + 1)) with part_eq
  have part_pos : 0 < part := by positivity
  have least : IsLocalMin (fun other => loss other + part * ‖other - point‖ ^ 2) point := by
    filter_upwards [rests part part_pos] with other near
    simpa using near
  have total := hasGradientAt_add_square (smooth.differentiable (by norm_num)) point part
  have curvature := inner_nonneg_of_isLocalMin (fun other => (total other).differentiableAt)
    (hasFDerivAt_gradient_add_square smooth point part) least direction
  simp only [add_apply, smul_apply, ContinuousLinearMap.id_apply, inner_add_left,
    inner_smul_left, real_inner_self_eq_norm_sq] at curvature
  have small : 2 * part * ‖direction‖ ^ 2 ≤ slack := by
    rw [part_eq]
    field_simp
    linarith
  simp only [map_mul, RCLike.conj_to_real] at curvature
  linarith

/-- **Points of rest are the critical points that are not strict saddles**, for a `C²` loss. -/
theorem restsAt_iff (smooth : ContDiff ℝ 2 loss) :
    RestsAt loss point ↔ gradient loss point = 0 ∧ ¬ IsStrictSaddle loss point :=
  ⟨fun rests => ⟨rests.gradient_eq_zero (smooth.differentiable (by norm_num) point),
    fun saddle => let ⟨direction, negative⟩ := saddle.exists_inner_neg
      not_lt.2 (rests.inner_nonneg smooth direction) negative⟩,
    fun ⟨critical, regular⟩ => restsAt_of_not_isStrictSaddle smooth critical regular⟩

/-! The witnesses: `x²` on the line at its minimum. -/

example := hasGradientAt_add_square (loss := fun number : ℝ => number ^ 2) (by fun_prop) 0 1 2

example := hasFDerivAt_gradient_add_square (loss := fun number : ℝ => number ^ 2) (by fun_prop) 0 1

example := restsAt_square.gradient_eq_zero (by fun_prop)

example := restsAt_square.inner_nonneg (by fun_prop) 1

example := (restsAt_iff (by fun_prop)).1 restsAt_square

example := restsAt_of_not_isStrictSaddle (loss := fun number : ℝ => number ^ 2) (by fun_prop)
  ((restsAt_iff (by fun_prop)).1 restsAt_square).1 ((restsAt_iff (by fun_prop)).1 restsAt_square).2

end Transformer.CapriMilli.Wide
