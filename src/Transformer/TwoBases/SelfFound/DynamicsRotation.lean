module

public import Transformer.TwoBases.SelfFound.DynamicsCurvature

/-!
# Gradient descent does not see a rotation

Source: the gradient step of arXiv:1710.07406, `gradientStep` in
`Transformer.Landscape.SaddleAvoidance`. Let `before x = constant + after (rotation x)` for a linear
map `rotation` that keeps distances. Then the gradient of `before` is the gradient of `after` turned
back (`gradient_rotation`), so a run of gradient descent on `before` is the run on `after` turned
back (`iterate_gradientStep_rotation`), and critical points, local minima and strict saddles are the
same. `DynamicsCoordinates` supplies such a rotation for the loss of one product unit.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open InnerProductSpace Filter
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {source target : Type*} [NormedAddCommGroup source] [InnerProductSpace ℝ source]
  [CompleteSpace source] [NormedAddCommGroup target] [InnerProductSpace ℝ target]
  [CompleteSpace target] {rotation : source ≃ₗᵢ[ℝ] target} {before : source → ℝ}
  {after : target → ℝ} {constant : ℝ}

/-- **The gradient turns with the coordinates.** -/
theorem gradient_rotation (differentiable : Differentiable ℝ after)
    (same : ∀ point, before point = constant + after (rotation point)) (point : source) :
    gradient before point = rotation.symm (gradient after (rotation point)) := by
  apply HasGradientAt.gradient
  rw [hasGradientAt_iff_hasFDerivAt]
  have h := ((hasGradientAt_iff_hasFDerivAt.1 (differentiable (rotation point)).hasGradientAt).comp
    point rotation.toContinuousLinearEquiv.hasFDerivAt).const_add constant
  rw [funext same]
  refine h.congr_fderiv (ContinuousLinearMap.ext fun direction => ?_)
  simp only [ContinuousLinearMap.comp_apply, toDual_apply_apply]
  rw [← rotation.inner_map_map (rotation.symm _) direction, rotation.apply_symm_apply]
  rfl

example := gradient_rotation (rotation := LinearIsometryEquiv.neg ℝ)
  (before := fun point : ℝ => point ^ 2) (after := fun point : ℝ => point ^ 2) (constant := 0)
  (by fun_prop) (fun point => by simp) 3

/-- **A step of gradient descent turns with the coordinates.** -/
theorem gradientStep_rotation (differentiable : Differentiable ℝ after)
    (same : ∀ point, before point = constant + after (rotation point)) (rate : ℝ)
    (point : source) :
    rotation (gradientStep before rate point) = gradientStep after rate (rotation point) := by
  rw [gradientStep, gradientStep, gradient_rotation differentiable same, map_sub, map_smul,
    rotation.apply_symm_apply]

example := gradientStep_rotation (rotation := LinearIsometryEquiv.neg ℝ)
  (before := fun point : ℝ => point ^ 2) (after := fun point : ℝ => point ^ 2) (constant := 0)
  (by fun_prop) (fun point => by simp) (1 / 4) 3

/-- **A run of gradient descent turns with the coordinates.** -/
theorem iterate_gradientStep_rotation (differentiable : Differentiable ℝ after)
    (same : ∀ point, before point = constant + after (rotation point)) (rate : ℝ) (step : ℕ)
    (point : source) :
    rotation ((gradientStep before rate)^[step] point) =
      (gradientStep after rate)^[step] (rotation point) :=
  Function.Semiconj.iterate_right (f := rotation)
    (gradientStep_rotation differentiable same rate) step point

example := iterate_gradientStep_rotation (rotation := LinearIsometryEquiv.neg ℝ)
  (before := fun point : ℝ => point ^ 2) (after := fun point : ℝ => point ^ 2) (constant := 0)
  (by fun_prop) (fun point => by simp) (1 / 4) 7 3

/-- Critical points are the same in both coordinates. -/
theorem gradient_rotation_eq_zero_iff (differentiable : Differentiable ℝ after)
    (same : ∀ point, before point = constant + after (rotation point)) (point : source) :
    gradient before point = 0 ↔ gradient after (rotation point) = 0 := by
  rw [gradient_rotation differentiable same, LinearIsometryEquiv.map_eq_zero_iff]

example := gradient_rotation_eq_zero_iff (rotation := LinearIsometryEquiv.neg ℝ)
  (before := fun point : ℝ => point ^ 2) (after := fun point : ℝ => point ^ 2) (constant := 0)
  (by fun_prop) (fun point => by simp) 0

omit [CompleteSpace source] [CompleteSpace target] in
/-- Local minima are the same in both coordinates. -/
theorem isLocalMin_rotation_iff
    (same : ∀ point, before point = constant + after (rotation point)) (point : source) :
    IsLocalMin before point ↔ IsLocalMin after (rotation point) := by
  have h : IsLocalMin before point ↔ IsLocalMin (after ∘ rotation) point := by
    simp only [IsLocalMin, IsMinFilter, same, add_le_add_iff_left, Function.comp_apply]
  rw [h]
  constructor
  · intro hmin
    have h2 : ∀ᶠ other in 𝓝 (rotation point), after (rotation point) ≤
        after (rotation (rotation.symm other)) := by
      refine (rotation.symm.continuous.tendsto (rotation point)).eventually
        (p := fun other => after (rotation point) ≤ after (rotation other)) ?_
      rw [rotation.symm_apply_apply]
      exact hmin
    exact h2.mono fun other hother => by rwa [rotation.apply_symm_apply] at hother
  · intro hmin
    exact (rotation.continuous.tendsto point).eventually hmin

example := isLocalMin_rotation_iff (rotation := LinearIsometryEquiv.neg ℝ)
  (before := fun point : ℝ => point ^ 2) (after := fun point : ℝ => point ^ 2) (constant := 0)
  (fun point => by simp) 0

/-- **Strict saddles are the same in both coordinates.** -/
theorem isStrictSaddle_rotation [FiniteDimensional ℝ source]
    [FiniteDimensional ℝ target] (smooth : ContDiff ℝ 2 after)
    (same : ∀ point, before point = constant + after (rotation point)) {point : source}
    (saddle : IsStrictSaddle after (rotation point)) : IsStrictSaddle before point := by
  have hdifferentiable := smooth.differentiable two_ne_zero
  have hbefore : ContDiff ℝ 2 before := by
    rw [funext same]
    exact contDiff_const.add (smooth.comp rotation.toContinuousLinearEquiv.contDiff)
  obtain ⟨direction, hdirection⟩ := saddle.exists_inner_neg
  refine isStrictSaddle_of_inner_neg hbefore
    ((gradient_rotation_eq_zero_iff hdifferentiable same point).2 saddle.1)
    (h := rotation.symm direction) ?_
  have hgradient : gradient before = fun point => rotation.symm (gradient after (rotation point)) :=
    funext (gradient_rotation hdifferentiable same)
  have hderiv : HasFDerivAt (gradient before)
      ((rotation.symm.toContinuousLinearEquiv : target →L[ℝ] source).comp
        ((fderiv ℝ (gradient after) (rotation point)).comp
          (rotation.toContinuousLinearEquiv : source →L[ℝ] target))) point := by
    rw [hgradient]
    exact rotation.symm.toContinuousLinearEquiv.hasFDerivAt.comp point
      ((((contDiff_gradient smooth).differentiable one_ne_zero _).hasFDerivAt).comp point
        rotation.toContinuousLinearEquiv.hasFDerivAt)
  rw [hderiv.fderiv]
  have happly : ((rotation.symm.toContinuousLinearEquiv : target →L[ℝ] source).comp
        ((fderiv ℝ (gradient after) (rotation point)).comp
          (rotation.toContinuousLinearEquiv : source →L[ℝ] target))) (rotation.symm direction) =
      rotation.symm (fderiv ℝ (gradient after) (rotation point) direction) := by
    show rotation.symm (fderiv ℝ (gradient after) (rotation point)
      (rotation (rotation.symm direction))) = _
    rw [rotation.apply_symm_apply]
  rw [happly, rotation.symm.inner_map_map]
  exact hdirection

example : IsStrictSaddle (fun point : ℝ => point ^ 4 - point ^ 2) 0 :=
  isStrictSaddle_rotation (rotation := LinearIsometryEquiv.neg ℝ)
    (after := fun point : ℝ => point ^ 4 - point ^ 2) (constant := 0) (by fun_prop)
    (fun point => by simp; ring)
    (isStrictSaddle_of_line (by fun_prop) (direction := 1)
      (by rw [gradient_eq_deriv']; simp) (second := -1) (third := 0) (fourth := 1) (fifth := 0)
      (sixth := 0) (by norm_num) fun time => by simp; ring)

end Transformer.TwoBases.SelfFound
