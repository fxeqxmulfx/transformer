module

public import Mathlib.Analysis.Calculus.ContDiff.Comp
public import Transformer.CapriMilli.Wide.FeaturesSteps

/-!
# Far away only the weight decay bends the loss of a stage

Part of target T9a, for the blocks after the first. `FeaturesSteps.lean` needs one point where the
derivative of a step of gradient descent is invertible. For a loss with weight decay such a point is
far away, for every rate but `1 / decay`, so no bound of the rate depends on the loss.

The write of a stage goes through RMSNorm, so far away it depends on the direction of the matrix
only: with `down = point / small` the loss without decay is `profile small point`, where `profile`
is smooth also at `small = 0` (`FeaturesRate.lean`). For any such loss the second derivative at
`direction / small` is `small²` times that of the profile, so it tends to `0` with `small`
(`tendsto_fderiv_gradient_far`). The derivative of the step tends to `(1 - rate · decay) · id`,
whose determinant is not zero (`quasiMeasurePreserving_decayedStep`).
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Filter MeasureTheory Topology
open Transformer.Landscape.SaddleAvoidance

/-- **The second derivative dies out along a ray** when the loss is a smooth function of the
direction and the inverse distance. -/
theorem tendsto_fderiv_gradient_far {space : Type*} [NormedAddCommGroup space]
    [InnerProductSpace ℝ space] [FiniteDimensional ℝ space] {loss : space → ℝ}
    {profile : ℝ → space → ℝ}
    (scaled : ∀ small > 0, ∀ point, loss point = profile small (small • point)) {direction : space}
    (smooth : ContDiffAt ℝ 2 (Function.uncurry profile) (0, direction)) :
    Tendsto (fun small : ℝ => fderiv ℝ (gradient loss) (small⁻¹ • direction)) (𝓝[>] 0) (𝓝 0) := by
  have first : ContDiffAt ℝ 1 (fun pair : ℝ × space => fderiv ℝ (profile pair.1) pair.2)
      (0, direction) := by
    refine ContDiffAt.fderiv (f := fun (pair : ℝ × space) point => profile pair.1 point)
      (g := Prod.snd) (n := 2) ?_ contDiffAt_snd (by norm_num)
    exact ContDiffAt.comp (g := Function.uncurry profile)
      (f := fun pair : (ℝ × space) × space => (pair.1.1, pair.2)) ((0, direction), direction)
      smooth (by fun_prop)
  have second : ContDiffAt ℝ 0 (fun small : ℝ =>
      fderiv ℝ (fun point => fderiv ℝ (profile small) point) direction) 0 :=
    ContDiffAt.fderiv (f := fun small point => fderiv ℝ (profile small) point)
      (g := fun _ => direction) (n := 1) first contDiffAt_const (by norm_num)
  have bounded := second.continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
  have small_tends : Tendsto (fun small : ℝ => small) (𝓝[>] 0) (𝓝 0) :=
    tendsto_id.mono_left nhdsWithin_le_nhds
  have product := small_tends.smul (small_tends.smul bounded)
  rw [zero_smul] at product
  let identify : (space →L[ℝ] ℝ) ≃L[ℝ] space :=
    (InnerProductSpace.toDual ℝ space).symm.toContinuousLinearEquiv
  have composed : Tendsto (fun small : ℝ => (identify : _ →L[ℝ] space).comp (small • small •
      fderiv ℝ (fun point => fderiv ℝ (profile small) point) direction)) (𝓝[>] 0) (𝓝 0) := by
    have limit := (((ContinuousLinearMap.compL ℝ space _ space)
      (identify : _ →L[ℝ] space)).continuous.tendsto _).comp product
    rw [map_zero] at limit
    exact limit
  refine composed.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with small small_pos
  have slope : fderiv ℝ loss = fun point => small • fderiv ℝ (profile small) (small • point) := by
    funext point
    rw [← fderiv_comp_smul]
    congr 1
    exact funext (scaled small small_pos)
  have gradient_eq : gradient loss = identify ∘ fderiv ℝ loss := rfl
  rw [gradient_eq, ContinuousLinearEquiv.comp_fderiv, slope]
  congr 1
  have outer := fderiv_const_smul_field (𝕜 := ℝ) (f := fun point : space =>
    fderiv ℝ (profile small) (small • point)) small
  have inner := fderiv_comp_smul (𝕜 := ℝ) (f := fderiv ℝ (profile small))
    (x := small⁻¹ • direction) small
  rw [smul_inv_smul₀ small_pos.ne'] at inner
  rw [← inner]
  exact (congrFun outer (small⁻¹ • direction)).symm

variable {coordinate : Type*} [Fintype coordinate]

/-- The derivative of the gradient of a loss with weight decay. -/
theorem fderiv_gradient_decayed {space : Type*} [NormedAddCommGroup space]
    [InnerProductSpace ℝ space] [FiniteDimensional ℝ space] {loss : space → ℝ}
    (smooth : ContDiff ℝ 2 loss) (decay : ℝ) (point : space) :
    fderiv ℝ (gradient fun other => loss other + decay / 2 * ‖other‖ ^ 2) point =
      fderiv ℝ (gradient loss) point + decay • ContinuousLinearMap.id ℝ space := by
  have gradient_eq : (gradient fun other => loss other + decay / 2 * ‖other‖ ^ 2) =
      fun other => gradient loss other + decay • other := by
    funext other
    refine HasGradientAt.gradient (hasGradientAt_iff_hasFDerivAt.2 ?_)
    have bowl : HasFDerivAt (fun other : space => decay / 2 * ‖other‖ ^ 2)
        (InnerProductSpace.toDual ℝ space (decay • other)) other := by
      refine ((hasStrictFDerivAt_norm_sq other).hasFDerivAt.const_mul (decay / 2)).congr_fderiv ?_
      ext change
      simp only [smul_apply, innerSL_apply_apply, InnerProductSpace.toDual_apply_apply,
        real_inner_smul_left, smul_eq_mul, nsmul_eq_mul, Nat.cast_ofNat]
      ring
    rw [map_add]
    exact (hasGradientAt_iff_hasFDerivAt.1
      ((smooth.differentiable (by norm_num)) other).hasGradientAt).add bowl
  rw [gradient_eq]
  exact ((((contDiff_gradient smooth).differentiable one_ne_zero) point).hasFDerivAt.add
    ((hasFDerivAt_id point).const_smul decay)).fderiv

/-- **For every rate but `1 / decay` gradient descent with weight decay keeps null sets null**, when
the loss without decay is analytic and far away a smooth function of the direction and the inverse
distance. -/
theorem quasiMeasurePreserving_decayedStep {loss : EuclideanSpace ℝ coordinate → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) {profile : ℝ → EuclideanSpace ℝ coordinate → ℝ}
    (scaled : ∀ small > 0, ∀ point, loss point = profile small (small • point))
    {direction : EuclideanSpace ℝ coordinate}
    (smooth : ContDiffAt ℝ 2 (Function.uncurry profile) (0, direction)) {rate decay : ℝ}
    (regular : rate * decay ≠ 1) : QuasiMeasurePreserving
      (gradientStep (fun point => loss point + decay / 2 * ‖point‖ ^ 2) rate) volume volume := by
  have loss_smooth : ContDiff ℝ 2 loss :=
    contDiff_iff_contDiffAt.2 fun point => (analytic point).contDiffAt
  have total_analytic (point : EuclideanSpace ℝ coordinate) :
      AnalyticAt ℝ (fun point => loss point + decay / 2 * ‖point‖ ^ 2) point :=
    (analytic point).fun_add
      (analyticAt_const.fun_mul (contDiff_norm_sq ℝ).contDiffAt.analyticAt)
  have total_smooth : ContDiff ℝ 2 fun point : EuclideanSpace ℝ coordinate =>
      loss point + decay / 2 * ‖point‖ ^ 2 :=
    contDiff_iff_contDiffAt.2 fun point => (total_analytic point).contDiffAt
  have limit : Tendsto (fun small : ℝ => (fderiv ℝ (gradientStep
      (fun point => loss point + decay / 2 * ‖point‖ ^ 2) rate) (small⁻¹ • direction)).det)
      (𝓝[>] 0) (𝓝 ((1 - rate * decay) • ContinuousLinearMap.id ℝ
        (EuclideanSpace ℝ coordinate)).det) := by
    refine (ContinuousLinearMap.continuous_det.tendsto _).comp ?_
    have far := ((tendsto_fderiv_gradient_far scaled smooth).const_smul rate).const_sub
      ((1 - rate * decay) • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ coordinate))
    rw [smul_zero, sub_zero] at far
    refine far.congr fun small => ?_
    rw [(hasFDerivAt_gradientStep total_smooth rate _).fderiv,
      fderiv_gradient_decayed loss_smooth]
    module
  have invertible : ((1 - rate * decay) • ContinuousLinearMap.id ℝ
      (EuclideanSpace ℝ coordinate)).det ≠ 0 := by
    rw [ContinuousLinearMap.det, ContinuousLinearMap.toLinearMap_smul, LinearMap.det_smul,
      ContinuousLinearMap.coe_id, LinearMap.det_id, mul_one]
    exact pow_ne_zero _ (sub_ne_zero.2 (Ne.symm regular))
  obtain ⟨small, apart⟩ := (limit.eventually_ne invertible).exists
  exact quasiMeasurePreserving_gradientStep total_analytic apart

/-! The witnesses: a constant loss, on the plane. `FeaturesRate.lean` has the loss of a stage. -/

private theorem constant_smooth : ContDiffAt ℝ 2
    (Function.uncurry fun (_ : ℝ) (_ : EuclideanSpace ℝ (Fin 2)) => (1 : ℝ)) (0, 0) :=
  contDiffAt_const

example := tendsto_fderiv_gradient_far (loss := fun _ : EuclideanSpace ℝ (Fin 2) => 1)
  (fun _ _ _ => rfl) constant_smooth

example := fderiv_gradient_decayed (loss := fun _ : EuclideanSpace ℝ (Fin 2) => 1)
  contDiff_const 1 0

example := quasiMeasurePreserving_decayedStep (loss := fun _ : EuclideanSpace ℝ (Fin 2) => 1)
  (fun _ => analyticAt_const) (fun _ _ _ => rfl) constant_smooth (rate := 1) (decay := 2)
  (by norm_num)

end Transformer.CapriMilli.Wide
