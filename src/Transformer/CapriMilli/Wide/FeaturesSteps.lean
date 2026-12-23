module

public import Mathlib.Analysis.Calculus.FDeriv.Analytic
public import Transformer.CapriMilli.Wide.FeaturesNull
public import Transformer.Landscape.SaddleAvoidance.GradientDescent

/-!
# Steps of gradient descent on an analytic loss keep null sets null

Part of target T9a, for the blocks after the first. A stage of the training starts from a random
matrix and makes some steps of gradient descent. If a set of matrices is null, the starts that a
fixed number of steps brings into it are null too: the step pulls null sets back to null sets
(`quasiMeasurePreserving_gradientStep`), so what holds for almost every matrix holds for almost
every start after any number of steps (`ae_all_steps`).

`Landscape/SaddleAvoidance/Preimage.lean` has this where the derivative of the step is invertible.
For an analytic loss the determinant of this derivative is an analytic function, so it is not zero
almost everywhere as soon as it is not zero at one point, and no bound of the second derivative over
the whole space is needed. At any chosen point it is not zero for every small rate
(`exists_rate_quasiMeasurePreserving`).
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open MeasureTheory
open Transformer.Landscape.SaddleAvoidance

variable {coordinate : Type*} [Fintype coordinate]

/-- The determinant of the derivative of an analytic map is analytic. -/
theorem analyticAt_det_fderiv {map : EuclideanSpace ℝ coordinate → EuclideanSpace ℝ coordinate}
    (analytic : ∀ point, AnalyticAt ℝ map point) (point : EuclideanSpace ℝ coordinate) :
    AnalyticAt ℝ (fun other => (fderiv ℝ map other).det) point := by
  classical
  set basis := (EuclideanSpace.basisFun coordinate ℝ).toBasis
  have expand (other : EuclideanSpace ℝ coordinate) : (fderiv ℝ map other).det =
      ∑ order : Equiv.Perm coordinate, ((Equiv.Perm.sign order : ℤ) : ℝ) *
        ∏ index, (fderiv ℝ map other (basis index)) (order index) := by
    rw [ContinuousLinearMap.det, ← LinearMap.det_toMatrix basis, Matrix.det_apply']
    simp [basis, LinearMap.toMatrix_apply]
  simp only [expand]
  refine Finset.analyticAt_fun_sum _ fun order _ => analyticAt_const.fun_mul
    (Finset.analyticAt_fun_prod _ fun index _ => ?_)
  have column : AnalyticAt ℝ (fun other => (fderiv ℝ map other) (basis index)) point :=
    ((ContinuousLinearMap.apply ℝ (EuclideanSpace ℝ coordinate) (basis index)).analyticAt
      (fderiv ℝ map point)).comp (analytic point).fderiv
  exact ((PiLp.proj (𝕜 := ℝ) 2 (fun _ : coordinate => ℝ) (order index)).analyticAt _).comp column

/-- **An analytic map pulls null sets back to null sets** once its derivative is invertible at one
point. -/
theorem quasiMeasurePreserving_of_analyticAt
    {map : EuclideanSpace ℝ coordinate → EuclideanSpace ℝ coordinate}
    (analytic : ∀ point, AnalyticAt ℝ map point) {witness : EuclideanSpace ℝ coordinate}
    (invertible : (fderiv ℝ map witness).det ≠ 0) :
    QuasiMeasurePreserving map volume volume := by
  have smooth : ContDiff ℝ 1 map :=
    contDiff_iff_contDiffAt.2 fun point => (analytic point).contDiffAt
  refine ⟨smooth.continuous.aemeasurable,
    Measure.AbsolutelyContinuous.mk fun bad measurable null => ?_⟩
  rw [Measure.map_apply smooth.continuous.measurable measurable]
  have regular := measure_inter_preimage_eq_zero volume smooth
    (S := {point | (fderiv ℝ map point).det ≠ 0}) (fun _ apart => apart) null
  have singular := euclidean_ae_ne_zero (analyticAt_det_fderiv analytic) invertible
  rw [ae_iff] at singular
  refine measure_mono_null (fun point member => ?_) (measure_union_null regular singular)
  by_cases apart : (fderiv ℝ map point).det ≠ 0
  · exact .inl ⟨apart, member⟩
  · exact .inr apart

/-- The gradient of an analytic loss is analytic. -/
theorem analyticAt_gradient {loss : EuclideanSpace ℝ coordinate → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (point : EuclideanSpace ℝ coordinate) :
    AnalyticAt ℝ (gradient loss) point :=
  ((InnerProductSpace.toDual ℝ (EuclideanSpace ℝ coordinate)).symm.toContinuousLinearEquiv
    |>.analyticAt _).comp (analytic point).fderiv

/-- **A step of gradient descent on an analytic loss pulls null sets back to null sets** once its
derivative is invertible at one point. -/
theorem quasiMeasurePreserving_gradientStep {loss : EuclideanSpace ℝ coordinate → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) {rate : ℝ}
    {witness : EuclideanSpace ℝ coordinate}
    (invertible : (fderiv ℝ (gradientStep loss rate) witness).det ≠ 0) :
    QuasiMeasurePreserving (gradientStep loss rate) volume volume :=
  quasiMeasurePreserving_of_analyticAt (fun point => analyticAt_id.fun_sub
    (analyticAt_const.fun_smul (analyticAt_gradient analytic point))) invertible

/-- **For every small rate gradient descent on an analytic loss keeps null sets null.** The bound
of the rate comes from the second derivative at the point `0` alone. -/
theorem exists_rate_quasiMeasurePreserving {loss : EuclideanSpace ℝ coordinate → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) : ∃ rateBound > 0, ∀ rate, 0 < rate →
      rate < rateBound → QuasiMeasurePreserving (gradientStep loss rate) volume volume := by
  have size_pos : 0 < ‖fderiv ℝ (gradient loss) 0‖ + 1 := by positivity
  refine ⟨1 / (‖fderiv ℝ (gradient loss) 0‖ + 1), by positivity, fun rate rate_pos small => ?_⟩
  refine quasiMeasurePreserving_gradientStep analytic (witness := 0)
    (det_fderiv_gradientStep_ne_zero_of_norm_le
      (contDiff_iff_contDiffAt.2 fun point => (analytic point).contDiffAt)
      (le_add_of_nonneg_right zero_le_one) rate_pos.le ((lt_div_iff₀ size_pos).1 small))

/-- What holds for almost every point holds for almost every start after every number of steps. -/
theorem ae_all_steps {space : Type*} [MeasurableSpace space] {law : Measure space}
    {map : space → space} (keeps : QuasiMeasurePreserving map law law)
    {property : space → Prop} (generic : ∀ᵐ point ∂law, property point) :
    ∀ᵐ start ∂law, ∀ steps : ℕ, property (map^[steps] start) :=
  ae_all_iff.2 fun steps => (keeps.iterate steps).ae generic

/-! The witnesses: the squared length on the plane, and the identity as the map. -/

private theorem squared_length_analytic (point : EuclideanSpace ℝ (Fin 2)) :
    AnalyticAt ℝ (fun point : EuclideanSpace ℝ (Fin 2) => ‖point‖ ^ 2) point :=
  (contDiff_norm_sq ℝ).contDiffAt.analyticAt

private theorem identity_invertible :
    (fderiv ℝ (fun point : EuclideanSpace ℝ (Fin 2) => point) 0).det ≠ 0 := by
  rw [fderiv_fun_id, ContinuousLinearMap.det, ContinuousLinearMap.coe_id, LinearMap.det_id]
  exact one_ne_zero

example := analyticAt_det_fderiv (map := fun point : EuclideanSpace ℝ (Fin 2) => point)
  (fun _ => analyticAt_id) 0

example := quasiMeasurePreserving_of_analyticAt (fun _ => analyticAt_id) identity_invertible

example := analyticAt_gradient squared_length_analytic 0

example := quasiMeasurePreserving_gradientStep squared_length_analytic (rate := 0) (witness := 0)
  (by
    rw [show gradientStep (fun point : EuclideanSpace ℝ (Fin 2) => ‖point‖ ^ 2) 0 =
      fun point => point from funext fun point => by simp [gradientStep]]
    exact identity_invertible)

example := exists_rate_quasiMeasurePreserving squared_length_analytic

example := ae_all_steps (QuasiMeasurePreserving.id (volume : Measure ℝ)) (property := (· ≠ 0))
  (line_ae_ne_zero (value := fun number => number) (fun _ => analyticAt_id) (witness := 1)
    one_ne_zero)

end Transformer.CapriMilli.Wide
