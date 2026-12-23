module

public import Transformer.CapriMilli.Wide.JointCritical
public import Mathlib.Analysis.Calculus.FDeriv.Pow

/-!
# A much wider Capri-Milli, all weights trained together: flat losses and decayed weights

Two tools for `JointBasin.lean`. A `C²` loss that is constant up to `o(‖step‖²)` at a point has the
gradient and the Hessian `0` there (`hessian_eq_zero_of_isLittleO`): the loss and its negative both
rest at the point, so no direction has a curvature of either sign. And `decayedPart` keeps the
decayed weights and puts `0` in the place of the others, a projection that lengthens nothing.

Source: elementary; the decayed weights of the program are those of `CapriMilli.V3.decays`.
-/

@[expose] public section

open Asymptotics Filter Topology
open Transformer.Landscape.SaddleAvoidance

namespace Transformer.CapriMilli.Wide

section Flat

variable {weights : Type*} [NormedAddCommGroup weights] {loss : weights → ℝ} {point : weights}
  {level : ℝ}

theorem restsAt_of_isLittleO
    (flat : (fun other => loss other - level) =o[𝓝 point] fun other => ‖other - point‖ ^ 2) :
    RestsAt loss point := by
  have value : loss point = level := by
    have here := (flat.def one_pos).self_of_nhds
    simpa [sub_eq_zero] using here
  intro slack slack_pos
  filter_upwards [flat.def slack_pos] with other near
  rw [Real.norm_eq_abs, Real.norm_of_nonneg (sq_nonneg ‖other - point‖)] at near
  linarith [(abs_le.1 near).1]

variable [InnerProductSpace ℝ weights] [FiniteDimensional ℝ weights]

/-- **A loss that is constant up to `o(‖step‖²)` has the gradient and the Hessian `0`.** -/
theorem hessian_eq_zero_of_isLittleO (smooth : ContDiff ℝ 2 loss)
    (flat : (fun other => loss other - level) =o[𝓝 point] fun other => ‖other - point‖ ^ 2) :
    gradient loss point = 0 ∧ fderiv ℝ (gradient loss) point = 0 := by
  have rests := restsAt_of_isLittleO flat
  have opposite : RestsAt (fun other => -loss other) point :=
    restsAt_of_isLittleO (level := -level) (flat.neg_left.congr_left fun other => by ring)
  refine ⟨rests.gradient_eq_zero (smooth.differentiable (by norm_num) point), ?_⟩
  have reversed : gradient (fun other => -loss other) = fun other => -gradient loss other := by
    funext other
    exact (hasGradientAt_iff_hasFDerivAt.2 (by
      rw [map_neg]
      exact (hasGradientAt_iff_hasFDerivAt.1
        (smooth.differentiable (by norm_num) other).hasGradientAt).fun_neg)).gradient
  have zero : ((fderiv ℝ (gradient loss) point : weights →L[ℝ] weights) : weights →ₗ[ℝ] weights) =
      0 := by
    refine ((isSymmetric_fderiv_gradient smooth point).inner_map_self_eq_zero).1
      fun direction => le_antisymm ?_ (rests.inner_nonneg smooth direction)
    have other_side := opposite.inner_nonneg smooth.neg direction
    rw [reversed, fderiv_fun_neg] at other_side
    simpa using other_side
  ext direction
  exact congrArg (fun map => map direction) zero

end Flat

variable {index : Type*} [Fintype index] {decayed : index → Bool}

/-- The decayed weights, with `0` in the place of the others. -/
noncomputable def decayedPart (decayed : index → Bool) :
    EuclideanSpace ℝ index →L[ℝ] EuclideanSpace ℝ index :=
  LinearMap.toContinuousLinearMap
    { toFun := fun point => WithLp.toLp 2 fun entry => if decayed entry then point entry else 0
      map_add' := fun left right => by
        ext entry
        by_cases decays : decayed entry <;> simp [decays]
      map_smul' := fun factor point => by
        ext entry
        by_cases decays : decayed entry <;> simp [decays] }

theorem decayedPart_apply (point : EuclideanSpace ℝ index) (entry : index) :
    decayedPart decayed point entry = if decayed entry then point entry else 0 := rfl

theorem decayedPart_decayedPart (point : EuclideanSpace ℝ index) :
    decayedPart decayed (decayedPart decayed point) = decayedPart decayed point := by
  ext entry
  by_cases decays : decayed entry <;> simp [decayedPart_apply, decays]

theorem norm_decayedPart_le (point : EuclideanSpace ℝ index) :
    ‖decayedPart decayed point‖ ≤ ‖point‖ := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
  refine Real.sqrt_le_sqrt (Finset.sum_le_sum fun entry _ => ?_)
  by_cases decays : decayed entry <;> simp [decayedPart_apply, decays, sq_nonneg]

theorem norm_sub_decayedPart_le (point : EuclideanSpace ℝ index) :
    ‖point - decayedPart decayed point‖ ≤ ‖point‖ := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
  refine Real.sqrt_le_sqrt (Finset.sum_le_sum fun entry _ => ?_)
  by_cases decays : decayed entry <;> simp [decayedPart_apply, decays, sq_nonneg]

/-- The part is `0` exactly when every decayed weight is `0`. -/
theorem decayedPart_eq_zero_iff (point : EuclideanSpace ℝ index) :
    decayedPart decayed point = 0 ↔ ∀ entry, decayed entry → point entry = 0 := by
  constructor
  · intro zero entry decays
    have here := congrArg (fun other : EuclideanSpace ℝ index => other entry) zero
    simpa [decayedPart_apply, decays] using here
  · intro zero
    ext entry
    by_cases decays : decayed entry <;> simp [decayedPart_apply, decays, zero entry]

/-- **The gradient of the weight decay** is `decay` times the decayed weights. -/
theorem hasGradientAt_decay (decay : ℝ) (point : EuclideanSpace ℝ index) :
    HasGradientAt (fun other : EuclideanSpace ℝ index =>
        decay / 2 * ∑ entry, if decayed entry then other entry ^ 2 else 0)
      (decay • decayedPart decayed point) point := by
  have term (entry : index) : HasFDerivAt (fun other : EuclideanSpace ℝ index =>
      if decayed entry then other entry ^ 2 else 0) ((2 * decayedPart decayed point entry) •
        (PiLp.proj (𝕜 := ℝ) 2 (fun _ : index => ℝ) entry :
          EuclideanSpace ℝ index →L[ℝ] ℝ)) point := by
    by_cases decays : decayed entry
    · simp only [decays, ite_true, decayedPart_apply]
      have projection := (PiLp.proj (𝕜 := ℝ) 2 (fun _ : index => ℝ) entry :
        EuclideanSpace ℝ index →L[ℝ] ℝ).hasFDerivAt (x := point)
      simpa using projection.pow 2
    · simp only [decays, Bool.false_eq_true, ite_false, decayedPart_apply, mul_zero, zero_smul]
      exact hasFDerivAt_const _ _
  rw [hasGradientAt_iff_hasFDerivAt]
  refine ((HasFDerivAt.fun_sum fun entry (_ : entry ∈ Finset.univ) =>
    term entry).const_mul (decay / 2)).congr_fderiv ?_
  ext direction
  simp only [smul_apply, sum_apply, PiLp.proj_apply, InnerProductSpace.toDual_apply_apply,
    PiLp.inner_apply, PiLp.smul_apply, smul_eq_mul, RCLike.inner_apply, conj_trivial,
    Finset.mul_sum]
  exact Finset.sum_congr rfl fun entry _ => by ring

/-! The witnesses: the constant loss, and two weights of which the first is decayed. -/

example := restsAt_of_isLittleO (loss := fun _ : ℝ => 1) (point := 0) (level := 1) (by simp)

example := hessian_eq_zero_of_isLittleO (loss := fun _ : ℝ => 1) (point := 0) (level := 1)
  contDiff_const (by simp)

example := hasGradientAt_decay (decayed := fun entry : Fin 2 => entry = 0) 1 0

end Transformer.CapriMilli.Wide
