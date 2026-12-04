module

public import Transformer.Landscape.Neural.Basic
public import Mathlib.Analysis.InnerProductSpace.Adjoint
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# The RMSNorm Jacobian

Field Notes “Capri-Milli v1”, “What does epsilon do to the score row?”.
Positive epsilon keeps the actual RMSNorm differentiable everywhere.
The radial and orthogonal derivatives give the sharp local amplification cap.
-/

@[expose] public section

open scoped RealInnerProductSpace

namespace Transformer.CapriMilli.V1

open Landscape.Neural (meanSquare rmsNorm)

variable {ι : Type*} [Fintype ι]

/-- The actual coordinatewise RMSNorm in the Euclidean norm used for backward. -/
noncomputable def rmsVector (eps : ℝ) (x : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (rmsNorm eps x.ofLp)

/-- The RMSNorm denominator from the squared Euclidean norm of the input. -/
noncomputable def rmsRadius (eps : ℝ) (x : EuclideanSpace ℝ ι) : ℝ :=
  Real.sqrt (eps + ‖x‖ ^ 2 / Fintype.card ι)

private theorem radius_pos {eps : ℝ} (h : 0 < eps) (x : EuclideanSpace ℝ ι) :
    0 < rmsRadius eps x :=
  Real.sqrt_pos.mpr (add_pos_of_pos_of_nonneg h (by positivity))

private theorem rmsVector_eq_smul (eps : ℝ) (x : EuclideanSpace ℝ ι) :
    rmsVector eps x = (rmsRadius eps x)⁻¹ • x := by
  have hnorm : ‖x‖ ^ 2 = ∑ i, x.ofLp i ^ 2 := by
    rw [EuclideanSpace.norm_eq, Real.sq_sqrt (by positivity)]
    simp [Real.norm_eq_abs]
  ext i
  change rmsNorm eps x.ofLp i = (rmsRadius eps x)⁻¹ * x.ofLp i
  rw [rmsNorm, meanSquare, rmsRadius, hnorm, div_eq_mul_inv, mul_comm]

/-- The Euclidean Jacobian of positive-epsilon RMSNorm. The second term
acts only through the input direction. -/
noncomputable def rmsJacobian (eps : ℝ) (x : EuclideanSpace ℝ ι) :
    EuclideanSpace ℝ ι →L[ℝ] EuclideanSpace ℝ ι :=
  let r := rmsRadius eps x
  r⁻¹ • ContinuousLinearMap.id ℝ _ -
    ((1 / ((Fintype.card ι : ℝ) * r ^ 3)) • ((innerSL ℝ x).smulRight x))

private theorem jacobian_apply (eps : ℝ) (x v : EuclideanSpace ℝ ι) :
    rmsJacobian eps x v =
      (rmsRadius eps x)⁻¹ • v +
      (-⟪x, v⟫ / ((Fintype.card ι : ℝ) * rmsRadius eps x ^ 3)) • x := by
  rw [rmsJacobian, sub_apply, smul_apply, ContinuousLinearMap.id_apply,
    smul_apply, ContinuousLinearMap.smulRight_apply, smul_smul, sub_eq_add_neg, ← neg_smul]
  change _ + (-((1 / _) * ⟪x, v⟫)) • x = _
  have h : -((1 / ((Fintype.card ι : ℝ) * rmsRadius eps x ^ 3)) * ⟪x, v⟫) =
      -⟪x, v⟫ / ((Fintype.card ι : ℝ) * rmsRadius eps x ^ 3) := by ring
  rw [h]

/-- Differentiate the actual RMSNorm with its positive epsilon. -/
theorem rmsVector_hasFDerivAt {eps : ℝ} (heps : 0 < eps) (x : EuclideanSpace ℝ ι) :
    HasFDerivAt (rmsVector eps) (rmsJacobian eps x) x := by
  let f := fun y : EuclideanSpace ℝ ι => eps + (Fintype.card ι : ℝ)⁻¹ * ‖y‖ ^ 2
  have hf := (((hasFDerivAt_id (𝕜 := ℝ) x).norm_sq).const_smul
    ((Fintype.card ι : ℝ)⁻¹)).const_add eps
  have hpos : 0 < f x := add_pos_of_pos_of_nonneg heps (by positivity)
  have hs : Real.sqrt (f x) ≠ 0 := (Real.sqrt_pos.mpr hpos).ne'
  have houter := (Real.hasDerivAt_sqrt hpos.ne').inv hs
  have hg := houter.comp_hasFDerivAt x hf
  have h := hg.smul (hasFDerivAt_id (𝕜 := ℝ) x)
  rw [show rmsVector eps = (fun y => ((Real.sqrt (f y))⁻¹ : ℝ) • y) from
    funext (fun y => by rw [rmsVector_eq_smul, rmsRadius, div_eq_mul_inv, mul_comm])]
  apply h.congr_fderiv
  apply ContinuousLinearMap.ext
  intro v
  rw [jacobian_apply]
  have hrad : Real.sqrt (f x) = rmsRadius eps x := by simp [f, rmsRadius, div_eq_mul_inv, mul_comm]
  simp only [Function.comp_apply, id_eq, add_apply, smul_apply,
    ContinuousLinearMap.smulRight_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.id_apply, smul_eq_mul, Pi.inv_apply, hrad, nsmul_eq_mul, Nat.cast_ofNat]
  congr 1
  apply congrArg (fun c : ℝ => c • x)
  change (-_ / _ * (_ * (2 * ⟪x, v⟫))) = _
  ring

/-- The component perpendicular to the input has gain `1/r`. -/
theorem rmsJacobian_orthogonal (eps : ℝ) (x v : EuclideanSpace ℝ ι) (h : ⟪x, v⟫ = 0) :
    rmsJacobian eps x v = (rmsRadius eps x)⁻¹ • v := by
  simp [jacobian_apply, h]

/-- The component along the input has gain `eps/r³`. -/
theorem rmsJacobian_radial [Nonempty ι] {eps : ℝ} (heps : 0 < eps)
    (x : EuclideanSpace ℝ ι) :
    rmsJacobian eps x x = (eps / rmsRadius eps x ^ 3) • x := by
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hr := radius_pos heps x
  have hs : rmsRadius eps x ^ 2 = eps + ‖x‖ ^ 2 / Fintype.card ι :=
    Real.sq_sqrt (by positivity)
  rw [jacobian_apply, real_inner_self_eq_norm_sq, ← add_smul]
  congr 1
  field_simp at hs ⊢
  linear_combination hs

private theorem rmsJacobian_action_le [Nonempty ι] {eps : ℝ} (heps : 0 < eps)
    (x v : EuclideanSpace ℝ ι) : ‖rmsJacobian eps x v‖ ≤ ‖v‖ / rmsRadius eps x := by
  let n := (Fintype.card ι : ℝ)
  let r := rmsRadius eps x
  have hn : 0 < n := by
    dsimp [n]
    exact_mod_cast (Fintype.card_pos (α := ι))
  have hr : 0 < r := radius_pos heps x
  have hs : r ^ 2 = eps + ‖x‖ ^ 2 / n := Real.sq_sqrt (by positivity)
  have hcoef : 0 ≤ 2 * n * r ^ 2 - ‖x‖ ^ 2 := by
    rw [hs, mul_add]
    have hcancel : n * (‖x‖ ^ 2 / n) = ‖x‖ ^ 2 := mul_div_cancel₀ _ hn.ne'
    nlinarith only [hcancel, mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hn.le) heps.le,
      sq_nonneg ‖x‖]
  have hsq : ‖rmsJacobian eps x v‖ ^ 2 = (‖v‖ / r) ^ 2 -
      (2 * n * r ^ 2 - ‖x‖ ^ 2) * ⟪x, v⟫ ^ 2 / (n ^ 2 * r ^ 6) := by
    rw [jacobian_apply]
    change ‖r⁻¹ • v + (-⟪x, v⟫ / (n * r ^ 3)) • x‖ ^ 2 = _
    rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      mul_pow, mul_pow, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right, real_inner_comm v x]
    field_simp
    ring
  apply le_of_sq_le_sq _ (by positivity)
  rw [hsq]
  exact sub_le_self _ (by positivity)

/-- Operator norm bound for a single RMSNorm Jacobian and hence its adjoint. -/
theorem rmsVector_fderiv_norm_le [Nonempty ι] {eps : ℝ} (heps : 0 < eps)
    (x : EuclideanSpace ℝ ι) : ‖fderiv ℝ (rmsVector eps) x‖ ≤ 1 / Real.sqrt eps := by
  rw [(rmsVector_hasFDerivAt heps x).fderiv]
  have hr : Real.sqrt eps ≤ rmsRadius eps x := by
    unfold rmsRadius
    exact Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity))
  refine ContinuousLinearMap.opNorm_le_bound (rmsJacobian eps x) (by positivity) ?_
  intro v
  have hdiv := div_le_div_of_nonneg_left (norm_nonneg v) (Real.sqrt_pos.mpr heps) hr
  exact (rmsJacobian_action_le heps x v).trans (by simpa [div_eq_mul_inv, mul_comm] using hdiv)

/-- Reverse-mode multiplication by the adjoint has the same operator bound. -/
theorem rmsVector_backward_norm_le [Nonempty ι] {eps : ℝ} (heps : 0 < eps)
    (x : EuclideanSpace ℝ ι) :
    ‖ContinuousLinearMap.adjoint (fderiv ℝ (rmsVector eps) x)‖ ≤ 1 / Real.sqrt eps := by
  rw [ContinuousLinearMap.adjoint.norm_map]
  exact rmsVector_fderiv_norm_le heps x

/-- At the zero row the RMSNorm Jacobian attains the bound. -/
theorem rmsVector_fderiv_zero_norm [Nonempty ι] {eps : ℝ} (heps : 0 < eps) :
    ‖fderiv ℝ (rmsVector (ι := ι) eps) 0‖ = 1 / Real.sqrt eps := by
  rw [(rmsVector_hasFDerivAt heps (0 : EuclideanSpace ℝ ι)).fderiv]
  simp [rmsJacobian, rmsRadius, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (Real.sqrt_nonneg eps), one_div]

example (x : EuclideanSpace ℝ (Fin 32)) :
    ‖fderiv ℝ (rmsVector (1 / 100000000)) x‖ ≤ 1 / Real.sqrt (1 / 100000000) :=
  rmsVector_fderiv_norm_le (by norm_num) x

example : ‖fderiv ℝ (rmsVector (ι := Fin 2) (1 / 100000000)) 0‖ = 10000 := by
  rw [rmsVector_fderiv_zero_norm (by norm_num)]
  have h : Real.sqrt (1 / 100000000) = 1 / 10000 := calc
    _ = Real.sqrt ((1 / 10000 : ℝ) ^ 2) := by norm_num
    _ = _ := Real.sqrt_sq (by norm_num)
  norm_num [h]

example (x : EuclideanSpace ℝ (Fin 2)) :
    HasFDerivAt (rmsVector (1 / 100000)) (rmsJacobian (1 / 100000) x) x :=
  rmsVector_hasFDerivAt (by norm_num) x

example (v : EuclideanSpace ℝ (Fin 2)) :
    rmsJacobian (1 / 8388608) 0 v = (rmsRadius (1 / 8388608) (0 : EuclideanSpace ℝ (Fin 2)))⁻¹ • v :=
  rmsJacobian_orthogonal _ _ _ (by simp)

example (x : EuclideanSpace ℝ (Fin 32)) :
    rmsJacobian (1 / 100000) x x = ((1 / 100000) / rmsRadius (1 / 100000) x ^ 3) • x :=
  rmsJacobian_radial (by norm_num) x

example (x : EuclideanSpace ℝ (Fin 32)) :
    ‖ContinuousLinearMap.adjoint (fderiv ℝ (rmsVector (1 / 100000)) x)‖ ≤
      1 / Real.sqrt (1 / 100000) :=
  rmsVector_backward_norm_le (by norm_num) x

end Transformer.CapriMilli.V1
