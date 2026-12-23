module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersCurvature

/-!
# The coordinates in which the linear part of AdamW is symmetric

Source: `review/flat_spectrum.md`, items WD13 and WD17; arXiv:1710.07406 (Lee et al.), §4. Near a
point `center` with the gradient `g` and the derivative `H` of the gradient field, an update of
AdamW acts on differences as `1 - rate (decay + ε / (|g| + ε)² H)`, coordinatewise. This matrix is
not symmetric. In the coordinates `(|g i| + ε) / √ε · v i` (`slopeScale`, `scaleMap`) it becomes
`1 + rate M` with the symmetric `M` of `stretchMap` (`scaleMap_update`), and
`⟨M u, u⟩ = -penalizedCurvature d` for `u` the scaled `d` (`inner_stretchMap_self`): the
directions in which `loss + ε Σ h` bends down are those in which two runs move apart.

The scales lie between `√ε` and `(bound + ε) / √ε` for `|g| ≤ bound`, so the constants of this file
do not depend on `center`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι]

local notation "⟪" x ", " y "⟫" => inner ℝ x y

/-- A vector whose coordinates are at most `size` has the Euclidean norm at most
`√(card ι) · size`. -/
lemma norm_toLp_le {value : ι → ℝ} {size : ℝ} (size_nonneg : 0 ≤ size)
    (below : ∀ coordinate, |value coordinate| ≤ size) :
    ‖(WithLp.toLp 2 value : EuclideanSpace ℝ ι)‖ ≤ √(Fintype.card ι) * size := by
  rw [EuclideanSpace.norm_eq]
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  calc ∑ coordinate, ‖value coordinate‖ ^ 2 ≤ ∑ _ : ι, size ^ 2 :=
        Finset.sum_le_sum fun coordinate _ => pow_le_pow_left₀ (norm_nonneg _) (below coordinate) 2
    _ = Fintype.card ι * size ^ 2 := by simp

/-- The linear map that multiplies every coordinate by its scale, into Euclidean space. -/
noncomputable def scaleMap (scale : ι → ℝ) : (ι → ℝ) →ₗ[ℝ] EuclideanSpace ℝ ι where
  toFun vector := WithLp.toLp 2 fun coordinate => scale coordinate * vector coordinate
  map_add' first second := by
    ext coordinate
    simp [mul_add]
  map_smul' factor vector := by
    ext coordinate
    simp only [PiLp.smul_apply, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    ring

omit [Fintype ι] in
@[simp]
lemma scaleMap_apply (scale vector : ι → ℝ) (coordinate : ι) :
    scaleMap scale vector coordinate = scale coordinate * vector coordinate := rfl

/-- The scale `(|g| + ε) / √ε` of a coordinate with the gradient `g`. -/
noncomputable def slopeScale (eps slope : ℝ) : ℝ := (|slope| + eps) / √eps

/-- The symmetric form of the linear part of AdamW: the coordinate `i` of `M u` is
`-(decay u i + (H (u / scale)) i / scale i)`. -/
noncomputable def stretchMap (derivative : (ι → ℝ) →L[ℝ] ι → ℝ) (decay : ℝ) (scale : ι → ℝ) :
    EuclideanSpace ℝ ι →ₗ[ℝ] EuclideanSpace ℝ ι where
  toFun vector := WithLp.toLp 2 fun coordinate => -(decay * vector coordinate +
    (scale coordinate)⁻¹ * derivative (fun index => (scale index)⁻¹ * vector index) coordinate)
  map_add' first second := by
    have split : (fun index => (scale index)⁻¹ * (first + second) index) =
        (fun index => (scale index)⁻¹ * first index) + fun index => (scale index)⁻¹ * second index :=
      funext fun index => mul_add _ _ _
    ext coordinate
    rw [split, map_add]
    simp only [PiLp.add_apply, Pi.add_apply]
    ring
  map_smul' factor vector := by
    have split : (fun index => (scale index)⁻¹ * (factor • vector) index) =
        factor • fun index => (scale index)⁻¹ * vector index := by
      funext index
      simp only [PiLp.smul_apply, Pi.smul_apply, smul_eq_mul]
      ring
    ext coordinate
    rw [split, map_smul]
    simp only [PiLp.smul_apply, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    ring

variable {eps decay slope bound lipschitz : ℝ} {derivative : (ι → ℝ) →L[ℝ] ι → ℝ} {scale : ι → ℝ}

omit [Fintype ι] in
lemma slopeScale_pos (eps_pos : 0 < eps) (slope : ℝ) : 0 < slopeScale eps slope :=
  div_pos (by positivity) (Real.sqrt_pos.2 eps_pos)

omit [Fintype ι] in
/-- The square of the scale is the weight `(|g| + ε)² / ε` of the second-order form. -/
lemma slopeScale_sq (eps_pos : 0 < eps) (slope : ℝ) :
    slopeScale eps slope ^ 2 = (|slope| + eps) ^ 2 / eps := by
  rw [slopeScale, div_pow, Real.sq_sqrt eps_pos.le]

omit [Fintype ι] in
lemma sqrt_le_slopeScale (eps_pos : 0 < eps) (slope : ℝ) : √eps ≤ slopeScale eps slope := by
  rw [slopeScale, le_div_iff₀ (Real.sqrt_pos.2 eps_pos), Real.mul_self_sqrt eps_pos.le]
  linarith [abs_nonneg slope]

omit [Fintype ι] in
lemma slopeScale_le (eps_pos : 0 < eps) (slope_le : |slope| ≤ bound) :
    slopeScale eps slope ≤ (bound + eps) / √eps := by
  unfold slopeScale
  gcongr

omit [Fintype ι] in
/-- **The scaled update is `1 + rate M`.** -/
theorem scaleMap_update (scale_pos : ∀ coordinate, 0 < scale coordinate) (rate : ℝ)
    (vector : ι → ℝ) :
    scaleMap scale (fun coordinate => vector coordinate - rate * (decay * vector coordinate +
      ((scale coordinate) ^ 2)⁻¹ * derivative vector coordinate)) =
      scaleMap scale vector + rate • stretchMap derivative decay scale (scaleMap scale vector) := by
  have undo : (fun index => (scale index)⁻¹ * (scale index * vector index)) = vector :=
    funext fun index => by
      rw [inv_mul_cancel_left₀ (scale_pos index).ne']
  ext coordinate
  have nonzero := (scale_pos coordinate).ne'
  simp only [PiLp.add_apply, PiLp.smul_apply, stretchMap, LinearMap.coe_mk, AddHom.coe_mk,
    scaleMap_apply, undo, smul_eq_mul]
  field_simp
  ring

/-- **The form of `M`** is minus the second-order form of the penalized loss. -/
theorem inner_stretchMap_self {field : (ι → ℝ) → ι → ℝ} {center : ι → ℝ} (eps_pos : 0 < eps)
    (direction : ι → ℝ) :
    ⟪stretchMap (fderiv ℝ field center) decay (fun index => slopeScale eps (field center index))
        (scaleMap (fun index => slopeScale eps (field center index)) direction),
      scaleMap (fun index => slopeScale eps (field center index)) direction⟫ =
      -penalizedCurvature field eps decay center direction := by
  have undo : (fun index => (slopeScale eps (field center index))⁻¹ *
      (slopeScale eps (field center index) * direction index)) = direction :=
    funext fun index => by
      rw [inv_mul_cancel_left₀ (slopeScale_pos eps_pos _).ne']
  rw [penalizedCurvature, PiLp.inner_apply, Finset.mul_sum, ← Finset.sum_add_distrib,
    ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun coordinate _ => ?_
  have nonzero := (slopeScale_pos eps_pos (field center coordinate)).ne'
  simp only [stretchMap, LinearMap.coe_mk, AddHom.coe_mk, scaleMap_apply, undo, ← slopeScale_sq
    eps_pos, RCLike.inner_apply, conj_trivial]
  field_simp
  ring

/-- **`M` is symmetric** when the derivative of the field is. -/
theorem stretchMap_isSymmetric (symmetric : ∀ first second : ι → ℝ,
      ∑ i, derivative first i * second i = ∑ i, first i * derivative second i) :
    (stretchMap derivative decay scale).IsSymmetric := fun first second => by
  have key := symmetric (fun index => (scale index)⁻¹ * first index)
    fun index => (scale index)⁻¹ * second index
  rw [PiLp.inner_apply, PiLp.inner_apply, ← sub_eq_zero, ← Finset.sum_sub_distrib]
  rw [← sub_eq_zero, ← Finset.sum_sub_distrib] at key
  rw [← neg_eq_zero, ← Finset.sum_neg_distrib]
  refine (Finset.sum_congr rfl fun coordinate _ => ?_).trans key
  simp only [stretchMap, LinearMap.coe_mk, AddHom.coe_mk, RCLike.inner_apply, conj_trivial]
  ring

/-- **A bound of `M`** that depends on the scales only through `√ε ≤ scale`. -/
theorem norm_stretchMap_le (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay)
    (scale_ge : ∀ coordinate, √eps ≤ scale coordinate) (derivative_le : ‖derivative‖ ≤ lipschitz)
    (vector : EuclideanSpace ℝ ι) :
    ‖stretchMap derivative decay scale vector‖ ≤
      √(Fintype.card ι) * (decay + lipschitz / eps) * ‖vector‖ := by
  have root_pos := Real.sqrt_pos.2 eps_pos
  have inverse (coordinate : ι) : |(scale coordinate)⁻¹| ≤ (√eps)⁻¹ := by
    rw [abs_of_pos (inv_pos.2 (root_pos.trans_le (scale_ge coordinate)))]
    exact inv_anti₀ root_pos (scale_ge coordinate)
  have lipschitz_nonneg := (norm_nonneg _).trans derivative_le
  have entry (coordinate : ι) : |vector coordinate| ≤ ‖vector‖ := PiLp.norm_apply_le vector coordinate
  have shrunk : ‖fun index => (scale index)⁻¹ * vector index‖ ≤ (√eps)⁻¹ * ‖vector‖ :=
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun index => by
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul (inverse index) (entry index) (abs_nonneg _) (by positivity)
  rw [mul_assoc]
  refine norm_toLp_le (by positivity) fun coordinate => ?_
  rw [abs_neg, add_mul]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul, abs_of_nonneg decay_nonneg]
    exact mul_le_mul_of_nonneg_left (entry coordinate) decay_nonneg
  · rw [abs_mul]
    have image := (norm_le_pi_norm (derivative _) coordinate).trans
      ((derivative.le_opNorm _).trans (mul_le_mul derivative_le shrunk (norm_nonneg _)
        lipschitz_nonneg))
    refine (mul_le_mul (inverse coordinate) image (abs_nonneg _) (by positivity)).trans
      (le_of_eq ?_)
    have square : (√eps)⁻¹ * (√eps)⁻¹ = eps⁻¹ := by
      rw [← mul_inv, Real.mul_self_sqrt eps_pos.le]
    rw [div_eq_mul_inv, ← square]
    ring

/-! The witnesses: the field `point ↦ point` of two coordinates at `0`, with `ε = decay = 1`. -/

example := scaleMap_update (derivative := .id ℝ (Fin 2 → ℝ)) (decay := 1) (scale := 1)
  (fun _ => one_pos) 1 1
example := inner_stretchMap_self (field := fun point : Fin 2 → ℝ => point) (decay := 1)
  (center := 0) one_pos 1
example := norm_stretchMap_le (derivative := .id ℝ (Fin 2 → ℝ)) (scale := 1) one_pos zero_le_one
  (by simp) le_rfl 0

end Transformer.Grokking.Protocol.AdamConvergence
