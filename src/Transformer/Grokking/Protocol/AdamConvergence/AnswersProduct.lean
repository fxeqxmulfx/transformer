module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersDual
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersResidual

/-!
# The second-order form of the squared loss when only one factor has a kernel

Source: `review/flat_spectrum.md`, items WD10, WD17 and WD20. For the squared loss over `Ω` the form
of the loss along `(A, B)` is `2 ⟨G, A Bᴴ⟩ + ‖A Vᴴ + U Bᴴ‖²_Ω` (`sum_fderiv_pairField_mask_mul`).

When the width exceeds the number `n` of columns of the product, `V z = 0` for a unit vector `z`
(`exists_unit_mulVec_eq_zero_of_wide`). With weight decay, `G V = -ρ U` then gives `U z = 0`. For
AdamW it gives `U z = -(R U) z` with the residual `R`, which is small and not zero. Along
`(-(1 / total) G y zᴴ, y zᴴ)` with a unit vector `y` the form is at most
`-‖G y‖² / total + ‖U z‖² + total`, where `total = weight + margin`. So a form that is at least
`-margin |d|²` has

`‖G y‖² ≤ total · (total + ‖U z‖²)` (`frobeniusSq_mul_le_of_curvature`).

The scale `1 / total` of the first factor is what makes the bound proportional to `total`: equal
scales give only `‖G y‖ ≤ total + ‖U z‖² / 2`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {eps decay weight margin : ℝ}

/-- **The second-order form of the squared loss on the factors**, along every direction `(A, B)`:
`2 ⟨G, A Bᴴ⟩ + ‖A Vᴴ + U Bᴴ‖²_Ω` with `G = P_Ω (U Vᴴ - K)`. -/
theorem sum_fderiv_pairField_mask_mul (Ω : Set (m × n)) (K : Matrix m n ℂ) (U A : Matrix m k ℂ)
    (V B : Matrix n k ℂ) :
    ∑ q, fderiv ℝ (pairField fun X => mask Ω (X - K)) (pairCoords U V) (pairCoords A B) q *
        pairCoords A B q =
      2 * pairing (mask Ω (U * Vᴴ - K)) (A * Bᴴ) + frobeniusSq (mask Ω (A * Vᴴ + U * Bᴴ)) := by
  set field := pairField (k := k) fun X => mask Ω (X - K)
  set first := A * Vᴴ + U * Bᴴ
  have line : HasDerivAt (fun time : ℝ => pairCoords U V + time • pairCoords A B)
      (pairCoords A B) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (pairCoords A B)).const_add (pairCoords U V)
  have along : HasDerivAt (fun time : ℝ => field (pairCoords U V + time • pairCoords A B))
      (fderiv ℝ field (pairCoords U V) (pairCoords A B)) 0 := by
    have base : HasFDerivAt field (fderiv ℝ field (pairCoords U V))
        (pairCoords U V + (0 : ℝ) • pairCoords A B) := by
      simpa using ((contDiff_pairField_mask_sub (order := 1) Ω K).differentiable one_ne_zero
        (pairCoords U V)).hasFDerivAt
    exact base.comp_hasDerivAt 0 line
  have paired : HasDerivAt (fun time : ℝ => ∑ q,
      field (pairCoords U V + time • pairCoords A B) q * pairCoords A B q)
      (∑ q, fderiv ℝ field (pairCoords U V) (pairCoords A B) q * pairCoords A B q) 0 :=
    HasDerivAt.fun_sum fun q _ => ((hasDerivAt_pi.1 along) q).mul_const _
  have value : (fun time : ℝ => ∑ q,
      field (pairCoords U V + time • pairCoords A B) q * pairCoords A B q) = fun time =>
        pairing (mask Ω (U * Vᴴ - K)) first + time * (2 * pairing (mask Ω (U * Vᴴ - K)) (A * Bᴴ) +
          frobeniusSq (mask Ω first)) + time ^ 2 * (2 * pairing (mask Ω first) (A * Bᴴ) +
            pairing (mask Ω (A * Bᴴ)) first) + time ^ 3 * (2 * pairing (mask Ω (A * Bᴴ)) (A * Bᴴ)) := by
    funext time
    have gradient : mask Ω ((U + time • A) * (V + time • B)ᴴ - K) =
        mask Ω (U * Vᴴ - K) + time • mask Ω first + time ^ 2 • mask Ω (A * Bᴴ) := by
      rw [add_smul_mul_conjTranspose]
      ext row column
      simp only [mask, of_apply, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, first]
      split_ifs
      · simp only [Complex.real_smul]
        push_cast
        ring
      · simp
    have direction : A * (V + time • B)ᴴ + (U + time • A) * Bᴴ = first + (2 * time) • (A * Bᴴ) := by
      rw [conjTranspose_add, conjTranspose_smul, star_trivial, Matrix.mul_add, Matrix.add_mul,
        Matrix.mul_smul, Matrix.smul_mul, two_mul, add_smul]
      simp only [first]
      abel
    have moved : ∑ q, field (pairCoords U V + time • pairCoords A B) q * pairCoords A B q =
        pairing (mask Ω ((U + time • A) * (V + time • B)ᴴ - K))
          (A * (V + time • B)ᴴ + (U + time • A) * Bᴴ) := by
      simp only [field]
      rw [← pairCoords_add_smul, pairField_pairCoords, sum_pairCoords_mul, pairing_mul_right,
        pairing_mul_left, conjTranspose_conjTranspose, pairing_comm (U + time • A),
        pairing_mul_right, pairing_add_right]
    have square : pairing (mask Ω first) first = frobeniusSq (mask Ω first) := by
      rw [pairing_mask_left, pairing_self]
    rw [moved, gradient, direction]
    simp only [pairing_add_left, pairing_add_right, pairing_smul_left, pairing_smul_right, square]
    ring
  have limit (constant slope second third : ℝ) : HasDerivAt (fun time : ℝ =>
      constant + time * slope + time ^ 2 * second + time ^ 3 * third) slope 0 := by
    simpa using ((((hasDerivAt_id (0 : ℝ)).fun_mul (hasDerivAt_const _ slope)).const_add
      constant).fun_add (((hasDerivAt_id (0 : ℝ)).fun_pow 2).fun_mul (hasDerivAt_const _ second))).fun_add
        (((hasDerivAt_id (0 : ℝ)).fun_pow 3).fun_mul (hasDerivAt_const _ third))
  rw [value] at paired
  exact paired.unique (limit _ _ _ _)

/-- **A factor with more columns than rows sends a unit vector to zero.** -/
theorem exists_unit_mul_eq_zero (wide : Fintype.card n < Fintype.card k) (V : Matrix n k ℂ) :
    ∃ z : Matrix k Unit ℂ, V * z = 0 ∧ frobeniusSq z = 1 := by
  obtain ⟨z, -, kernel, unit⟩ := exists_unit_mulVec_eq_zero (m := Fin 0) (by simpa using wide) 0 V
  refine ⟨of fun row _ => z row, ?_, by simpa [frobeniusSq] using unit⟩
  ext row column
  exact congrFun kernel row

/-- The squared entries of a column times a row. -/
lemma frobeniusSq_column_mul (left : Matrix m Unit ℂ) (right : Matrix k Unit ℂ) :
    frobeniusSq (left * rightᴴ) = frobeniusSq left * frobeniusSq right := by
  simp only [frobeniusSq, Matrix.mul_apply, conjTranspose_apply, Finset.univ_unique,
    Finset.sum_singleton, norm_mul, norm_star, mul_pow, Finset.sum_mul_sum]

/-- **The second-order form bounds the gradient when one factor has a kernel**
(`review/flat_spectrum.md`, items WD10 and WD20): let `V z = 0` for a unit vector `z`. If the form
of the squared loss with the penalty of AdamW is at least `-margin · |d|²` and its weights are at most
`weight`, then `‖G y‖² ≤ (weight + margin) (weight + margin + ‖U z‖²)` for every unit vector `y`. -/
theorem frobeniusSq_mul_le_of_curvature (Ω : Set (m × n)) (K : Matrix m n ℂ) {U : Matrix m k ℂ}
    {V : Matrix n k ℂ} {z : Matrix k Unit ℂ} (kernel : V * z = 0) (unit : frobeniusSq z = 1)
    (total_pos : 0 < weight + margin)
    (weights : ∀ q, decay * ((|pairField (fun X => mask Ω (X - K)) (pairCoords U V) q| + eps) ^ 2 /
      eps) ≤ weight)
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V) direction)
    {y : Matrix n Unit ℂ} (y_unit : frobeniusSq y = 1) :
    frobeniusSq (mask Ω (U * Vᴴ - K) * y) ≤
      (weight + margin) * (weight + margin + frobeniusSq (U * z)) := by
  set slope := mask Ω (U * Vᴴ - K)
  set total := weight + margin with total_def
  set A : Matrix m k ℂ := (-total⁻¹) • (slope * y * zᴴ)
  set B : Matrix n k ℂ := y * zᴴ
  have first : A * Vᴴ = 0 := by
    rw [Matrix.smul_mul, Matrix.mul_assoc, ← conjTranspose_mul, kernel, conjTranspose_zero,
      Matrix.mul_zero, smul_zero]
  have second : U * Bᴴ = U * z * yᴴ := by
    rw [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]
  have length : zᴴ * z = 1 := by
    ext row column
    rw [Matrix.mul_apply, Matrix.one_apply_eq]
    simp only [conjTranspose_apply, Complex.star_def, Complex.conj_mul']
    simp only [frobeniusSq, Finset.univ_unique, Finset.sum_singleton] at unit
    exact_mod_cast unit
  have product : A * Bᴴ = (-total⁻¹) • (slope * y * yᴴ) := by
    rw [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.smul_mul, Matrix.mul_assoc _ zᴴ,
      ← Matrix.mul_assoc zᴴ, length, Matrix.one_mul]
  have squares : ∑ q, pairCoords A B q ^ 2 = total⁻¹ ^ 2 * frobeniusSq (slope * y) + 1 := by
    simp_rw [sq (pairCoords _ _ _)]
    rw [sum_pairCoords_mul, pairing_self, pairing_self, frobeniusSq_smul, frobeniusSq_column_mul,
      frobeniusSq_column_mul, unit, y_unit, neg_sq, mul_one, mul_one]
  have form := curved (pairCoords A B)
  rw [penalizedCurvature, sum_fderiv_pairField_mask_mul, first, second, zero_add, product,
    pairing_smul_right, ← pairing_mul_right, pairing_self] at form
  have weighted : decay * ∑ q, (|pairField (fun X => mask Ω (X - K)) (pairCoords U V) q| + eps) ^ 2 /
      eps * pairCoords A B q ^ 2 ≤ weight * ∑ q, pairCoords A B q ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_le_sum fun q _ => ?_
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right (weights q) (sq_nonneg _)
  have moved : frobeniusSq (mask Ω (U * z * yᴴ)) ≤ frobeniusSq (U * z) := by
    refine (frobeniusSq_mask_le Ω _).trans_eq ?_
    rw [frobeniusSq_column_mul, y_unit, mul_one]
  have combined : total⁻¹ * frobeniusSq (slope * y) ≤ total + frobeniusSq (U * z) := by
    have cancel : total * (total⁻¹ ^ 2 * frobeniusSq (slope * y) + 1) =
        total⁻¹ * frobeniusSq (slope * y) + total := by
      field_simp
    rw [squares] at form weighted
    rw [total_def] at cancel
    linarith
  rwa [inv_mul_le_iff₀ total_pos] at combined

/-! The witnesses: `1 × 1` factors of width `3` at zero, with the kernel `0`. -/

example := sum_fderiv_pairField_mask_mul (Set.univ : Set (Fin 1 × Fin 1)) 1
  (1 : Matrix (Fin 1) (Fin 1) ℂ) 1 1 1

example := exists_unit_mul_eq_zero (n := Fin 1) (k := Fin 3) (by simp) 0

/-- The form at the zero factors for the kernel `0` is `|d|²`. -/
lemma curvature_mask_zero (direction : (Fin 1 × Fin 3 ⊕ Fin 1 × Fin 3) × Bool → ℝ) :
    -0 * ∑ q, direction q ^ 2 ≤ penalizedCurvature (pairField fun X : Matrix (Fin 1) (Fin 1) ℂ =>
      mask Set.univ (X - 0)) 1 1 (pairCoords (0 : Matrix (Fin 1) (Fin 3) ℂ) 0) direction := by
  obtain ⟨A, B, rfl⟩ : ∃ A B, pairCoords A B = direction := ⟨_, _, pairCoords_coords direction⟩
  have flat : mask (Set.univ : Set (Fin 1 × Fin 1)) (0 : Matrix (Fin 1) (Fin 1) ℂ) = 0 := by
    ext
    simp [mask]
  rw [penalizedCurvature, sum_fderiv_pairField_mask_mul]
  simp only [Matrix.zero_mul, conjTranspose_zero, Matrix.mul_zero, sub_zero, add_zero, flat,
    pairing_zero_left, neg_zero, zero_mul, mul_zero, zero_add]
  have := frobeniusSq_nonneg (0 : Matrix (Fin 1) (Fin 1) ℂ)
  positivity

example := frobeniusSq_mul_le_of_curvature (eps := 1) (decay := 1) (weight := 1) (margin := 0)
  Set.univ (0 : Matrix (Fin 1) (Fin 1) ℂ) (U := 0) (V := 0)
  (z := of fun row _ => if row = 0 then 1 else 0) (by simp)
  (by simp [frobeniusSq, Fin.sum_univ_succ]) (by norm_num)
  (by simp [pairField_pairCoords, pairCoords, reIm, mask]) curvature_mask_zero (y := of fun _ _ => 1)
  (by simp [frobeniusSq])

end Transformer.Grokking.Protocol.AdamConvergence
