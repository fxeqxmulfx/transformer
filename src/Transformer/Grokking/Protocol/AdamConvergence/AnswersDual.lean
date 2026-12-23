module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersCurvature

/-!
# The second-order form of AdamW bounds the gradient beyond the width `m + n`

Source: `review/flat_spectrum.md`, items WD10, WD17 and WD20. When the width exceeds `m + n`,
the factors `(U, V)` send a common unit vector `z` to zero (`exists_unit_mulVec_eq_zero`). Along
`(a zᴴ, b zᴴ)` the product moves by `t² a bᴴ`, so a second-order form that is at least
`-margin · |d|²` gives `-2 Re aᴴ G b ≤ (weight + margin) (|a|² + |b|²)`, where `weight` bounds the
weights `decay (|g| + ε)² / ε` of the form. Summed over the columns of the optimal factorization
`K = A Bᴴ` of Lemma 1 this is `-⟨G, K⟩ ≤ (weight + margin) ‖K‖_S1`
(`neg_pairing_le_of_curvature`). For gradient descent with weight decay this is the statement
`‖G‖ ≤ λ` of item WD10. The penalty of AdamW is not invariant under rotations of the columns, and
the argument does not use that it is.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {G : Matrix m n ℂ → Matrix m n ℂ}
  {eps decay weight margin : ℝ}

/-- The squared entries of a matrix with proportional rows sum to the product of the sums. -/
lemma frobeniusSq_vecMulVec_star {row : Type*} [Fintype row] (left : row → ℂ) (right : k → ℂ) :
    frobeniusSq (vecMulVec left (star right)) = (∑ i, ‖left i‖ ^ 2) * ∑ j, ‖right j‖ ^ 2 := by
  simp only [frobeniusSq, vecMulVec_apply, Pi.star_apply, norm_mul, norm_star, mul_pow,
    Finset.sum_mul_sum]

/-- **A factorization wider than `m + n` has a unit vector that both factors send to zero.** -/
theorem exists_unit_mulVec_eq_zero (wide : Fintype.card m + Fintype.card n < Fintype.card k)
    (U : Matrix m k ℂ) (V : Matrix n k ℂ) :
    ∃ z : k → ℂ, U *ᵥ z = 0 ∧ V *ᵥ z = 0 ∧ ∑ j, ‖z j‖ ^ 2 = 1 := by
  obtain ⟨z, kernel, nonzero⟩ : ∃ z : k → ℂ, (stack U V).mulVecLin z = 0 ∧ z ≠ 0 := by
    have notInjective : ¬ Function.Injective (stack U V).mulVecLin := fun injective => by
      have := LinearMap.finrank_le_finrank_of_injective injective
      simp only [Module.finrank_fintype_fun_eq_card, Fintype.card_sum] at this
      omega
    by_contra! none
    exact notInjective ((injective_iff_map_eq_zero _).2 fun z zero => none z zero)
  rw [mulVecLin_apply, stack, fromRows_mulVec] at kernel
  have left : U *ᵥ z = 0 := funext fun i => congrFun kernel (Sum.inl i)
  have right : V *ᵥ z = 0 := funext fun j => congrFun kernel (Sum.inr j)
  have positive : 0 < ∑ j, ‖z j‖ ^ 2 := by
    refine lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => sq_nonneg _) fun zero => nonzero ?_
    funext j
    have := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).1 zero.symm j
      (Finset.mem_univ j)
    simpa using this
  refine ⟨(((√(∑ j, ‖z j‖ ^ 2))⁻¹ : ℝ) : ℂ) • z, by rw [mulVec_smul, left, smul_zero],
    by rw [mulVec_smul, right, smul_zero], ?_⟩
  simp only [Pi.smul_apply, smul_eq_mul, norm_mul, mul_pow, ← Finset.mul_sum, Complex.norm_real,
    Real.norm_eq_abs, sq_abs, inv_pow, Real.sq_sqrt positive.le]
  exact inv_mul_cancel₀ positive.ne'

/-- **The second-order form bounds the gradient** (`review/flat_spectrum.md`, items WD10 and
WD20): at factors `(U, V)` that send a unit vector to zero, if the form is at least
`-margin · |d|²` and its weights are at most `weight`, then
`-⟨G(U Vᴴ), K⟩ ≤ (weight + margin) ‖K‖_S1` for every matrix `K`. -/
theorem neg_pairing_le_of_curvature [DecidableEq n] (continuous : Continuous G)
    {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (smooth : DifferentiableAt ℝ (pairField G) (pairCoords U V)) {z : k → ℂ}
    (left : U *ᵥ z = 0) (right : V *ᵥ z = 0) (unit : ∑ j, ‖z j‖ ^ 2 = 1)
    (weights : ∀ q, decay * ((|pairField G (pairCoords U V) q| + eps) ^ 2 / eps) ≤ weight)
    (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤
      penalizedCurvature (pairField G) eps decay (pairCoords U V) direction)
    (K : Matrix m n ℂ) :
    -pairing (G (U * Vᴴ)) K ≤ (weight + margin) * nuclearNorm K := by
  obtain ⟨width, A, B, rfl, optimal⟩ := (nuclearNorm_isLeast K).1
  have column (index : Fin width) :
      -(2 * pairing (G (U * Vᴴ)) (vecMulVec (A.col index) (star (B.col index)))) ≤
        (weight + margin) * (∑ i, ‖A i index‖ ^ 2 + ∑ j, ‖B j index‖ ^ 2) := by
    have first : vecMulVec (A.col index) (star z) * Vᴴ = 0 := by
      rw [vecMulVec_mul, ← star_mulVec, right, star_zero, vecMulVec_zero]
    have second : U * (vecMulVec (B.col index) (star z))ᴴ = 0 := by
      rw [conjTranspose_vecMulVec, star_star, mul_vecMulVec, left, zero_vecMulVec]
    have product : vecMulVec (A.col index) (star z) * (vecMulVec (B.col index) (star z))ᴴ =
        vecMulVec (A.col index) (star (B.col index)) := by
      have length : star z ⬝ᵥ z = 1 := by
        rw [dotProduct]
        simp only [Pi.star_apply, Complex.star_def, Complex.conj_mul']
        exact_mod_cast unit
      rw [conjTranspose_vecMulVec, star_star, vecMulVec_mul_vecMulVec, length, one_smul]
    have form := curved (pairCoords (vecMulVec (A.col index) (star z))
      (vecMulVec (B.col index) (star z)))
    rw [penalizedCurvature, sum_fderiv_pairField_mul continuous smooth first second, product]
      at form
    have squares : ∑ q, pairCoords (vecMulVec (A.col index) (star z))
        (vecMulVec (B.col index) (star z)) q ^ 2 =
        ∑ i, ‖A i index‖ ^ 2 + ∑ j, ‖B j index‖ ^ 2 := by
      simp_rw [sq (pairCoords _ _ _)]
      rw [sum_pairCoords_mul, pairing_self, pairing_self, frobeniusSq_vecMulVec_star,
        frobeniusSq_vecMulVec_star, unit, mul_one, mul_one]
      rfl
    have weighted : decay * ∑ q, (|pairField G (pairCoords U V) q| + eps) ^ 2 / eps *
        pairCoords (vecMulVec (A.col index) (star z)) (vecMulVec (B.col index) (star z)) q ^ 2 ≤
        weight * ∑ q, pairCoords (vecMulVec (A.col index) (star z))
          (vecMulVec (B.col index) (star z)) q ^ 2 := by
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_le_sum fun q _ => ?_
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (weights q) (sq_nonneg _)
    rw [squares] at form weighted
    linarith
  have total := Finset.sum_le_sum fun index (_ : index ∈ Finset.univ) => column index
  have split : A * Bᴴ = ∑ index, vecMulVec (A.col index) (star (B.col index)) := by
    ext i j
    simp [Matrix.mul_apply, Matrix.sum_apply, vecMulVec_apply]
  have paired : pairing (G (U * Vᴴ)) (A * Bᴴ) =
      ∑ index, pairing (G (U * Vᴴ)) (vecMulVec (A.col index) (star (B.col index))) := by
    rw [split]
    simp only [pairing, Matrix.mul_sum, trace_sum, Complex.re_sum]
  have firstSquares : ∑ index, ∑ i, ‖A i index‖ ^ 2 = frobeniusSq A := Finset.sum_comm
  have secondSquares : ∑ index, ∑ j, ‖B j index‖ ^ 2 = frobeniusSq B := Finset.sum_comm
  rw [Finset.sum_neg_distrib, ← Finset.mul_sum, ← paired, ← Finset.mul_sum,
    Finset.sum_add_distrib, firstSquares, secondSquares] at total
  rw [optimal]
  linarith

/-! The witnesses: `1 × 1` factors of width `3`, and the zero field, whose form is
`decay ε · |d|²`. -/

example := exists_unit_mulVec_eq_zero (m := Fin 1) (n := Fin 1) (k := Fin 3) (by simp) 0 0

example := frobeniusSq_vecMulVec_star (![1] : Fin 1 → ℂ) (![1] : Fin 1 → ℂ)

/-- The zero field on `1 × 1` factors of width `3`: every coordinate of the field is `0`. -/
lemma pairField_zero : pairField (k := Fin 3) (fun _ : Matrix (Fin 1) (Fin 1) ℂ => 0) = 0 := by
  funext point ⟨entry, part⟩
  rcases entry with _ | _ <;> cases part <;> simp [pairField, pairCoords, reIm]

lemma curvature_pairField_zero (direction : (Fin 1 × Fin 3 ⊕ Fin 1 × Fin 3) × Bool → ℝ) :
    -0 * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField (k := Fin 3) fun _ : Matrix (Fin 1) (Fin 1) ℂ => 0) 1 1 (pairCoords 0 0)
      direction := by
  rw [pairField_zero, penalizedCurvature, neg_zero, zero_mul]
  have flat : fderiv ℝ (0 : ((Fin 1 × Fin 3 ⊕ Fin 1 × Fin 3) × Bool → ℝ) →
      (Fin 1 × Fin 3 ⊕ Fin 1 × Fin 3) × Bool → ℝ) (pairCoords 0 0) = 0 := (hasFDerivAt_const _ _).fderiv
  simp only [flat, _root_.zero_apply, Pi.zero_apply, zero_mul, Finset.sum_const_zero, zero_add]
  positivity

example := neg_pairing_le_of_curvature (m := Fin 1) (n := Fin 1) (k := Fin 3) (eps := 1)
  (decay := 1) (weight := 1) (G := fun _ => 0) continuous_const (U := 0) (V := 0)
  (by rw [pairField_zero]; exact differentiableAt_const _) (z := ![1, 0, 0]) (by simp) (by simp)
  (by simp [Fin.sum_univ_succ]) (by simp [pairField_zero]) curvature_pairField_zero 1

end Transformer.Grokking.Protocol.AdamConvergence
