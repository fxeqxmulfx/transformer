module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersDual

/-!
# Directions of a wide factorization that cost little

Source: `review/flat_spectrum.md`, items WD10 and WD20, for the directions `(a zᴴ, b zᴴ)` with
`U z = V z = 0`. The statements are not there.

When the width `k` exceeds `m + n`, the factors have a common kernel of dimension at least
`k - m - n`. Over an orthonormal basis of it the squares of one coordinate have a sum of at most
`1`, so for any costs of the columns some unit vector of the kernel pays at most their sum over
`k - m - n` (`exists_unit_mulVec_eq_zero_cost_le`). `sum_mul_sq_pairCoords_le` writes the weighted
squares of a direction `(a zᴴ, b zᴴ)` as such a cost, and `neg_pairing_le_mul_nuclearNorm` passes
from rank-one matrices to all of them.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]

/-- **A cheap unit vector in the common kernel of two factors**: for costs `cost j ≥ 0` of the
columns some unit vector `z` with `U z = V z = 0` has
`(k - m - n) ∑ cost j |z j|² ≤ ∑ cost j`. -/
theorem exists_unit_mulVec_eq_zero_cost_le
    (wide : Fintype.card m + Fintype.card n < Fintype.card k) (U : Matrix m k ℂ) (V : Matrix n k ℂ)
    {cost : k → ℝ} (cost_nonneg : ∀ column, 0 ≤ cost column) :
    ∃ z : k → ℂ, U *ᵥ z = 0 ∧ V *ᵥ z = 0 ∧ ∑ j, ‖z j‖ ^ 2 = 1 ∧
      ((Fintype.card k : ℝ) - Fintype.card m - Fintype.card n) * ∑ j, cost j * ‖z j‖ ^ 2 ≤
        ∑ j, cost j := by
  classical
  let through : EuclideanSpace ℂ k →ₗ[ℂ] (m ⊕ n → ℂ) :=
    (stack U V).mulVecLin ∘ₗ (WithLp.linearEquiv 2 ℂ (k → ℂ)).toLinearMap
  have dimension := LinearMap.finrank_range_add_finrank_ker through
  have image := Submodule.finrank_le (LinearMap.range through)
  rw [finrank_euclideanSpace] at dimension
  rw [Module.finrank_fintype_fun_eq_card, Fintype.card_sum] at image
  have room : (Fintype.card k : ℝ) - Fintype.card m - Fintype.card n ≤
      Module.finrank ℂ (LinearMap.ker through) := by
    have : Fintype.card k ≤ Module.finrank ℂ (LinearMap.ker through) +
        (Fintype.card m + Fintype.card n) := by omega
    have := (Nat.cast_le (α := ℝ)).2 this
    push_cast at this
    linarith
  let basis := stdOrthonormalBasis ℂ (LinearMap.ker through)
  have orthonormal : Orthonormal ℂ fun index => (basis index : EuclideanSpace ℂ k) :=
    basis.orthonormal.comp_linearIsometry (LinearMap.ker through).subtypeₗᵢ
  have coordinate (column : k) : ∑ index, ‖(basis index : EuclideanSpace ℂ k) column‖ ^ 2 ≤ 1 := by
    have bessel := orthonormal.sum_inner_products_le (s := Finset.univ)
      (EuclideanSpace.single column (1 : ℂ))
    simpa [EuclideanSpace.inner_single_right] using bessel
  have total : ∑ index, ∑ j, cost j * ‖(basis index : EuclideanSpace ℂ k) j‖ ^ 2 ≤ ∑ j, cost j := by
    rw [Finset.sum_comm]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [← Finset.mul_sum]
    exact mul_le_of_le_one_right (cost_nonneg j) (coordinate j)
  have positive : 0 < Module.finrank ℂ (LinearMap.ker through) := by omega
  obtain ⟨index, cheap⟩ : ∃ index, ((Fintype.card k : ℝ) - Fintype.card m - Fintype.card n) *
      ∑ j, cost j * ‖(basis index : EuclideanSpace ℂ k) j‖ ^ 2 ≤ ∑ j, cost j := by
    by_contra! dear
    have inhabited :
        (Finset.univ : Finset (Fin (Module.finrank ℂ (LinearMap.ker through)))).Nonempty :=
      ⟨⟨0, positive⟩, Finset.mem_univ _⟩
    have strict := Finset.sum_lt_sum_of_nonempty inhabited fun index _ => dear index
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum]
      at strict
    have sum_nonneg : 0 ≤ ∑ j, cost j := Finset.sum_nonneg fun j _ => cost_nonneg j
    have costs_nonneg : 0 ≤ ∑ index, ∑ j, cost j * ‖(basis index : EuclideanSpace ℂ k) j‖ ^ 2 :=
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun j _ =>
        mul_nonneg (cost_nonneg j) (sq_nonneg _)
    linarith [mul_le_mul_of_nonneg_right room costs_nonneg,
      mul_le_mul_of_nonneg_left total (Nat.cast_nonneg (α := ℝ)
        (Module.finrank ℂ (LinearMap.ker through)))]
  have member : stack U V *ᵥ WithLp.ofLp (basis index : EuclideanSpace ℂ k) = 0 :=
    (basis index).2
  rw [stack, fromRows_mulVec] at member
  refine ⟨WithLp.ofLp (basis index : EuclideanSpace ℂ k),
    funext fun i => congrFun member (Sum.inl i),
    funext fun j => congrFun member (Sum.inr j), ?_, cheap⟩
  have unit := orthonormal.1 index
  rw [EuclideanSpace.norm_eq, Real.sqrt_eq_one] at unit
  exact unit

/-- The weighted squares of a direction `(a zᴴ, b zᴴ)` in terms of the costs of the columns. -/
lemma sum_mul_sq_pairCoords_le {weight : (m × k ⊕ n × k) × Bool → ℝ}
    (weight_nonneg : ∀ q, 0 ≤ weight q) (left : m → ℂ) (right : n → ℂ) (z : k → ℂ) :
    ∑ q, weight q * pairCoords (vecMulVec left (star z)) (vecMulVec right (star z)) q ^ 2 ≤
      ∑ j, (∑ i, ‖left i‖ ^ 2 * ∑ part, weight (Sum.inl (i, j), part) +
        ∑ l, ‖right l‖ ^ 2 * ∑ part, weight (Sum.inr (l, j), part)) * ‖z j‖ ^ 2 := by
  have part_le (value : ℂ) (part : Bool) : reIm value part ^ 2 ≤ ‖value‖ ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_apply]
    cases part <;> simp only [reIm, Bool.cond_true, Bool.cond_false] <;>
      nlinarith [sq_nonneg value.re, sq_nonneg value.im]
  have entry (value : ℂ) (j : k) (part : Bool) :
      reIm (value * star (z j)) part ^ 2 ≤ ‖value‖ ^ 2 * ‖z j‖ ^ 2 := by
    refine (part_le _ part).trans_eq ?_
    rw [norm_mul, norm_star, mul_pow]
  rw [Fintype.sum_prod_type, Fintype.sum_sum_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
  rw [Finset.sum_comm (γ := m), Finset.sum_comm (γ := n), ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [add_mul, Finset.sum_mul, Finset.sum_mul]
  refine add_le_add (Finset.sum_le_sum fun i _ => ?_) (Finset.sum_le_sum fun l _ => ?_)
  · rw [mul_right_comm, Finset.mul_sum]
    refine Finset.sum_le_sum fun part _ => ?_
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right (entry (left i) j part) (weight_nonneg _)
  · rw [mul_right_comm, Finset.mul_sum]
    refine Finset.sum_le_sum fun part _ => ?_
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right (entry (right l) j part) (weight_nonneg _)

/-- A bound on all rank-one matrices is a bound by the nuclear norm: sum it over the columns of the
least factorization. -/
lemma neg_pairing_le_mul_nuclearNorm [DecidableEq n] {gradient : Matrix m n ℂ} {slope : ℝ}
    (bound : ∀ (left : m → ℂ) (right : n → ℂ),
      -(2 * pairing gradient (vecMulVec left (star right))) ≤
        slope * (∑ i, ‖left i‖ ^ 2 + ∑ j, ‖right j‖ ^ 2)) (other : Matrix m n ℂ) :
    -pairing gradient other ≤ slope * nuclearNorm other := by
  obtain ⟨width, A, B, rfl, optimal⟩ := (nuclearNorm_isLeast other).1
  have total := Finset.sum_le_sum fun index (_ : index ∈ Finset.univ) =>
    bound (A.col index) (B.col index)
  have split : A * Bᴴ = ∑ index, vecMulVec (A.col index) (star (B.col index)) := by
    ext i j
    simp [Matrix.mul_apply, Matrix.sum_apply, vecMulVec_apply]
  have paired : pairing gradient (A * Bᴴ) =
      ∑ index, pairing gradient (vecMulVec (A.col index) (star (B.col index))) := by
    rw [split]
    simp only [pairing, Matrix.mul_sum, trace_sum, Complex.re_sum]
  have firstSquares : ∑ index, ∑ i, ‖A.col index i‖ ^ 2 = frobeniusSq A := Finset.sum_comm
  have secondSquares : ∑ index, ∑ j, ‖B.col index j‖ ^ 2 = frobeniusSq B := Finset.sum_comm
  rw [Finset.sum_neg_distrib, ← Finset.mul_sum, ← paired, ← Finset.mul_sum,
    Finset.sum_add_distrib, firstSquares, secondSquares] at total
  rw [optimal]
  linarith

/-! The witnesses: factors of width `3` with the common kernel `(0, 0, 1)` and the costs `1`, `2`
and `3`; the weight `1` on `1 × 1` factors; the matrix `-1`, for which
`2 Re (a conj b) ≤ |a|² + |b|²`. -/

example := exists_unit_mulVec_eq_zero_cost_le (m := Fin 1) (n := Fin 1) (by simp) !![1, 0, 0]
  !![0, 1, 0] (cost := ![1, 2, 3]) fun column => by fin_cases column <;> simp

example := sum_mul_sq_pairCoords_le (m := Fin 1) (n := Fin 1) (k := Fin 3) (weight := fun _ => 1)
  (fun _ => zero_le_one) 1 1 1

example := neg_pairing_le_mul_nuclearNorm (gradient := (-1 : Matrix (Fin 1) (Fin 1) ℂ)) (slope := 1)
  (fun left right => by
    have := sq_nonneg ((left 0).re - (right 0).re)
    have := sq_nonneg ((left 0).im - (right 0).im)
    simp only [pairing_eq_sum, Finset.univ_unique, Finset.sum_singleton, Fin.default_eq_zero,
      Matrix.neg_apply, Matrix.one_apply_eq, vecMulVec_apply, Pi.star_apply, Complex.sq_norm,
      Complex.normSq_apply, Complex.neg_re, Complex.neg_im, Complex.one_re, Complex.one_im,
      Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im]
    linarith) 1

end Transformer.Grokking.Protocol.AdamConvergence
