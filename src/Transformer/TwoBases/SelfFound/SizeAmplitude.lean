module

public import Transformer.TwoBases.SelfFound.SizeLayer

/-!
# Three matrices that waste no weight have an even middle

Source: the question whether weight decay makes product units find their bases by themselves. The
volume bound of `volume_three_le` is an inequality of means, so a layer attains it only when its
weight decay is spread evenly.

* `sizes_of_attained`: the middle matrix of three, when it is diagonal, has entries of one modulus
  only, apart from zeros.
* `unitTable_eq_scaled`, `frobeniusSq_scaled`: a layer of product units is a product of three
  matrices in many ways, one for each choice of the scales between them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

variable {a d A B C k ι : Type*} [Fintype a] [Fintype d] [Fintype A] [Fintype B] [Fintype C]
  [Fintype k] [DecidableEq k] [Fintype ι] [DecidableEq ι] [Nonempty ι]

/-- **A diagonal matrix between two others that wastes no weight** has entries of one modulus only,
apart from zeros. -/
theorem sizes_of_attained {first : Matrix a k ℂ} {sizes : k → ℝ} {third : Matrix k d ℂ}
    {frame : Matrix d ι ℂ} {total : ℝ}
    (independent : Function.Injective
      (first * (diagonal (fun j => (sizes j : ℂ)) * (third * frame))).mulVec)
    (budget : frobeniusSq first + frobeniusSq (diagonal fun j => (sizes j : ℂ)) +
      frobeniusSq third ≤ total)
    (attained : volume frame * ((total / (3 * Fintype.card ι)) ^ 3) ^ Fintype.card ι ≤
      volume (first * (diagonal (fun j => (sizes j : ℂ)) * (third * frame)))) (j : k) :
    sizes j = 0 ∨ sizes j ^ 2 = total / (3 * Fintype.card ι) := by
  obtain ⟨⟨combination, hcombination⟩, -, hgram⟩ :=
    (volume_three_le first _ third independent budget).2 attained
  set middle : Matrix k k ℂ := diagonal fun j => (sizes j : ℂ) with hmiddle
  have hreal : middleᴴ = middle := conjTranspose_diagonal_ofReal sizes
  have h : (middle * middleᴴ)ᴴ * (middle * middleᴴ) =
      ((total / (3 * Fintype.card ι) : ℝ) : ℂ) • (middleᴴᴴ * middleᴴ) := by
    calc _ = combinationᴴ * ((middle * (third * frame))ᴴ * (middle * (third * frame))) *
          combination := by
          rw [hcombination]
          simp only [conjTranspose_mul, Matrix.mul_assoc]
      _ = _ := by
          rw [hgram, hcombination]
          simp only [conjTranspose_mul, Matrix.mul_assoc, Matrix.mul_smul, Matrix.smul_mul]
  rw [hreal, hreal, conjTranspose_mul, hreal, hmiddle] at h
  simp only [diagonal_mul_diagonal] at h
  have hentry := congrFun (congrFun h j) j
  simp only [diagonal_apply_eq, Matrix.smul_apply, smul_eq_mul] at hentry
  by_cases hj : sizes j = 0
  · exact .inl hj
  · refine .inr ?_
    have hentry' : sizes j * sizes j * (sizes j * sizes j) =
        total / (3 * Fintype.card ι) * (sizes j * sizes j) := by exact_mod_cast hentry
    rw [sq]
    exact mul_right_cancel₀ (mul_ne_zero hj hj) hentry'

/-- Two identity matrices around the diagonal matrix `1`. -/
example := sizes_of_attained (first := (1 : Matrix (Fin 2) (Fin 2) ℂ)) (sizes := fun _ => 1)
  (third := 1) (frame := (1 : Matrix (Fin 2) (Fin 2) ℂ)) (total := 6)
  (fun _ _ h => by simpa using h) (by norm_num [frobeniusSq_one])
  (by norm_num [volume]) 0

variable (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ)

omit [Fintype A] [Fintype B] [Fintype C] in
/-- A layer of product units with any choice of scales between its three matrices. -/
lemma unitTable_eq_scaled {outer middle inner : k → ℝ}
    (scales : ∀ j, left j = 0 ∨ right j = 0 ∨ out j = 0 ∨ outer j * middle j * inner j = 1) :
    unitTable left right out =
      (Matrix.of fun inputs j => (outer j : ℂ) * (left j inputs.1 * right j inputs.2)) *
        (diagonal (fun j => (middle j : ℂ)) *
          Matrix.of fun j answer => (inner j : ℂ) * out j answer) := by
  ext inputs answer
  rw [unitTable, of_apply, Matrix.mul_apply]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [diagonal_mul, of_apply, of_apply]
  rcases scales j with h | h | h | h
  · simp [h]
  · simp [h]
  · simp [h]
  · have : (outer j : ℂ) * middle j * inner j = 1 := by exact_mod_cast h
    linear_combination -(left j inputs.1 * right j inputs.2 * out j answer) * this

/-- The squared norms of the three matrices, for any choice of scales. -/
lemma frobeniusSq_scaled (outer middle inner : k → ℝ) :
    frobeniusSq (Matrix.of fun (inputs : A × B) j =>
        (outer j : ℂ) * (left j inputs.1 * right j inputs.2)) +
      frobeniusSq (diagonal fun j => (middle j : ℂ)) +
      frobeniusSq (Matrix.of fun j answer => (inner j : ℂ) * out j answer) =
    ∑ j, (outer j ^ 2 * (size (left j) ^ 2 * size (right j) ^ 2) + middle j ^ 2 +
      inner j ^ 2 * size (out j) ^ 2) := by
  have hmiddle : frobeniusSq (diagonal fun j => (middle j : ℂ)) = ∑ j, middle j ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_eq_single i (fun j _ hj => by simp [diagonal_apply_ne _ hj.symm]) (by simp)]
    simp
  rw [hmiddle, Finset.sum_add_distrib, Finset.sum_add_distrib]
  congr 1
  · congr 1
    rw [frobeniusSq, Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [of_apply, norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs,
      ← Finset.mul_sum, Fintype.sum_prod_type, ← Finset.sum_mul, ← size_sq_eq_sum]
  · refine Finset.sum_congr rfl fun j _ => ?_
    simp only [of_apply, norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs,
      ← Finset.mul_sum, ← size_sq_eq_sum]

end Transformer.TwoBases.SelfFound
