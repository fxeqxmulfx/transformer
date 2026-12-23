module

public import Transformer.TwoBases.SelfFound.SizePairing
public import Transformer.TwoBases.SelfFound.SizeThree

/-!
# A layer of product units as a product of three matrices

Source: the question whether weight decay makes product units find their bases by themselves. The
weight decay adds squares: a unit costs `size left² + size right² + size out²`. A layer of product
units is a product of three matrices, `(left j / size left_j · right j) · diag (size left_j) · out`,
and the squared norms of the three sum to at most the weight decay.

* `weightDecay` is the sum of the squares of all weights of a layer.
* `unitTable` is the matrix that a layer of product units applies to a function of its answers. The
  two inputs and the answer may range over any finite sets.
* `unitTable_eq_mul`, `frobeniusSq_units_le`: a layer of product units is such a product, and
  the squared norms sum to at most its weight decay, so that `volume_three_le` applies.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

variable {A B C k : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype k]

/-- The weight decay of a layer of product units: the sum of the squares of its weights. -/
noncomputable def weightDecay (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) : ℝ :=
  ∑ j, (size (left j) ^ 2 + size (right j) ^ 2 + size (out j) ^ 2)

/-- The table that a layer of product units writes: a row for each pair of inputs, a column for
each answer. -/
def unitTable (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) : Matrix (A × B) C ℂ :=
  Matrix.of fun inputs answer => ∑ j, left j inputs.1 * right j inputs.2 * out j answer

variable [DecidableEq k]

/-- The products of the two inputs, with the size of `left` taken out. -/
noncomputable def unitProducts (left : k → A → ℂ) (right : k → B → ℂ) : Matrix (A × B) k ℂ :=
  Matrix.of fun inputs j => ((size (left j) : ℂ))⁻¹ * (left j inputs.1 * right j inputs.2)

/-- The sizes of `left`, on the diagonal. -/
noncomputable def unitSizes (left : k → A → ℂ) : Matrix k k ℂ :=
  diagonal fun j => (size (left j) : ℂ)

omit [Fintype B] in
/-- The size that was taken out of the products comes back through the diagonal. -/
lemma unitProducts_mul_unitSizes (left : k → A → ℂ) (right : k → B → ℂ) :
    unitProducts left right * unitSizes left =
      Matrix.of fun inputs j => left j inputs.1 * right j inputs.2 := by
  ext inputs j
  simp only [unitProducts, unitSizes, mul_diagonal, of_apply]
  by_cases h : left j = 0
  · simp [h]
  · have : (size (left j) : ℂ) ≠ 0 := by exact_mod_cast size_ne_zero.mpr h
    field_simp

omit [Fintype B] [Fintype C] in
/-- **A layer of product units is a product of three matrices.** -/
lemma unitTable_eq_mul (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) :
    unitTable left right out = unitProducts left right * (unitSizes left * Matrix.of out) := by
  rw [← Matrix.mul_assoc, unitProducts_mul_unitSizes]
  ext inputs answer
  simp [unitTable, Matrix.mul_apply]

/-- The squared norms of the three matrices sum to at most the weight decay. -/
lemma frobeniusSq_units_le (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) :
    frobeniusSq (unitProducts left right) + frobeniusSq (unitSizes left) +
      frobeniusSq (Matrix.of out) ≤ weightDecay left right out := by
  have hproducts : frobeniusSq (unitProducts left right) ≤ ∑ j, size (right j) ^ 2 := by
    rw [frobeniusSq, Finset.sum_comm]
    refine Finset.sum_le_sum fun j _ => ?_
    have h : ∑ inputs : A × B, ‖unitProducts left right inputs j‖ ^ 2 =
        (size (left j) ^ 2)⁻¹ * size (left j) ^ 2 * size (right j) ^ 2 := by
      simp only [unitProducts, of_apply, norm_mul, mul_pow, norm_inv, Complex.norm_real, inv_pow,
        Real.norm_eq_abs, sq_abs, ← Finset.mul_sum, Fintype.sum_prod_type, ← Finset.sum_mul,
        ← size_sq_eq_sum]
      ring
    rw [h]
    exact mul_le_of_le_one_left (sq_nonneg _) (inv_mul_le_one)
  have hsizes : frobeniusSq (unitSizes left) = ∑ j, size (left j) ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_eq_single i (fun j _ hj => by simp [unitSizes, diagonal_apply_ne _ hj.symm])
      (by simp)]
    simp [unitSizes]
  have hout : frobeniusSq (Matrix.of out) = ∑ j, size (out j) ^ 2 :=
    Finset.sum_congr rfl fun j _ => (size_sq_eq_sum (out j)).symm
  rw [weightDecay, Finset.sum_add_distrib, Finset.sum_add_distrib, hsizes, hout]
  linarith

end Transformer.TwoBases.SelfFound
