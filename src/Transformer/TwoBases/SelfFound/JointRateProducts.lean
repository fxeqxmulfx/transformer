module

public import Transformer.TwoBases.SelfFound.JointRateStretch
public import Transformer.TwoBases.SelfFound.SizeLayer

/-!
# The products of the two inputs of each unit, and how much they stretch

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is about any layer of
units that multiply a function of one input by a function of another.

* `pairProducts`: the products, one column for each unit.
* `steered`: the same with the first function of each unit divided by its size, so that the sizes of
  the first functions stand apart, on a diagonal (`pairProducts_eq_mul`).
* `isWithin_pairProducts`: the products stretch by at most the stretch of these two parts. When one
  or both functions are exchanged for a direction, the size of the table of the direction takes the
  place of the stretch.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

variable {A B k : Type*} [Fintype A] [Fintype B] [Fintype k] [DecidableEq k]

/-- The products of the two functions of each unit: a row for each pair of inputs. -/
def pairProducts (left : k → A → ℂ) (right : k → B → ℂ) : Matrix (A × B) k ℂ :=
  Matrix.of fun inputs j => left j inputs.1 * right j inputs.2

/-- The size of all functions of a table together. -/
noncomputable def tableSize (table : k → A → ℂ) : ℝ := √(∑ j, size (table j) ^ 2)

omit [DecidableEq k] in
lemma tableSize_sq (table : k → A → ℂ) : tableSize table ^ 2 = ∑ j, size (table j) ^ 2 :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)

omit [DecidableEq k] in
lemma tableSize_nonneg (table : k → A → ℂ) : 0 ≤ tableSize table := Real.sqrt_nonneg _

omit [DecidableEq k] in
lemma frobeniusSq_of (table : k → A → ℂ) :
    frobeniusSq (Matrix.of table) = tableSize table ^ 2 := by
  rw [tableSize_sq]
  exact Finset.sum_congr rfl fun j _ => (size_sq_eq_sum (table j)).symm

omit [DecidableEq k] in
/-- The squared size of the products, unit by unit. -/
lemma frobeniusSq_pairProducts (left : k → A → ℂ) (right : k → B → ℂ) :
    frobeniusSq (pairProducts left right) = ∑ j, size (left j) ^ 2 * size (right j) ^ 2 := by
  rw [frobeniusSq, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [pairProducts, of_apply, norm_mul, mul_pow, Fintype.sum_prod_type, ← Finset.mul_sum,
    ← Finset.sum_mul, ← size_sq_eq_sum]

omit [DecidableEq k] in
/-- The products of tables whose first or second functions are bounded, one by one. -/
lemma frobeniusSq_pairProducts_le {left : k → A → ℂ} {right : k → B → ℂ} {one two : ℝ}
    (bound : (∀ j, size (left j) ^ 2 ≤ one ^ 2) ∧ tableSize right ^ 2 ≤ two ^ 2 ∨
      tableSize left ^ 2 ≤ one ^ 2 ∧ ∀ j, size (right j) ^ 2 ≤ two ^ 2) :
    frobeniusSq (pairProducts left right) ≤ (one * two) ^ 2 := by
  rw [frobeniusSq_pairProducts, mul_pow]
  rcases bound with ⟨each, all⟩ | ⟨all, each⟩
  · refine le_trans (Finset.sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_right (each j) (sq_nonneg _)) ?_
    rw [← Finset.mul_sum, ← tableSize_sq]
    exact mul_le_mul_of_nonneg_left all (sq_nonneg _)
  · refine le_trans (Finset.sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_left (each j) (sq_nonneg _)) ?_
    rw [← Finset.sum_mul, ← tableSize_sq]
    exact mul_le_mul_of_nonneg_right all (sq_nonneg _)

omit [DecidableEq k] in
/-- One function of a table is not larger than all together. -/
lemma size_sq_le_tableSize (table : k → A → ℂ) (j : k) :
    size (table j) ^ 2 ≤ tableSize table ^ 2 := by
  rw [tableSize_sq]
  exact Finset.single_le_sum (f := fun j => size (table j) ^ 2) (fun _ _ => sq_nonneg _)
    (Finset.mem_univ j)

section Steered

variable [Nonempty A]

open scoped Classical in
/-- The function divided by its size, and some function of size `1` if it is zero. -/
noncomputable def unitVector (function : A → ℂ) : A → ℂ :=
  if function = 0 then Pi.single (Classical.arbitrary A) 1 else
    fun x => (size function : ℂ)⁻¹ * function x

lemma size_unitVector (function : A → ℂ) : size (unitVector function) ^ 2 = 1 := by
  classical
  unfold unitVector
  split_ifs with zero
  · rw [size_sq_eq_sum, Finset.sum_eq_single (Classical.arbitrary A)
      (fun other _ differs => by rw [Pi.single_eq_of_ne differs]; simp) (by simp)]
    simp
  · have positive : size function ^ 2 ≠ 0 := pow_ne_zero 2 (size_ne_zero.mpr zero)
    rw [size_sq_eq_sum]
    simp only [norm_mul, mul_pow, norm_inv, Complex.norm_real, Real.norm_eq_abs, inv_pow, sq_abs,
      ← Finset.mul_sum, ← size_sq_eq_sum]
    exact inv_mul_cancel₀ positive

lemma size_mul_unitVector (function : A → ℂ) (x : A) :
    unitVector function x * (size function : ℂ) = function x := by
  classical
  unfold unitVector
  split_ifs with zero
  · simp [zero, size]
  · have : (size function : ℂ) ≠ 0 := by exact_mod_cast size_ne_zero.mpr zero
    field_simp

/-- The products of the two inputs, with the first function of each unit divided by its size. -/
noncomputable def steered (left : k → A → ℂ) (right : k → B → ℂ) : Matrix (A × B) k ℂ :=
  pairProducts (fun j => unitVector (left j)) right

omit [Fintype B] in
/-- The sizes of the first functions stand apart on a diagonal. -/
lemma pairProducts_eq_mul (left : k → A → ℂ) (right : k → B → ℂ) :
    pairProducts left right = steered left right * unitSizes left := by
  ext inputs j
  simp only [steered, pairProducts, unitSizes, mul_diagonal, of_apply]
  rw [mul_right_comm, size_mul_unitVector]

omit [DecidableEq k] in
lemma frobeniusSq_steered (left : k → A → ℂ) (right : k → B → ℂ) :
    frobeniusSq (steered left right) = tableSize right ^ 2 := by
  rw [steered, frobeniusSq_pairProducts, tableSize_sq]
  simp only [size_unitVector, one_mul]

omit [Fintype B] [Nonempty A] in
lemma frobeniusSq_unitSizes (left : k → A → ℂ) :
    frobeniusSq (unitSizes left) = tableSize left ^ 2 := by
  rw [tableSize_sq]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i (fun j _ hj => by simp [unitSizes, diagonal_apply_ne _ hj.symm])
    (by simp)]
  simp [unitSizes]

/-- A column of a matrix is not longer than the matrix can make a vector. -/
lemma column_le_stretch {m : Type*} [Fintype m] (layer : Matrix m k ℂ) (j : k) :
    ∑ i, ‖layer i j‖ ^ 2 ≤ stretch layer ^ 2 := by
  have h := stretch_mulVec layer (Pi.single j 1)
  have one : ∑ i, ‖(Pi.single j 1 : k → ℂ) i‖ ^ 2 = 1 := by
    rw [Finset.sum_eq_single j (fun other _ differs => by rw [Pi.single_eq_of_ne differs]; simp)
      (by simp)]
    simp
  rw [one, mul_one] at h
  simpa using h

omit [Fintype B] [Nonempty A] in
lemma size_left_le (left : k → A → ℂ) (j : k) :
    size (left j) ^ 2 ≤ stretch (unitSizes left) ^ 2 := by
  refine le_trans (le_of_eq ?_) (column_le_stretch (unitSizes left) j)
  rw [Finset.sum_eq_single j (fun i _ hi => by simp [unitSizes, diagonal_apply_ne _ hi])
    (by simp)]
  simp [unitSizes]

lemma size_right_le (left : k → A → ℂ) (right : k → B → ℂ) (j : k) :
    size (right j) ^ 2 ≤ stretch (steered left right) ^ 2 := by
  refine le_trans (le_of_eq ?_) (column_le_stretch (steered left right) j)
  simp only [steered, pairProducts, of_apply, norm_mul, mul_pow, Fintype.sum_prod_type,
    ← Finset.mul_sum, ← Finset.sum_mul, ← size_sq_eq_sum, size_unitVector, one_mul]

/-- **The products of a layer, with some of its functions exchanged for a direction.** Each function
that stays counts with its stretch, each table that is exchanged with its size. -/
theorem isWithin_pairProducts (left change : k → A → ℂ) (right turn : k → B → ℂ)
    (first second : Prop) [Decidable first] [Decidable second] :
    IsWithin (pairProducts (if first then change else left) (if second then turn else right))
      ((if first then tableSize change else stretch (unitSizes left)) *
        if second then tableSize turn else stretch (steered left right)) (first ∨ second) := by
  by_cases one : first <;> by_cases two : second <;> simp only [one, two, ite_true, ite_false]
  · exact IsWithin.of_size (mul_nonneg (tableSize_nonneg _) (tableSize_nonneg _))
      (frobeniusSq_pairProducts_le (.inl ⟨size_sq_le_tableSize change, le_rfl⟩)) _
  · exact IsWithin.of_size (mul_nonneg (tableSize_nonneg _) (stretch_nonneg _))
      (frobeniusSq_pairProducts_le (.inr ⟨le_rfl, size_right_le left right⟩)) _
  · exact IsWithin.of_size (mul_nonneg (stretch_nonneg _) (tableSize_nonneg _))
      (frobeniusSq_pairProducts_le (.inl ⟨size_left_le left, le_rfl⟩)) _
  · refine ⟨?_, by simp⟩
    rw [pairProducts_eq_mul, mul_comm]
    exact stretch_mul _ _

end Steered

end Transformer.TwoBases.SelfFound
