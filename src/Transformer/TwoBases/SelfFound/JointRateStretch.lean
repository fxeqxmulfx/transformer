module

public import Transformer.Grokking.FlatSpectrum.SeenShare
public import Transformer.TwoBases.SelfFound.SizeVolume
public import Mathlib.Analysis.CStarAlgebra.Matrix

/-!
# How much a matrix stretches, beside its size

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`. This file is about matrices.

The squared size `frobeniusSq` of a matrix adds the squares of all its entries, and the weight decay
counts it. What a matrix does to a vector is bounded by less: by its largest factor `stretch`. In a
network with one character in each of `97` units the square of the second is `97` times smaller.

* `stretch`: the largest factor by which a matrix makes a vector longer.
* `IsWithin`: a matrix stretches by at most `bound`, and if `whole` holds, its size is at most
  `bound` too. A product of such matrices is within the product of the bounds, and one factor with a
  bounded size is enough for the size of the product (`IsWithin.mul`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Matrix
open Transformer.Grokking.FlatSpectrum

variable {m n o : Type*} [Fintype m] [Fintype n] [Fintype o] [DecidableEq m] [DecidableEq n]
  [DecidableEq o]

open scoped Matrix.Norms.L2Operator in
/-- The largest factor by which a matrix makes a vector longer. -/
noncomputable def stretch (layer : Matrix m n ℂ) : ℝ := ‖layer‖

omit [DecidableEq m] in
lemma stretch_nonneg (layer : Matrix m n ℂ) : 0 ≤ stretch layer := by
  open scoped Matrix.Norms.L2Operator in exact norm_nonneg layer

omit [DecidableEq m] in
lemma stretch_mulVec (layer : Matrix m n ℂ) (vector : n → ℂ) :
    ∑ i, ‖(layer *ᵥ vector) i‖ ^ 2 ≤ stretch layer ^ 2 * ∑ j, ‖vector j‖ ^ 2 := by
  open scoped Matrix.Norms.L2Operator in
  have h := pow_le_pow_left₀ (norm_nonneg _) (l2_opNorm_mulVec layer vector) 2
  rwa [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq] at h

omit [DecidableEq m] in
/-- A bound for every vector is a bound of the stretch. -/
lemma stretch_le {layer : Matrix m n ℂ} {bound : ℝ} (bound_nonneg : 0 ≤ bound)
    (every : ∀ vector : n → ℂ, ∑ i, ‖(layer *ᵥ vector) i‖ ^ 2 ≤
      bound ^ 2 * ∑ j, ‖vector j‖ ^ 2) : stretch layer ≤ bound := by
  open scoped Matrix.Norms.L2Operator in
  refine ContinuousLinearMap.opNorm_le_bound _ bound_nonneg fun vector => ?_
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
  exact every vector

omit [DecidableEq m] in
lemma stretch_add_le (first second : Matrix m n ℂ) :
    stretch (first + second) ≤ stretch first + stretch second := by
  open scoped Matrix.Norms.L2Operator in exact norm_add_le first second

omit [DecidableEq o] in
lemma stretch_mul (first : Matrix o m ℂ) (second : Matrix m n ℂ) :
    stretch (first * second) ≤ stretch first * stretch second := by
  open scoped Matrix.Norms.L2Operator in exact l2_opNorm_mul first second

lemma stretch_conjTranspose (layer : Matrix m n ℂ) : stretch layerᴴ = stretch layer := by
  open scoped Matrix.Norms.L2Operator in exact l2_opNorm_conjTranspose layer

private lemma stretch_transpose_le (layer : Matrix m n ℂ) : stretch layerᵀ ≤ stretch layer := by
  rw [← stretch_conjTranspose layer]
  refine stretch_le (stretch_nonneg _) fun vector => ?_
  have h := stretch_mulVec layerᴴ (star vector)
  have same (j : n) : ‖(layerᴴ *ᵥ star vector) j‖ = ‖(layerᵀ *ᵥ vector) j‖ := by
    rw [← norm_star ((layerᵀ *ᵥ vector) j)]
    simp only [mulVec, dotProduct, star_sum, star_mul', conjTranspose_apply, transpose_apply,
      Pi.star_apply]
  simpa only [same, norm_star, Pi.star_apply] using h

lemma stretch_transpose (layer : Matrix m n ℂ) : stretch layerᵀ = stretch layer := by
  refine le_antisymm (stretch_transpose_le layer) ?_
  simpa only [transpose_transpose] using stretch_transpose_le layerᵀ

omit [DecidableEq m] [DecidableEq o] in
/-- The size of a product, column by column of the second factor. -/
lemma frobeniusSq_mul_le_stretch (first : Matrix m n ℂ) (second : Matrix n o ℂ) :
    frobeniusSq (first * second) ≤ stretch first ^ 2 * frobeniusSq second := by
  rw [frobeniusSq, frobeniusSq, Finset.sum_comm, Finset.sum_comm (γ := n), Finset.mul_sum]
  exact Finset.sum_le_sum fun j _ => stretch_mulVec first fun i => second i j

omit [DecidableEq m] in
lemma stretch_sq_le (layer : Matrix m n ℂ) : stretch layer ^ 2 ≤ frobeniusSq layer := by
  have size_nonneg := frobeniusSq_nonneg layer
  have h : stretch layer ≤ √(frobeniusSq layer) := by
    refine stretch_le (Real.sqrt_nonneg _) fun vector => ?_
    rw [Real.sq_sqrt size_nonneg, frobeniusSq, Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => ?_
    refine le_trans (pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le _ _) 2) ?_
    simp only [norm_mul]
    exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  exact (pow_le_pow_left₀ (stretch_nonneg _) h 2).trans_eq (Real.sq_sqrt size_nonneg)

/-- **A matrix stretches by at most `bound`**, and if `whole` holds, its size is at most `bound`. -/
structure IsWithin (layer : Matrix m n ℂ) (bound : ℝ) (whole : Prop) : Prop where
  /-- No vector is made longer by more than the factor `bound`. -/
  stretch_le : stretch layer ≤ bound
  /-- The size. -/
  size_le : whole → frobeniusSq layer ≤ bound ^ 2

namespace IsWithin

variable {first : Matrix m n ℂ} {second : Matrix n o ℂ} {one two : ℝ} {this that : Prop}

omit [DecidableEq m] in
lemma nonneg (within : IsWithin first one this) : 0 ≤ one :=
  (stretch_nonneg first).trans within.stretch_le

omit [DecidableEq m] in
/-- A matrix of bounded size stretches by no more than the size. -/
lemma of_size {layer : Matrix m n ℂ} {bound : ℝ} (bound_nonneg : 0 ≤ bound)
    (small : frobeniusSq layer ≤ bound ^ 2) (whole : Prop) : IsWithin layer bound whole :=
  ⟨le_of_sq_le_sq ((stretch_sq_le layer).trans small) bound_nonneg, fun _ => small⟩

omit [DecidableEq m] in
/-- **A product is within the product of the bounds.** One factor of bounded size is enough for the
size of the product. -/
lemma mul (left : IsWithin first one this) (right : IsWithin second two that) :
    IsWithin (first * second) (one * two) (this ∨ that) := by
  refine ⟨(stretch_mul first second).trans
    (mul_le_mul left.stretch_le right.stretch_le (stretch_nonneg _) left.nonneg), fun whole => ?_⟩
  rw [mul_pow]
  rcases whole with whole | whole
  · have h := frobeniusSq_mul_le_stretch secondᴴ firstᴴ
    rw [← conjTranspose_mul, frobeniusSq_conjTranspose, frobeniusSq_conjTranspose,
      stretch_conjTranspose, mul_comm] at h
    exact h.trans (mul_le_mul (left.size_le whole) (pow_le_pow_left₀ (stretch_nonneg _)
      right.stretch_le 2) (sq_nonneg _) (sq_nonneg _))
  · exact (frobeniusSq_mul_le_stretch first second).trans
      (mul_le_mul (pow_le_pow_left₀ (stretch_nonneg _) left.stretch_le 2) (right.size_le whole)
        (frobeniusSq_nonneg _) (sq_nonneg _))

lemma transpose (within : IsWithin first one this) : IsWithin firstᵀ one this :=
  ⟨(stretch_transpose first).trans_le within.stretch_le, fun whole =>
    (Finset.sum_comm : frobeniusSq firstᵀ = frobeniusSq first).trans_le (within.size_le whole)⟩

omit [DecidableEq m] in
lemma mono (within : IsWithin first one this) (implies : that → this) : IsWithin first one that :=
  ⟨within.stretch_le, fun whole => within.size_le (implies whole)⟩

end IsWithin

/-- The identity stretches by `1` and has the squared size `2`, so its square root is a bound of
both. -/
example : IsWithin ((1 : Matrix (Fin 2) (Fin 2) ℂ) * 1) (√2 * √2) (True ∨ True) := by
  have one : IsWithin (1 : Matrix (Fin 2) (Fin 2) ℂ) √2 True :=
    IsWithin.of_size (Real.sqrt_nonneg _) (by norm_num [frobeniusSq_one]) _
  exact one.mul one

end Transformer.TwoBases.SelfFound
