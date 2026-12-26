module

public import Transformer.TwoBases.SelfFound.JointRateBend

/-!
# How much a network can stretch near another one

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

A rate that is known from the loss alone has to do for the worst network with this loss. Somebody
who sees the weights knows more. The numbers here are read off the six tables of a network, and they
change little when the weights change little.

* `seenStretches weights`: for the numerators, the writes, the reads and the summands how much the
  table stretches a vector at most, and for the denominators and the outs the size of the largest
  function in the table.
* `seenSize weights`: the root of the sum of their squares. It is at most `‖weights‖`.
* `seenSize_add_le`: with a change of the weights it grows by at most the size of the change.
* `bend_le_seen`: the loss bends at `weights` at most by `bendOf (seenSize weights ^ 2 / 6)` of the
  error and the weight decay there.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

section Layer

variable {A B units : Type*} [Fintype A] [Fintype B] [Fintype units] [DecidableEq A]
  [DecidableEq B] [DecidableEq units]

lemma size_sq_le_stretch (table : units → A → ℂ) (j : units) :
    size (table j) ^ 2 ≤ stretch (Matrix.of table) ^ 2 := by
  rw [← stretch_transpose, size_sq_eq_sum]
  exact column_le_stretch (Matrix.of table)ᵀ j

omit [DecidableEq B] in
/-- The products of a layer stretch at most as much as the table of the first functions, times the
size of the largest second function. -/
lemma stretch_pairProducts_le (left : units → A → ℂ) (right : units → B → ℂ) :
    stretch (pairProducts left right) ≤ stretch (Matrix.of left) * stretch (unitSizes right) := by
  have product_nonneg := mul_nonneg (stretch_nonneg (Matrix.of left))
    (stretch_nonneg (unitSizes right))
  refine stretch_le product_nonneg fun vector => ?_
  have rows (b : B) : ∑ a, ‖(pairProducts left right *ᵥ vector) (a, b)‖ ^ 2 ≤
      stretch (Matrix.of left) ^ 2 * ∑ j, ‖right j b‖ ^ 2 * ‖vector j‖ ^ 2 := by
    have h := stretch_mulVec (Matrix.of left)ᵀ fun j => right j b * vector j
    rw [stretch_transpose] at h
    simp only [norm_mul, mul_pow] at h
    refine le_trans (le_of_eq (sum_congr rfl fun a _ => ?_)) h
    simp only [mulVec, dotProduct, pairProducts, of_apply, transpose_apply, mul_assoc]
  rw [Fintype.sum_prod_type, sum_comm]
  calc _ ≤ ∑ b, stretch (Matrix.of left) ^ 2 * ∑ j, ‖right j b‖ ^ 2 * ‖vector j‖ ^ 2 :=
        sum_le_sum fun b _ => rows b
    _ = stretch (Matrix.of left) ^ 2 * ∑ j, size (right j) ^ 2 * ‖vector j‖ ^ 2 := by
        rw [← mul_sum, sum_comm]
        simp only [size_sq_eq_sum, sum_mul]
    _ ≤ stretch (Matrix.of left) ^ 2 * ∑ j, stretch (unitSizes right) ^ 2 * ‖vector j‖ ^ 2 := by
        exact mul_le_mul_of_nonneg_left (sum_le_sum fun j _ =>
          mul_le_mul_of_nonneg_right (size_left_le right j) (sq_nonneg _)) (sq_nonneg _)
    _ = _ := by rw [← mul_sum]; ring

omit [DecidableEq B] in
/-- The products of a layer, with some of its functions exchanged for a direction. -/
lemma isWithin_pairProducts_seen (left change : units → A → ℂ) (right turn : units → B → ℂ)
    (first second : Prop) [Decidable first] [Decidable second] :
    IsWithin (pairProducts (if first then change else left) (if second then turn else right))
      ((if first then tableSize change else stretch (Matrix.of left)) *
        if second then tableSize turn else stretch (unitSizes right)) (first ∨ second) := by
  by_cases one : first <;> by_cases two : second <;> simp only [one, two, ite_true, ite_false]
  · exact IsWithin.of_size (mul_nonneg (tableSize_nonneg _) (tableSize_nonneg _))
      (frobeniusSq_pairProducts_le (.inl ⟨size_sq_le_tableSize change, le_rfl⟩)) _
  · exact IsWithin.of_size (mul_nonneg (tableSize_nonneg _) (stretch_nonneg _))
      (frobeniusSq_pairProducts_le (.inr ⟨le_rfl, size_left_le right⟩)) _
  · exact IsWithin.of_size (mul_nonneg (stretch_nonneg _) (tableSize_nonneg _))
      (frobeniusSq_pairProducts_le (.inl ⟨size_sq_le_stretch left, le_rfl⟩)) _
  · exact ⟨stretch_pairProducts_le left right, by simp⟩

omit [DecidableEq A] in
lemma size_add_le (function change : A → ℂ) :
    size (function + change) ≤ size function + size change := by
  have norm_eq (function : A → ℂ) :
      size function = ‖(WithLp.toLp 2 function : EuclideanSpace ℂ A)‖ :=
    (EuclideanSpace.norm_eq _).symm
  rw [norm_eq, norm_eq, norm_eq]
  exact norm_add_le _ _

omit [DecidableEq A] in
/-- The largest function of a sum of tables. -/
lemma stretch_unitSizes_add_le (table change : units → A → ℂ) :
    stretch (unitSizes (table + change)) ≤ stretch (unitSizes table) + tableSize change := by
  have bound_nonneg := add_nonneg (stretch_nonneg (unitSizes table)) (tableSize_nonneg change)
  have each (j : units) : size ((table + change) j) ≤
      stretch (unitSizes table) + tableSize change :=
    (size_add_le _ _).trans (add_le_add
      (le_of_sq_le_sq (size_left_le table j) (stretch_nonneg _))
      (le_of_sq_le_sq (size_sq_le_tableSize change j) (tableSize_nonneg _)))
  refine stretch_le bound_nonneg fun vector => ?_
  rw [mul_sum]
  refine sum_le_sum fun j _ => ?_
  simp only [unitSizes, mulVec_diagonal, norm_mul, Complex.norm_real, mul_pow]
  gcongr
  rw [Real.norm_of_nonneg (size_nonneg _)]
  exact each j

omit [DecidableEq units] in
lemma stretch_of_add_le (table change : units → A → ℂ) :
    stretch (Matrix.of (table + change)) ≤ stretch (Matrix.of table) + tableSize change := by
  rw [← of_add_of]
  refine (stretch_add_le _ _).trans (add_le_add le_rfl ?_)
  exact le_of_sq_le_sq ((stretch_sq_le _).trans_eq (frobeniusSq_of change)) (tableSize_nonneg _)

end Layer

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]

/-- Six numbers read off the tables: how much four of them stretch a vector at most, and the sizes
of the largest functions of the denominators and of the outs. -/
noncomputable def seenStretches (weights : AllWeights k l) : Fin 6 → ℝ :=
  ![stretch (Matrix.of (numerators weights)), stretch (unitSizes (denominators weights)),
    stretch (Matrix.of (writes weights)), stretch (Matrix.of (reads weights)),
    stretch (Matrix.of (summands weights)), stretch (unitSizes (outs weights))]

/-- The root of the sum of their squares. -/
noncomputable def seenSize (weights : AllWeights k l) : ℝ :=
  ‖(WithLp.toLp 2 (seenStretches weights) : EuclideanSpace ℝ (Fin 6))‖

lemma seenStretches_nonneg (weights : AllWeights k l) (slot : Fin 6) :
    0 ≤ seenStretches weights slot := by
  fin_cases slot <;> exact stretch_nonneg _

lemma seenSize_nonneg (weights : AllWeights k l) : 0 ≤ seenSize weights := norm_nonneg _

lemma seenSize_sq (weights : AllWeights k l) :
    seenSize weights ^ 2 = ∑ slot, seenStretches weights slot ^ 2 := by
  simp only [seenSize, EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs]

omit [DecidableEq k] [DecidableEq l] in
lemma norm_tableSizes (weights : AllWeights k l) :
    ‖(WithLp.toLp 2 (tableSizes weights) : EuclideanSpace ℝ (Fin 6))‖ = ‖weights‖ := by
  refine (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp ?_
  rw [← sum_tableSizes_sq, EuclideanSpace.norm_sq_eq]
  simp only [Real.norm_eq_abs, sq_abs]

/-- **A change of the weights raises the seen size by at most its own size.** -/
theorem seenSize_add_le (weights change : AllWeights k l) :
    seenSize (weights + change) ≤ seenSize weights + ‖change‖ := by
  have each (slot : Fin 6) : seenStretches (weights + change) slot ≤
      seenStretches weights slot + tableSizes change slot := by
    fin_cases slot
    exacts [stretch_of_add_le (numerators weights) (numerators change),
      stretch_unitSizes_add_le (denominators weights) (denominators change),
      stretch_of_add_le (writes weights) (writes change),
      stretch_of_add_le (reads weights) (reads change),
      stretch_of_add_le (summands weights) (summands change),
      stretch_unitSizes_add_le (outs weights) (outs change)]
  rw [← norm_tableSizes change]
  refine le_trans ?_ (norm_add_le _ _)
  rw [seenSize, EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
  refine Real.sqrt_le_sqrt (sum_le_sum fun slot _ => pow_le_pow_left₀ (norm_nonneg _) ?_ 2)
  rw [Real.norm_of_nonneg (seenStretches_nonneg _ _)]
  exact (each slot).trans (le_abs_self _)

/-- **The loss bends at most by `bendOf`** of a sixth of the squared seen size, the error and the
weight decay. -/
theorem bend_le_seen (decay : ℝ) (weights direction : AllWeights k l) :
    deriv (deriv fun time : ℝ => jointLoss decay (weights + time • direction)) 0 ≤
      bendOf (seenSize weights ^ 2 / 6) (jointError weights) decay * ‖direction‖ ^ 2 := by
  rw [seenSize_sq]
  refine bend_le_of_sizes decay weights direction (seenStretches_nonneg weights)
    fun changed some => ?_
  have inputs := isWithin_pairProducts_seen (numerators weights) (numerators direction)
    (denominators weights) (denominators direction) (0 ∈ changed) (1 ∈ changed)
  have answers := (isWithin_pairProducts_seen (summands weights) (summands direction)
    (outs weights) (outs direction) (4 ∈ changed) (5 ∈ changed)).transpose
  refine (frobeniusSq_mixedScores_le_of weights direction some inputs answers).trans_eq ?_
  simp only [Fin.prod_univ_six, mixedSizes, seenStretches, tableSizes, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val]
  ring

end Transformer.TwoBases.SelfFound
