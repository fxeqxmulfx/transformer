module

public import Transformer.Landscape.SaddleAvoidance.LevelStep
public import Transformer.TwoBases.SelfFound.JointRateLine

/-!
# How much the loss of both layers can bend

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `bendOf mean error decay`: the number `6 * mean ^ 5 + 5 * √(2 * error) * mean ^ 2 + decay`.
* `bend_le_of_sizes`, `bend_le`: the second derivative of the loss along any line is at most this
  number times the squared speed, where `mean` is a sixth of the sum of the squared stretches of the
  six tables, and `error` is half the squared error of the scores.
* `bendsAtMost_jointLoss`: so a bound of the stretches and of the error, for all weights with a loss
  of at most `level`, bounds the bend there.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

section Tables

variable {m n : Type*} [Fintype m] [Fintype n]

/-- The size of a sum of tables is at most the sum of bounds of their sizes. -/
lemma frobeniusSq_sum_le {index : Type*} (some : Finset index) {table : index → Matrix m n ℂ}
    {bound : index → ℝ} (bound_nonneg : ∀ i ∈ some, 0 ≤ bound i)
    (small : ∀ i ∈ some, frobeniusSq (table i) ≤ bound i ^ 2) :
    frobeniusSq (∑ i ∈ some, table i) ≤ (∑ i ∈ some, bound i) ^ 2 := by
  let flat (table : Matrix m n ℂ) : EuclideanSpace ℂ (m × n) :=
    WithLp.toLp 2 fun place => table place.1 place.2
  have square (table : Matrix m n ℂ) : ‖flat table‖ ^ 2 = frobeniusSq table := by
    rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type]
    rfl
  have whole : flat (∑ i ∈ some, table i) = ∑ i ∈ some, flat (table i) := by
    ext place
    simp [flat, Matrix.sum_apply]
  rw [← square, whole]
  refine pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le_of_le _ fun i member => ?_) 2
  exact le_of_sq_le_sq ((square _).trans_le (small i member)) (bound_nonneg i member)

/-- What two tables share is at most the product of their sizes. -/
lemma sum_inner_le (first second : Matrix m n ℂ) {bound : ℝ} (bound_nonneg : 0 ≤ bound)
    (small : frobeniusSq second ≤ bound ^ 2) :
    ∑ i, ∑ j, inner ℝ (first i j) (second i j) ≤ √(frobeniusSq first) * bound := by
  calc _ ≤ ∑ place : m × n, ‖first place.1 place.2‖ * ‖second place.1 place.2‖ := by
        rw [Fintype.sum_prod_type]
        exact sum_le_sum fun i _ => sum_le_sum fun j _ => real_inner_le_norm _ _
    _ ≤ √(∑ place : m × n, ‖first place.1 place.2‖ ^ 2) *
        √(∑ place : m × n, ‖second place.1 place.2‖ ^ 2) := Real.sum_mul_le_sqrt_mul_sqrt _ _ _
    _ = √(frobeniusSq first) * √(frobeniusSq second) := by
        simp only [Fintype.sum_prod_type, frobeniusSq]
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.mpr ⟨bound_nonneg, small⟩)
        (Real.sqrt_nonneg _)

end Tables

/-- How much the loss can bend where the squared stretches of the six tables have the mean `mean`
and half the squared error is `error`. -/
noncomputable def bendOf (mean error decay : ℝ) : ℝ :=
  6 * mean ^ 5 + 5 * √(2 * error) * mean ^ 2 + decay

lemma bendOf_mono {mean larger error more decay : ℝ} (mean_nonneg : 0 ≤ mean)
    (means : mean ≤ larger) (errors : error ≤ more) :
    bendOf mean error decay ≤ bendOf larger more decay := by
  unfold bendOf
  gcongr

variable {k l : Type*} [Fintype k] [Fintype l]

lemma tableSizes_nonneg (weights : AllWeights k l) (slot : Fin 6) :
    0 ≤ tableSizes weights slot := by
  fin_cases slot <;> exact tableSize_nonneg _

section Stretches

variable [DecidableEq k] [DecidableEq l]

lemma stretches_nonneg (weights : AllWeights k l) (slot : Fin 6) : 0 ≤ stretches weights slot := by
  fin_cases slot <;> exact stretch_nonneg _

omit [DecidableEq k] [DecidableEq l] in
lemma mixedSizes_nonneg {sizes : Fin 6 → ℝ} (sizes_nonneg : ∀ slot, 0 ≤ sizes slot)
    (direction : AllWeights k l) (changed : Finset (Fin 6)) :
    0 ≤ ∏ slot, mixedSizes sizes (tableSizes direction) changed slot := by
  refine prod_nonneg fun slot _ => ?_
  unfold mixedSizes
  split_ifs
  exacts [tableSizes_nonneg _ _, sizes_nonneg _]

/-- A sixth of the sum of the squared stretches of the six tables. -/
noncomputable def meanStretch (weights : AllWeights k l) : ℝ :=
  (∑ slot, stretches weights slot ^ 2) / 6

lemma meanStretch_nonneg (weights : AllWeights k l) : 0 ≤ meanStretch weights := by
  unfold meanStretch
  positivity

omit [DecidableEq k] [DecidableEq l] in
/-- **How much the loss bends along a line**, for any six numbers `sizes` that bound the scores with
some tables exchanged for those of the direction. -/
theorem bend_le_of_sizes (decay : ℝ) (weights direction : AllWeights k l) {sizes : Fin 6 → ℝ}
    (sizes_nonneg : ∀ slot, 0 ≤ sizes slot)
    (within : ∀ changed : Finset (Fin 6), changed.Nonempty →
      frobeniusSq (mixedScores (exchange weights direction changed)) ≤
        (∏ slot, mixedSizes sizes (tableSizes direction) changed slot) ^ 2) :
    deriv (deriv fun time : ℝ => jointLoss decay (weights + time • direction)) 0 ≤
      bendOf ((∑ slot, sizes slot ^ 2) / 6) (jointError weights) decay * ‖direction‖ ^ 2 := by
  have some {changed : Finset (Fin 6)} {count : ℕ} (count_ne : count ≠ 0)
      (member : changed ∈ ({changed | #changed = count} : Finset (Finset (Fin 6)))) :
      changed.Nonempty :=
    card_ne_zero.mp ((mem_filter.mp member).2.trans_ne count_ne)
  have speed := (frobeniusSq_sum_le _ (fun changed _ => mixedSizes_nonneg sizes_nonneg direction
    changed) fun changed member => within changed (some one_ne_zero member)).trans
      (first_order_le sizes (tableSizes direction))
  have turn := sum_inner_le (scoreGap weights) (scoreTurn weights direction)
    (sum_nonneg fun changed _ => mixedSizes_nonneg sizes_nonneg direction changed)
    (frobeniusSq_sum_le _ (fun changed _ => mixedSizes_nonneg sizes_nonneg direction changed)
      fun changed member => within changed (some two_ne_zero member))
  have pairs := mul_le_mul_of_nonneg_left (second_order_le sizes (tableSizes direction))
    (Real.sqrt_nonneg (2 * jointError weights))
  rw [sum_tableSizes_sq] at speed pairs
  rw [← two_mul_jointError] at turn
  rw [deriv_deriv_jointLoss, bendOf, scoreSpeed]
  linarith

/-- **The loss of both layers bends along no line by more than `bendOf`** of the mean squared
stretch, the error and the weight decay there. -/
theorem bend_le (decay : ℝ) (weights direction : AllWeights k l) :
    deriv (deriv fun time : ℝ => jointLoss decay (weights + time • direction)) 0 ≤
      bendOf (meanStretch weights) (jointError weights) decay * ‖direction‖ ^ 2 :=
  bend_le_of_sizes decay weights direction (stretches_nonneg weights)
    fun _ some => frobeniusSq_mixedScores_le weights direction some

end Stretches

/-- **A bound of the bend below a level.** If the six tables of all weights with a loss of at most
`level` have a mean squared stretch of at most `mean`, and an error of at most `error`, then the
loss bends there by at most `bendOf mean error decay`. -/
theorem bendsAtMost_jointLoss {decay level mean error : ℝ}
    (bounds : ∀ weights : AllWeights k l, jointLoss decay weights ≤ level →
      jointError weights ≤ error ∧ ∃ (_ : DecidableEq k) (_ : DecidableEq l),
        meanStretch weights ≤ mean) :
    BendsAtMost (jointLoss decay : AllWeights k l → ℝ) level (bendOf mean error decay) := by
  intro weights low direction
  obtain ⟨errors, _, _, means⟩ := bounds weights low
  exact (bend_le decay weights direction).trans (mul_le_mul_of_nonneg_right
    (bendOf_mono (meanStretch_nonneg _) means errors) (sq_nonneg _))

/-- The network whose weights are all `1`, moved along itself. The six numbers are the stretches. -/
example := bend_le_of_sizes (k := Fin 97) (l := Fin 97) (1 / 100) (WithLp.toLp 2 fun _ => 1)
  (WithLp.toLp 2 fun _ => 1) (stretches_nonneg _) fun _ some => frobeniusSq_mixedScores_le _ _ some

/-- All weights with a loss of at most `1` have an error of at most `1`, and at the weight decay `2`
their squares add up to at most `1`. -/
example : BendsAtMost (jointLoss 2 : AllWeights (Fin 97) (Fin 97) → ℝ) 1 (bendOf (1 / 6) 1 2) :=
  bendsAtMost_jointLoss fun weights low => by
    have error_nonneg : 0 ≤ jointError weights := by
      unfold jointError
      positivity
    have low' : jointError weights + 2 / 2 * ‖weights‖ ^ 2 ≤ 1 := low
    refine ⟨by nlinarith [sq_nonneg ‖weights‖], inferInstance, inferInstance, ?_⟩
    rw [meanStretch]
    linarith [sum_stretches_sq_le weights]

end Transformer.TwoBases.SelfFound
