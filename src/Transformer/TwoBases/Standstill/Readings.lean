module

public import Transformer.TwoBases.Standstill.Way

/-!
# With only the readings of `a` and `b` missing, the loss falls with a square

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, hypotheses A and B, for the
tables of `Network`.

Here all that comes after the quotient is there already and is held: each unit writes the candidate
and reads `c` with two given functions of the size `1`. Only its readings of `a` and `b` are trained
(`ReadingWeights`), beside the tables of any two of the numbers. So two parts are missing, not six.

* `readingLoss_ge`: the loss is at least `442320 - √97 · x ^ 2`: the second derivative at the
  standstill can be other than `0`, and nothing falls faster.

`ReadingsLeave` has the time that follows, a logarithm of the start.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)

attribute [local instance] fact97

/-- The readings of `a` and of `b` of all units. -/
abbrev ReadingWeights (k : Type*) := EuclideanSpace ℂ (k × (ZMod 97 ⊕ (ZMod 97)ˣ))

variable {k : Type*} [Fintype k] {summand out : k → ZMod 97 → ℂ}

/-- The scores of units whose functions `summand` of `c` and `out` of the candidate are held. -/
noncomputable def readingTable (summand out : k → ZMod 97 → ℂ)
    (weights : ReadingWeights k) : ScoreTable :=
  ∑ unit, wayTable (fun number => weights (unit, .inl number))
    (fun number => weights (unit, .inr number)) (summand unit) (out unit)

/-- Half the squared error of these units and the tables, against the labels of all questions. -/
noncomputable def readingLoss (summand out : k → ZMod 97 → ℂ) (table : PairTables)
    (weights : ReadingWeights k) : ℝ :=
  restLoss pairScores (readingTable summand out) missedTable table weights

/-- A way holds of the missed at most `√97` times the sizes of its four parts. -/
lemma inner_missedTable_wayTable_le (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ)
    (summand out : ZMod 97 → ℂ) : ⟪missedTable, wayTable numerator denominator summand out⟫_ℝ ≤
      √97 * ((partSize numerator * partSize out) * (partSize denominator * partSize summand)) := by
  rw [inner_missedTable, ← partSize_mul, ← partSize_mul]
  exact (Complex.re_le_norm _).trans (norm_sum_missed_mul_le
    (fun number candidate => numerator number * out candidate)
      fun number other => denominator number * summand other)

/-- The products of the two readings are at most the square of the mean size. -/
lemma sum_partSize_mul_le (weights : ReadingWeights k) :
    ∑ unit, partSize (fun number => weights (unit, .inl number)) *
      partSize (fun number => weights (unit, .inr number)) ≤ partMean 2 weights ^ 2 := by
  have total : ‖weights‖ ^ 2 = ∑ unit, (partSize (fun number => weights (unit, .inl number)) ^ 2 +
      partSize (fun number => weights (unit, .inr number)) ^ 2) := by
    simp only [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type, Fintype.sum_sum_type, sq_partSize]
  rw [partMean, Real.sq_sqrt (by positivity), total, sum_div]
  refine sum_le_sum fun unit _ => ?_
  push_cast
  linarith [two_mul_le_add_sq (partSize fun number => weights (unit, .inl number))
    (partSize fun number => weights (unit, .inr number))]

theorem inner_missedTable_readingTable_le (summand_one : ∀ unit, partSize (summand unit) = 1)
    (out_one : ∀ unit, partSize (out unit) = 1) (weights : ReadingWeights k) :
    ⟪missedTable, readingTable summand out weights⟫_ℝ ≤ √97 * partMean 2 weights ^ 2 := by
  rw [readingTable, inner_sum]
  refine (sum_le_sum fun unit _ => inner_missedTable_wayTable_le _ _ _ _).trans ?_
  simp only [summand_one, out_one, mul_one, ← mul_sum]
  exact mul_le_mul_of_nonneg_left (sum_partSize_mul_le weights) (Real.sqrt_nonneg _)

theorem norm_readingTable_le (summand_one : ∀ unit, partSize (summand unit) = 1)
    (out_one : ∀ unit, partSize (out unit) = 1) (weights : ReadingWeights k) :
    ‖readingTable summand out weights‖ ≤ partMean 2 weights ^ 2 := by
  refine (norm_sum_le _ _).trans (le_of_eq_of_le (sum_congr rfl fun unit _ => ?_)
    (sum_partSize_mul_le weights))
  rw [norm_wayTable, summand_one, out_one, mul_one, mul_one]

lemma readingTable_smul (factor : ℝ) (weights : ReadingWeights k) :
    readingTable summand out (factor • weights) = factor ^ 2 • readingTable summand
      out weights := by
  rw [readingTable, readingTable, smul_sum]
  refine sum_congr rfl fun unit _ => ?_
  ext place
  simp only [wayTable, PiLp.smul_apply, Complex.real_smul]
  push_cast
  ring

lemma differentiable_readingTable : Differentiable ℝ (readingTable summand out) := by
  refine Differentiable.fun_sum fun unit _ => ?_
  refine (PiLp.continuousLinearEquiv 2 ℝ fun _ : Question × ZMod 97 => ℂ).symm.differentiable.comp
    (differentiable_pi.2 fun place => ?_)
  have weight (index : k × (ZMod 97 ⊕ (ZMod 97)ˣ)) :
      Differentiable ℝ fun weights : ReadingWeights k => weights index :=
    (EuclideanSpace.proj (𝕜 := ℂ) index).restrictScalars ℝ |>.differentiable
  exact ((weight _).mul_const _).mul ((weight _).mul_const _)

/-- **With two missing parts the loss falls with the square of their size**, and no faster. -/
theorem readingLoss_ge (summand_one : ∀ unit, partSize (summand unit) = 1)
    (out_one : ∀ unit, partSize (out unit) = 1) (table : PairTables) (weights : ReadingWeights k) :
    442320 - √97 * partMean 2 weights ^ 2 ≤ readingLoss summand out table weights := by
  have flat := restLoss_ge (degree := 2) inner_missedTable_pairScores
    (inner_missedTable_readingTable_le summand_one out_one) table weights
  rw [norm_sq_missedTable] at flat
  rw [readingLoss]
  linarith

example (weights : ReadingWeights (Fin 3)) :=
  readingLoss_ge (summand := fun _ place => if place = 0 then 1 else 0)
    (out := fun _ place => if place = 0 then 1 else 0)
      (fun _ => (partSize_single 0 1).trans norm_one)
      (fun _ => (partSize_single 0 1).trans norm_one) 0 weights

end Transformer.TwoBases.Standstill
