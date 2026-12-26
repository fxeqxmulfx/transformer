module

public import Transformer.TwoBases.TwoRoads.Memory

/-!
# What two halves hold of a set of divisions

Source: `experiments/capri_milli_convergence/tracks/roads.md`. A tool of `DivisionMemory`: a memory
knows all divisions `(a, b)` but those of the set `free`, with every `c`.

* `sum_free_eq`: a function of `(a, b)` times one of `(c, q)` holds of the free divisions what the
  first one gives there with the sum of the second over the pairs of one difference, provided that
  this sum is `0` at the quotient `0` and `0` over all quotients.
* `sum_free_quotient`: a sum over the free divisions, if every nonzero quotient has as many.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (missed sum_units)

attribute [local instance] fact97

/-- A function of the quotient with the sum `0` that is `0` at `0`, summed over `b`. -/
lemma sum_over_denominator {function : ZMod 97 → ℝ} (zero : function 0 = 0)
    (total : ∑ quotient, function quotient = 0) (numerator : ZMod 97) :
    ∑ denominator : (ZMod 97)ˣ, function (numerator / denominator) = 0 := by
  by_cases nothing : numerator = 0
  · simp [nothing, zero]
  · have term (denominator : (ZMod 97)ˣ) : function (numerator / denominator) =
        function (Equiv.divLeft (Units.mk0 numerator nothing) denominator : (ZMod 97)ˣ) := by
      rw [Equiv.divLeft_apply, Units.val_div_eq_div_val, Units.val_mk0]
    rw [sum_congr rfl fun denominator _ => term denominator,
      Equiv.sum_comp (Equiv.divLeft (Units.mk0 numerator nothing))
        fun number : (ZMod 97)ˣ => function number, sum_units (function := function) zero, total]

/-- The memory knows every division but the free ones. -/
noncomputable def allButFree (free : Finset Pair) (question : Question) : ℝ :=
  if question.1 ∈ free then 1 else 0

/-- **What a function of `(a, b)` times one of `(c, q)` holds of the free divisions.** -/
lemma sum_free_eq (free : Finset Pair) (first : Pair → ℝ) {second : ZMod 97 × ZMod 97 → ℝ}
    (zero : differenceSum second 0 = 0) (total : ∑ quotient, differenceSum second quotient = 0) :
    ∑ question, allButFree free question * ∑ candidate, missed question candidate *
      (first question.1 * second (question.2, candidate)) =
        ∑ pair ∈ free, first pair * differenceSum second (pair.1 / (pair.2 : ZMod 97)) := by
  set cut : Pair → ℝ := fun pair => if pair ∈ free then first pair else 0 with cut_eq
  have move : ∑ question, allButFree free question * ∑ candidate, missed question candidate *
      (first question.1 * second (question.2, candidate)) =
        ∑ question, ∑ candidate, missed question candidate *
          (cut question.1 * second (question.2, candidate)) := by
    refine sum_congr rfl fun question _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun candidate _ => ?_
    simp only [allButFree, cut_eq]
    split_ifs <;> ring
  have sorted : ∑ quotient, quotientSum (lessMean cut) quotient * differenceSum second quotient =
      ∑ pair, lessMean cut pair * differenceSum second (pair.1 / (pair.2 : ZMod 97)) := by
    rw [sum_pair_eq fun quotient pair => lessMean cut pair * differenceSum second quotient]
    exact sum_congr rfl fun quotient _ => sum_mul _ _ _
  have row (numerator : ZMod 97) : ∑ denominator : (ZMod 97)ˣ, (∑ other, cut (numerator, other)) /
      96 * differenceSum second (numerator / denominator) = 0 := by
    refine (mul_sum _ _ _).symm.trans ?_
    rw [sum_over_denominator zero total, mul_zero]
  have mean : ∑ pair : Pair, (∑ other, cut (pair.1, other)) / 96 *
      differenceSum second (pair.1 / (pair.2 : ZMod 97)) = 0 :=
    (Fintype.sum_prod_type _).trans (sum_eq_zero fun numerator _ => row numerator)
  have whole := sum_missed_mul_eq (𝕜 := ℝ) cut second
  refine move.trans (whole.trans (sorted.trans ?_))
  simp only [lessMean, sub_mul]
  refine (sum_sub_distrib _ _).trans ?_
  rw [mean, sub_zero]
  simp only [cut_eq, ite_mul, zero_mul]
  rw [sum_ite_mem, univ_inter]

/-- A sum over the free divisions, of which each nonzero quotient has `count`. -/
lemma sum_free_quotient {free : Finset Pair} {count : ℕ} (even : ∀ quotient ≠ 0,
      #(free.filter fun pair => pair.1 / (pair.2 : ZMod 97) = quotient) = count)
    {function : ZMod 97 → ℝ} (zero : function 0 = 0) :
    ∑ pair ∈ free, function (pair.1 / (pair.2 : ZMod 97)) =
      count * ∑ quotient, function quotient := by
  rw [← sum_fiberwise free (fun pair => pair.1 / (pair.2 : ZMod 97)), mul_sum]
  refine sum_congr rfl fun quotient _ => ?_
  rw [sum_congr rfl fun pair member => congrArg function (mem_filter.1 member).2, sum_const,
    nsmul_eq_mul]
  by_cases nothing : quotient = 0
  · rw [nothing, zero, mul_zero, mul_zero]
  · rw [even quotient nothing]

end Transformer.TwoBases.TwoRoads
