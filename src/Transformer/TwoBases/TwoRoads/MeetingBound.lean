module

public import Transformer.TwoBases.Standstill.Lift
public import Transformer.TwoBases.Standstill.Size
public import Transformer.TwoBases.TwoRoads.Meeting

/-!
# One bound for the two halves of `(a / b) + c`

Source: `experiments/capri_milli_convergence/tracks/roads.md`; the task has 9,312 divisions and
9,409 sums. A function of `(a, b)` times a function of `c` and the candidate holds at most
`√(96 · 97) = √9312` times the two sizes, of the labels (`norm_sum_label_mul_le`) and of what the
guess of the standstill misses of them (`norm_sum_missed_mul_le`).

Each quotient has 96 divisions and each difference of the candidate and `c` has 97 pairs, and what
counts is the root of the product of these two numbers.

This is one upper bound for units of both roads, whichever half has the table. It does not say that
the two tables are worth the same. For the whole task and complex weights that is `other_price` with
`common_price`: each road alone reaches the least price, though the table of the sums has 97 entries
more.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair fact97)
open Transformer.TwoBases.Standstill (beyondMean card_units label missed partSize partSize_nonneg
  norm_sum_mul_le_partSize sum_sq_beyondMean_le)

attribute [local instance] fact97

/-- Taking the mean over `b` off shortens a function. -/
lemma partSize_lessMean_le (table : Pair → ℂ) : partSize (lessMean table) ≤ partSize table := by
  have parts (value : ℂ) : ‖value‖ ^ 2 = value.re ^ 2 + value.im ^ 2 := by
    rw [Complex.sq_norm, Complex.normSq_apply]
    ring
  have real := sum_sq_beyondMean_le fun denominator numerator => (table (numerator, denominator)).re
  have imaginary := sum_sq_beyondMean_le fun denominator numerator =>
    (table (numerator, denominator)).im
  refine Real.sqrt_le_sqrt ?_
  rw [Fintype.sum_prod_type_right, Fintype.sum_prod_type_right]
  simp only [parts, sum_add_distrib]
  refine (add_le_add real imaginary).trans' (le_of_eq ?_)
  have cast (denominator : (ZMod 97)ˣ) (numerator : ZMod 97) :
      (lessMean table (numerator, denominator)).re = beyondMean
        (fun denominator numerator => (table (numerator, denominator)).re) denominator numerator ∧
      (lessMean table (numerator, denominator)).im = beyondMean
        (fun denominator numerator => (table (numerator, denominator)).im) denominator
          numerator := by
    have number : (96 : ℂ) = ((96 : ℝ) : ℂ) := by norm_num
    constructor <;> simp only [lessMean, beyondMean, number, Complex.sub_re, Complex.sub_im,
      Complex.div_ofReal_re, Complex.div_ofReal_im, Complex.re_sum, Complex.im_sum]
  simp only [cast]

/-- The square of a sum is at most the number of terms times the sum of the squares. -/
lemma norm_sum_sq_le {index : Type*} [Fintype index] (value : index → ℂ) :
    ‖∑ place, value place‖ ^ 2 ≤ Fintype.card index * ∑ place, ‖value place‖ ^ 2 :=
  (pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le _ _) 2).trans
    (by simpa using sq_sum_le_card_mul_sum_sq (s := (univ : Finset index))
          (f := fun place => ‖value place‖))

/-- **Summed over the 96 pairs with one quotient a function grows by `√96` at most.** -/
lemma partSize_quotientSum_le (table : Pair → ℂ) :
    partSize (quotientSum table) ≤ √96 * partSize table := by
  rw [partSize, partSize, ← Real.sqrt_mul (by norm_num),
    sum_pair_eq fun _ pair => ‖table pair‖ ^ 2, mul_sum]
  refine Real.sqrt_le_sqrt (sum_le_sum fun quotient _ => (norm_sum_sq_le _).trans_eq ?_)
  rw [card_units]
  norm_num

/-- **Summed over the 97 pairs with one difference a function grows by `√97` at most.** -/
lemma partSize_differenceSum_le (table : ZMod 97 × ZMod 97 → ℂ) :
    partSize (differenceSum table) ≤ √97 * partSize table := by
  rw [partSize, partSize, ← Real.sqrt_mul (by norm_num), Fintype.sum_prod_type]
  have sorted : ∑ summand, ∑ candidate, ‖table (summand, candidate)‖ ^ 2 =
      ∑ quotient, ∑ summand, ‖table (summand, quotient + summand)‖ ^ 2 := by
    rw [sum_comm (f := fun quotient summand => ‖table (summand, quotient + summand)‖ ^ 2)]
    exact sum_congr rfl fun summand _ => (Equiv.sum_comp (Equiv.addRight summand)
      fun candidate => ‖table (summand, candidate)‖ ^ 2).symm
  rw [sorted, mul_sum]
  refine Real.sqrt_le_sqrt (sum_le_sum fun quotient _ => (norm_sum_sq_le _).trans_eq ?_)
  rw [ZMod.card]
  norm_num

lemma sqrt_numbers : √96 * √97 = √9312 := by
  rw [← Real.sqrt_mul (by norm_num)]
  norm_num

/-- **A function of `(a, b)` times one of `(c, q)` holds at most `√9312` times the two sizes of the
labels.** -/
theorem norm_sum_label_mul_le (first : Pair → ℂ) (second : ZMod 97 × ZMod 97 → ℂ) :
    ‖∑ question, ∑ candidate, (label question candidate : ℂ) *
      (first question.1 * second (question.2, candidate))‖ ≤
        √9312 * (partSize first * partSize second) := by
  rw [← sqrt_numbers, mul_mul_mul_comm]
  refine (congrArg norm (sum_label_mul_eq first second)).trans_le ?_
  exact (norm_sum_mul_le_partSize _ _).trans (mul_le_mul (partSize_quotientSum_le first)
    (partSize_differenceSum_le second) (partSize_nonneg _)
      (mul_nonneg (Real.sqrt_nonneg _) (partSize_nonneg _)))

/-- **The same for what the guess of the standstill misses.** -/
theorem norm_sum_missed_mul_le (first : Pair → ℂ) (second : ZMod 97 × ZMod 97 → ℂ) :
    ‖∑ question, ∑ candidate, (missed question candidate : ℂ) *
      (first question.1 * second (question.2, candidate))‖ ≤
        √9312 * (partSize first * partSize second) := by
  refine (congrArg norm ((sum_missed_mul_eq first second).trans
    (sum_label_mul_eq (lessMean first) second).symm)).trans_le ?_
  exact (norm_sum_label_mul_le _ _).trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right
    (partSize_lessMean_le first) (partSize_nonneg _)) (Real.sqrt_nonneg _))

end Transformer.TwoBases.TwoRoads
