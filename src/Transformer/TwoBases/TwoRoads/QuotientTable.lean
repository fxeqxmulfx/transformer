module

public import Transformer.TwoBases.TwoRoads.Heights
public import Transformer.TwoBases.TwoRoads.MeetingBound

/-!
# The table of quotients and differences that a network writes

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs. A tool of
`LeastLoss` and `DecayPrice`, for units of either road: a unit is a function of `(a, b)` times a
function of `c` and the candidate.

Sum the scores over the 96 pairs `(a, b)` with one quotient and over the 97 pairs of `c` and the
candidate with one difference. What is left is a table of 97 by 97 numbers. Of the labels it keeps
the diagonal, `9312` at each place.

* `writtenQuotients`, `readDifferences`: the two halves of a unit after these sums, no longer than
  the halves themselves (`norm_writtenQuotients_le`, `norm_readDifferences_le`).
* `unitTable_quotients`: these halves write the table, over `√9312`.
* `sum_norm_sq_blocks_le`: the squares of the table are at most `9312` times the squares of the
  scores.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question answer fact97)
open Transformer.TwoBases.Standstill (card_units label partSize sq_partSize)

attribute [local instance] fact97

/-- A complex number for each quotient. -/
abbrev Quotients := EuclideanSpace ℂ (ZMod 97)

/-- A function of `(a, b)`, summed over the pairs with one quotient. -/
noncomputable def writtenQuotients (table : Pair → ℂ) : Quotients :=
  WithLp.toLp 2 fun quotient => quotientSum table quotient / √96

/-- A function of `c` and the candidate, summed over the pairs with one difference. It is read, and
so it stands with its conjugate. -/
noncomputable def readDifferences (table : ZMod 97 × ZMod 97 → ℂ) : Quotients :=
  WithLp.toLp 2 fun quotient => conj (differenceSum table quotient) / √97

lemma norm_writtenQuotients_le (table : Pair → ℂ) : ‖writtenQuotients table‖ ≤ partSize table := by
  have size : ‖writtenQuotients table‖ = partSize (quotientSum table) / √96 := by
    rw [EuclideanSpace.norm_eq, partSize, ← Real.sqrt_div (sum_nonneg fun _ _ => sq_nonneg _),
      sum_div]
    refine congrArg Real.sqrt (sum_congr rfl fun quotient _ => ?_)
    rw [writtenQuotients, norm_div, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _),
      div_pow, Real.sq_sqrt (by norm_num)]
  rw [size, div_le_iff₀' (by positivity)]
  exact partSize_quotientSum_le table

lemma norm_readDifferences_le (table : ZMod 97 × ZMod 97 → ℂ) :
    ‖readDifferences table‖ ≤ partSize table := by
  have size : ‖readDifferences table‖ = partSize (differenceSum table) / √97 := by
    rw [EuclideanSpace.norm_eq, partSize, ← Real.sqrt_div (sum_nonneg fun _ _ => sq_nonneg _),
      sum_div]
    refine congrArg Real.sqrt (sum_congr rfl fun quotient _ => ?_)
    rw [readDifferences, norm_div, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _),
      div_pow, Real.sq_sqrt (by norm_num), RCLike.norm_conj]
  rw [size, div_le_iff₀' (by positivity)]
  exact partSize_differenceSum_le table

/-- Some scores, summed over the pairs with one quotient and the pairs with one difference. -/
def blockSum (scores : Question → ZMod 97 → ℂ) (quotient difference : ZMod 97) : ℂ :=
  ∑ denominator : (ZMod 97)ˣ, ∑ summand,
    scores ((quotient * denominator, denominator), summand) (difference + summand)

/-- The labels keep the diagonal. -/
lemma blockSum_label (quotient difference : ZMod 97) :
    blockSum (fun question candidate => (label question candidate : ℂ)) quotient difference =
      if difference = quotient then 9312 else 0 := by
  have term (denominator : (ZMod 97)ˣ) (summand : ZMod 97) :
      (label ((quotient * denominator, denominator), summand) (difference + summand) : ℂ) =
        if difference = quotient then 1 else 0 := by
    rw [label, answer, mul_div_cancel_right₀ _ denominator.ne_zero]
    simp only [add_left_inj]
    split_ifs <;> simp
  simp only [blockSum, term, sum_const, card_univ, ZMod.card, card_units, nsmul_eq_mul]
  split_ifs <;> norm_num

/-- **The squares of the table are at most `9312` times the squares of the scores.** -/
theorem sum_norm_sq_blocks_le (scores : Question → ZMod 97 → ℂ) :
    ∑ quotient, ∑ difference, ‖blockSum scores quotient difference‖ ^ 2 ≤
      9312 * ∑ question, ∑ candidate, ‖scores question candidate‖ ^ 2 := by
  have single (quotient difference : ZMod 97) : ‖blockSum scores quotient difference‖ ^ 2 ≤
      9312 * ∑ denominator : (ZMod 97)ˣ, ∑ summand, ‖scores ((quotient * denominator, denominator),
        summand) (difference + summand)‖ ^ 2 := by
    have bound := norm_sum_sq_le fun place : (ZMod 97)ˣ × ZMod 97 =>
      scores ((quotient * place.1, place.1), place.2) (difference + place.2)
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Fintype.card_prod, card_units,
      ZMod.card] at bound
    exact bound.trans_eq (by norm_num)
  refine (sum_le_sum fun quotient _ => sum_le_sum fun difference _ =>
    single quotient difference).trans_eq ?_
  simp only [← mul_sum]
  refine congrArg (fun total : ℝ => 9312 * total) ?_
  rw [Fintype.sum_prod_type, sum_pair_eq fun _ pair => ∑ summand, ∑ candidate,
    ‖scores (pair, summand) candidate‖ ^ 2]
  refine sum_congr rfl fun quotient _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun denominator _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun summand _ => Equiv.sum_comp (Equiv.addRight summand) fun candidate =>
    ‖scores ((quotient * denominator, denominator), summand) candidate‖ ^ 2

/-- **The halves of the units write the table of the scores**, over `√9312`. -/
theorem unitTable_quotients {unit : Type*} [Fintype unit] (first : unit → Pair → ℂ)
    (second : unit → ZMod 97 × ZMod 97 → ℂ) (quotient difference : ZMod 97) :
    unitTable (fun here => writtenQuotients (first here))
      (fun here => readDifferences (second here)) (EuclideanSpace.single difference 1) quotient =
        blockSum (fun question candidate => ∑ here, first here question.1 *
          second here (question.2, candidate)) quotient difference / √9312 := by
  have root : ((√9312 : ℝ) : ℂ) = (√96 : ℝ) * (√97 : ℝ) := by
    rw [← Complex.ofReal_mul, sqrt_numbers]
  have read (here : unit) : ⟪readDifferences (second here), EuclideanSpace.single difference 1⟫_ℂ =
      differenceSum (second here) difference / √97 := by
    rw [EuclideanSpace.inner_single_right, readDifferences]
    simp
  rw [unitTable_apply, WithLp.ofLp_sum, Finset.sum_apply]
  simp only [read, PiLp.smul_apply, smul_eq_mul, writtenQuotients, blockSum]
  have sorted : ∑ denominator : (ZMod 97)ˣ, ∑ summand, ∑ here,
      first here (quotient * denominator, denominator) *
        second here (summand, difference + summand) =
          ∑ here, quotientSum (first here) quotient * differenceSum (second here) difference := by
    simp only [quotientSum, differenceSum, sum_mul_sum]
    conv_rhs => rw [sum_comm]
    exact sum_congr rfl fun denominator _ => sum_comm
  rw [sorted, sum_div]
  refine sum_congr rfl fun here _ => ?_
  rw [root]
  ring

end Transformer.TwoBases.TwoRoads
