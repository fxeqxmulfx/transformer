module

public import Transformer.TwoBases.TwoRoads.ComplexRoads
public import Transformer.TwoBases.TwoRoads.QuotientTable

/-!
# The squared error pays for the distance of a table from that of the labels

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs. A tool of
`LeastLoss`.

Summed over the quotients and the differences the labels leave `√9312` times the identity of 97 by
97 numbers (`QuotientTable`). `sum_norm_sq_table_le`: the table that some units leave is no farther
from it than their scores are from the labels.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (label)

attribute [local instance] fact97

/-- **The squared error pays for the distance of the table from the labels'**, which is `√9312`
times the identity. -/
lemma sum_norm_sq_table_le (scores : EuclideanSpace ℂ Place) {unit : Type*} [Fintype unit]
    (first : unit → Pair → ℂ) (second : unit → ZMod 97 × ZMod 97 → ℂ)
    (writes : ∀ question candidate, ∑ which, first which question.1 *
      second which (question.2, candidate) = scores (question, candidate)) :
    ∑ difference, ‖unitTable (fun here => writtenQuotients (first here))
      (fun here => readDifferences (second here)) (EuclideanSpace.basisFun (ZMod 97) ℂ difference) -
        ((√9312 : ℝ) : ℂ) • EuclideanSpace.basisFun (ZMod 97) ℂ difference‖ ^ 2 ≤
          ‖scores - labelScores‖ ^ 2 := by
  set left := fun question candidate => scores (question, candidate) -
    (label question candidate : ℂ) with left_eq
  have root : ((√9312 : ℝ) : ℂ) * (√9312 : ℝ) = 9312 := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
    norm_num
  have root_ne : ((√9312 : ℝ) : ℂ) ≠ 0 := fun zero => by simp [zero] at root
  have entry (quotient difference : ZMod 97) :
      (unitTable (fun here => writtenQuotients (first here))
      (fun here => readDifferences (second here)) (EuclideanSpace.basisFun (ZMod 97) ℂ difference) -
        ((√9312 : ℝ) : ℂ) • EuclideanSpace.basisFun (ZMod 97) ℂ difference) quotient =
          blockSum left quotient difference / √9312 := by
    have written : (fun question candidate => ∑ here, first here question.1 *
        second here (question.2, candidate)) = fun question candidate =>
          scores (question, candidate) := funext fun question => funext fun candidate =>
      writes question candidate
    have apart : blockSum left quotient difference = blockSum (fun question candidate =>
        ∑ here, first here question.1 * second here (question.2, candidate)) quotient difference -
          blockSum (fun question candidate => (label question candidate : ℂ)) quotient
            difference := by
      rw [written]
      simp only [blockSum, left_eq, sum_sub_distrib]
    rw [apart, blockSum_label, EuclideanSpace.basisFun_apply, PiLp.sub_apply, PiLp.smul_apply,
      unitTable_quotients, sub_div, smul_eq_mul, PiLp.single_apply]
    refine congrArg _ ?_
    by_cases same : difference = quotient
    · rw [ite_eq_left same, ite_eq_left same.symm, mul_one, eq_div_iff root_ne, root]
    · rw [ite_eq_right same, ite_eq_right fun turned => same turned.symm, mul_zero, zero_div]
  have error : ∑ question, ∑ candidate, ‖left question candidate‖ ^ 2 =
      ‖scores - labelScores‖ ^ 2 := by
    refine ((EuclideanSpace.norm_sq_eq _).trans ((Fintype.sum_prod_type _).trans ?_)).symm
    exact sum_congr rfl fun question _ => sum_congr rfl fun candidate _ => rfl
  have bound := sum_norm_sq_blocks_le left
  rw [error] at bound
  have size (quotient difference : ZMod 97) :
      ‖blockSum left quotient difference / √9312‖ ^ 2 =
        ‖blockSum left quotient difference‖ ^ 2 / 9312 := by
    rw [norm_div, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _), div_pow,
      Real.sq_sqrt (by norm_num)]
  have rows (difference : ZMod 97) : ‖unitTable (fun here => writtenQuotients (first here))
      (fun here => readDifferences (second here)) (EuclideanSpace.basisFun (ZMod 97) ℂ difference) -
        ((√9312 : ℝ) : ℂ) • EuclideanSpace.basisFun (ZMod 97) ℂ difference‖ ^ 2 =
          (∑ quotient, ‖blockSum left quotient difference‖ ^ 2) / 9312 := by
    rw [EuclideanSpace.norm_sq_eq, sum_div]
    exact sum_congr rfl fun quotient _ => by rw [entry, size]
  rw [sum_congr rfl fun difference _ => rows difference, ← sum_div, sum_comm,
    div_le_iff₀' (show (0 : ℝ) < 9312 by norm_num)]
  exact bound

end Transformer.TwoBases.TwoRoads
