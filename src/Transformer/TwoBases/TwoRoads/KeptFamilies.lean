module

public import Transformer.TwoBases.TwoRoads.ComplexRoads
public import Transformer.TwoBases.TwoRoads.QuotientTable

/-!
# What scores cost that keep a family of functions of the quotient

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs, in the products
of the sizes and in the weight decay. A tool of `DecayPrice`, for units of either road.

Scores summed over the quotients and the differences are a table of 97 by 97 numbers. Let this table
take each function of an orthonormal family to `9312` times itself. Then for units that write the
scores, with a function of `(a, b)` times one of `(c, q)` each:

* `price_ge_of_family`: the products of the two sizes add up to `√9312` for each member of the
  family at least;
* `root_price_ge_of_family`: their powers `2 / 3` add up to `9312 ^ (1 / 3)` for each member.

The labels keep all 97 functions, and what the guess of the standstill misses of them keeps 95.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (partSize partSize_nonneg)

attribute [local instance] fact97

variable {unit : Type*} [Fintype unit] {first : unit → Pair → ℂ}
  {second : unit → ZMod 97 × ZMod 97 → ℂ} {scores : Question → ZMod 97 → ℂ}

/-- The table that the units leave, at any function of the quotient. -/
lemma unitTable_halves (writes : ∀ question candidate, ∑ which, first which question.1 *
      second which (question.2, candidate) = scores question candidate) (vector : Quotients)
    (quotient : ZMod 97) : unitTable (fun here => writtenQuotients (first here))
      (fun here => readDifferences (second here)) vector quotient =
        (∑ difference, blockSum scores quotient difference * vector difference) / √9312 := by
  have written : (fun question candidate => ∑ here, first here question.1 *
      second here (question.2, candidate)) = scores :=
    funext fun question => funext fun candidate => writes question candidate
  nth_rewrite 1 [← (EuclideanSpace.basisFun (ZMod 97) ℂ).sum_repr vector]
  rw [map_sum, WithLp.ofLp_sum, Finset.sum_apply, sum_div]
  refine sum_congr rfl fun difference _ => ?_
  rw [map_smul, PiLp.smul_apply, EuclideanSpace.basisFun_apply, unitTable_quotients, written,
    EuclideanSpace.basisFun_repr, smul_eq_mul]
  ring

variable {index : Type*} [Fintype index] {family : index → Quotients}

omit [Fintype index] in
lemma family_kept (writes : ∀ question candidate, ∑ which, first which question.1 *
      second which (question.2, candidate) = scores question candidate)
    (keeps : ∀ which quotient, ∑ difference, blockSum scores quotient difference *
      family which difference = 9312 * family which quotient) (which : index) :
    ∑ here, ⟪readDifferences (second here), family which⟫_ℂ • writtenQuotients (first here) =
      ((√9312 : ℝ) : ℂ) • family which := by
  have root : ((√9312 : ℝ) : ℂ) * (√9312 : ℝ) = 9312 := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
    norm_num
  have root_ne : ((√9312 : ℝ) : ℂ) ≠ 0 := fun zero => by simp [zero] at root
  rw [← unitTable_apply]
  ext quotient
  rw [unitTable_halves writes, keeps, PiLp.smul_apply, smul_eq_mul, div_eq_iff root_ne,
    mul_right_comm, root]

/-- **The products of the two sizes** add up to `√9312` at least for each function that is kept. -/
theorem price_ge_of_family (orthonormal : Orthonormal ℂ family)
    (writes : ∀ question candidate, ∑ which, first which question.1 *
      second which (question.2, candidate) = scores question candidate)
    (keeps : ∀ which quotient, ∑ difference, blockSum scores quotient difference *
      family which difference = 9312 * family which quotient) :
    Fintype.card index * √9312 ≤ ∑ which, partSize (first which) * partSize (second which) := by
  have capped := sum_min_le orthonormal orthonormal (height := fun _ => √9312)
    (fun _ => Real.sqrt_nonneg _) (family_kept writes keeps) (Real.sqrt_nonneg 9312)
  simp only [min_self, sum_const, card_univ, nsmul_eq_mul] at capped
  refine capped.trans (sum_le_sum fun which _ => (min_le_left _ _).trans ?_)
  exact mul_le_mul (norm_writtenQuotients_le _) (norm_readDifferences_le _) (norm_nonneg _)
    (partSize_nonneg _)

/-- **Their powers `2 / 3`** add up to `9312 ^ (1 / 3)` at least for each function that is kept. -/
theorem root_price_ge_of_family (orthonormal : Orthonormal ℂ family)
    (writes : ∀ question candidate, ∑ which, first which question.1 *
      second which (question.2, candidate) = scores question candidate)
    (keeps : ∀ which quotient, ∑ difference, blockSum scores quotient difference *
      family which difference = 9312 * family which quotient) :
    Fintype.card index * (9312 : ℝ) ^ (1 / 3 : ℝ) ≤
      ∑ which, (partSize (first which) * partSize (second which)) ^ (2 / 3 : ℝ) := by
  have powers := sum_height_rpow_le orthonormal orthonormal (height := fun _ => √9312)
    (fun _ => Real.sqrt_nonneg _) (family_kept writes keeps) (power := 2 / 3) (by norm_num)
      (by norm_num)
  have root : √9312 ^ (2 / 3 : ℝ) = (9312 : ℝ) ^ (1 / 3 : ℝ) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_mul (by norm_num)]
    norm_num
  simp only [root, sum_const, card_univ, nsmul_eq_mul] at powers
  refine powers.trans (sum_le_sum fun which _ => Real.rpow_le_rpow (mul_nonneg (norm_nonneg _)
    (norm_nonneg _)) ?_ (by norm_num))
  exact mul_le_mul (norm_writtenQuotients_le _) (norm_readDifferences_le _) (norm_nonneg _)
    (partSize_nonneg _)

end Transformer.TwoBases.TwoRoads
