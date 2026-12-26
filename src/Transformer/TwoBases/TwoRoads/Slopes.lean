module

public import Transformer.TwoBases.TablePrice.Real
public import Transformer.TwoBases.TwoRoads.MeetingBound
public import Transformer.TwoBases.TwoRoads.Products

/-!
# How steep each road can be with real weights

Source: `experiments/capri_milli_convergence/tracks/roads.md`: which of the two roads grows faster
from small random weights. Near the standstill the loss moves by what the scores hold of
`missedScores`, what the guess of the standstill misses of the labels.

* `inner_missedScores_common_le`: a product of the common road, a row of `a`, a row of `b` and a
  table of the sums, holds at most `√9312 ≈ 96.5` times the three sizes.
* `inner_missedScores_other_le`: a product of the other road, a table of the divisions, a row of `c`
  and a row of the candidate, holds at most `√4656 ≈ 68.2` times the three sizes.

Both are the best constants: `Legendre` and `Sine` have products that reach them. The factor `√2`
between them comes from the real weights. The rows of the other road have to hold a wave, `97` is
odd, and so no wave but the constant one is real: it needs two rows, and one row has half of it. The
rows of the common road have to hold a character, `96` is even, and one character that is not
constant is real, the Legendre symbol.

**The factor `√2` is that of the Legendre symbol alone, which does not divide.** Every other
character is, with real weights, exactly as steep as a wave: `WithoutLegendre` has the bound `√4656`
for a unit with a row that holds nothing of the symbol, and `CosineCharacter` a unit that reaches it
for each of the 94 characters that are not real.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (missed partMean partSize partSize_nonneg)
open Transformer.TwoBases.TablePrice (norm_weighedPairing_one_real_le transform_zero
  weighedPairing)

attribute [local instance] fact97

/-- What some scores hold of what the guess misses. -/
lemma inner_missedScores (scores : Scores) : ⟪missedScores, scores⟫_ℝ =
    ∑ question, ∑ candidate, missed question candidate * scores (question, candidate) := by
  rw [PiLp.inner_apply, Fintype.sum_prod_type]
  exact sum_congr rfl fun question _ => sum_congr rfl fun candidate _ => mul_comm _ _

lemma partSize_ofReal {index : Type*} [Fintype index] (part : index → ℝ) :
    partSize (fun place => (part place : ℂ)) = realSize part := by
  simp only [partSize, realSize, Complex.norm_real, Real.norm_eq_abs, sq_abs]

/-- The size of a product of two rows, as a table. -/
lemma realSize_mul {index other : Type*} [Fintype index] [Fintype other] (first : index → ℝ)
    (second : other → ℝ) : realSize (fun place : index × other => first place.1 * second place.2) =
      realSize first * realSize second := by
  rw [realSize, realSize, realSize, ← Real.sqrt_mul (sum_nonneg fun _ _ => sq_nonneg _),
    Fintype.sum_prod_type, sum_mul_sum]
  simp only [mul_pow]

/-- **The common road is at most `√9312` steep.** -/
theorem inner_missedScores_common_le (numerator : ZMod 97 → ℝ) (denominator : (ZMod 97)ˣ → ℝ)
    (sums : ZMod 97 × ZMod 97 → ℝ) :
    ⟪missedScores, product commonCut numerator denominator sums⟫_ℝ ≤
      √9312 * (realSize numerator * realSize denominator * realSize sums) := by
  have bound := norm_sum_missed_mul_le
    (fun pair => ((numerator pair.1 * denominator pair.2 : ℝ) : ℂ)) fun pair => (sums pair : ℂ)
  rw [partSize_ofReal fun pair : Pair => numerator pair.1 * denominator pair.2,
    partSize_ofReal sums, realSize_mul] at bound
  refine le_trans ?_ bound
  refine le_trans (le_of_eq ?_) (Complex.re_le_norm _)
  rw [inner_missedScores, Complex.re_sum]
  refine sum_congr rfl fun question _ => ?_
  rw [Complex.re_sum]
  refine sum_congr rfl fun candidate _ => ?_
  rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, Complex.ofReal_re]
  rfl

/-- **The other road is at most `√4656` steep**, with real weights. -/
theorem inner_missedScores_other_le (divisions : Pair → ℝ) (summand candidate : ZMod 97 → ℝ) :
    ⟪missedScores, product otherCut divisions summand candidate⟫_ℝ ≤
      √4656 * (realSize divisions * realSize summand * realSize candidate) := by
  set table := fun pair => (divisions pair : ℂ) with table_eq
  set turned := quotientSum (lessMean table) with turned_eq
  have total : ∑ quotient, turned quotient = 0 := by
    rw [turned_eq]
    simp only [quotientSum]
    rw [← sum_pair_eq fun _ pair => lessMean table pair, Fintype.sum_prod_type]
    exact sum_eq_zero fun numerator _ => sum_lessMean table numerator
  have held : ((⟪missedScores, product otherCut divisions summand candidate⟫_ℝ : ℝ) : ℂ) =
      weighedPairing (fun _ => 1) (fun place => (candidate place : ℂ))
        (fun place => (summand (-place) : ℂ)) turned := by
    rw [inner_missedScores]
    push_cast
    have regroup : ∑ question, ∑ place, (missed question place : ℂ) *
        (table question.1 * ((summand question.2 : ℂ) * candidate place)) =
          ∑ quotient, turned quotient *
            ∑ place, (summand place : ℂ) * candidate (quotient + place) :=
      sum_missed_mul_eq table fun pair => (summand pair.1 : ℂ) * candidate pair.2
    refine Eq.trans ?_ (regroup.trans ?_)
    · refine sum_congr rfl fun question _ => sum_congr rfl fun place _ => ?_
      rw [product_apply]
      simp only [otherCut, Equiv.coe_fn_mk, table_eq]
      push_cast
      ring
    · rw [weighedPairing, Fintype.sum_prod_type]
      simp only [mul_sum]
      rw [sum_comm]
      conv_rhs => rw [sum_comm, ← Equiv.sum_comp (Equiv.neg (ZMod 97))]
      refine sum_congr rfl fun place _ => ?_
      rw [← Equiv.sum_comp (Equiv.addRight place) fun other => ((1 : ℝ) : ℂ) *
        ((candidate other : ℂ) *
          summand (- Equiv.neg (ZMod 97) place) * turned (other + Equiv.neg (ZMod 97) place))]
      refine sum_congr rfl fun quotient _ => ?_
      simp only [Equiv.neg_apply, neg_neg, Equiv.coe_addRight, add_neg_cancel_right,
        Complex.ofReal_one, one_mul]
      ring
  have bound := norm_weighedPairing_one_real_le (G := ZMod 97) (by rw [ZMod.card]; decide)
    (left := fun place => (candidate place : ℂ)) (right := fun place => (summand (-place) : ℂ))
    (out := turned) (fun _ => Complex.ofReal_im _) (by rw [transform_zero, total])
  rw [← held, Complex.norm_real] at bound
  have sizes : SelfFound.size (fun place => (candidate place : ℂ)) = realSize candidate ∧
      SelfFound.size (fun place => (summand (-place) : ℂ)) = realSize summand ∧
        SelfFound.size turned ≤ √96 * realSize divisions := by
    refine ⟨partSize_ofReal candidate, ?_, ?_⟩
    · refine (partSize_ofReal fun place => summand (-place)).trans ?_
      exact congrArg Real.sqrt (Equiv.sum_comp (Equiv.neg (ZMod 97)) fun place => summand place ^ 2)
    · refine (partSize_quotientSum_le _).trans (mul_le_mul_of_nonneg_left ?_ (Real.sqrt_nonneg _))
      exact (partSize_lessMean_le table).trans_eq (partSize_ofReal divisions)
  rw [sizes.1, sizes.2.1, ZMod.card] at bound
  have numbers : √((97 : ℕ) / 2 : ℝ) * √96 = √4656 := by
    rw [← Real.sqrt_mul (by positivity)]
    norm_num
  calc _ ≤ _ := le_abs_self _
    _ ≤ _ := bound
    _ ≤ √((97 : ℕ) / 2 : ℝ) * (realSize candidate * realSize summand *
        (√96 * realSize divisions)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
          sizes.2.2 (mul_nonneg (realSize_nonneg _) (realSize_nonneg _))) (Real.sqrt_nonneg _)
    _ = _ := by
      rw [← numbers]
      ring

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **All units of the common road together** hold at most `√9312` times the third power of
`partMean 3`. -/
theorem inner_missedScores_commonScores_le (weights : CommonWeights k) :
    ⟪missedScores, commonScores weights⟫_ℝ ≤ √9312 * partMean 3 weights ^ 3 :=
  inner_roadScores_le (Real.sqrt_nonneg _) inner_missedScores_common_le weights

/-- **All units of the other road together** hold at most `√4656` times the third power of
`partMean 3`. -/
theorem inner_missedScores_otherScores_le (weights : OtherWeights l) :
    ⟪missedScores, otherScores weights⟫_ℝ ≤ √4656 * partMean 3 weights ^ 3 :=
  inner_roadScores_le (Real.sqrt_nonneg _) inner_missedScores_other_le weights

end Transformer.TwoBases.TwoRoads
