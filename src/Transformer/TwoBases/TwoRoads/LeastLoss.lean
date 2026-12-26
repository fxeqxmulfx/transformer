module

public import Transformer.TwoBases.TwoRoads.Bowl
public import Transformer.TwoBases.TwoRoads.ComplexRoads
public import Transformer.TwoBases.TwoRoads.TableDistance

/-!
# The least loss of a network with both roads, complex weights and a weight decay

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs in loss and in
weight decay.

`answerLoss_ge`: whatever the weights of the two roads are, in any numbers of units and any mix, the
loss of `ComplexRoads` is at least that of 97 units at their rest size side by side,
`451632 + 97 · floorAt √9312 decay top`. This is for a weight decay at which the rest size `top` has
`2 · top ^ 3 ≥ √9312`, which holds up to the decay `100` (`half_of_small`).

`LeastRoads` has weights of each road alone that reach it.

The proof sums the scores over the quotients and the differences (`QuotientTable`), takes the 97
heights of the table that is left (`exists_heights`) and minds each of them by itself: one height
costs at least `floorAt` (`floorAt_least`).
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (partSize partSize_mul partSize_nonneg)

attribute [local instance] fact97

/-- **No size at all is lower than the rest size**, if the unit fits at least half of its line
there. -/
lemma floorAt_least {gain decay top : ℝ} (rests : IsRestSize gain decay top)
    (half : gain ≤ 2 * top ^ 3) {size : ℝ} (size_nonneg : 0 ≤ size) :
    floorAt gain decay top ≤ floorAt gain decay size := by
  have positive := rests.1
  have same : floorAt gain decay size - floorAt gain decay top = (size - top) ^ 2 *
      (1 / 2 * size ^ 4 + size ^ 3 * top + 3 / 2 * size ^ 2 * top ^ 2 +
        (2 * top ^ 3 - gain) * (size + top / 2)) := by
    rw [floorAt, floorAt, ← rests.2.1]
    ring
  have lower : 0 ≤ (size - top) ^ 2 * (1 / 2 * size ^ 4 + size ^ 3 * top +
      3 / 2 * size ^ 2 * top ^ 2 + (2 * top ^ 3 - gain) * (size + top / 2)) := by
    have := mul_nonneg (sub_nonneg.2 half) (by positivity : 0 ≤ size + top / 2)
    positivity
  linarith

/-- For a decay up to `100` the rest size of the gain `√9312` is that large. -/
lemma half_of_small {decay top : ℝ} (rests : IsRestSize √9312 decay top) (small : decay ≤ 100) :
    √9312 ≤ 2 * top ^ 3 := by
  have steep : 96 ≤ √9312 := Real.le_sqrt_of_sq_le (by norm_num)
  by_contra below
  have large : 2.8 < top := by
    refine lt_of_pow_lt_pow_left₀ 3 rests.1.le ?_
    norm_num
    linarith [rests.2.2]
  have wide : 48 < √9312 - top ^ 3 := by linarith
  have product := mul_lt_mul large wide.le (by norm_num) rests.1.le
  rw [rests.2.1] at product
  norm_num at product
  linarith

/-- The size of a product of two functions of two places. -/
lemma partSize_product {index other : Type*} [Fintype index] [Fintype other] (first : index → ℂ)
    (second : other → ℂ) : partSize (fun place : index × other => first place.1 * second place.2) =
      partSize first * partSize second := by
  rw [← partSize_mul, partSize, Fintype.sum_prod_type]

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The half of a unit that is a function of `(a, b)`. -/
def pairHalf (common : ComplexCommon k) (other : ComplexOther l) : k ⊕ l → Pair → ℂ :=
  Sum.elim (fun which pair => complexFirst common which pair.1 * complexSecond common which pair.2)
    fun which => complexFirst other which

/-- The half of a unit that is a function of `c` and the candidate. -/
def sumHalf (common : ComplexCommon k) (other : ComplexOther l) : k ⊕ l → ZMod 97 × ZMod 97 → ℂ :=
  Sum.elim (fun which => complexThird common which)
    fun which pair => complexSecond other which pair.1 * complexThird other which pair.2

/-- The two halves of the units write the scores of both roads. -/
lemma sum_halves (common : ComplexCommon k) (other : ComplexOther l) (question : Question)
    (candidate : ZMod 97) : ∑ which, pairHalf common other which question.1 *
      sumHalf common other which (question.2, candidate) =
        (complexRoadScores commonCut common + complexRoadScores otherCut other)
          (question, candidate) := by
  rw [Fintype.sum_sum_type]
  simp only [pairHalf, sumHalf, Sum.elim_inl, Sum.elim_inr, PiLp.add_apply]
  refine congrArg₂ (· + ·) rfl (sum_congr rfl fun which _ => ?_)
  exact (mul_assoc _ _ _).symm

omit [Fintype k] [Fintype l] in
/-- The product of the sizes of the two halves is that of the three parts. -/
lemma partSize_halves (common : ComplexCommon k) (other : ComplexOther l) (which : k ⊕ l) :
    partSize (pairHalf common other which) * partSize (sumHalf common other which) =
      Sum.elim (complexPrice common) (complexPrice other) which := by
  cases which with
  | inl which =>
    simp only [pairHalf, sumHalf, Sum.elim_inl, complexPrice]
    rw [partSize_product (complexFirst common which) (complexSecond common which)]
  | inr which =>
    simp only [pairHalf, sumHalf, Sum.elim_inr, complexPrice]
    rw [partSize_product (complexSecond other which) (complexThird other which), mul_assoc]

/-- **The weight decay of both roads pays for the products of the halves.** -/
lemma three_mul_halves_le (common : ComplexCommon k) (other : ComplexOther l) :
    3 * ∑ which, (partSize (pairHalf common other which) *
      partSize (sumHalf common other which)) ^ (2 / 3 : ℝ) ≤ ‖common‖ ^ 2 + ‖other‖ ^ 2 := by
  refine le_trans (le_of_eq ?_) (add_le_add (three_mul_price_rpow_le common)
    (three_mul_price_rpow_le other))
  simp only [partSize_halves]
  rw [← mul_add, Fintype.sum_sum_type]
  rfl

/-- **The least loss of a network of both roads with a weight decay.** The weights are complex, all
questions are seen and nothing is given. For any numbers of units and any mix of the two roads the
loss is at least that of 97 units at the rest size `top`. -/
theorem answerLoss_ge {decay top : ℝ} (decay_nonneg : 0 ≤ decay)
    (rests : IsRestSize √9312 decay top) (half : √9312 ≤ 2 * top ^ 3) (common : ComplexCommon k)
    (other : ComplexOther l) :
    451632 + 97 * floorAt √9312 decay top ≤ answerLoss decay common other := by
  obtain ⟨height, nonneg, near, powers⟩ := exists_heights
    (fun here => writtenQuotients (pairHalf common other here))
    (fun here => readDifferences (sumHalf common other here)) (Real.sqrt_nonneg 9312)
    (EuclideanSpace.basisFun (ZMod 97) ℂ)
  have error := near.trans (sum_norm_sq_table_le _ _ _ (sum_halves common other))
  have shorter := (powers (2 / 3) (by norm_num) (by norm_num)).trans
    (sum_le_sum fun which _ => Real.rpow_le_rpow (mul_nonneg (norm_nonneg _) (norm_nonneg _))
      (mul_le_mul (norm_writtenQuotients_le (pairHalf common other which))
        (norm_readDifferences_le (sumHalf common other which)) (norm_nonneg _)
          (partSize_nonneg _)) (by norm_num))
  have pays := (mul_le_mul_of_nonneg_left shorter (by norm_num : (0 : ℝ) ≤ 3)).trans
    (three_mul_halves_le common other)
  have single (which) : 4656 + floorAt √9312 decay top ≤
      1 / 2 * (height which - √9312) ^ 2 + 3 / 2 * decay * height which ^ (2 / 3 : ℝ) := by
    set size := height which ^ (1 / 3 : ℝ) with size_eq
    have cube : size ^ 3 = height which := by
      rw [size_eq, ← Real.rpow_natCast, ← Real.rpow_mul (nonneg which)]
      norm_num
    have square : height which ^ (2 / 3 : ℝ) = size ^ 2 := by
      rw [size_eq, ← Real.rpow_natCast, ← Real.rpow_mul (nonneg which)]
      norm_num
    have least := floorAt_least rests half (Real.rpow_nonneg (nonneg which) (1 / 3 : ℝ))
    have root := Real.sq_sqrt (show (0 : ℝ) ≤ 9312 by norm_num)
    rw [← size_eq] at least
    rw [square, ← cube]
    refine (add_le_add_right least 4656).trans_eq ?_
    rw [floorAt]
    linear_combination (-1 / 2 : ℝ) * root
  have total := sum_le_sum fun which (_ : which ∈ univ) => single which
  have places : (Module.finrank ℂ Quotients : ℝ) = 97 := by
    rw [finrank_euclideanSpace, ZMod.card]
    norm_num
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, places, sum_add_distrib, ← mul_sum,
    ← mul_sum] at total
  have weigh := mul_le_mul_of_nonneg_left pays (by positivity : 0 ≤ decay / 2)
  rw [answerLoss, roadsLoss]
  linarith

end Transformer.TwoBases.TwoRoads
