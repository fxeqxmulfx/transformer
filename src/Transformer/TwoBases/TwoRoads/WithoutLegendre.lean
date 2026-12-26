module

public import Transformer.TwoBases.TwoRoads.RealRows

/-!
# Without the Legendre symbol the common road is no steeper than the other

Source: `experiments/capri_milli_convergence/tracks/roads.md`: which road grows faster. `Slopes` has
the bounds `√9312` for the common road and `√4656` for the other. The factor `√2` between them is
that of the Legendre symbol alone, which tells the squares from the other numbers and does not
divide.

`inner_missedScores_common_le_of_no_legendre`: let one of the two rows of a unit of the common road
hold nothing of the symbol. Then with real weights the unit holds at most `√4656` times its three
sizes of what the guess of the standstill misses, as much as a unit of the other road can.

The reason is that of `inner_missedScores_other_le`. A real row holds a character and its conjugate
alike, so at most half of its square is at one of them. `CosineCharacter` has units that reach the
bound, one for each of the 94 characters that are not real.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair fact97)
open Transformer.TwoBases.Standstill (card_units sum_units)

attribute [local instance] fact97

/-- A sum over the nonzero numbers leaves the number `0` out. -/
lemma sum_units_le {function : ZMod 97 → ℝ} (nonneg : ∀ number, 0 ≤ function number) :
    ∑ number : (ZMod 97)ˣ, function number ≤ ∑ number, function number := by
  have erased := sum_units (function := fun number => if number = 0 then 0 else function number)
    (by simp)
  simp only [Units.ne_zero, ite_false] at erased
  rw [erased]
  refine sum_le_sum fun number _ => ?_
  split_ifs
  · exact nonneg _
  · exact le_rfl

/-- **Without the Legendre symbol a unit of the common road is at most `√4656` steep**, with real
weights: as steep as a unit of the other road can be. It is enough that one of the two rows holds
nothing of the symbol. -/
theorem inner_missedScores_common_le_of_no_legendre {numerator : ZMod 97 → ℝ}
    {denominator : (ZMod 97)ˣ → ℝ} (none : ∑ number, numerator number * legendre number = 0 ∨
      ∑ number : (ZMod 97)ˣ, denominator number * legendre number = 0)
    (sums : ZMod 97 × ZMod 97 → ℝ) :
    ⟪missedScores, product commonCut numerator denominator sums⟫_ℝ ≤
      √4656 * (realSize numerator * realSize denominator * realSize sums) := by
  set mean := (∑ number, denominator number) / 96 with mean_eq
  set level := fun number : (ZMod 97)ˣ => denominator number - mean with level_eq
  set held := fun quotient : (ZMod 97)ˣ => ∑ place : (ZMod 97)ˣ,
    numerator ((quotient * place : (ZMod 97)ˣ) : ZMod 97) * level place with held_eq
  have flat : ∑ number, level number = 0 := by
    rw [level_eq, sum_sub_distrib, sum_const, card_univ, card_units, nsmul_eq_mul,
      mean_eq]
    push_cast
    ring
  have shorter : ∑ number, level number ^ 2 ≤ ∑ number, denominator number ^ 2 := by
    have expand : ∑ number, level number ^ 2 = ∑ number, denominator number ^ 2 -
        96 * mean ^ 2 := by
      have term (number : (ZMod 97)ˣ) : level number ^ 2 = denominator number ^ 2 -
          2 * mean * level number - mean ^ 2 := by
        rw [level_eq]
        ring
      rw [sum_congr rfl fun number _ => term number, sum_sub_distrib, sum_sub_distrib, ← mul_sum,
        flat, sum_const, card_univ, card_units, nsmul_eq_mul]
      push_cast
      ring
    linarith [sq_nonneg mean]
  have whole : ⟪missedScores, product commonCut numerator denominator sums⟫_ℝ =
      ∑ quotient : (ZMod 97)ˣ, held quotient * differenceSum sums quotient := by
    have turned := sum_missed_mul_eq (𝕜 := ℝ)
      (fun pair : Pair => numerator pair.1 * denominator pair.2) sums
    have less (pair : Pair) : lessMean (fun pair : Pair => numerator pair.1 * denominator pair.2)
        pair = numerator pair.1 * level pair.2 := by
      simp only [lessMean, ← mul_sum, level_eq, mean_eq]
      ring
    rw [inner_missedScores]
    refine turned.trans ?_
    have zero : quotientSum (lessMean fun pair : Pair => numerator pair.1 * denominator pair.2) 0 *
        differenceSum sums 0 = 0 := by
      simp only [quotientSum, less, zero_mul, ← mul_sum, flat, mul_zero]
    rw [← sum_units (function := fun quotient => quotientSum (lessMean fun pair : Pair =>
      numerator pair.1 * denominator pair.2) quotient * differenceSum sums quotient) zero]
    refine sum_congr rfl fun quotient _ => ?_
    simp only [quotientSum, less, held_eq, Units.val_mul]
  have first : √(∑ quotient, held quotient ^ 2) ≤
      √48 * (realSize numerator * realSize denominator) := by
    have none' : ∑ number : (ZMod 97)ˣ, numerator number * legendre number = 0 ∨
        ∑ number : (ZMod 97)ˣ, level number * legendre number = 0 := by
      refine none.imp (fun nothing => ?_) fun nothing => ?_
      · rwa [sum_units (function := fun number => numerator number * legendre number)
          (by rw [legendre_zero, mul_zero])]
      · simp only [level_eq, sub_mul, sum_sub_distrib, nothing, ← mul_sum, sum_legendre_units]
        ring
    have squares := sum_sq_quotients_le flat none'
    have units : ∑ number : (ZMod 97)ˣ, numerator number ^ 2 ≤ ∑ number, numerator number ^ 2 :=
      sum_units_le (function := fun number => numerator number ^ 2) fun _ => sq_nonneg _
    refine Real.sqrt_le_iff.2 ⟨mul_nonneg (Real.sqrt_nonneg _) (mul_nonneg
      (realSize_nonneg _) (realSize_nonneg _)), squares.trans ?_⟩
    rw [mul_pow, mul_pow, Real.sq_sqrt (by norm_num), sq_realSize, sq_realSize, mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_mul units shorter
      (sum_nonneg fun _ _ => sq_nonneg _) (sum_nonneg fun _ _ => sq_nonneg _)) (by norm_num)
  have second : √(∑ quotient : (ZMod 97)ˣ, differenceSum sums quotient ^ 2) ≤
      √97 * realSize sums := by
    have bound := partSize_differenceSum_le fun pair => (sums pair : ℂ)
    rw [partSize_ofReal sums] at bound
    refine le_trans (Real.sqrt_le_sqrt ?_) bound
    have cast (quotient : ZMod 97) : ‖differenceSum (fun pair => (sums pair : ℂ)) quotient‖ ^ 2 =
        differenceSum sums quotient ^ 2 := by
      rw [← sq_abs (differenceSum sums quotient), ← Real.norm_eq_abs, ← Complex.norm_real]
      simp only [differenceSum]
      push_cast
      rfl
    simp only [cast]
    exact sum_units_le (function := fun quotient => differenceSum sums quotient ^ 2)
      fun _ => sq_nonneg _
  rw [whole]
  calc _ ≤ √(∑ quotient, held quotient ^ 2) *
        √(∑ quotient : (ZMod 97)ˣ, differenceSum sums quotient ^ 2) :=
        Real.sum_mul_le_sqrt_mul_sqrt _ _ _
    _ ≤ √48 * (realSize numerator * realSize denominator) * (√97 * realSize sums) :=
        mul_le_mul first second (Real.sqrt_nonneg _) (mul_nonneg (Real.sqrt_nonneg _)
          (mul_nonneg (realSize_nonneg _) (realSize_nonneg _)))
    _ = _ := by
        rw [show (4656 : ℝ) = 48 * 97 by norm_num, Real.sqrt_mul (by norm_num)]
        ring

end Transformer.TwoBases.TwoRoads
