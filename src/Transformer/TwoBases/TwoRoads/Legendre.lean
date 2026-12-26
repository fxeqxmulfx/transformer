module

public import Mathlib.NumberTheory.LegendreSymbol.QuadraticChar.Basic
public import Transformer.TwoBases.Standstill.Character
public import Transformer.TwoBases.TwoRoads.OneUnit
public import Transformer.TwoBases.TwoRoads.Slopes

/-!
# The steepest way into the common road: the Legendre symbol

Source: `experiments/capri_milli_convergence/tracks/roads.md`, the common road, which divides by a
character and adds by a table; `characters.md` in the same folder of the branch `why-characters`,
where the real character, 48, leads first in 11 of 16 runs.

`legendre` is `1` at the squares modulo 97 and `-1` at the other nonzero numbers. It is the one real
character that is not constant, so a row of `a` and a row of `b` can hold it whole.

* `legendreWeights here`: one unit of the common road reads `a` and `b` in the symbol, and its table
  has the symbol of `q - c`. Each part has the size `1`.
* `inner_missedScores_legendreWeights`: it holds `√9312` of what the guess of the standstill misses,
  the most that any product of the common road of this size holds.

The symbol tells the squares from the other numbers, and nothing more. Such a unit alone does not
divide: it leaves 48 candidates alike.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (missed partMean sum_ite_card sum_units)

attribute [local instance] fact97

/-- The Legendre symbol modulo 97: `1` at the squares, `-1` at the others, `0` at `0`. -/
def legendre (number : ZMod 97) : ℝ := (quadraticChar (ZMod 97) number : ℝ)

lemma legendre_zero : legendre 0 = 0 := by
  rw [legendre, MulChar.map_zero, Int.cast_zero]

lemma legendre_mul (first second : ZMod 97) :
    legendre (first * second) = legendre first * legendre second := by
  rw [legendre, map_mul, Int.cast_mul]
  rfl

lemma legendre_sq (number : ZMod 97) : legendre number ^ 2 = if number = 0 then 0 else 1 := by
  split_ifs with zero
  · rw [zero, legendre_zero]
    norm_num
  · rw [legendre, ← Int.cast_pow, quadraticChar_sq_one zero, Int.cast_one]

lemma sum_legendre : ∑ number, legendre number = 0 := by
  have nothing := quadraticChar_sum_zero (F := ZMod 97) (by rw [ZMod.ringChar_zmod_n]; decide)
  simp only [legendre]
  exact_mod_cast nothing

lemma sum_legendre_sq : ∑ number, legendre number ^ 2 = 96 := by
  simp only [legendre_sq, sum_ite_card]
  norm_num

/-- The symbol does not see the sign. -/
lemma legendre_neg (number : ZMod 97) : legendre (-number) = legendre number := by
  have one : quadraticChar (ZMod 97) (-1) = 1 := by
    rw [quadraticChar_neg_one (by rw [ZMod.ringChar_zmod_n]; decide), ZMod.card]
    decide
  rw [← neg_one_mul, legendre_mul, legendre, one, Int.cast_one, one_mul]

lemma sum_legendre_units : ∑ number : (ZMod 97)ˣ, legendre number = 0 := by
  rw [sum_units (function := legendre) legendre_zero, sum_legendre]

lemma sum_legendre_sq_units : ∑ number : (ZMod 97)ˣ, legendre number ^ 2 = 96 := by
  rw [sum_units (function := fun number => legendre number ^ 2) (by simp [legendre_zero]),
    sum_legendre_sq]

/-- The row of `a`, of size `1`. -/
noncomputable def legendreNumerator (number : ZMod 97) : ℝ := legendre number / √96

/-- The row of `b`, of size `1`. -/
noncomputable def legendreDenominator (number : (ZMod 97)ˣ) : ℝ := legendre number / √96

/-- The table of the sums: the symbol of `q - c`, of size `1`. -/
noncomputable def legendreSums (pair : ZMod 97 × ZMod 97) : ℝ := legendre (pair.2 - pair.1) / √9312

lemma realSize_legendreNumerator : realSize legendreNumerator = 1 :=
  realSize_div (by norm_num) sum_legendre_sq

lemma realSize_legendreDenominator : realSize legendreDenominator = 1 :=
  realSize_div (by norm_num) sum_legendre_sq_units

lemma realSize_legendreSums : realSize legendreSums = 1 := by
  refine realSize_div (by norm_num) ?_
  rw [Fintype.sum_prod_type]
  have row (summand : ZMod 97) : ∑ candidate, legendre (candidate - summand) ^ 2 = 96 := by
    rw [← sum_legendre_sq]
    exact Equiv.sum_comp (Equiv.subRight summand) fun number => legendre number ^ 2
  simp only [row, sum_const, card_univ, ZMod.card]
  norm_num

variable {k : Type*} [Fintype k] [DecidableEq k]

/-- **The steepest unit of the common road.** -/
noncomputable def legendreWeights (here : k) : CommonWeights k :=
  oneUnit here legendreNumerator legendreDenominator legendreSums

lemma commonScores_legendreWeights (here : k) : commonScores (legendreWeights here) =
    product commonCut legendreNumerator legendreDenominator legendreSums :=
  roadScores_oneUnit _ _ _ _ _

/-- The weights have `partMean 3 = 1`. -/
lemma norm_sq_legendreWeights (here : k) : ‖legendreWeights here‖ ^ 2 = 3 := by
  rw [legendreWeights, norm_sq_oneUnit, realSize_legendreNumerator, realSize_legendreDenominator,
    realSize_legendreSums]
  norm_num

/-- The scores have the size `1`. -/
lemma norm_commonScores_legendreWeights (here : k) :
    ‖commonScores (legendreWeights here)‖ = 1 := by
  rw [commonScores_legendreWeights, norm_product, realSize_legendreNumerator,
    realSize_legendreDenominator, realSize_legendreSums]
  norm_num

/-- What the two rows give together, summed over the pairs with one quotient. -/
lemma quotientSum_legendre (quotient : ZMod 97) : quotientSum
    (fun pair : Pair => legendreNumerator pair.1 * legendreDenominator pair.2) quotient =
      legendre quotient := by
  have term (denominator : (ZMod 97)ˣ) : legendreNumerator (quotient * denominator) *
      legendreDenominator denominator = legendre quotient / 96 * legendre denominator ^ 2 := by
    have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 96 by norm_num)
    rw [legendreNumerator, legendreDenominator, legendre_mul, div_mul_div_comm, root]
    ring
  rw [quotientSum, sum_congr rfl fun denominator _ => term denominator, ← mul_sum,
    sum_legendre_sq_units]
  ring

lemma differenceSum_legendre (quotient : ZMod 97) :
    differenceSum legendreSums quotient = 97 / √9312 * legendre quotient := by
  simp only [differenceSum, legendreSums, add_sub_cancel_right, sum_const, card_univ, ZMod.card,
    nsmul_eq_mul]
  push_cast
  ring

/-- **The Legendre symbol makes the common road as steep as it can be**: `√9312`. -/
theorem inner_missedScores_legendreWeights (here : k) :
    ⟪missedScores, commonScores (legendreWeights here)⟫_ℝ = √9312 := by
  have even : lessMean (fun pair : Pair => legendreNumerator pair.1 * legendreDenominator pair.2) =
      fun pair : Pair => legendreNumerator pair.1 * legendreDenominator pair.2 := by
    funext pair
    have nothing : ∑ other : (ZMod 97)ˣ, legendreDenominator other = 0 := by
      simp only [legendreDenominator, ← sum_div, sum_legendre_units, zero_div]
    simp only [lessMean, ← mul_sum, nothing]
    ring
  have held : ∑ question, ∑ candidate, missed question candidate *
      ((legendreNumerator question.1.1 * legendreDenominator question.1.2) *
        legendreSums (question.2, candidate)) = _ :=
    sum_missed_mul_eq (𝕜 := ℝ) (fun pair => legendreNumerator pair.1 * legendreDenominator pair.2)
      legendreSums
  rw [commonScores_legendreWeights, inner_missedScores]
  refine held.trans ?_
  have term (quotient : ZMod 97) : legendre quotient * (97 / √9312 * legendre quotient) =
      97 / √9312 * legendre quotient ^ 2 := by ring
  simp only [even, quotientSum_legendre, differenceSum_legendre, term, ← mul_sum, sum_legendre_sq]
  rw [div_mul_eq_mul_div, div_eq_iff (by positivity), Real.mul_self_sqrt (by norm_num)]
  norm_num

end Transformer.TwoBases.TwoRoads
