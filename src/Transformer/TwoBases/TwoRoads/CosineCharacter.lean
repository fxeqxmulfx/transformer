module

public import Transformer.TwoBases.TwoRoads.RealCharacter
public import Transformer.TwoBases.TwoRoads.Sine
public import Transformer.TwoBases.TwoRoads.WithoutLegendre

/-!
# A unit of the common road for each character that is not real

Source: `experiments/capri_milli_convergence/tracks/roads.md`, the common road, which divides by one
Dirichlet character; `characters.md` in the same folder of the branch `why-characters`.

A real row can not hold a character that is not real, but it can hold its real part. Let
`cosineWeights character here` be the unit of the common road that reads `a` and `b` in the real
part of the character, with the real part at `q - c` as its table. Each part has the size `1`.

`inner_missedScores_cosineWeights`: it holds `√4656 ≈ 68.2` of what the guess of the standstill
misses. This is the most that a unit without the Legendre symbol can hold
(`inner_missedScores_common_le_of_no_legendre`), and as much as a wave holds in the other road
(`inner_missedScores_sineWeights`). So for the 94 characters that are not real neither road has an
advantage in steepness, and the `√2` of `Slopes` belongs to the Legendre symbol only.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair fact97)
open Transformer.TwoBases.Standstill (sum_units)

attribute [local instance] fact97

variable {character : ZMod 96}

/-- The row of `a`, of size `1`. -/
noncomputable def cosineNumerator (character : ZMod 96) (number : ZMod 97) : ℝ :=
  realCharacter character number / √48

/-- The row of `b`, of size `1`. -/
noncomputable def cosineDenominator (character : ZMod 96) (number : (ZMod 97)ˣ) : ℝ :=
  realCharacter character number / √48

/-- The table of the sums: the real part of the character at `q - c`, of size `1`. -/
noncomputable def cosineSums (character : ZMod 96) (pair : ZMod 97 × ZMod 97) : ℝ :=
  realCharacter character (pair.2 - pair.1) / √4656

lemma realSize_cosineNumerator (not_real : character + character ≠ 0) :
    realSize (cosineNumerator character) = 1 :=
  realSize_div (by norm_num) (sum_realCharacter_sq not_real)

lemma realSize_cosineDenominator (not_real : character + character ≠ 0) :
    realSize (cosineDenominator character) = 1 :=
  realSize_div (by norm_num) (sum_realCharacter_sq_units not_real)

lemma realSize_cosineSums (not_real : character + character ≠ 0) :
    realSize (cosineSums character) = 1 := by
  refine realSize_div (by norm_num) ?_
  rw [Fintype.sum_prod_type]
  have row (summand : ZMod 97) :
      ∑ candidate, realCharacter character (candidate - summand) ^ 2 = 48 := by
    rw [← sum_realCharacter_sq not_real]
    exact Equiv.sum_comp (Equiv.subRight summand) fun number => realCharacter character number ^ 2
  simp only [row, sum_const, card_univ, ZMod.card]
  norm_num

variable {k : Type*} [Fintype k] [DecidableEq k]

/-- **The unit of the common road for one character** with real weights. -/
noncomputable def cosineWeights (character : ZMod 96) (here : k) : CommonWeights k :=
  oneUnit here (cosineNumerator character) (cosineDenominator character) (cosineSums character)

/-- The weights have `partMean 3 = 1`. -/
lemma norm_sq_cosineWeights (not_real : character + character ≠ 0) (here : k) :
    ‖cosineWeights character here‖ ^ 2 = 3 := by
  rw [cosineWeights, norm_sq_oneUnit, realSize_cosineNumerator not_real,
    realSize_cosineDenominator not_real, realSize_cosineSums not_real]
  norm_num

/-- **Every character that is not real makes the common road as steep as a wave makes the other**:
`√4656`. The characters that are left out are the constant one and the Legendre symbol. -/
theorem inner_missedScores_cosineWeights (not_real : character + character ≠ 0) (here : k) :
    ⟪missedScores, commonScores (cosineWeights character here)⟫_ℝ = √4656 := by
  have nontrivial : character ≠ 0 := fun zero => not_real (by rw [zero, add_zero])
  have even : lessMean (fun pair : Pair => cosineNumerator character pair.1 *
      cosineDenominator character pair.2) = fun pair : Pair => cosineNumerator character pair.1 *
        cosineDenominator character pair.2 := by
    funext pair
    have nothing : ∑ other : (ZMod 97)ˣ, cosineDenominator character other = 0 := by
      simp only [cosineDenominator, ← sum_div]
      rw [sum_units (function := realCharacter character) (realCharacter_zero _),
        sum_realCharacter nontrivial, zero_div]
    simp only [lessMean, ← mul_sum, nothing]
    ring
  have divides (quotient : ZMod 97) : quotientSum (fun pair : Pair =>
      cosineNumerator character pair.1 * cosineDenominator character pair.2) quotient =
        realCharacter character quotient := by
    have term (number : (ZMod 97)ˣ) : cosineNumerator character (quotient * number) *
        cosineDenominator character number = realCharacter character (quotient * number) *
          realCharacter character number / 48 := by
      rw [cosineNumerator, cosineDenominator, div_mul_div_comm, Real.mul_self_sqrt (by norm_num)]
    simp only [quotientSum, term, ← sum_div]
    rw [sum_units (function := fun number => realCharacter character (quotient * number) *
      realCharacter character number) (by simp [realCharacter_zero]),
      sum_realCharacter_mul not_real]
    ring
  have adds (quotient : ZMod 97) : differenceSum (cosineSums character) quotient =
      97 / √4656 * realCharacter character quotient := by
    simp only [differenceSum, cosineSums, add_sub_cancel_right, sum_const, card_univ, ZMod.card,
      nsmul_eq_mul]
    push_cast
    ring
  have held := sum_missed_mul_eq (𝕜 := ℝ) (fun pair : Pair => cosineNumerator character pair.1 *
    cosineDenominator character pair.2) (cosineSums character)
  have scores : commonScores (cosineWeights character here) = product commonCut
      (cosineNumerator character) (cosineDenominator character) (cosineSums character) :=
    roadScores_oneUnit _ _ _ _ _
  rw [scores, inner_missedScores]
  refine held.trans ?_
  have term (quotient : ZMod 97) : realCharacter character quotient * (97 / √4656 *
      realCharacter character quotient) = 97 / √4656 * realCharacter character quotient ^ 2 := by
    ring
  simp only [even, divides, adds, term, ← mul_sum, sum_realCharacter_sq not_real]
  rw [div_mul_eq_mul_div, div_eq_iff (by positivity), Real.mul_self_sqrt (by norm_num)]
  norm_num

/-- **The bound of `WithoutLegendre` is reached**: here is a unit whose row of `a` holds nothing of
the Legendre symbol, whose parts have the size `1`, and that holds `√4656`. -/
example : ∑ number, cosineNumerator 1 number * legendre number = 0 ∧
    realSize (cosineNumerator 1) * realSize (cosineDenominator 1) * realSize (cosineSums 1) = 1 ∧
      ⟪missedScores, product commonCut (cosineNumerator 1) (cosineDenominator 1)
        (cosineSums 1)⟫_ℝ = √4656 := by
  have not_real : (1 : ZMod 96) + 1 ≠ 0 := by decide
  refine ⟨?_, ?_, ?_⟩
  · simp only [cosineNumerator, div_mul_eq_mul_div, ← sum_div,
      sum_realCharacter_mul_legendre not_real, zero_div]
  · rw [realSize_cosineNumerator not_real, realSize_cosineDenominator not_real,
      realSize_cosineSums not_real]
    norm_num
  · rw [← inner_missedScores_cosineWeights not_real (0 : Fin 2)]
    exact congrArg _ (roadScores_oneUnit _ _ _ _ _).symm

/-- The first character: as steep as a wave. -/
example : ⟪missedScores, commonScores (cosineWeights 1 (0 : Fin 2))⟫_ℝ =
    ⟪missedScores, otherScores (l := Fin 2) (sineWeights 4 0)⟫_ℝ := by
  rw [inner_missedScores_cosineWeights (by decide), inner_missedScores_sineWeights (by decide)]

end Transformer.TwoBases.TwoRoads
