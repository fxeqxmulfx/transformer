module

public import Transformer.TwoBases.TwoRoads.Legendre
public import Transformer.TwoBases.TwoRoads.Sine

/-!
# The Legendre symbol and a sine do not feel each other

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the two roads race in one network.

What the scores of the two roads share is a sum over the pairs of units, one of each road, of two
numbers (`inner_commonScores_otherScores`): `divideTogether`, what the rows of `a` and `b` of the
one share with the table of the divisions of the other, and `addTogether`, what the table of the
sums of the one shares with the rows of `c` and the candidate of the other.

For the unit of `Legendre` and that of `Sine` both numbers are `0`, because the symbol does not see
the sign and the sine changes with it (`divideTogether_line`, `addTogether_line`). So not only the
scores share nothing: no small change of the weights of one road makes its scores feel those of the
other (`quiet_common`, `quiet_other`).
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)

attribute [local instance] fact97

variable {k l : Type*}

/-- What the rows of a unit of the common road share with the table of divisions of a unit of the
other. -/
def divideTogether (common : CommonWeights k) (other : OtherWeights l) (here : k) (there : l) : ℝ :=
  ∑ pair : Pair, firstPart common here pair.1 * secondPart common here pair.2 *
    firstPart other there pair

/-- What the table of sums of a unit of the common road shares with the rows of a unit of the
other. -/
def addTogether (common : CommonWeights k) (other : OtherWeights l) (here : k) (there : l) : ℝ :=
  ∑ pair : ZMod 97 × ZMod 97, thirdPart common here pair *
    (secondPart other there pair.1 * thirdPart other there pair.2)

/-- A sum of products of two numbers that are both `0` somewhere is flat there. -/
lemma hasFDerivAt_sum_mul_of_zero {index Space : Type*} [Fintype index] [NormedAddCommGroup Space]
    [NormedSpace ℝ Space] {first second : index → Space → ℝ} {point : Space}
    (first_smooth : ∀ which, DifferentiableAt ℝ (first which) point)
    (second_smooth : ∀ which, DifferentiableAt ℝ (second which) point)
    (first_zero : ∀ which, first which point = 0) (second_zero : ∀ which, second which point = 0) :
    HasFDerivAt (fun place => ∑ which, first which place * second which place)
      (0 : Space →L[ℝ] ℝ) point := by
  have total := HasFDerivAt.fun_sum fun which (_ : which ∈ (univ : Finset index)) =>
    (first_smooth which).hasFDerivAt.fun_mul (second_smooth which).hasFDerivAt
  refine total.congr_fderiv ?_
  simp [first_zero, second_zero]

variable [DecidableEq k] [DecidableEq l] {wave : ZMod 97}

/-- The symbol and a sine share nothing: one is even and the other odd. -/
lemma sum_legendre_mul_sine (wave : ZMod 97) :
    ∑ number, legendre number * sine wave number = 0 := by
  have turned := Equiv.sum_comp (Equiv.neg (ZMod 97)) fun number =>
    legendre number * sine wave number
  simp only [Equiv.neg_apply, legendre_neg, sine_neg, mul_neg, sum_neg_distrib] at turned
  linarith

lemma divideTogether_line (wave : ZMod 97) (first second : ℝ) (one here : k) (two there : l) :
    divideTogether (first • legendreWeights one) (second • sineWeights wave two) here there =
      0 := by
  have rows (pair : Pair) : firstPart (first • legendreWeights one) here pair.1 *
      secondPart (first • legendreWeights one) here pair.2 *
        firstPart (second • sineWeights wave two) there pair =
      (if here = one then first ^ 2 else 0) * (if there = two then second else 0) *
        (legendreNumerator pair.1 * legendreDenominator pair.2 * sineDivisions wave pair) := by
    change first * (if here = one then legendreNumerator pair.1 else 0) *
      (first * (if here = one then legendreDenominator pair.2 else 0)) *
        (second * (if there = two then sineDivisions wave pair else 0)) = _
    split_ifs <;> ring
  have nothing : ∑ pair : Pair, legendreNumerator pair.1 * legendreDenominator pair.2 *
      sineDivisions wave pair = 0 := by
    have sorted := sum_pair_eq fun quotient pair => legendreNumerator pair.1 *
      legendreDenominator pair.2 * (sine wave quotient / √4656)
    refine sorted.trans ?_
    have inner (quotient : ZMod 97) : ∑ denominator : (ZMod 97)ˣ,
        legendreNumerator (quotient * denominator) * legendreDenominator denominator *
          (sine wave quotient / √4656) = legendre quotient * sine wave quotient / √4656 := by
      refine (sum_mul _ _ _).symm.trans ((congrArg (· * (sine wave quotient / √4656))
        (quotientSum_legendre quotient)).trans ?_)
      ring
    refine (sum_congr rfl fun quotient _ => inner quotient).trans ?_
    exact (sum_div _ _ _).symm.trans (by rw [sum_legendre_mul_sine, zero_div])
  rw [divideTogether, sum_congr rfl fun pair _ => rows pair, ← mul_sum, nothing, mul_zero]

lemma addTogether_line (wave_ne : wave ≠ 0) (first second : ℝ) (one here : k) (two there : l) :
    addTogether (first • legendreWeights one) (second • sineWeights wave two) here there = 0 := by
  have rows (pair : ZMod 97 × ZMod 97) : thirdPart (first • legendreWeights one) here pair *
      (secondPart (second • sineWeights wave two) there pair.1 *
        thirdPart (second • sineWeights wave two) there pair.2) =
      (if here = one then first else 0) * (if there = two then second ^ 2 else 0) *
        (legendreSums pair * (cosineSummand wave pair.1 * sineCandidate wave pair.2)) := by
    change first * (if here = one then legendreSums pair else 0) *
      (second * (if there = two then cosineSummand wave pair.1 else 0) *
        (second * (if there = two then sineCandidate wave pair.2 else 0))) = _
    split_ifs <;> ring
  have nothing : ∑ pair : ZMod 97 × ZMod 97, legendreSums pair *
      (cosineSummand wave pair.1 * sineCandidate wave pair.2) = 0 := by
    have sorted (summand : ZMod 97) : ∑ candidate, legendreSums (summand, candidate) *
        (cosineSummand wave summand * sineCandidate wave candidate) =
          ∑ quotient, legendre quotient / √9312 *
            (cosineSummand wave summand * sineCandidate wave (quotient + summand)) := by
      rw [← Equiv.sum_comp (Equiv.addRight summand)]
      simp only [Equiv.coe_addRight, legendreSums, add_sub_cancel_right]
    rw [Fintype.sum_prod_type, sum_congr rfl fun summand _ => sorted summand, sum_comm]
    simp only [← mul_sum]
    have inner (quotient : ZMod 97) : legendre quotient / √9312 * ∑ summand,
        cosineSummand wave summand * sineCandidate wave (quotient + summand) =
          legendre quotient * sine wave quotient / √9312 := by
      rw [show ∑ summand, cosineSummand wave summand * sineCandidate wave (quotient + summand) = _
        from differenceSum_sine wave_ne quotient]
      ring
    rw [sum_congr rfl fun quotient _ => inner quotient, ← sum_div, sum_legendre_mul_sine, zero_div]
  rw [addTogether, sum_congr rfl fun pair _ => rows pair, ← mul_sum, nothing, mul_zero]

variable [Fintype k] [Fintype l]

omit [DecidableEq k] [DecidableEq l] in
/-- **What the two roads share** is a sum over the pairs of their units. -/
theorem inner_commonScores_otherScores (common : CommonWeights k) (other : OtherWeights l) :
    ⟪commonScores common, otherScores other⟫_ℝ =
      ∑ units : k × l, divideTogether common other units.1 units.2 *
        addTogether common other units.1 units.2 := by
  have term (place : Place) : ⟪commonScores common place, otherScores other place⟫_ℝ =
      ∑ units : k × l, (firstPart common units.1 place.1.1.1 *
        secondPart common units.1 place.1.1.2 * firstPart other units.2 place.1.1) *
          (thirdPart common units.1 (place.1.2, place.2) *
            (secondPart other units.2 place.1.2 * thirdPart other units.2 place.2)) := by
    change otherScores other place * commonScores common place = _
    rw [mul_comm, commonScores_apply common place.1 place.2,
      otherScores_apply other place.1 place.2, sum_mul_sum, Fintype.sum_prod_type]
    exact sum_congr rfl fun here _ => sum_congr rfl fun there _ => by ring
  rw [PiLp.inner_apply, sum_congr rfl fun place _ => term place, sum_comm]
  refine sum_congr rfl fun units _ => ?_
  rw [divideTogether, addTogether, sum_mul_sum, ← Fintype.sum_prod_type',
    ← Equiv.sum_comp (Equiv.prodAssoc Pair (ZMod 97) (ZMod 97)).symm]
  rfl

lemma differentiable_weight {index : Type*} [Fintype index] (here : index) :
    Differentiable ℝ fun weights : EuclideanSpace ℝ index => weights here :=
  (contDiff_euclidean.1 contDiff_id here).differentiable (n := 1) one_ne_zero

/-- **At the Legendre symbol no change of the common road feels a sine** in the other. -/
theorem quiet_common (wave_ne : wave ≠ 0) (first second : ℝ) (here : k) (there : l) :
    HasFDerivAt (fun common : CommonWeights k => ⟪commonScores common,
      otherScores (second • sineWeights wave there)⟫_ℝ) (0 : CommonWeights k →L[ℝ] ℝ)
        (first • legendreWeights here) := by
  simp only [inner_commonScores_otherScores]
  refine hasFDerivAt_sum_mul_of_zero (fun units => ?_) (fun units => ?_)
    (fun units => divideTogether_line _ _ _ _ _ _ _)
      fun units => addTogether_line wave_ne _ _ _ _ _ _
  · exact DifferentiableAt.fun_sum fun pair _ => (((differentiable_weight _ _).mul
      (differentiable_weight _ _)).mul_const _)
  · exact DifferentiableAt.fun_sum fun pair _ => (differentiable_weight _ _).mul_const _

/-- **At a sine no change of the other road feels the Legendre symbol** in the common one. -/
theorem quiet_other (wave_ne : wave ≠ 0) (first second : ℝ) (here : k) (there : l) :
    HasFDerivAt (fun other : OtherWeights l => ⟪commonScores (first • legendreWeights here),
      otherScores other⟫_ℝ) (0 : OtherWeights l →L[ℝ] ℝ) (second • sineWeights wave there) := by
  simp only [inner_commonScores_otherScores]
  refine hasFDerivAt_sum_mul_of_zero (fun units => ?_) (fun units => ?_)
    (fun units => divideTogether_line _ _ _ _ _ _ _)
      fun units => addTogether_line wave_ne _ _ _ _ _ _
  · exact DifferentiableAt.fun_sum fun pair _ => (differentiable_weight _ _).const_mul _
  · exact DifferentiableAt.fun_sum fun pair _ => ((differentiable_weight _ _).mul
      (differentiable_weight _ _)).const_mul _

/-- Their scores share nothing. -/
lemma inner_lines (wave : ZMod 97) (first second : ℝ) (here : k) (there : l) :
    ⟪commonScores (first • legendreWeights here), otherScores (second • sineWeights wave there)⟫_ℝ =
      0 := by
  rw [inner_commonScores_otherScores]
  exact sum_eq_zero fun units _ => by rw [divideTogether_line, zero_mul]

example := quiet_common (wave := 4) (by decide) 1 1 (0 : Fin 2) (0 : Fin 3)

example := quiet_other (wave := 4) (by decide) 1 1 (0 : Fin 2) (0 : Fin 3)

end Transformer.TwoBases.TwoRoads
