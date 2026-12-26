module

public import Transformer.TwoBases.TwoRoads.KeptFamilies
public import Transformer.TwoBases.TwoRoads.Slopes

/-!
# What two roads with real weights pay for given scores

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs. A tool of
`PriceReal`.

`network_costs_of_family` is `KeptFamilies` for the network of `Defs`, with units of both roads in
any numbers. Let the scores of the two roads together, summed over the quotients and the
differences, keep an orthonormal family of functions of the quotient. Then for each member the
products of the sizes of the three parts (`realPrice`) add up to `√9312` at least, and the squares
of the weights to `3 · 9312 ^ (1 / 3)`.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (partSize)

attribute [local instance] fact97

/-- The size of a unit's product: that of its three parts, multiplied. -/
noncomputable def realPrice {unit first second third : Type*} [Fintype first] [Fintype second]
    [Fintype third] (weights : RoadWeights unit first second third) (which : unit) : ℝ :=
  realSize (firstPart weights which) * realSize (secondPart weights which) *
    realSize (thirdPart weights which)

/-- The weight decay goes with the power `2 / 3` of the products. -/
lemma three_mul_realPrice_le {unit first second third : Type*} [Fintype unit] [Fintype first]
    [Fintype second] [Fintype third] (weights : RoadWeights unit first second third) :
    3 * ∑ which, realPrice weights which ^ (2 / 3 : ℝ) ≤ ‖weights‖ ^ 2 := by
  rw [norm_sq_weights, mul_sum]
  exact sum_le_sum fun which _ => three_mul_rpow_le (realSize_nonneg _) (realSize_nonneg _)
    (realSize_nonneg _)

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **What two roads with real weights pay for scores that keep a family of functions of the
quotient**: `√9312` in products for each member, and `3 · 9312 ^ (1 / 3)` in squares of weights. -/
theorem network_costs_of_family {index : Type*} [Fintype index] {family : index → Quotients}
    (orthonormal : Orthonormal ℂ family) {scores : Question → ZMod 97 → ℝ}
    {common : CommonWeights k} {other : OtherWeights l}
    (fits : ∀ question candidate, commonScores common (question, candidate) +
      otherScores other (question, candidate) = scores question candidate)
    (keeps : ∀ which quotient, ∑ difference, blockSum (fun question candidate =>
      (scores question candidate : ℂ)) quotient difference * family which difference =
        9312 * family which quotient) :
    Fintype.card index * √9312 ≤ ∑ which, realPrice common which + ∑ which, realPrice other which ∧
      Fintype.card index * (3 * (9312 : ℝ) ^ (1 / 3 : ℝ)) ≤ ‖common‖ ^ 2 + ‖other‖ ^ 2 := by
  set first : k ⊕ l → Pair → ℂ := Sum.elim (fun which pair => ((firstPart common which pair.1 *
    secondPart common which pair.2 : ℝ) : ℂ)) fun which pair => (firstPart other which pair : ℂ)
    with first_eq
  set second : k ⊕ l → ZMod 97 × ZMod 97 → ℂ := Sum.elim (fun which pair =>
    (thirdPart common which pair : ℂ)) fun which pair => ((secondPart other which pair.1 *
      thirdPart other which pair.2 : ℝ) : ℂ) with second_eq
  have writes (question : Question) (candidate : ZMod 97) : ∑ which, first which question.1 *
      second which (question.2, candidate) = (scores question candidate : ℂ) := by
    rw [Fintype.sum_sum_type, ← fits, commonScores_apply, otherScores_apply]
    push_cast
    simp only [first_eq, second_eq, Sum.elim_inl, Sum.elim_inr, Complex.ofReal_mul, mul_assoc]
  have one (which : k) : partSize (first (.inl which)) * partSize (second (.inl which)) =
      realPrice common which := by
    simp only [first_eq, second_eq, Sum.elim_inl]
    rw [partSize_ofReal fun pair : Pair => firstPart common which pair.1 *
      secondPart common which pair.2, partSize_ofReal (thirdPart common which), realSize_mul,
      realPrice]
  have two (which : l) : partSize (first (.inr which)) * partSize (second (.inr which)) =
      realPrice other which := by
    simp only [first_eq, second_eq, Sum.elim_inr]
    rw [partSize_ofReal fun pair : ZMod 97 × ZMod 97 => secondPart other which pair.1 *
      thirdPart other which pair.2, partSize_ofReal (firstPart other which), realSize_mul,
      realPrice, mul_assoc]
  constructor
  · have price := price_ge_of_family orthonormal writes keeps
    rw [Fintype.sum_sum_type] at price
    simpa only [one, two] using price
  · have powers := root_price_ge_of_family orthonormal writes keeps
    rw [Fintype.sum_sum_type] at powers
    simp only [one, two] at powers
    linarith [three_mul_realPrice_le common, three_mul_realPrice_le other]

end Transformer.TwoBases.TwoRoads
