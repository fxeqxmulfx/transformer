module

public import Transformer.TwoBases.SelfFound.ForcedPrecisionQuotientLayer
public import Transformer.TwoBases.SelfFound.ForcedPrecisionSum
public import Transformer.TwoBases.SelfFound.ForcedStable

/-!
# Scores close to the labels of `a / b + c`: how close the two layers are to the two bases

Source: the claim T8c of the question whether product units find their bases by themselves, for a
network whose scores come within some precision `δ` of the labels.

* `norm_firstLayerReading_le`, `norm_secondLayerReadout_le`: with 97 units in each layer, `m`
  channels and weights at most `r`, what one layer hands to the other is at most `R = 97 m r⁴`.
* `two_bases_within_precision`: if `208 · 97⁶ R¹² δ < 1`, every unit of the first layer is a
  Dirichlet character and every unit of the second an additive wave, up to distances linear in `δ`.

The first layer is read off the questions with `c = 0` and the second off those with `b = 1`, as in
`ForcedBases`. The constants are derived and far from sharp: the precision they ask for is much
smaller than the rounding of a training run, so the theorems give the form of the dependence and do
not certify a run.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97PrecisionBases : Fact (Nat.Prime 97) := ⟨by decide⟩

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {weights : TwoLayerWeights k l channel} {weightBound precision : ℝ}

/-- Every weight is at most the norm of the weights. -/
lemma weights_le (bounded : ‖weights‖ ≤ weightBound) :
    (∀ j a, ‖weights.1 j a‖ ≤ weightBound) ∧ (∀ j b, ‖weights.2.1 j b‖ ≤ weightBound) ∧
      (∀ j i, ‖weights.2.2.1 j i‖ ≤ weightBound) ∧
      (∀ unit i, ‖weights.2.2.2.1 unit i‖ ≤ weightBound) ∧
      (∀ unit c, ‖weights.2.2.2.2.1 unit c‖ ≤ weightBound) ∧
      ∀ unit q, ‖weights.2.2.2.2.2 unit q‖ ≤ weightBound := by
  have nonneg := (norm_nonneg weights).trans bounded
  simpa only [Prod.norm_def, sup_le_iff, pi_norm_le_iff_of_nonneg nonneg] using bounded

/-- What the second layer reads from the first is at most `97 m r⁴`. -/
lemma norm_firstLayerReading_le (firstWidth : Fintype.card k = 97)
    (bounded : ‖weights‖ ≤ weightBound) (unit : l) (a : ZMod 97) :
    ‖firstLayerReading weights.1 weights.2.1 weights.2.2.1 weights.2.2.2.1 unit a‖ ≤
      97 * Fintype.card channel * weightBound ^ 4 := by
  obtain ⟨hnumerator, hdenominator, hwrite, hread, -, -⟩ := weights_le bounded
  have hinner : ∀ i, ‖∑ j, weights.1 j a * weights.2.1 j 1 * weights.2.2.1 j i‖ ≤
      97 * (weightBound * weightBound * weightBound) := fun i => by
    have h := norm_errors_le (fun j => norm_mul_le_of_le (hnumerator j a) (hdenominator j 1))
      fun j => hwrite j i
    rwa [firstWidth, Nat.cast_ofNat] at h
  refine (norm_errors_le (hread unit) hinner).trans (le_of_eq ?_)
  ring

/-- What a unit of the first layer adds to a score is at most `97 m r⁴`. -/
lemma norm_secondLayerReadout_le (secondWidth : Fintype.card l = 97)
    (bounded : ‖weights‖ ≤ weightBound) (j : k) (q : ZMod 97) :
    ‖secondLayerReadout weights.2.2.1 weights.2.2.2.1 weights.2.2.2.2.1 weights.2.2.2.2.2 j q‖ ≤
      97 * Fintype.card channel * weightBound ^ 4 := by
  obtain ⟨-, -, hwrite, hread, hsummand, hout⟩ := weights_le bounded
  have h := norm_errors_le (fun unit => norm_mul_le_of_le
    (norm_errors_le (hread unit) (hwrite j)) (hsummand unit 0)) fun unit => hout unit q
  rw [secondWidth, Nat.cast_ofNat] at h
  refine h.trans (le_of_eq ?_)
  ring

/-- The weights of the explicit network of `network_fits`. -/
noncomputable def networkWeights :
    TwoLayerWeights (Option (MulChar (ZMod 97) ℂ)) (AddChar (ZMod 97) ℂ) (ZMod 97) :=
  (quotientNumerator, quotientDenominator, quotientOut, fun wave => ⇑wave, fun wave => ⇑wave,
    networkOut)

/-- They are at most `1`. -/
lemma norm_networkWeights_le : ‖networkWeights‖ ≤ 1 := by
  simp only [Prod.norm_def, sup_le_iff, pi_norm_le_iff_of_nonneg zero_le_one]
  exact ⟨fun j => (quotientLayer_bounded j).1, fun j => (quotientLayer_bounded j).2.1,
    fun j => (quotientLayer_bounded j).2.2, fun wave x => (characterLayer_bounded wave x).1,
    fun wave x => (characterLayer_bounded wave x).1, fun wave x =>
      (characterLayer_bounded wave x).2.2⟩

/-- Its scores are within every precision of the labels. -/
lemma networkWeights_near (nonneg : 0 ≤ precision) (question : Question) (candidate : ZMod 97) :
    ‖weightScores networkWeights question candidate -
      (if candidate = answer question then 1 else 0)‖ ≤ precision := by
  rwa [weightScores, networkWeights, network_fits, sub_self, norm_zero]

/-- **T8c with a computed precision.** Two layers of 97 product units, `m ≥ 1` channels between
them, weights at most `r ≥ 1`, and scores within `δ` of the labels of `a / b + c`, where
`208 · 97⁶ R¹² δ < 1` with `R = 97 m r⁴`. Every unit of the first layer is a Dirichlet character in
`b` and, off `a = 0`, in `a`, and every unit of the second is an additive wave in `c` and in the
answer, up to distances linear in `δ`. All characters and waves occur, and the multiples in `b`, in
`c` and in the answer are not zero. -/
theorem two_bases_within_precision [Nonempty channel] (firstWidth : Fintype.card k = 97)
    (secondWidth : Fintype.card l = 97) (one_le : 1 ≤ weightBound)
    (bounded : ‖weights‖ ≤ weightBound) {largest : ℝ}
    (hlargest : largest = 97 * Fintype.card channel * weightBound ^ 4)
    (small : 208 * 97 ^ 6 * largest ^ 12 * precision < 1)
    (near : ∀ question candidate, ‖weightScores weights question candidate -
      (if candidate = answer question then 1 else 0)‖ ≤ precision) :
    (∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
      (∃ scale ≠ 0, ∀ b, ‖weights.2.1 j b - scale * conj (character j b)‖ ≤
        8 * 97 ^ 3 * largest ^ 4 * precision) ∧
      ∃ scale, ∀ a ≠ 0, ‖weights.1 j a - scale * character j a‖ ≤
        24 * 97 ^ 4 * largest ^ 7 * precision) ∧
    ∃ wave : l ≃ AddChar (ZMod 97) ℂ, ∀ unit,
      (∃ scale ≠ 0, ∀ c, ‖weights.2.2.2.2.1 unit c - scale * wave unit c‖ ≤
        8 * 97 ^ 3 * largest ^ 4 * precision) ∧
      ∃ scale ≠ 0, ∀ q, ‖weights.2.2.2.2.2 unit q - scale * conj (wave unit q)‖ ≤
        100 * 97 ^ 6 * largest ^ 10 * precision := by
  obtain ⟨hnumerator, hdenominator, -, -, hsummand, hout⟩ := weights_le bounded
  have hchannel : (1 : ℝ) ≤ Fintype.card channel := Nat.one_le_cast.mpr Fintype.card_pos
  have hbound : weightBound ≤ largest := by
    rw [hlargest]
    calc weightBound = 1 * 1 * weightBound ^ 1 := by ring
      _ ≤ 97 * Fintype.card channel * weightBound ^ 4 := by gcongr <;> norm_num
  have hone := one_le.trans hbound
  constructor
  · obtain ⟨character, surjective, units⟩ := quotient_units_within_precision firstWidth hone
      (fun j a => (hnumerator j a).trans hbound) (fun j b => (hdenominator j b).trans hbound)
      (fun j y => (norm_secondLayerReadout_le secondWidth bounded j y).trans hlargest.ge) small
      fun a b y => by
        have h := near ((a, b), 0) y
        rwa [weightScores, scores_at_summand_zero, answer, add_zero] at h
    refine ⟨character, surjective, fun j => ⟨⟨_, fun h => ?_, (units j).2.1⟩, _, (units j).2.2⟩⟩
    have hlarge := (units j).1
    rw [h, norm_zero, mul_zero] at hlarge
    exact absurd hlarge (by norm_num)
  · have hcard : ((Fintype.card (ZMod 97) : ℕ) : ℝ) = 97 := by rw [ZMod.card]; norm_num
    obtain ⟨wave, units⟩ := units_within_precision (G := ZMod 97)
      (left := firstLayerReading weights.1 weights.2.1 weights.2.2.1 weights.2.2.2.1)
      (secondWidth.trans (ZMod.card 97).symm) hone
      (fun unit x => ⟨(norm_firstLayerReading_le firstWidth bounded unit x).trans hlargest.ge,
        (hsummand unit x).trans hbound, (hout unit x).trans hbound⟩) (by rwa [hcard])
      fun a c q => by
        have h := near ((a, 1), c) q
        rwa [weightScores, scores_at_denominator_one, answer, Units.val_one, div_one] at h
    rw [hcard] at units
    refine ⟨wave, fun unit => ?_⟩
    obtain ⟨hlarge, -, hright, hanswer⟩ := units unit
    have nonzero : firstLayerReading weights.1 weights.2.1 weights.2.2.1 weights.2.2.2.1 unit 0 *
        weights.2.2.2.2.1 unit 0 ≠ 0 := fun h => by
      rw [h, norm_zero, mul_zero] at hlarge
      exact absurd hlarge (by norm_num)
    exact ⟨⟨_, right_ne_zero_of_mul nonzero, hright⟩, ⟨_, inv_ne_zero (mul_ne_zero
      (Nat.cast_ne_zero.mpr Fintype.card_ne_zero) nonzero), hanswer⟩⟩

example := two_bases_within_precision (weights := networkWeights) (weightBound := 1)
  (precision := 1 / 10 ^ 63) card_quotientLayer (AddChar.card_eq.trans (ZMod.card 97)) le_rfl
  norm_networkWeights_le rfl (by rw [ZMod.card]; norm_num) (networkWeights_near (by positivity))

end Transformer.TwoBases.SelfFound
