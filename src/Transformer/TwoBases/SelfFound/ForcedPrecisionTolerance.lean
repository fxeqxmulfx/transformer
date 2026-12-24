module

public import Transformer.TwoBases.SelfFound.ForcedPrecisionBases

/-!
# Two bases within a tolerance

Source: the claim T8c of the question whether product units find their bases by themselves, for a
network whose scores come close to the labels of `a / b + c`.

`two_bases_near`: two layers of 97 product units with `m` channels and weights at most `r ≥ 1`, and
a tolerance `ε ≤ 1`. If every score is within `ε / (209 · 97⁶ R¹²)` of its label, where
`R = 97 m r⁴`, then every unit is within `ε` of a multiple of a Dirichlet character or of an
additive wave.

The precision is computed and far from sharp. With `m = 97` channels and weights at most `1` it is
below `10⁻⁶¹ ε`, far below the rounding of a run in floating point. So the theorem says that the two
bases are stable, at a linear rate, and does not certify a trained network.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {weights : TwoLayerWeights k l channel} {weightBound : ℝ}

/-- **T8c for a tolerance.** Scores within `ε / (209 · 97⁶ R¹²)` of the labels of `a / b + c`, with
`R = 97 m r⁴`, put every unit within `ε ≤ 1` of a multiple of a Dirichlet character or of a wave. -/
theorem two_bases_near [Nonempty channel] (firstWidth : Fintype.card k = 97)
    (secondWidth : Fintype.card l = 97) (one_le : 1 ≤ weightBound)
    (bounded : ‖weights‖ ≤ weightBound) {tolerance : ℝ} (positive : 0 < tolerance)
    (le_one : tolerance ≤ 1)
    (near : ∀ question candidate, ‖weightScores weights question candidate -
      (if candidate = answer question then 1 else 0)‖ ≤
        tolerance / (209 * 97 ^ 6 * (97 * Fintype.card channel * weightBound ^ 4) ^ 12)) :
    (∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
      (∃ scale ≠ 0, ∀ b, ‖weights.2.1 j b - scale * conj (character j b)‖ ≤ tolerance) ∧
      ∃ scale, ∀ a ≠ 0, ‖weights.1 j a - scale * character j a‖ ≤ tolerance) ∧
    ∃ wave : l ≃ AddChar (ZMod 97) ℂ, ∀ unit,
      (∃ scale ≠ 0, ∀ c, ‖weights.2.2.2.2.1 unit c - scale * wave unit c‖ ≤ tolerance) ∧
      ∃ scale ≠ 0, ∀ q, ‖weights.2.2.2.2.2 unit q - scale * conj (wave unit q)‖ ≤ tolerance := by
  have hchannel : (1 : ℝ) ≤ Fintype.card channel := Nat.one_le_cast.mpr Fintype.card_pos
  obtain ⟨largest, hlargest⟩ : ∃ largest : ℝ,
      largest = 97 * Fintype.card channel * weightBound ^ 4 := ⟨_, rfl⟩
  have hone : 1 ≤ largest := by
    rw [hlargest]
    calc (1 : ℝ) = 1 * 1 * 1 ^ 4 := by norm_num
      _ ≤ 97 * Fintype.card channel * weightBound ^ 4 := by gcongr; norm_num
  rw [← hlargest] at near
  have hprecision : 209 * 97 ^ 6 * largest ^ 12 *
      (tolerance / (209 * 97 ^ 6 * largest ^ 12)) = tolerance := by field_simp
  have hsmaller : ∀ (factor : ℝ) (first second : ℕ), 0 ≤ factor → factor ≤ 209 → first ≤ 6 →
      second ≤ 12 → factor * 97 ^ first * largest ^ second *
        (tolerance / (209 * 97 ^ 6 * largest ^ 12)) ≤ tolerance := by
    intro factor first second hfactor hle hfirst hsecond
    refine le_trans ?_ hprecision.le
    gcongr
    norm_num
  obtain ⟨⟨character, surjective, first⟩, wave, second⟩ := two_bases_within_precision firstWidth
    secondWidth one_le bounded hlargest (by
      refine lt_of_lt_of_le ?_ le_one
      refine lt_of_lt_of_eq ?_ hprecision
      gcongr
      norm_num) near
  refine ⟨⟨character, surjective, fun j => ?_⟩, wave, fun unit => ?_⟩
  · obtain ⟨⟨scale, hscale, hvalue⟩, other, hother⟩ := first j
    exact ⟨⟨scale, hscale, fun b => (hvalue b).trans (hsmaller 8 3 4 (by norm_num) (by norm_num)
      (by norm_num) (by norm_num))⟩, other, fun a ha => (hother a ha).trans
      (hsmaller 24 4 7 (by norm_num) (by norm_num) (by norm_num) (by norm_num))⟩
  · obtain ⟨⟨scale, hscale, hvalue⟩, other, hother, hother'⟩ := second unit
    exact ⟨⟨scale, hscale, fun c => (hvalue c).trans (hsmaller 8 3 4 (by norm_num) (by norm_num)
      (by norm_num) (by norm_num))⟩, other, hother, fun q => (hother' q).trans
      (hsmaller 100 6 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num))⟩

example := two_bases_near (weights := networkWeights) (weightBound := 1) (tolerance := 1 / 100)
  card_quotientLayer (AddChar.card_eq.trans (ZMod.card 97)) le_rfl norm_networkWeights_le
  (by norm_num) (by norm_num) (networkWeights_near (by positivity))

end Transformer.TwoBases.SelfFound
