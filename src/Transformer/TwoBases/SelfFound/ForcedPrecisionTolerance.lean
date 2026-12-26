module

public import Transformer.TwoBases.SelfFound.ForcedPrecisionBases

/-!
# Two bases within a tolerance

Source: the claim T8c of the question whether product units find their bases by themselves, for a
network whose scores come close to the labels of `a / b + c`.

* `two_bases_near`: two layers of 97 product units with `m` channels and weights at most `r ≥ 1`,
  and a tolerance `ε ≤ 1`. If every score is within `ε / (209 · 97⁶ R¹²)` of its label, where
  `R = 97 m r⁴`, then every unit is within `ε` of a multiple of a Dirichlet character or of an
  additive wave.
* `two_bases_near_in_proportion`: under the same condition the distance is at most `ε` times the
  size of this multiple, so it says something of small units too.

The precision is computed and far from sharp. With `m = 97` channels and weights at most `1` it is
below `10⁻⁶¹ ε`, far below the rounding of a run in floating point. So the theorems say that the two
bases are stable, at a linear rate, and do not certify a trained network.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {weights : TwoLayerWeights k l channel} {weightBound : ℝ}

/-- `R = 97 m r⁴` is at least `1`. -/
lemma one_le_reach [Nonempty channel] (one_le : 1 ≤ weightBound) :
    1 ≤ 97 * (Fintype.card channel : ℝ) * weightBound ^ 4 := by
  have hchannel : (1 : ℝ) ≤ Fintype.card channel := Nat.one_le_cast.mpr Fintype.card_pos
  calc (1 : ℝ) = 1 * 1 * 1 ^ 4 := by norm_num
    _ ≤ 97 * Fintype.card channel * weightBound ^ 4 := by gcongr; norm_num

/-- The distances of `two_bases_within_precision` at the precision of `two_bases_near`. -/
lemma error_le [Nonempty channel] (one_le : 1 ≤ weightBound) {tolerance : ℝ}
    (nonneg : 0 ≤ tolerance) (factor : ℝ) (first second : ℕ)
    (factor_le : factor ≤ 209) (first_le : first ≤ 6) (second_le : second ≤ 12) :
    factor * 97 ^ first * (97 * Fintype.card channel * weightBound ^ 4) ^ second *
      (tolerance / (209 * 97 ^ 6 * (97 * Fintype.card channel * weightBound ^ 4) ^ 12)) ≤
        tolerance := by
  have hone := one_le_reach (channel := channel) one_le
  set reach : ℝ := 97 * Fintype.card channel * weightBound ^ 4
  have hprecision : 209 * 97 ^ 6 * reach ^ 12 *
      (tolerance / (209 * 97 ^ 6 * reach ^ 12)) = tolerance := by field_simp
  refine le_trans ?_ hprecision.le
  gcongr
  norm_num

/-- The precision of `two_bases_near` is enough for `two_bases_within_precision`. -/
lemma precision_lt [Nonempty channel] (one_le : 1 ≤ weightBound) {tolerance : ℝ}
    (positive : 0 < tolerance) (le_one : tolerance ≤ 1) :
    208 * 97 ^ 6 * (97 * Fintype.card channel * weightBound ^ 4) ^ 12 *
      (tolerance / (209 * 97 ^ 6 * (97 * Fintype.card channel * weightBound ^ 4) ^ 12)) < 1 := by
  have hone := one_le_reach (channel := channel) one_le
  set reach : ℝ := 97 * Fintype.card channel * weightBound ^ 4
  have hprecision : 209 * 97 ^ 6 * reach ^ 12 *
      (tolerance / (209 * 97 ^ 6 * reach ^ 12)) = tolerance := by field_simp
  refine lt_of_lt_of_le (lt_of_lt_of_eq ?_ hprecision) le_one
  gcongr
  norm_num

lemma scale_ne_zero {reach : ℝ} {scale : ℂ} (large : 1 ≤ 388 * reach ^ 2 * ‖scale‖) :
    scale ≠ 0 := fun zero => by
  rw [zero, norm_zero, mul_zero] at large
  exact absurd large (by norm_num)

/-- **T8c for a tolerance.** Scores within `ε / (209 · 97⁶ R¹²)` of the labels of `a / b + c`, with
`R = 97 m r⁴`, put every unit within `ε ≤ 1` of a multiple of a Dirichlet character or of a wave.

**What it does not say.** `ε` is a distance and not a share, so the conclusion also holds of every
function with values of at most `ε / 2`, and of one without weights. In the network of least weight
decay the values are near `0.22`, and only for `ε` well below that does the theorem tell its units
from others. `two_bases_near_in_proportion` has the distance in proportion to the multiple. -/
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
  obtain ⟨⟨character, surjective, first⟩, wave, second⟩ := two_bases_within_precision firstWidth
    secondWidth one_le bounded rfl (precision_lt one_le positive le_one) near
  refine ⟨⟨character, surjective, fun j => ?_⟩, wave, fun unit => ?_⟩
  · obtain ⟨⟨scale, hscale, hvalue⟩, other, hother⟩ := first j
    exact ⟨⟨scale, scale_ne_zero hscale, fun b => (hvalue b).trans (error_le one_le positive.le
      8 3 4 (by norm_num) (by norm_num) (by norm_num))⟩, other, fun a ha =>
      (hother a ha).trans (error_le one_le positive.le 24 4 7 (by norm_num) (by norm_num)
        (by norm_num))⟩
  · obtain ⟨⟨scale, hscale, hvalue⟩, other, hother, hother'⟩ := second unit
    exact ⟨⟨scale, scale_ne_zero hscale, fun c => (hvalue c).trans (error_le one_le positive.le
      8 3 4 (by norm_num) (by norm_num) (by norm_num))⟩, other, fun zero => by
        rw [zero, norm_zero, mul_zero] at hother; exact absurd hother (by norm_num),
      fun q => (hother' q).trans (error_le one_le positive.le 100 6 10 (by norm_num) (by norm_num)
        (by norm_num))⟩

example := two_bases_near (weights := networkWeights) (weightBound := 1) (tolerance := 1 / 100)
  card_quotientLayer (AddChar.card_eq.trans (ZMod.card 97)) le_rfl norm_networkWeights_le
  (by norm_num) (by norm_num) (networkWeights_near (by positivity))

/-- **The same in proportion to the units.** Under the condition of `two_bases_near` the distance of
each unit from a multiple `scale * character` or `scale * wave` is at most `ε` times the size of
`scale`. For `ε < 1` such a unit has no weight `0` in these functions. So a network with an empty
unit, or with one that is zero at some denominator, does not meet the condition.

**What it does not say.** How large `scale` is, and nothing of the numerators, for which
`two_bases_near` has the absolute distance only. One unit may answer to `a = 0` only. -/
theorem two_bases_near_in_proportion [Nonempty channel] (firstWidth : Fintype.card k = 97)
    (secondWidth : Fintype.card l = 97) (one_le : 1 ≤ weightBound)
    (bounded : ‖weights‖ ≤ weightBound) {tolerance : ℝ} (positive : 0 < tolerance)
    (le_one : tolerance ≤ 1)
    (near : ∀ question candidate, ‖weightScores weights question candidate -
      (if candidate = answer question then 1 else 0)‖ ≤
        tolerance / (209 * 97 ^ 6 * (97 * Fintype.card channel * weightBound ^ 4) ^ 12)) :
    (∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
      ∃ scale ≠ 0, ∀ b, ‖weights.2.1 j b - scale * conj (character j b)‖ ≤ tolerance * ‖scale‖) ∧
    ∃ wave : l ≃ AddChar (ZMod 97) ℂ, ∀ unit,
      (∃ scale ≠ 0, ∀ c, ‖weights.2.2.2.2.1 unit c - scale * wave unit c‖ ≤
        tolerance * ‖scale‖) ∧
      ∃ scale ≠ 0, ∀ q, ‖weights.2.2.2.2.2 unit q - scale * conj (wave unit q)‖ ≤
        tolerance * ‖scale‖ := by
  have hnonneg : 0 ≤ 97 * (Fintype.card channel : ℝ) * weightBound ^ 4 :=
    zero_le_one.trans (one_le_reach one_le)
  have first_error := error_le (channel := channel) one_le positive.le (8 * 388 / 97) 4 6
    (by norm_num) (by norm_num) (by norm_num)
  have out_error := error_le (channel := channel) one_le positive.le 100 6 12
    (by norm_num) (by norm_num) (by norm_num)
  obtain ⟨⟨character, surjective, first⟩, wave, second⟩ := two_bases_within_precision firstWidth
    secondWidth one_le bounded rfl (precision_lt one_le positive le_one) near
  set reach : ℝ := 97 * Fintype.card channel * weightBound ^ 4
  set precision := tolerance / (209 * 97 ^ 6 * reach ^ 12)
  have precision_nonneg : 0 ≤ precision := by positivity
  have share {error : ℝ} {scale : ℂ} (large : 1 ≤ 388 * reach ^ 2 * ‖scale‖)
      (small : error ≤ 8 * 97 ^ 3 * reach ^ 4 * precision) : error ≤ tolerance * ‖scale‖ := by
    refine small.trans ((le_mul_of_one_le_right (by positivity) large).trans ?_)
    calc _ = 8 * 388 / 97 * 97 ^ 4 * reach ^ 6 * precision * ‖scale‖ := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right first_error (norm_nonneg scale)
  refine ⟨⟨character, surjective, fun j => ?_⟩, wave, fun unit => ?_⟩
  · obtain ⟨⟨scale, hscale, hvalue⟩, -⟩ := first j
    exact ⟨scale, scale_ne_zero hscale, fun b => share hscale (hvalue b)⟩
  · obtain ⟨⟨scale, hscale, hvalue⟩, other, hother, hother'⟩ := second unit
    refine ⟨⟨scale, scale_ne_zero hscale, fun c => share hscale (hvalue c)⟩, other, fun zero => by
      rw [zero, norm_zero, mul_zero] at hother; exact absurd hother (by norm_num), fun q => ?_⟩
    refine (hother' q).trans ((le_mul_of_one_le_right (by positivity) hother).trans ?_)
    calc _ = 100 * 97 ^ 6 * reach ^ 12 * precision * ‖other‖ := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right out_error (norm_nonneg other)

example := two_bases_near_in_proportion (weights := networkWeights) (weightBound := 1)
  (tolerance := 1 / 100) card_quotientLayer (AddChar.card_eq.trans (ZMod.card 97)) le_rfl
  norm_networkWeights_le (by norm_num) (by norm_num) (networkWeights_near (by positivity))

end Transformer.TwoBases.SelfFound
