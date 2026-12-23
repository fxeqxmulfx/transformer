module

public import Transformer.TwoBases.SelfFound.SizeDecay
public import Transformer.TwoBases.SelfFound.SizeTwoLayers

/-!
# Two layers for `a / b + c` cost at least `6 · 97 · (97 · 96) ^ (1/6)`

Source: the question whether weight decay makes product units find the two bases of `a / b + c` by
themselves. The two layers may have any number of units and any number of channels.

* `least_decay_two_layers`: two layers that reproduce the labels have together a weight decay of at
  least `6 · 97 · (97 · 96) ^ (1/6)`.
* `products_of_least_decay`: in two layers that attain this, `numerator j a · denominator j b`
  depends on the quotient `a / b` alone, in every unit of the first layer, and
  `summand u c · out u q` on the difference `q - c` alone, in every unit of the second.

The proof follows the `97` functions of `shiftFrame` through the network. Their volume grows by the
factor `(97 · 96) ^ 97`, and each layer multiplies it by at most `(decay / (3 · 97)) ^ (3 · 97)`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {write : k → channel → ℂ}
  {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}

/-- The weight decay of a layer does not see the order of its three functions. -/
lemma weightDecay_rotate {A B C k : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype k]
    (first : k → A → ℂ) (second : k → B → ℂ) (third : k → C → ℂ) :
    weightDecay first second third = weightDecay second third first :=
  Finset.sum_congr rfl fun j _ => by ring

lemma weightDecay_nonneg {A B C k : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype k]
    (first : k → A → ℂ) (second : k → B → ℂ) (third : k → C → ℂ) :
    0 ≤ weightDecay first second third :=
  Finset.sum_nonneg fun j _ => by positivity

/-- Two steps that each multiply a volume by a bounded factor, and a known gain of both: the factors
are large enough for the gain, and when they are only just large enough, no step wastes any. -/
lemma two_steps {count : ℕ} (count_ne : count ≠ 0) {start middle finish gain first second : ℝ}
    (start_pos : 0 < start) (first_nonneg : 0 ≤ first) (second_nonneg : 0 ≤ second)
    (gain_pos : 0 < gain) (earlier : middle ≤ start * (second ^ 3) ^ count)
    (later : finish ≤ middle * (first ^ 3) ^ count) (known : finish = start * gain ^ count) :
    gain ≤ (first * second) ^ 3 ∧ ((first * second) ^ 3 = gain →
      start * (second ^ 3) ^ count ≤ middle ∧ middle * (first ^ 3) ^ count ≤ finish) := by
  have hboth : finish ≤ start * ((first * second) ^ 3) ^ count := by
    calc finish ≤ start * (second ^ 3) ^ count * (first ^ 3) ^ count :=
          later.trans (mul_le_mul_of_nonneg_right earlier (by positivity))
      _ = _ := by rw [mul_pow first, mul_pow (first ^ 3)]; ring
  constructor
  · rw [known] at hboth
    exact le_of_pow_le_pow_left₀ count_ne (by positivity) (le_of_mul_le_mul_left hboth start_pos)
  · intro attained
    have hfinish : finish = start * (second ^ 3) ^ count * (first ^ 3) ^ count := by
      rw [known, ← attained, mul_pow first, mul_pow (first ^ 3)]
      ring
    have hfirst : 0 < (first ^ 3) ^ count := by
      have : first ≠ 0 := fun h => by simp [h, gain_pos.ne] at attained
      positivity
    refine ⟨le_of_mul_le_mul_right (hfinish ▸ later) hfirst, ?_⟩
    rw [hfinish]
    exact mul_le_mul_of_nonneg_right earlier hfirst.le

/-- What the volume says about two layers that reproduce the labels of `a / b + c`. -/
lemma volume_of_fits_two_layers
    (fits : FitsQuotientSum numerator denominator write read summand out) :
    (9312 : ℝ) ≤ (weightDecay numerator denominator write / 291 *
      (weightDecay read summand out / 291)) ^ 3 ∧
    ((weightDecay numerator denominator write / 291 *
        (weightDecay read summand out / 291)) ^ 3 = 9312 →
      (∀ j, ∃ quotient : ZMod 97 → ℂ, ∀ a (b : (ZMod 97)ˣ),
        numerator j a * denominator j b = quotient (a / b)) ∧
      ∀ u, ∃ difference : ZMod 97 → ℂ, ∀ c q, summand u c * out u q = difference (q - c)) := by
  classical
  have htable := table_mul_shiftFrame fits
  have hindependent : Function.Injective (unitTable numerator denominator write *
      ((unitTable summand out read)ᵀ * shiftFrame)).mulVec := by
    rw [htable]
    exact independent_of_gram (by norm_num) gram_quotients
  have hsecond := volume_transpose_unitTable_le (left := summand) (right := out) (out := read)
    (independent_of_mul _ hindependent)
  have hfirst := volume_unitTable_le hindependent
  have hstart : volume shiftFrame = 97 ^ 97 := volume_of_gram gram_shiftFrame
  have hend : volume (unitTable numerator denominator write *
      ((unitTable summand out read)ᵀ * shiftFrame)) = (97 * 9312) ^ 97 := by
    rw [htable]
    exact volume_of_gram gram_quotients
  rw [hstart, ← weightDecay_rotate read summand out] at hsecond
  rw [hend] at hfirst
  have hcount : (3 : ℝ) * (Fintype.card (ZMod 97) : ℝ) = 291 := by rw [ZMod.card]; norm_num
  rw [hcount, ZMod.card] at hsecond hfirst
  obtain ⟨hbound, hattained⟩ := two_steps (Nat.succ_ne_zero 96) (by positivity)
    (div_nonneg (weightDecay_nonneg numerator denominator write) (by norm_num))
    (div_nonneg (weightDecay_nonneg read summand out) (by norm_num)) (by norm_num)
    hsecond.1 hfirst.1 (mul_pow (97 : ℝ) 9312 97)
  refine ⟨hbound, fun attained => ?_⟩
  obtain ⟨hreads, hwrites⟩ := hattained attained
  refine ⟨fun j => ?_, fun u => ?_⟩
  · obtain ⟨combination, h⟩ := (hfirst.2 hwrites).1 j
    refine ⟨fun quotient => 97 * combination quotient, fun a b => ?_⟩
    rw [h, htable]
    simp [mulVec, dotProduct]
  · obtain ⟨combination, h⟩ := hsecond.2 hreads u
    refine ⟨fun difference => star (combination difference), fun c q => ?_⟩
    rw [← star_star (summand u c * out u q), h]
    have hshift : ∀ quotient : ZMod 97, q = quotient + c ↔ q - c = quotient := fun quotient =>
      sub_eq_iff_eq_add.symm
    simp [mulVec, dotProduct, shiftFrame, hshift]

lemma root_six : ((97 * 96 : ℝ) ^ (1 / 6 : ℝ)) ^ 6 = 9312 := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
  norm_num

/-- The product of the decays of the two layers is largest when they are equal. -/
lemma cube_mul_le (first second : ℝ) (first_nonneg : 0 ≤ first) (second_nonneg : 0 ≤ second) :
    (first / 291 * (second / 291)) ^ 3 ≤ ((first + second) / 582) ^ 6 := by
  rw [show ((first + second) / 582) ^ 6 = (((first + second) / 582) ^ 2) ^ 3 by ring]
  refine pow_le_pow_left₀ (by positivity) ?_ 3
  nlinarith [sq_nonneg (first - second)]

/-- **The labels of `a / b + c` cost two layers a weight decay of at least
`6 · 97 · (97 · 96) ^ (1/6)`**, with any numbers of units and channels. -/
theorem least_decay_two_layers
    (fits : FitsQuotientSum numerator denominator write read summand out) :
    6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ) ≤
      weightDecay numerator denominator write + weightDecay read summand out := by
  have hone := weightDecay_nonneg numerator denominator write
  have htwo := weightDecay_nonneg read summand out
  have h := (volume_of_fits_two_layers fits).1.trans (cube_mul_le _ _ hone htwo)
  rw [← root_six] at h
  have := le_of_pow_le_pow_left₀ (by norm_num) (by positivity) h
  linarith

/-- **In the cheapest two layers every unit computes its operation.** Each product
`numerator j a · denominator j b` depends on `a / b` alone, and each product `summand u c · out u q`
on `q - c` alone. -/
theorem products_of_least_decay
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (attained : weightDecay numerator denominator write + weightDecay read summand out =
      6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ)) :
    (∀ j, ∃ quotient : ZMod 97 → ℂ, ∀ a (b : (ZMod 97)ˣ),
      numerator j a * denominator j b = quotient (a / b)) ∧
    ∀ u, ∃ difference : ZMod 97 → ℂ, ∀ c q, summand u c * out u q = difference (q - c) := by
  obtain ⟨hbound, hproducts⟩ := volume_of_fits_two_layers fits
  refine hproducts (le_antisymm ?_ hbound)
  refine (cube_mul_le _ _ (weightDecay_nonneg _ _ _) (weightDecay_nonneg _ _ _)).trans_eq ?_
  rw [attained, ← root_six]
  ring

end Transformer.TwoBases.SelfFound
