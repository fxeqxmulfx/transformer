module

public import Transformer.TwoBases.SelfFound.SizeTwoDecay

/-!
# Two layers for `a / b + c` cost at least `6 · 97 · (97 · 96) ^ (1/6)`

Source: the question whether weight decay makes product units find the two bases of `a / b + c` by
themselves. The two layers may have any number of units and any number of channels.

* `least_decay_two_layers`: two layers that reproduce the labels have together a weight decay of at
  least `6 · 97 · (97 · 96) ^ (1/6)`.
* `products_of_least_decay`: in two layers that attain this, `numerator j a · denominator j b`
  depends on the quotient `a / b` alone, in every unit of the first layer, and
  `summand u c · out u q` on the difference `q - c` alone, in every unit of the second.
* `halves_of_least_decay`, `even_of_least_decay`: the two layers then share the weight decay
  equally, and every function of every unit is zero or has the squared size `(97 · 96) ^ (1/6)`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {write : k → channel → ℂ}
  {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}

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

lemma gain_of_least_decay (fits : FitsQuotientSum numerator denominator write read summand out)
    (attained : weightDecay numerator denominator write + weightDecay read summand out =
      6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ)) :
    (weightDecay numerator denominator write / 291 *
      (weightDecay read summand out / 291)) ^ 3 = 9312 := by
  refine le_antisymm ?_ (volume_of_fits_two_layers fits).1
  refine (cube_mul_le _ _ (weightDecay_nonneg _ _ _) (weightDecay_nonneg _ _ _)).trans_eq ?_
  rw [attained, ← root_six]
  ring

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
  have h := (volume_of_fits_two_layers fits).2 (gain_of_least_decay fits attained)
  exact ⟨h.1, h.2.1⟩

/-- **The two layers share the weight decay equally.** -/
lemma halves_of_least_decay
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (attained : weightDecay numerator denominator write + weightDecay read summand out =
      6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ)) :
    weightDecay numerator denominator write / 291 = (97 * 96 : ℝ) ^ (1 / 6 : ℝ) ∧
      weightDecay read summand out / 291 = (97 * 96 : ℝ) ^ (1 / 6 : ℝ) := by
  have hgain := gain_of_least_decay fits attained
  have hsix := root_six
  have hpositive : 0 < (97 * 96 : ℝ) ^ (1 / 6 : ℝ) := by positivity
  have hone := weightDecay_nonneg numerator denominator write
  have htwo := weightDecay_nonneg read summand out
  generalize (97 * 96 : ℝ) ^ (1 / 6 : ℝ) = energy at attained hsix hpositive ⊢
  generalize weightDecay numerator denominator write = first at attained hgain hone ⊢
  generalize weightDecay read summand out = second at attained hgain htwo ⊢
  have hproduct : first / 291 * (second / 291) = energy ^ 2 := by
    refine (pow_left_inj₀ (by positivity) (by positivity) three_ne_zero).mp ?_
    rw [hgain, ← hsix]
    ring
  have hsum : first / 291 + second / 291 = 2 * energy := by linarith
  have hsquare : (first / 291 - second / 291) ^ 2 = 0 := by
    calc _ = (first / 291 + second / 291) ^ 2 - 4 * (first / 291 * (second / 291)) := by ring
      _ = 0 := by rw [hproduct, hsum]; ring
  have hsame := sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp hsquare)
  exact ⟨by linarith, by linarith⟩

/-- **In the cheapest two layers all functions are equally large**: each function of each unit is
zero or has the squared size `(97 · 96) ^ (1/6)`. -/
theorem even_of_least_decay
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (attained : weightDecay numerator denominator write + weightDecay read summand out =
      6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ)) :
    (∀ j, EvenlySized numerator denominator write ((97 * 96 : ℝ) ^ (1 / 6 : ℝ)) j) ∧
    ∀ u, EvenlySized summand out read ((97 * 96 : ℝ) ^ (1 / 6 : ℝ)) u := by
  have h := ((volume_of_fits_two_layers fits).2 (gain_of_least_decay fits attained)).2.2
  obtain ⟨hfirst, hsecond⟩ := halves_of_least_decay fits attained
  rwa [hfirst, hsecond] at h

end Transformer.TwoBases.SelfFound
