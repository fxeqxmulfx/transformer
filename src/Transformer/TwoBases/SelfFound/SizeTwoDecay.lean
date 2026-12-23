module

public import Transformer.TwoBases.SelfFound.SizeDecay
public import Transformer.TwoBases.SelfFound.SizeEven
public import Transformer.TwoBases.SelfFound.SizeTwoLayers

/-!
# The volume that two layers must add for `a / b + c`

Source: the question whether weight decay makes product units find the two bases of `a / b + c` by
themselves. The proof follows the `97` functions of `shiftFrame` through the network. Their volume
grows by the factor `(97 · 96) ^ 97`, and each layer multiplies it by at most
`(decay / (3 · 97)) ^ (3 · 97)`.

* `two_steps`: two steps that each multiply a volume by a bounded factor, and what follows when they
  are only just large enough.
* `volume_of_fits_two_layers`: the bound for two layers that reproduce the labels, and what holds
  for their units when it is attained.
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

example := two_steps (count := 1) one_ne_zero (start := 1) (middle := 1) (finish := 1) (gain := 1)
  (first := 1) (second := 1) one_pos zero_le_one zero_le_one one_pos (by norm_num) (by norm_num)
  (by norm_num)

/-- Each function of the unit is zero or has the squared size `energy`. -/
def EvenlySized {A B C k : Type*} [Fintype A] [Fintype B] [Fintype C] (left : k → A → ℂ)
    (right : k → B → ℂ) (out : k → C → ℂ) (energy : ℝ) (j : k) : Prop :=
  (left j = 0 ∨ size (left j) ^ 2 = energy) ∧ (right j = 0 ∨ size (right j) ^ 2 = energy) ∧
    (out j = 0 ∨ size (out j) ^ 2 = energy)

/-- What the volume says about two layers that reproduce the labels of `a / b + c`. -/
lemma volume_of_fits_two_layers
    (fits : FitsQuotientSum numerator denominator write read summand out) :
    (9312 : ℝ) ≤ (weightDecay numerator denominator write / 291 *
      (weightDecay read summand out / 291)) ^ 3 ∧
    ((weightDecay numerator denominator write / 291 *
        (weightDecay read summand out / 291)) ^ 3 = 9312 →
      (∀ j, ∃ quotient : ZMod 97 → ℂ, ∀ a (b : (ZMod 97)ˣ),
        numerator j a * denominator j b = quotient (a / b)) ∧
      (∀ u, ∃ difference : ZMod 97 → ℂ, ∀ c q, summand u c * out u q = difference (q - c)) ∧
      (∀ j, EvenlySized numerator denominator write
        (weightDecay numerator denominator write / 291) j) ∧
      ∀ u, EvenlySized summand out read (weightDecay read summand out / 291) u) := by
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
  have heven := even_of_attained hindependent
    (by rw [hcount, ZMod.card, hend]; exact hwrites)
  have heven' := even_of_attained_transpose (left := summand) (right := out) (out := read)
    (independent_of_mul _ hindependent)
    (by rw [hcount, ZMod.card, hstart, ← weightDecay_rotate read summand out]; exact hreads)
  rw [hcount] at heven heven'
  rw [← weightDecay_rotate read summand out] at heven'
  refine ⟨fun j => ?_, fun u => ?_, heven, heven'⟩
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

end Transformer.TwoBases.SelfFound
