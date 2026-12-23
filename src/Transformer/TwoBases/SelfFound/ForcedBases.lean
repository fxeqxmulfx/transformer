module

public import Transformer.TwoBases.SelfFound.ForcedCharacters
public import Transformer.TwoBases.SelfFound.ForcedNetwork

/-!
# The labels of `a / b + c` force the two bases

Source: the claims T8c and T8d of the question whether a network that learns `a / b + c` modulo 97
finds its two bases by itself: Dirichlet characters for the division, additive waves for the sum.
The hypotheses are the labels of the task and the number of units of each layer; no character and
no wave stands in them.

* `first_layer_forced`: with 97 units in the first layer, and any second layer, the first layer
  computes in Dirichlet characters.
* `second_layer_forced`: with 97 units in the second layer, and any first layer, the second layer
  computes in additive waves.
* `two_bases_forced` (T8c) joins them.
* `two_layers_least_width` (T8d): neither layer can have fewer than 97 units.

The first layer is read off the questions with `c = 0`: there the second layer is a fixed linear map
of the channels, so the first layer alone reproduces the labels of `a / b`. The second layer is read
off the questions with `b = 1`: there the first layer is a function of `a`, and the network is one
layer for `a + c`.

What is built in: product units, complex weights, two layers, 97 units in each, and scores equal to
the labels. What the theorems do not cover is the subject of `ForcedLimits`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97Bases : Fact (Nat.Prime 97) := ⟨by decide⟩

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {write : k → channel → ℂ}
  {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}

/-- What unit `j` of the first layer adds to the score of a candidate through all channels and all
units of the second layer, at the summand `0`. -/
def secondLayerReadout (write : k → channel → ℂ) (read : l → channel → ℂ)
    (summand out : l → ZMod 97 → ℂ) (j : k) (candidate : ZMod 97) : ℂ :=
  ∑ unit, (∑ i, read unit i * write j i) * summand unit 0 * out unit candidate

/-- What unit `unit` of the second layer reads from the first layer at the denominator `1`. -/
def firstLayerReading (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (unit : l) (a : ZMod 97) : ℂ :=
  ∑ i, read unit i * ∑ j, numerator j a * denominator j 1 * write j i

/-- At `c = 0` the scores of the network are those of one layer that reads `a` and `b`. -/
lemma scores_at_summand_zero (a : ZMod 97) (b : (ZMod 97)ˣ) (y : ZMod 97) :
    twoLayerScores numerator denominator write read summand out ((a, b), 0) y =
      ∑ j, numerator j a * denominator j b * secondLayerReadout write read summand out j y := by
  rw [twoLayerScores]
  simp_rw [secondLayerReadout, Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm (γ := k)]
  refine Finset.sum_congr rfl fun unit _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- At `b = 1` the scores of the network are those of one layer that reads `a` and `c`. -/
lemma scores_at_denominator_one (a c q : ZMod 97) :
    twoLayerScores numerator denominator write read summand out ((a, 1), c) q =
      unitScores (firstLayerReading numerator denominator write read) summand out a c q := rfl

/-- At `c = 0` the network is one layer for the quotient. -/
lemma first_layer_fits
    (fits : ∀ question candidate,
      twoLayerScores numerator denominator write read summand out question candidate =
        if candidate = answer question then 1 else 0) (a : ZMod 97) (b : (ZMod 97)ˣ)
    (y : ZMod 97) :
    ∑ j, numerator j a * denominator j b * secondLayerReadout write read summand out j y =
      if y = a / (b : ZMod 97) then 1 else 0 := by
  rw [← scores_at_summand_zero, fits, answer, add_zero]

/-- At `b = 1` the network is one layer for the sum. -/
lemma second_layer_fits
    (fits : ∀ question candidate,
      twoLayerScores numerator denominator write read summand out question candidate =
        if candidate = answer question then 1 else 0) :
    FitsLabels (firstLayerReading numerator denominator write read) summand out := by
  intro a c q
  rw [← scores_at_denominator_one, fits, answer, Units.val_one, div_one]

/-- **The first layer computes in Dirichlet characters**, whatever the second layer is and however
many units it has. -/
theorem first_layer_forced (firstWidth : Fintype.card k = 97)
    (fits : ∀ question candidate,
      twoLayerScores numerator denominator write read summand out question candidate =
        if candidate = answer question then 1 else 0) :
    ∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
      (∃ scale ≠ 0, ∀ b, denominator j b = scale * conj (character j b)) ∧
      ∃ scale, ∀ a ≠ 0, numerator j a = scale * character j a := by
  obtain ⟨character, surjective, -, values⟩ := quotient_units firstWidth (first_layer_fits fits)
  exact ⟨character, surjective, fun j =>
    ⟨⟨_, (values j).1, (values j).2.1⟩, ⟨_, (values j).2.2.1⟩⟩⟩

example := first_layer_forced card_quotientLayer network_fits

/-- **The second layer computes in additive waves**, whatever the first layer is and however many
units it has. -/
theorem second_layer_forced (secondWidth : Fintype.card l = 97)
    (fits : ∀ question candidate,
      twoLayerScores numerator denominator write read summand out question candidate =
        if candidate = answer question then 1 else 0) :
    ∃ wave : l ≃ AddChar (ZMod 97) ℂ, ∀ unit,
      (∃ scale ≠ 0, ∀ c, summand unit c = scale * wave unit c) ∧
      ∃ scale ≠ 0, ∀ q, out unit q = scale * conj (wave unit q) := by
  obtain ⟨wave, values⟩ :=
    units_are_characters (secondWidth.trans (ZMod.card 97).symm) (second_layer_fits fits)
  exact ⟨wave, fun unit => (values unit).2⟩

example := second_layer_forced (AddChar.card_eq.trans (ZMod.card 97)) network_fits

/-- **T8c, the two bases are forced.** Two layers of `97` product units each, with any number of
channels between them, that reproduce the labels of `a / b + c`: every unit of the first layer is a
Dirichlet character in `b` and, off `a = 0`, a multiple of the same character in `a`; every unit of
the second layer is an additive wave in `c` and in the answer. All characters and waves occur. -/
theorem two_bases_forced (firstWidth : Fintype.card k = 97) (secondWidth : Fintype.card l = 97)
    (fits : ∀ question candidate,
      twoLayerScores numerator denominator write read summand out question candidate =
        if candidate = answer question then 1 else 0) :
    (∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
      (∃ scale ≠ 0, ∀ b, denominator j b = scale * conj (character j b)) ∧
      ∃ scale, ∀ a ≠ 0, numerator j a = scale * character j a) ∧
    ∃ wave : l ≃ AddChar (ZMod 97) ℂ, ∀ unit,
      (∃ scale ≠ 0, ∀ c, summand unit c = scale * wave unit c) ∧
      ∃ scale ≠ 0, ∀ q, out unit q = scale * conj (wave unit q) :=
  ⟨first_layer_forced firstWidth fits, second_layer_forced secondWidth fits⟩

example :=
  two_bases_forced card_quotientLayer (AddChar.card_eq.trans (ZMod.card 97)) network_fits

/-- **T8d.** Neither layer can be narrower. -/
theorem two_layers_least_width
    (fits : ∀ question candidate,
      twoLayerScores numerator denominator write read summand out question candidate =
        if candidate = answer question then 1 else 0) :
    97 ≤ Fintype.card k ∧ 97 ≤ Fintype.card l := by
  constructor
  · have h := least_width (target := fun (a : ZMod 97) (b : (ZMod 97)ˣ) => a / b) (base := 1)
      (fun a => by rw [Units.val_one, div_one]) (first_layer_fits fits)
    rwa [ZMod.card] at h
  · have h := least_width (target := fun x y : ZMod 97 => x + y) (base := 0) add_zero
      (second_layer_fits fits)
    rwa [ZMod.card] at h

example := two_layers_least_width network_fits

end Transformer.TwoBases.SelfFound
