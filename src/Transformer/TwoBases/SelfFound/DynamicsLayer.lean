module

public import Transformer.TwoBases.SelfFound.DynamicsThreshold

/-!
# Units that hold all the characters, one each, add up to the labels of one operation

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. `DynamicsAlmostEvery` shows that one unit trained alone on the plain labels of one operation
ends in one character. This file adds up units that hold different characters.

* `sum_scores_of_carries`: let there be one unit for each character, each a best single unit for the
  plain labels. Then the layer reproduces the labels of this one operation exactly.
* `fitsLabels_of_carries`: for the sums this is `FitsLabels` of `Defs`.

What is assumed: **one unit for each character.** The units are indexed by the characters, and the
hypothesis `carries` gives each character its own unit. This assignment is made by hand. Training
the units separately does not give it, because two of them may find the same character. Take `|G|`
units with independent starts as in `every_character_equally_likely`. All characters are found with
probability `|G|! / |G| ^ |G|`. For `|G| = 97` that is about `2 · 10⁻⁴¹`, and on average
`97 · (96 / 97) ^ 97`, about 35 of the 97 waves, are found by no unit. (These numbers are computed
by hand from the equal chances and are not proved here.)

What is left out: units that are trained together see what the others leave over, and nothing is
proved here about where they end. Nor is anything said about the two layers of `a / b + c`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **Units that hold all the characters, one each, reproduce the labels of the operation
together.** That each character has a unit of its own is the hypothesis `carries`. It is not a
result of the training: units trained separately may find the same character. -/
theorem sum_scores_of_carries {turn : G ≃+ G} {units : AddChar G ℂ → RoleWeights G}
    {scale : AddChar G ℂ → Fin 3 → ℂ}
    (carries : ∀ character, CarriesCharacter turn 0 (units character) character 1 (scale character))
    (first second answer : G) :
    unitScores (fun character element => units character (0, element))
        (fun character element => units character (1, element))
        (fun character element => units character (2, element)) first second answer =
      if answer = first + turn second then 1 else 0 := by
  have hcard : (Fintype.card G : ℂ) ≠ 0 := Nat.cast_ne_zero.2 Fintype.card_ne_zero
  simp only [unitScores, fun character => (carries character).scores first second answer,
    Complex.ofReal_one, one_mul]
  rw [← Finset.sum_div, AddChar.sum_apply_eq_ite]
  by_cases h : answer = first + turn second
  · rw [ite_eq_left h, ite_eq_left (by rw [h, sub_self]), div_self hcard]
  · rw [ite_eq_right h, ite_eq_right (fun hzero => h (sub_eq_zero.1 hzero).symm), zero_div]

example := sum_scores_of_carries (fun character => carries_plain (AddEquiv.neg (ZMod 97)) character)
  68 52 16

/-- For the sums a layer with one unit for each character fits the labels in the sense of
`FitsLabels`. The hypothesis `carries` gives each character its unit. -/
theorem fitsLabels_of_carries {units : AddChar G ℂ → RoleWeights G}
    {scale : AddChar G ℂ → Fin 3 → ℂ}
    (carries : ∀ character,
      CarriesCharacter (AddEquiv.refl G) 0 (units character) character 1 (scale character)) :
    FitsLabels (fun character element => units character (0, element))
      (fun character element => units character (1, element))
      (fun character element => units character (2, element)) :=
  fun first second answer => sum_scores_of_carries carries first second answer

example := fitsLabels_of_carries fun character => carries_plain (AddEquiv.refl (ZMod 97)) character

end Transformer.TwoBases.SelfFound
