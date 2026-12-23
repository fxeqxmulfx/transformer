module

public import Transformer.TwoBases.SelfFound.DynamicsThreshold

/-!
# One unit for each character solves the task

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. `DynamicsAlmostEvery` shows that one unit trained alone on the plain labels ends in one
character. This file adds up such units.

* `sum_scores_of_carries`: a layer with one unit for each character, each a best single unit for the
  plain labels, reproduces the labels exactly.
* `fitsLabels_of_carries`: for the sums this is `FitsLabels` of `Defs`.

What is left out: units that are trained together see what the others leave over. The dynamics of
this file's units is that of each one alone.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **One unit for each character, each trained alone, reproduce the labels together.** -/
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

/-- For the sums the layer fits the labels in the sense of `FitsLabels`. -/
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
