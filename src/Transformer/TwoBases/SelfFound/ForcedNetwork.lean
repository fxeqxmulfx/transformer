module

public import Transformer.TwoBases.SelfFound.ForcedQuotientLayer

/-!
# Two layers of 97 units that reproduce the labels of `a / b + c`

Source: the claim T8c of the question whether product units find their bases by themselves. Its
hypotheses would be empty if no such network existed. This file writes one down.

* `network_fits`: the first layer is `quotientLayer_fits` and writes the answer `x = a / b` into the
  channels as an indicator, one channel for each remainder. The second layer reads each wave of the
  channels, multiplies it by the same wave of `c`, and writes the conjugate wave of the answer.
* `forall_exists_network`: hence for any two types of 97 units there are weights that reproduce the
  labels.

This is a construction, not a run: that training reaches such a network is not claimed here. That
every other network of 97 and 97 units consists of the same functions is the subject of
`ForcedBases`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97Network : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The answer functions of the second layer of the explicit network. -/
noncomputable def networkOut (wave : AddChar (ZMod 97) ℂ) (q : ZMod 97) : ℂ :=
  conj (wave q) / Fintype.card (ZMod 97)

/-- **An explicit network of 97 and 97 product units reproduces the labels of `a / b + c`.** -/
theorem network_fits (question : Question) (candidate : ZMod 97) :
    twoLayerScores quotientNumerator quotientDenominator quotientOut
        (fun wave : AddChar (ZMod 97) ℂ => ⇑wave) (fun wave => ⇑wave) networkOut question
        candidate =
      if candidate = answer question then 1 else 0 := by
  rw [answer, ← characterLayer_fits, twoLayerScores, unitScores]
  refine Finset.sum_congr rfl fun wave _ => ?_
  simp_rw [quotientLayer_fits]
  simp [networkOut]

/-- **For any two types of 97 units some weights reproduce the labels**, with 97 channels. -/
theorem forall_exists_network {k l : Type*} [Fintype k] [Fintype l]
    (firstWidth : Fintype.card k = 97) (secondWidth : Fintype.card l = 97) :
    ∃ (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ)
      (write : k → ZMod 97 → ℂ) (read : l → ZMod 97 → ℂ) (summand out : l → ZMod 97 → ℂ),
      ∀ question candidate,
        twoLayerScores numerator denominator write read summand out question candidate =
          if candidate = answer question then 1 else 0 := by
  let first : k ≃ Option (MulChar (ZMod 97) ℂ) :=
    Fintype.equivOfCardEq (firstWidth.trans card_quotientLayer.symm)
  let second : l ≃ AddChar (ZMod 97) ℂ := Fintype.equivOfCardEq
    (secondWidth.trans ((ZMod.card 97).symm.trans AddChar.card_eq.symm))
  refine ⟨quotientNumerator ∘ first, quotientDenominator ∘ first, quotientOut ∘ first,
    fun unit => ⇑(second unit), fun unit => ⇑(second unit), networkOut ∘ second,
    fun question candidate => ?_⟩
  rw [← network_fits question candidate, twoLayerScores, twoLayerScores, ← second.sum_comp]
  refine Finset.sum_congr rfl fun unit _ => ?_
  simp only [Function.comp_apply]
  congr 2
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← first.sum_comp]

example := forall_exists_network (k := Fin 97) (l := Fin 97) (Fintype.card_fin 97)
  (Fintype.card_fin 97)

end Transformer.TwoBases.SelfFound
