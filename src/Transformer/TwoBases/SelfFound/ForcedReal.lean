module

public import Transformer.TwoBases.SelfFound.ForcedLimits

/-!
# Real weights cannot fit the sums at the least width

Source: the claim T8a of the question whether product units find their bases by themselves.
`units_are_characters` allows complex weights. This is a hypothesis too, and the networks that are
trained in practice have real weights.

`real_weights_never_fit`: a layer of `97` product units whose functions of the first input are real
does not reproduce the labels of `x + c` modulo 97. By `units_are_characters` every unit would be a
multiple of one wave, and every wave would occur, but no wave besides the constant is a multiple of
a real function. A real layer that fits needs more units, and then the labels alone no longer force
a character into every unit (`one_more_unit_fits` in `ForcedLimits`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

local instance fact97Real : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- **At the least width real weights do not reproduce the labels of `x + c` modulo 97.** It is
enough that the functions of the first input are real. -/
theorem real_weights_never_fit {k : Type*} [Fintype k] (width : Fintype.card k = 97)
    {left right out : k → ZMod 97 → ℂ} (real : ∀ j x, conj (left j x) = left j x) :
    ¬ FitsLabels left right out := by
  intro fits
  obtain ⟨frequency, units⟩ := units_are_characters (width.trans (ZMod.card 97).symm) fits
  obtain ⟨wave, nontrivial⟩ := Fintype.exists_ne_of_one_lt_card
    (by rw [AddChar.card_eq, ZMod.card]; norm_num) (1 : AddChar (ZMod 97) ℂ)
  obtain ⟨⟨scale, scale_ne, value⟩, -⟩ := units (frequency.symm wave)
  rw [Equiv.apply_symm_apply] at value
  have scale_real : conj scale = scale := by
    have h := real (frequency.symm wave) 0
    rwa [value, AddChar.map_zero_eq_one, mul_one] at h
  have wave_real (x : ZMod 97) : conj (wave x) = wave x := by
    have h := real (frequency.symm wave) x
    rw [value, map_mul, scale_real] at h
    exact mul_left_cancel₀ scale_ne h
  refine nontrivial (DFunLike.ext _ _ fun x => ?_)
  have double (y : ZMod 97) : wave (y + y) = 1 := by
    rw [AddChar.map_add_eq_mul]
    nth_rewrite 1 [← wave_real y]
    rw [Complex.conj_mul', AddChar.norm_apply, Complex.ofReal_one, one_pow]
  have half : x = x * 49 + x * 49 := by
    rw [← mul_add, show (49 + 49 : ZMod 97) = 1 by decide, mul_one]
  rw [half, double, one_apply]

/-- A layer with the constant `1` in every first function. -/
example := real_weights_never_fit (k := Fin 97) (Fintype.card_fin 97) (left := fun _ _ => 1)
  (right := fun _ _ => 1) (out := fun _ _ => 1) fun _ _ => map_one _

end Transformer.TwoBases.SelfFound
