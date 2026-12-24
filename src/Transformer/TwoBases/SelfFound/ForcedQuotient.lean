module

public import Mathlib.NumberTheory.DirichletCharacter.Orthogonality
public import Transformer.TwoBases.SelfFound.Defs

/-!
# One product unit that moves with the quotient

Source: the first half of the claim T8c of the question whether product units find their bases by
themselves. The task is `a / b` modulo 97 with `b ≠ 0`. In a layer that reproduces the labels every
unit moves with the operation (`unit_moves` in `ForcedUnits`):
`numerator (a / b) · denominator 1 = numerator a · denominator b`.

* `quotient_unit`: the denominator function is then a multiple of the conjugate of a Dirichlet
  character, and off `a = 0` the numerator function is a multiple of the character. A nontrivial
  character comes with the value zero at `a = 0`.

If the numerator function is not zero at `1`, its values on the 96 units divided by the value at `1`
turn a product into a product. If it is zero at `1`, it is zero at every unit; the unit reads only
whether `a = 0`, and the character is the trivial one.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

local instance fact97Quotient : Fact (Nat.Prime 97) := ⟨by decide⟩

lemma conj_mulChar (character : MulChar (ZMod 97) ℂ) (x : ZMod 97) :
    conj (character x) = character⁻¹ x := MulChar.star_apply' character x

/-- Two Dirichlet characters are orthogonal over the remainders. -/
lemma sum_conj_mulChar_mul {first second : MulChar (ZMod 97) ℂ} (distinct : first ≠ second) :
    ∑ x, conj (first x) * second x = 0 := by
  simp_rw [conj_mulChar, ← MulChar.mul_apply]
  exact MulChar.sum_eq_zero_of_ne_one fun h => distinct (inv_mul_eq_one.mp h)

/-- The Dirichlet character of a unit: its function of the numerator divided by the value at `1`,
when the values at the 96 units of `ZMod 97` turn products into products. -/
noncomputable def quotientCharacter (numerator : ZMod 97 → ℂ) (nonzero : numerator 1 ≠ 0)
    (moves : ∀ u v : (ZMod 97)ˣ,
      numerator (u * v) * numerator 1 = numerator u * numerator v) : MulChar (ZMod 97) ℂ :=
  MulChar.ofUnitHom (MonoidHom.toHomUnits
    { toFun := fun u : (ZMod 97)ˣ => numerator u / numerator 1
      map_one' := by rw [Units.val_one, div_self nonzero]
      map_mul' := fun u v => by
        rw [Units.val_mul]
        field_simp
        exact moves u v })

lemma quotientCharacter_unit {numerator : ZMod 97 → ℂ} (nonzero : numerator 1 ≠ 0)
    (moves : ∀ u v : (ZMod 97)ˣ, numerator (u * v) * numerator 1 = numerator u * numerator v)
    (u : (ZMod 97)ˣ) :
    numerator u = numerator 1 * quotientCharacter numerator nonzero moves u := by
  rw [quotientCharacter, MulChar.ofUnitHom_coe, MonoidHom.coe_toHomUnits]
  exact (mul_div_cancel₀ (numerator u) nonzero).symm

/-- **One unit of a quotient.** If the numerator and the denominator function of a unit move with
the quotient and the unit is not zero, the first is a multiple of a Dirichlet character off `0` and
the second a multiple of its conjugate; unless the character is trivial, the first is zero at `0`
and its multiple is not. -/
theorem quotient_unit {numerator : ZMod 97 → ℂ} {denominator : (ZMod 97)ˣ → ℂ}
    (moves : ∀ (a : ZMod 97) (b : (ZMod 97)ˣ),
      numerator (a / b) * denominator 1 = numerator a * denominator b)
    (nonzero : ∃ a, numerator a * denominator 1 ≠ 0) :
    ∃ character : MulChar (ZMod 97) ℂ,
      (∀ b, denominator b = denominator 1 * conj (character b)) ∧
      (∀ a ≠ 0, numerator a = numerator 1 * character a) ∧
      (character ≠ 1 → numerator 0 = 0 ∧ numerator 1 ≠ 0) := by
  obtain ⟨a₀, ha₀⟩ := nonzero
  have hdenominator : denominator 1 ≠ 0 := right_ne_zero_of_mul ha₀
  have hself : ∀ u : (ZMod 97)ˣ,
      numerator 1 * denominator 1 = numerator u * denominator u := fun u => by
    rw [← moves u u, div_self u.ne_zero]
  have hproduct : ∀ u v : (ZMod 97)ˣ,
      numerator u * denominator 1 = numerator (u * v) * denominator v := fun u v => by
    rw [← moves (u * v) v, mul_div_cancel_right₀ _ v.ne_zero]
  by_cases hone : numerator 1 = 0
  · have hunits : ∀ u : (ZMod 97)ˣ, numerator u = 0 := fun u => by
      have h := hproduct u u⁻¹
      rw [Units.mul_inv, hone, zero_mul] at h
      exact (mul_eq_zero.mp h).resolve_right hdenominator
    have hvanish : ∀ a ≠ 0, numerator a = 0 := fun a ha => by
      simpa using hunits (Units.mk0 a ha)
    have hzero : numerator 0 ≠ 0 := by
      by_cases h : a₀ = 0
      · exact h ▸ left_ne_zero_of_mul ha₀
      · exact absurd (hvanish a₀ h) (left_ne_zero_of_mul ha₀)
    refine ⟨1, fun b => ?_, fun a ha => by rw [hvanish a ha, hone, zero_mul],
      fun h => absurd rfl h⟩
    have h := moves 0 b
    rw [zero_div] at h
    rw [MulChar.one_apply_coe, map_one, mul_one]
    exact (mul_left_cancel₀ hzero h).symm
  · have hmoves : ∀ u v : (ZMod 97)ˣ,
        numerator (u * v) * numerator 1 = numerator u * numerator v := fun u v => by
      apply mul_right_cancel₀ hdenominator
      linear_combination numerator (u * v) * hself v - numerator v * hproduct u v
    refine ⟨quotientCharacter numerator hone hmoves, fun b => ?_, fun a ha => ?_, fun h => ?_⟩
    · have hb := quotientCharacter_unit hone hmoves b
      have hnorm : quotientCharacter numerator hone hmoves b *
          conj (quotientCharacter numerator hone hmoves b) = 1 := by
        rw [conj_mulChar, ← MulChar.mul_apply, mul_inv_cancel, MulChar.one_apply_coe]
      have h := hself b
      rw [hb] at h
      apply mul_left_cancel₀ hone
      linear_combination -conj (quotientCharacter numerator hone hmoves b) * h -
        numerator 1 * denominator b * hnorm
    · simpa using quotientCharacter_unit hone hmoves (Units.mk0 a ha)
    · refine ⟨by_contra fun hzero => h ?_, hone⟩
      ext u
      have hu := moves 0 u
      rw [zero_div] at hu
      have hconstant := mul_left_cancel₀ hzero hu
      have h := hself u
      rw [← hconstant] at h
      have hvalue := quotientCharacter_unit hone hmoves u
      rw [← mul_right_cancel₀ hdenominator h] at hvalue
      rw [MulChar.one_apply_coe]
      exact (mul_left_cancel₀ hone (by rw [mul_one]; exact hvalue)).symm

example (character : MulChar (ZMod 97) ℂ) :=
  quotient_unit (numerator := character) (denominator := fun b => conj (character b))
    (fun a b => by
      rw [Units.val_one, map_one, map_one, mul_one, conj_mulChar, MulChar.inv_apply', ← map_mul,
        div_eq_mul_inv]) ⟨1, by simp⟩

end Transformer.TwoBases.SelfFound
