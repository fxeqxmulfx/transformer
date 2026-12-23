module

public import Transformer.TwoBases.SelfFound.SizeCharacters
public import Mathlib.NumberTheory.MulChar.Basic

/-!
# A product that depends on the quotient alone is a Dirichlet character

Source: the question whether product units find their bases by themselves, for the division in
`a / b + c`. The numerator may be zero and the denominator may not, so the group of the division is
smaller than the set of the numerators. This is where the zero numerator breaks the symmetry.

* `exists_dirichlet_of_mul_eq`: if `numerator a · denominator b` depends on `a / b` alone and
  neither function is zero, then `denominator` is a multiple of the conjugate of one multiplicative
  character of the field, and `numerator` is a multiple of the same character at every nonzero `a`.
  When the character is not trivial, `numerator` vanishes at `0` as the character does, so it is a
  multiple of it everywhere. Only a unit with the trivial character can tell `a = 0` apart.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped ComplexConjugate

variable {F : Type*} [Field F]

/-- The multiplicative character of a field that extends an additive character of its unit group
written additively. -/
noncomputable def fieldCharacter (character : AddChar (Additive Fˣ) ℂ) : MulChar F ℂ :=
  MulChar.ofUnitHom (MonoidHom.toHomUnits
    { toFun := fun unit => character (Additive.ofMul unit)
      map_one' := character.map_zero_eq_one
      map_mul' := fun _ _ => character.map_add_eq_mul _ _ })

lemma fieldCharacter_apply (character : AddChar (Additive Fˣ) ℂ) (unit : Fˣ) :
    fieldCharacter character unit = character (Additive.ofMul unit) := by
  rw [fieldCharacter, MulChar.ofUnitHom_coe]
  rfl

variable [Finite F]

/-- **A product that depends on the quotient alone is a Dirichlet character**, the zero numerator
included: a unit with a character other than the trivial one is zero at `a = 0`. -/
theorem exists_dirichlet_of_mul_eq {numerator : F → ℂ} {denominator : Fˣ → ℂ} {quotient : F → ℂ}
    (product : ∀ (a : F) (b : Fˣ), numerator a * denominator b = quotient (a / b))
    (numerator_ne : numerator ≠ 0) (denominator_ne : denominator ≠ 0) :
    ∃ character : MulChar F ℂ, denominator 1 ≠ 0 ∧
      (∀ b : Fˣ, denominator b = denominator 1 * conj (character b)) ∧
      (∀ a ≠ 0, numerator a = numerator 1 * character a) ∧
      (character = 1 ∨ (numerator 1 ≠ 0 ∧ ∀ a, numerator a = numerator 1 * character a)) := by
  -- a unit that sees the zero numerator does not see the denominator
  have hconstant : numerator 0 ≠ 0 → ∀ b, denominator b = denominator 1 := fun h b =>
    mul_left_cancel₀ h (by rw [product, product, zero_div, zero_div])
  obtain ⟨b₀, hb₀⟩ := Function.ne_iff.mp denominator_ne
  by_cases hunits : ∃ unit : Fˣ, numerator unit ≠ 0
  · obtain ⟨a₀, ha₀⟩ := hunits
    obtain ⟨hleft, hright, character, hl, hr⟩ := exists_character_of_mul_eq (G := Additive Fˣ)
      (left := fun x => numerator (x.toMul : Fˣ)) (right := fun y => denominator (y.toMul)⁻¹)
      (both := fun z => quotient (z.toMul : Fˣ))
      (fun x y => by rw [product, toMul_add]; congr 1; push_cast; rw [div_inv_eq_mul])
      (Function.ne_iff.mpr ⟨Additive.ofMul a₀, ha₀⟩)
      (Function.ne_iff.mpr ⟨Additive.ofMul b₀⁻¹, by simpa using hb₀⟩)
    simp only [toMul_zero, Units.val_one, inv_one] at hleft hright hl hr
    have hdenominator : ∀ b : Fˣ, denominator b =
        denominator 1 * conj (fieldCharacter character (b : F)) := fun b => by
      have h := hr (Additive.ofMul b⁻¹)
      rw [toMul_ofMul, inv_inv, ofMul_inv, AddChar.map_neg_eq_conj] at h
      rw [h, fieldCharacter_apply]
    have hnumerator : ∀ a ≠ 0, numerator a = numerator 1 * fieldCharacter character a :=
      fun a ha => by
        have h := hl (Additive.ofMul (Units.mk0 a ha))
        rw [← fieldCharacter_apply] at h
        simpa using h
    refine ⟨fieldCharacter character, hright, hdenominator, hnumerator, ?_⟩
    by_cases hzero : numerator 0 = 0
    · refine .inr ⟨hleft, fun a => ?_⟩
      by_cases ha : a = 0
      · rw [ha, hzero, MulChar.map_zero, mul_zero]
      · exact hnumerator a ha
    · refine .inl (MulChar.ext fun b => ?_)
      have h := (hdenominator b).symm.trans (hconstant hzero b)
      have hone := mul_left_cancel₀ hright (h.trans (mul_one _).symm)
      rw [MulChar.one_apply_coe, ← Complex.conj_conj (fieldCharacter character (b : F)), hone,
        map_one]
  · push Not at hunits
    have hoff : ∀ a ≠ 0, numerator a = 0 := fun a ha => hunits (Units.mk0 a ha)
    have hzero : numerator 0 ≠ 0 := fun h => numerator_ne (funext fun a => by
      by_cases ha : a = 0
      · rw [ha, h]; rfl
      · exact hoff a ha)
    refine ⟨1, fun h => hb₀ ((hconstant hzero b₀).trans h), fun b => ?_, fun a ha => ?_, .inl rfl⟩
    · rw [hconstant hzero b, MulChar.one_apply_coe, map_one, mul_one]
    · rw [hoff a ha, hoff 1 one_ne_zero, zero_mul]

local instance : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- A numerator that only tells `a = 0` apart, with a constant denominator. -/
example := exists_dirichlet_of_mul_eq (F := ZMod 5) (numerator := fun a => if a = 0 then 1 else 0)
  (denominator := fun _ => 1) (quotient := fun a => if a = 0 then 1 else 0)
  (fun a b => by simp) (Function.ne_iff.mpr ⟨0, by simp⟩) (Function.ne_iff.mpr ⟨1, by simp⟩)

end Transformer.TwoBases.SelfFound
