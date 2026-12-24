module

public import Transformer.TwoBases.SelfFound.ForcedPrecisionUnit
public import Transformer.TwoBases.SelfFound.ForcedQuotient

/-!
# A unit that almost moves with a quotient is almost a Dirichlet character

Source: the first half of the claim T8c of the question whether product units find their bases by
themselves, for scores within some precision `δ` of the labels of `a / b` modulo 97.

`quotient_unit_near`: a unit with weights at most `r ≥ 1` that moves with the quotient up to
`4 · 97 r² δ` and does not fade away. Its denominator function is within `8 · 97³ r⁴ δ` of a
multiple of the conjugate of a Dirichlet character, and off `a = 0` its numerator function is within
`24 · 97⁴ r⁷ δ` of a multiple of the character. If the numerator function is large at a nonzero
remainder, `exists_near_character` on the group of the 96 units gives the character. If it is large
only at `0`, the denominator function is almost constant and the character is the trivial one.

The constants are derived and not sharp. They are those of `unit_near_character` at `n = 97`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

local instance fact97PrecisionQuotient : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- A character of the 96 units, written additively, as a Dirichlet character. -/
noncomputable def unitsCharacter (character : AddChar (Additive (ZMod 97)ˣ) ℂ) :
    MulChar (ZMod 97) ℂ :=
  MulChar.ofUnitHom (MonoidHom.toHomUnits
    { toFun := fun u : (ZMod 97)ˣ => character (Additive.ofMul u)
      map_one' := character.map_zero_eq_one
      map_mul' := fun u v => character.map_add_eq_mul (Additive.ofMul u) (Additive.ofMul v) })

lemma unitsCharacter_apply (character : AddChar (Additive (ZMod 97)ˣ) ℂ) (u : (ZMod 97)ˣ) :
    unitsCharacter character u = character (Additive.ofMul u) := by
  rw [unitsCharacter, MulChar.ofUnitHom_coe, MonoidHom.coe_toHomUnits]
  rfl

lemma conj_mulChar_inv (character : MulChar (ZMod 97) ℂ) (u : (ZMod 97)ˣ) :
    conj (character ((u⁻¹ : (ZMod 97)ˣ) : ZMod 97)) = character u := by
  rw [conj_mulChar, MulChar.inv_apply', Units.val_inv_eq_inv_val, inv_inv]

lemma norm_mulChar_le (character : MulChar (ZMod 97) ℂ) (x : ZMod 97) : ‖character x‖ ≤ 1 :=
  DirichletCharacter.norm_le_one character x

/-- **One unit that almost moves with the quotient.** -/
theorem quotient_unit_near {numerator : ZMod 97 → ℂ} {denominator : (ZMod 97)ˣ → ℂ}
    {weightBound precision : ℝ} (one_le : 1 ≤ weightBound) (nonneg : 0 ≤ precision)
    (numerator_le : ∀ a, ‖numerator a‖ ≤ weightBound)
    (denominator_le : ∀ b, ‖denominator b‖ ≤ weightBound)
    (moves : ∀ (a : ZMod 97) (b : (ZMod 97)ˣ), ‖numerator (a / b) * denominator 1 -
      numerator a * denominator b‖ ≤ 4 * 97 * precision * (weightBound * weightBound))
    (large : ∃ a, 1 ≤ 2 * 97 * weightBound * ‖numerator a * denominator 1‖) :
    ∃ character : MulChar (ZMod 97) ℂ,
      1 ≤ 2 * 97 * weightBound ^ 2 * ‖denominator 1‖ ∧
      (∀ b, ‖denominator b - denominator 1 * conj (character b)‖ ≤
        8 * 97 ^ 3 * weightBound ^ 4 * precision) ∧
      ∀ a ≠ 0, ‖numerator a - numerator 1 * character a‖ ≤
        24 * 97 ^ 4 * weightBound ^ 7 * precision := by
  set r := weightBound with hr
  have hr0 : 0 ≤ r := zero_le_one.trans one_le
  obtain ⟨a₀, hlarge⟩ := large
  rw [norm_mul] at hlarge
  have hnumerator : 1 ≤ 2 * 97 * r ^ 2 * ‖numerator a₀‖ := hlarge.trans <| by
    calc 2 * 97 * r * (‖numerator a₀‖ * ‖denominator 1‖) ≤
          2 * 97 * r * (‖numerator a₀‖ * r) := by gcongr; exact denominator_le 1
      _ = 2 * 97 * r ^ 2 * ‖numerator a₀‖ := by ring
  have hdenominator : 1 ≤ 2 * 97 * r ^ 2 * ‖denominator 1‖ := hlarge.trans <| by
    calc 2 * 97 * r * (‖numerator a₀‖ * ‖denominator 1‖) ≤
          2 * 97 * r * (r * ‖denominator 1‖) := by gcongr; exact numerator_le a₀
      _ = 2 * 97 * r ^ 2 * ‖denominator 1‖ := by ring
  have scaled : ∀ value : ℂ, ‖numerator a₀‖ * ‖value‖ ≤ 97 * (4 * 97 * precision * (r * r)) →
      ‖value‖ ≤ 8 * 97 ^ 3 * r ^ 4 * precision := fun value h => by
    calc ‖value‖ ≤ 2 * 97 * r ^ 2 * ‖numerator a₀‖ * ‖value‖ :=
          le_mul_of_one_le_left (norm_nonneg _) hnumerator
      _ = 2 * 97 * r ^ 2 * (‖numerator a₀‖ * ‖value‖) := by ring
      _ ≤ 2 * 97 * r ^ 2 * (97 * (4 * 97 * precision * (r * r))) :=
          mul_le_mul_of_nonneg_left h (by positivity)
      _ = 8 * 97 ^ 3 * r ^ 4 * precision := by ring
  have hexists : ∃ character : MulChar (ZMod 97) ℂ, ∀ b,
      ‖denominator b - denominator 1 * conj (character b)‖ ≤ 8 * 97 ^ 3 * r ^ 4 * precision := by
    by_cases hzero : a₀ = 0
    · refine ⟨1, fun b => scaled _ ?_⟩
      have h := moves 0 b
      rw [zero_div, ← mul_sub, norm_mul, norm_sub_rev] at h
      rw [MulChar.one_apply_coe, map_one, mul_one, hzero]
      refine h.trans (le_mul_of_one_le_left (by positivity) (by norm_num))
    · obtain ⟨character, hcharacter⟩ := exists_near_character
        (first := fun u : Additive (ZMod 97)ˣ => numerator (u.toMul : ZMod 97))
        (second := fun v : Additive (ZMod 97)ˣ => denominator (v.toMul)⁻¹)
        (error := 4 * 97 * precision * (r * r)) fun u v => by
          have h := moves (u.toMul : ZMod 97) (v.toMul)⁻¹
          rw [Units.val_inv_eq_inv_val, div_inv_eq_mul] at h
          simpa using h
      refine ⟨unitsCharacter character, fun b => scaled _ ?_⟩
      have h := hcharacter (Additive.ofMul (Units.mk0 a₀ hzero)) (Additive.ofMul b⁻¹)
      rw [← unitsCharacter_apply, ← conj_mulChar_inv, inv_inv] at h
      simp only [toMul_ofMul, Units.val_mk0, inv_inv, toMul_zero, inv_one] at h
      refine h.trans (mul_le_mul_of_nonneg_right ?_ (by positivity))
      have hcard : Fintype.card (Additive (ZMod 97)ˣ) = 96 := by
        rw [Fintype.card_congr Additive.toMul, ZMod.card_units_eq_totient,
          Nat.totient_prime Fact.out]
      rw [hcard]
      norm_num
  obtain ⟨character, hcharacter⟩ := hexists
  refine ⟨character, hdenominator, hcharacter, fun a ha => ?_⟩
  have hfirst := moves 1 (Units.mk0 a ha)⁻¹
  have hsecond := hcharacter (Units.mk0 a ha)⁻¹
  rw [conj_mulChar_inv, Units.val_mk0] at hsecond
  rw [Units.val_inv_eq_inv_val, div_inv_eq_mul, one_mul, Units.val_mk0] at hfirst
  have hsplit : (numerator a - numerator 1 * character a) * denominator 1 =
      (numerator a * denominator 1 - numerator 1 * denominator (Units.mk0 a ha)⁻¹) +
        numerator 1 * (denominator (Units.mk0 a ha)⁻¹ - denominator 1 * character a) := by ring
  have hterm : ‖denominator 1‖ * ‖numerator a - numerator 1 * character a‖ ≤
      12 * 97 ^ 3 * r ^ 5 * precision := by
    rw [mul_comm, ← norm_mul, hsplit]
    calc _ ≤ 4 * 97 * precision * (r * r) + r * (8 * 97 ^ 3 * r ^ 4 * precision) := by
          refine (norm_add_le _ _).trans (add_le_add hfirst ?_)
          rw [norm_mul]
          exact mul_le_mul (numerator_le 1) hsecond (norm_nonneg _) hr0
      _ = 4 * 97 * r ^ 2 * precision + 8 * 97 ^ 3 * r ^ 5 * precision := by ring
      _ ≤ 4 * 97 ^ 3 * r ^ 5 * precision + 8 * 97 ^ 3 * r ^ 5 * precision := by
          gcongr <;> norm_num
      _ = 12 * 97 ^ 3 * r ^ 5 * precision := by ring
  calc ‖numerator a - numerator 1 * character a‖ ≤
        2 * 97 * r ^ 2 * ‖denominator 1‖ * ‖numerator a - numerator 1 * character a‖ :=
        le_mul_of_one_le_left (norm_nonneg _) hdenominator
    _ = 2 * 97 * r ^ 2 * (‖denominator 1‖ * ‖numerator a - numerator 1 * character a‖) := by ring
    _ ≤ 2 * 97 * r ^ 2 * (12 * 97 ^ 3 * r ^ 5 * precision) := by gcongr
    _ = 24 * 97 ^ 4 * r ^ 7 * precision := by ring

example (character : MulChar (ZMod 97) ℂ) := quotient_unit_near (weightBound := 1) (precision := 0)
  (numerator := character) (denominator := fun b => conj (character b)) le_rfl le_rfl
  (norm_mulChar_le character) (fun b => by rw [RCLike.norm_conj]; exact norm_mulChar_le character b)
  (fun a b => by
    rw [Units.val_one, map_one, map_one, mul_one, conj_mulChar, MulChar.inv_apply', ← map_mul,
      div_eq_mul_inv, sub_self, norm_zero]
    norm_num) ⟨1, by simp; norm_num⟩

end Transformer.TwoBases.SelfFound
