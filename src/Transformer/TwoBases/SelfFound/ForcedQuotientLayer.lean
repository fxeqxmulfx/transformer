module

public import Transformer.TwoBases.SelfFound.ForcedQuotient
public import Transformer.TwoBases.SelfFound.ForcedUnits

/-!
# The labels of a quotient force a Dirichlet character into every unit

Source: the first half of the claim T8c of the question whether product units find their bases by
themselves. The task is `a / b` modulo 97 with `b ≠ 0`, and the layer has `97` product units.

* `quotientLayer_fits`: such a layer exists. One unit for each of the 96 Dirichlet characters
  answers all questions with `a ≠ 0`, and one more unit answers `a = 0`.
* `quotient_units`: every layer of 97 units that reproduces the labels `1[y = a / b]` has in each
  unit a multiple of the conjugate of a Dirichlet character of `b` and, off `a = 0`, a multiple of
  the same character of `a`. Every character occurs, a nontrivial one in a single unit.
* `quotient_trivial_units`: hence two units carry the trivial character. They read the two
  functions that no quotient changes: whether `a = 0` and whether `a ≠ 0`, or two mixtures of them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

local instance fact97QuotientLayer : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The functions of the numerator in the explicit layer: `none` reads whether `a = 0`. -/
noncomputable def quotientNumerator : Option (MulChar (ZMod 97) ℂ) → ZMod 97 → ℂ
  | none, a => if a = 0 then 1 else 0
  | some character, a => character a

/-- The functions of the denominator in the explicit layer. -/
noncomputable def quotientDenominator : Option (MulChar (ZMod 97) ℂ) → (ZMod 97)ˣ → ℂ
  | none, _ => 1
  | some character, b => conj (character b)

/-- The functions of the answer in the explicit layer. -/
noncomputable def quotientOut : Option (MulChar (ZMod 97) ℂ) → ZMod 97 → ℂ
  | none, y => if y = 0 then 1 else 0
  | some character, y => conj (character y) / 96

/-- The explicit layer has 97 units. -/
lemma card_quotientLayer : Fintype.card (Option (MulChar (ZMod 97) ℂ)) = 97 := by
  have h : Fintype.card (MulChar (ZMod 97) ℂ) = Nat.totient 97 := by
    rw [← Nat.card_eq_fintype_card]
    exact DirichletCharacter.card_eq_totient_of_hasEnoughRootsOfUnity ℂ 97
  rw [Fintype.card_option, h, Nat.totient_prime Fact.out]

/-- **A layer of 97 product units that reproduces the labels of `a / b` exists.** This is a
construction and says nothing about training. -/
theorem quotientLayer_fits (a : ZMod 97) (b : (ZMod 97)ˣ) (y : ZMod 97) :
    ∑ j, quotientNumerator j a * quotientDenominator j b * quotientOut j y =
      if y = a / b then 1 else 0 := by
  simp only [Fintype.sum_option, quotientNumerator, quotientDenominator, quotientOut]
  have h : ∀ character : MulChar (ZMod 97) ℂ, character a * conj (character b) *
      (conj (character y) / 96) = character (b * y)⁻¹ * character a / 96 := by
    intro character
    rw [conj_mulChar, conj_mulChar, MulChar.inv_apply', MulChar.inv_apply', mul_inv, map_mul]
    ring
  simp_rw [h, ← Finset.sum_div]
  have hb : (b : ZMod 97) ≠ 0 := b.ne_zero
  by_cases hy : y = 0
  · subst hy
    have hzero : 0 = a / (b : ZMod 97) ↔ a = 0 := by
      rw [eq_comm, div_eq_zero_iff, or_iff_left hb]
    simp [MulChar.map_zero, hzero]
  · have hunit : IsUnit ((b : ZMod 97) * y) := isUnit_iff_ne_zero.mpr (mul_ne_zero hb hy)
    have hsum := DirichletCharacter.sum_char_inv_mul_char_eq ℂ hunit a
    have hiff : y = a / b ↔ (b : ZMod 97) * y = a := by
      rw [eq_div_iff hb, mul_comm]
    rw [hsum, Nat.totient_prime Fact.out]
    simp only [hy, hiff, ite_false, mul_zero, zero_add]
    split_ifs <;> norm_num

/-- **The labels of `a / b` force the Dirichlet characters.** Any layer of 97 product units that
reproduces them has a character in each unit, conjugated in the denominator. Every character
occurs; a nontrivial one occurs once, with the value zero at `a = 0`. The hypotheses are the labels
and the number of units. -/
theorem quotient_units {k : Type*} [Fintype k] (width : Fintype.card k = 97)
    {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {out : k → ZMod 97 → ℂ}
    (fits : ∀ a b y, ∑ j, numerator j a * denominator j b * out j y =
      if y = a / (b : ZMod 97) then 1 else 0) :
    ∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧
      (∀ i j, character i = character j → character i ≠ 1 → i = j) ∧
      ∀ j, denominator j 1 ≠ 0 ∧ (∀ b, denominator j b = denominator j 1 * conj (character j b)) ∧
        (∀ a ≠ 0, numerator j a = numerator j 1 * character j a) ∧
        (character j ≠ 1 → numerator j 0 = 0 ∧ numerator j 1 ≠ 0) := by
  classical
  have width' : Fintype.card k = Fintype.card (ZMod 97) := by rw [width, ZMod.card]
  have unmoved : ∀ a : ZMod 97, a / ((1 : (ZMod 97)ˣ) : ZMod 97) = a := fun a => by
    rw [Units.val_one, div_one]
  have dual := table_dual (target := fun (a : ZMod 97) (b : (ZMod 97)ˣ) => a / b) (base := 1)
    width' unmoved fits
  have moves := unit_moves (target := fun (a : ZMod 97) (b : (ZMod 97)ˣ) => a / b) (base := 1)
    width' unmoved fits
  have some_ne : ∀ j, ∃ a, numerator j a * denominator j 1 ≠ 0 := fun j => by
    by_contra! h
    simpa [h] using dual j j
  choose character hdenominator hnumerator hnontrivial using fun j =>
    quotient_unit (moves j) (some_ne j)
  refine ⟨character, fun wanted => ?_, fun i j hij hne => ?_, fun j => ⟨?_, hdenominator j,
    hnumerator j, hnontrivial j⟩⟩
  · by_contra! missing
    have hsum : ∀ j, ∑ a, conj (wanted a) * numerator j a = 0 := fun j => by
      have h : ∀ a, conj (wanted a) * numerator j a =
          numerator j 1 * (conj (wanted a) * character j a) := fun a => by
        by_cases ha : a = 0
        · simp [ha, MulChar.map_zero]
        · rw [hnumerator j a ha]
          ring
      simp_rw [h, ← Finset.mul_sum, sum_conj_mulChar_mul (missing j).symm, mul_zero]
    have hone : ∑ a, conj (wanted a) * ∑ j, numerator j a * denominator j 1 * out j 1 = 1 := by
      simp [fits]
    apply zero_ne_one (α := ℂ)
    rw [← hone]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine (Finset.sum_eq_zero fun j _ => ?_).symm
    simp_rw [← mul_assoc, ← Finset.sum_mul, hsum, zero_mul]
  · by_contra hdistinct
    have hij' := dual i j
    have hii := dual i i
    rw [ite_eq_right hdistinct] at hij'
    rw [ite_eq_left rfl] at hii
    have hvalue : ∀ a, numerator i 1 * numerator j a = numerator j 1 * numerator i a := fun a => by
      by_cases ha : a = 0
      · rw [ha, (hnontrivial i hne).1, (hnontrivial j (hij ▸ hne)).1, mul_zero, mul_zero]
      · rw [hnumerator i a ha, hnumerator j a ha, hij]
        ring
    have hzero : numerator j 1 * denominator j 1 *
        ∑ a, out i a * (numerator i a * denominator i 1) =
        numerator i 1 * denominator i 1 *
          ∑ a, out i a * (numerator j a * denominator j 1) := by
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      linear_combination -(denominator i 1 * denominator j 1 * out i a) * hvalue a
    rw [hij', hii, mul_zero, mul_one] at hzero
    obtain ⟨a, ha⟩ := some_ne j
    exact mul_ne_zero (hnontrivial j (hij ▸ hne)).2 (right_ne_zero_of_mul ha) hzero
  · obtain ⟨a, ha⟩ := some_ne j
    exact right_ne_zero_of_mul ha

example := quotient_units card_quotientLayer quotientLayer_fits

/-- **Two units carry the trivial character**: 97 units, 96 characters, and only the trivial one may
repeat. The hypotheses are three conclusions of `quotient_units`. -/
theorem quotient_trivial_units {k : Type*} [Fintype k] (width : Fintype.card k = 97)
    {character : k → MulChar (ZMod 97) ℂ} (surjective : Function.Surjective character)
    (once : ∀ i j, character i = character j → character i ≠ 1 → i = j) :
    Nat.card {j // character j = 1} = 2 := by
  classical
  have nontrivial : Fintype.card {j // character j ≠ 1} =
      Fintype.card {wanted : MulChar (ZMod 97) ℂ // wanted ≠ 1} := by
    refine Fintype.card_of_bijective
      (f := fun j : {j // character j ≠ 1} => ⟨character j, j.2⟩) ⟨fun i j hij => ?_, ?_⟩
    · exact Subtype.ext (once i j (congrArg Subtype.val hij) i.2)
    · rintro ⟨wanted, hwanted⟩
      obtain ⟨j, rfl⟩ := surjective wanted
      exact ⟨⟨j, hwanted⟩, rfl⟩
  have characters := card_quotientLayer
  rw [Fintype.card_option] at characters
  have positive := Fintype.card_subtype_le fun j => character j = 1
  rw [Fintype.card_subtype_compl, Fintype.card_subtype_compl, Fintype.card_subtype_eq] at nontrivial
  rw [Nat.card_eq_fintype_card]
  omega

example : ∃ character : Option (MulChar (ZMod 97) ℂ) → MulChar (ZMod 97) ℂ,
    Nat.card {j // character j = 1} = 2 := by
  obtain ⟨character, surjective, once, -⟩ := quotient_units card_quotientLayer quotientLayer_fits
  exact ⟨character, quotient_trivial_units card_quotientLayer surjective once⟩

end Transformer.TwoBases.SelfFound
