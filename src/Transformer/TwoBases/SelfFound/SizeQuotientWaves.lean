module

public import Transformer.TwoBases.SelfFound.SizeDivision
public import Transformer.TwoBases.SelfFound.SizeFourier
public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisDefs

/-!
# An orthonormal basis for functions of a quotient, made of products

Source: the question whether weight decay makes product units find the two bases of `a / b + c` by
themselves. These are the functions of the first layer of the cheapest fit.

* `quotientWave` lists `97` functions of the numerator: the `96` Dirichlet characters, and the
  function that is `1` at the numerator `0` only. `denominatorWave` gives each its partner in the
  denominator. All have size `1`
  (`size_quotientWave`, `size_denominatorWave`).
* `sum_quotientWave`: together they decide whether `a / b` is a given quotient, the quotient `0`
  included.
* `sum_norm_sq_character_sum`: the squares of all character sums of a function (Parseval).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- The squares of the character sums of a function add up to `|G|` times the square of its size. -/
lemma sum_norm_sq_character_sum {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]
    (function : G → ℂ) : ∑ character : AddChar G ℂ, ‖∑ x, function x * character x‖ ^ 2 =
      Fintype.card G * size function ^ 2 := by
  have h : ((∑ character : AddChar G ℂ, ‖∑ x, function x * character x‖ ^ 2 : ℝ) : ℂ) =
      ((Fintype.card G * size function ^ 2 : ℝ) : ℂ) := by
    rw [size_sq_eq_sum]
    push_cast
    simp only [← Complex.mul_conj', map_sum, map_mul, Finset.sum_mul_sum]
    rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Finset.sum_comm]
    have hterm : ∀ y, ∑ character : AddChar G ℂ, function x * character x *
        (conj (function y) * conj (character y)) =
        if y = x then (Fintype.card G : ℂ) * (function x * conj (function y)) else 0 := fun y => by
      have hsum := sum_character_labels x 0 y
      simp only [AddChar.map_zero_eq_one, mul_one, add_zero] at hsum
      calc _ = function x * conj (function y) *
            ∑ character : AddChar G ℂ, character x * conj (character y) := by
              rw [Finset.mul_sum]
              exact Finset.sum_congr rfl fun character _ => by ring
        _ = _ := by rw [hsum]; split_ifs <;> ring
    simp [hterm]
  exact_mod_cast h

/-- The characters of the group of nonzero residues, written additively. -/
abbrev UnitCharacter := AddChar (Additive (ZMod 97)ˣ) ℂ

/-- The numerator's part of the basis: `1` at `0` only, or a Dirichlet character over `√96`. -/
noncomputable def quotientWave : Option UnitCharacter → ZMod 97 → ℂ
  | none => fun a => if a = 0 then 1 else 0
  | some character => fun a => ((√96 : ℝ) : ℂ)⁻¹ * fieldCharacter character a

/-- The denominator's part: a constant, or the conjugate of the same Dirichlet character. -/
noncomputable def denominatorWave : Option UnitCharacter → (ZMod 97)ˣ → ℂ
  | none => fun _ => ((√96 : ℝ) : ℂ)⁻¹
  | some character => fun b => ((√96 : ℝ) : ℂ)⁻¹ * conj (fieldCharacter character (b : ZMod 97))

lemma card_nonzero : Fintype.card (ZMod 97)ˣ = 96 := by
  rw [ZMod.card_units_eq_totient, Nat.totient_prime (by decide)]

lemma card_quotientWave : Fintype.card (Option UnitCharacter) = 97 := by
  rw [Fintype.card_option, AddChar.card_eq, Fintype.card_additive, card_nonzero]

/-- **The basis decides the quotient.** -/
lemma sum_quotientWave (a : ZMod 97) (b : (ZMod 97)ˣ) (quotient : ZMod 97) :
    ∑ wave, quotientWave wave a * denominatorWave wave b * conj (quotientWave wave quotient) =
      if quotient = a / (b : ZMod 97) then ((√96 : ℝ) : ℂ)⁻¹ else 0 := by
  have hroot : ((√96 : ℝ) : ℂ) ^ 2 = 96 := by
    rw [← Complex.ofReal_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  have hne : ((√96 : ℝ) : ℂ) ≠ 0 := by
    intro h
    rw [h] at hroot
    norm_num at hroot
  rw [Fintype.sum_option]
  simp only [quotientWave, denominatorWave, map_mul, map_inv₀, Complex.conj_ofReal]
  by_cases ha : a = 0
  · subst ha
    simp [MulChar.map_zero]
  by_cases hq : quotient = 0
  · subst hq
    have : (0 : ZMod 97) ≠ a / (b : ZMod 97) := (div_ne_zero ha b.ne_zero).symm
    simp [ha, this, MulChar.map_zero]
  obtain ⟨a, rfl⟩ : ∃ unit : (ZMod 97)ˣ, a = unit := ⟨Units.mk0 a ha, rfl⟩
  obtain ⟨quotient, rfl⟩ : ∃ unit : (ZMod 97)ˣ, quotient = unit := ⟨Units.mk0 quotient hq, rfl⟩
  have hlabel := sum_character_labels (Additive.ofMul a) (Additive.ofMul b⁻¹)
    (Additive.ofMul quotient)
  have hsame : Additive.ofMul quotient = Additive.ofMul a + Additive.ofMul b⁻¹ ↔
      (quotient : ZMod 97) = a / (b : ZMod 97) := by
    rw [← ofMul_mul, Additive.ofMul.injective.eq_iff, ← div_eq_mul_inv, ← Units.val_div_eq_div_val,
      Units.val_inj]
  rw [Fintype.card_additive, card_nonzero] at hlabel
  simp only [hsame] at hlabel
  have hterm : ∀ character : UnitCharacter,
      ((√96 : ℝ) : ℂ)⁻¹ * fieldCharacter character (a : ZMod 97) *
        (((√96 : ℝ) : ℂ)⁻¹ * conj (fieldCharacter character (b : ZMod 97))) *
        (((√96 : ℝ) : ℂ)⁻¹ * conj (fieldCharacter character (quotient : ZMod 97))) =
      ((√96 : ℝ) : ℂ)⁻¹ ^ 3 * (character (Additive.ofMul a) * character (Additive.ofMul b⁻¹) *
        conj (character (Additive.ofMul quotient))) := fun character => by
    rw [fieldCharacter_apply, fieldCharacter_apply, fieldCharacter_apply, ofMul_inv,
      AddChar.map_neg_eq_conj]
    ring
  simp only [hterm, ← Finset.mul_sum, hlabel, ha, ite_false, zero_mul, zero_add]
  split_ifs
  · field_simp
    rw [hroot]
    norm_num
  · simp

lemma size_sq_mul {A : Type*} [Fintype A] (scale : ℂ) (function : A → ℂ) :
    size (fun x => scale * function x) ^ 2 = ‖scale‖ ^ 2 * size function ^ 2 := by
  simp only [size_sq_eq_sum, norm_mul, mul_pow, Finset.mul_sum]

lemma size_sq_conj {A : Type*} [Fintype A] (function : A → ℂ) :
    size (fun x => conj (function x)) ^ 2 = size function ^ 2 := by
  simp only [size_sq_eq_sum, RCLike.norm_conj]

lemma norm_sq_inv_sqrt {count : ℝ} (hcount : 0 ≤ count) : ‖((√count : ℝ) : ℂ)⁻¹‖ ^ 2 = count⁻¹ := by
  rw [norm_inv, Complex.norm_real, Real.norm_eq_abs, inv_pow, sq_abs, Real.sq_sqrt hcount]

lemma norm_fieldCharacter (character : UnitCharacter) (b : (ZMod 97)ˣ) :
    ‖fieldCharacter character (b : ZMod 97)‖ = 1 := by
  rw [fieldCharacter_apply, AddChar.norm_apply]

lemma size_quotientWave (wave : Option UnitCharacter) : size (quotientWave wave) ^ 2 = 1 := by
  cases wave with
  | none => simp [quotientWave, size_sq_eq_sum, apply_ite]
  | some character =>
    have hvalue : ∀ a : ZMod 97, ‖fieldCharacter character a‖ ^ 2 = if a = 0 then 0 else 1 := by
      intro a
      by_cases ha : a = 0
      · simp [ha, MulChar.map_zero]
      · have := norm_fieldCharacter character (Units.mk0 a ha)
        rw [Units.val_mk0] at this
        simp [ha, this]
    have hcount : ∑ a : ZMod 97, (if a = 0 then (0 : ℝ) else 1) = 96 := by
      have h : ∀ a : ZMod 97, (if a = 0 then (0 : ℝ) else 1) = 1 - if a = 0 then 1 else 0 :=
        fun a => by split_ifs <;> norm_num
      simp only [h, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, ZMod.card,
        Finset.sum_ite_eq', Finset.mem_univ, ite_true, nsmul_eq_mul]
      norm_num
    rw [quotientWave, size_sq_mul, size_sq_eq_sum, norm_sq_inv_sqrt (by norm_num)]
    simp only [hvalue, hcount]
    norm_num

lemma size_denominatorWave (wave : Option UnitCharacter) : size (denominatorWave wave) ^ 2 = 1 := by
  have hconstant : ∀ b, ‖denominatorWave wave b‖ = ‖((√96 : ℝ) : ℂ)⁻¹‖ := fun b => by
    cases wave with
    | none => rfl
    | some character =>
      rw [denominatorWave, norm_mul, RCLike.norm_conj, norm_fieldCharacter, mul_one]
  rw [size_sq_of_norm hconstant, card_nonzero, norm_sq_inv_sqrt (by norm_num)]
  norm_num

end Transformer.TwoBases.SelfFound
