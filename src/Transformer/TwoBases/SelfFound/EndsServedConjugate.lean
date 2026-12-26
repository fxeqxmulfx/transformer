module

public import Transformer.TwoBases.SelfFound.EndsServedCases

/-!
# Units with real weights hold a character and its conjugate alike

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for the real weights of a trained network.

* `norm_characterPart_inv`, `norm_numeratorPart_inv`, `norm_holding_inv`: what a real unit has of a
  character it has of the conjugate one with the same modulus.
* `agreeOn_inv`: the conjugates of two characters agree at the ratios of the waves if and only if
  the characters do.
-/


@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {waves : Finset (ZMod 97)ˣ} {numerator : ZMod 97 → ℂ} {denominator : (ZMod 97)ˣ → ℂ}

/-- A real function has a character and its conjugate with the same modulus. -/
lemma norm_characterPart_inv (real : ∀ b, conj (denominator b) = denominator b)
    (character : MulChar (ZMod 97) ℂ) :
    ‖characterPart denominator character⁻¹‖ = ‖characterPart denominator character‖ := by
  rw [← RCLike.norm_conj (characterPart denominator character)]
  refine congrArg _ ?_
  rw [characterPart, characterPart, map_mul, map_inv₀, Complex.conj_ofReal, map_sum]
  refine congrArg _ (sum_congr rfl fun b _ => ?_)
  rw [map_mul, real, conj_character, inv_inv, Complex.conj_conj]

/-- The same for the numerators and the best numerators of the two characters. -/
lemma norm_numeratorPart_inv (real : ∀ a, conj (numerator a) = numerator a)
    (character : MulChar (ZMod 97) ℂ) :
    ‖numeratorPart numerator character⁻¹‖ = ‖numeratorPart numerator character‖ := by
  have pairing (one : MulChar (ZMod 97) ℂ) : wavePairing ZMod.stdAddChar numerator
      (fun b => ((√96 : ℝ) : ℂ)⁻¹ * one (b : ZMod 97)) =
        ((√97 : ℝ) : ℂ) * numeratorPart numerator one := wavePairing_eq _ _ _
  have turned : conj (wavePairing ZMod.stdAddChar numerator
      (fun b => ((√96 : ℝ) : ℂ)⁻¹ * character (b : ZMod 97))) =
        character⁻¹ ((-1 : (ZMod 97)ˣ) : ZMod 97) * wavePairing ZMod.stdAddChar numerator
          (fun b => ((√96 : ℝ) : ℂ)⁻¹ * character⁻¹ (b : ZMod 97)) := by
    simp only [wavePairing, map_sum, mul_sum]
    refine sum_congr rfl fun a _ => ?_
    refine (sum_congr rfl fun b _ => ?_).trans (Equiv.sum_comp (Equiv.neg (ZMod 97)ˣ) fun b =>
      character⁻¹ ((-1 : (ZMod 97)ˣ) : ZMod 97) * (numerator a *
        (((√96 : ℝ) : ℂ)⁻¹ * character⁻¹ (b : ZMod 97)) *
          conj (ZMod.stdAddChar (a / (b : ZMod 97)))))
    have sign : character⁻¹ ((-1 : (ZMod 97)ˣ) : ZMod 97) *
        character⁻¹ ((-b : (ZMod 97)ˣ) : ZMod 97) = character⁻¹ (b : ZMod 97) := by
      rw [← map_mul, ← Units.val_mul, neg_mul_neg, one_mul]
    have wave : ZMod.stdAddChar (a / (b : ZMod 97)) =
        conj (ZMod.stdAddChar (a / ((-b : (ZMod 97)ˣ) : ZMod 97))) := by
      rw [Units.val_neg, div_neg, AddChar.map_neg_eq_conj, Complex.conj_conj]
    rw [Equiv.neg_apply, ← wave, map_mul, map_mul, map_mul, real, map_inv₀, Complex.conj_ofReal,
      Complex.conj_conj, conj_character, ← sign]
    ring
  have h := congrArg norm turned
  rw [RCLike.norm_conj, norm_mul, norm_character, one_mul, pairing, pairing, norm_mul, norm_mul,
    mul_right_inj' (norm_ne_zero_iff.mpr sqrt_ninety_seven_ne)] at h
  exact h.symm

lemma norm_holding_inv (first : ∀ a, conj (numerator a) = numerator a)
    (second : ∀ b, conj (denominator b) = denominator b) (character : MulChar (ZMod 97) ℂ) :
    ‖holding numerator denominator character⁻¹‖ = ‖holding numerator denominator character‖ := by
  rw [holding, holding, norm_div, norm_div, norm_mul, norm_mul, norm_characterPart_inv second,
    norm_numeratorPart_inv first]

lemma agreeOn_inv {character another : MulChar (ZMod 97) ℂ} :
    AgreeOn waves character⁻¹ another⁻¹ ↔ AgreeOn waves character another := by
  refine forall₂_congr fun r _ => forall₂_congr fun s _ => ?_
  rw [← conj_character, ← conj_character, (starRingEnd ℂ).injective.eq_iff]

/-- The best numerators of the trivial character are real. -/
lemma partner_one_real (a : ZMod 97) :
    conj (partner (waveAt 1) (fun _ => 1) a) = partner (waveAt 1) (fun _ => 1) a := by
  simp only [partner, map_mul, map_inv₀, Complex.conj_ofReal, map_sum, map_one, mul_one]
  refine congrArg _ ((sum_congr rfl fun b _ => ?_).trans (Equiv.sum_comp (Equiv.neg (ZMod 97)ˣ)
    fun b => waveAt 1 (a / (b : ZMod 97))))
  rw [Equiv.neg_apply, Units.val_neg, div_neg, AddChar.map_neg_eq_conj]

/-- So the unit with the trivial character holds each character and its conjugate alike. -/
example (character : MulChar (ZMod 97) ℂ) := norm_holding_inv (denominator := fun _ => 1)
  partner_one_real (fun _ => map_one _) character

end Transformer.TwoBases.SelfFound
