module

public import Transformer.TwoBases.SelfFound.EndsServedSample

/-!
# A unit that serves four waves nearly well

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`). The waves are the `sampleWaves`, with the blur `1 / 2`.

* `sampleMixture_service`: the denominators `10 + χ`, for an even character `χ` that differs at two
  of the waves, with their best numerators have the mean service `10051 / 10201`. So the error of
  `characters_of_near_service` is above `0`, and the theorem gives a class of characters more than
  `94 / 100` of the denominators. The trivial character has `100 / 101` of them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

/-- An equal service at the four waves is the mean service. -/
lemma meanService_sampleWaves (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ) :
    meanService sampleWaves numerator denominator =
      (service (waveAt six) numerator denominator +
        (service (waveAt (six ^ 5)) numerator denominator +
          (service (waveAt (six ^ 7)) numerator denominator +
            service (waveAt (six ^ 11)) numerator denominator))) / 4 := by
  rw [meanService, sum_sampleWaves, card_sampleWaves, Nat.cast_ofNat]

/-- Ten parts of the trivial character and one of another. -/
def sampleMixture (character : MulChar (ZMod 97) ℂ) (b : (ZMod 97)ˣ) : ℂ :=
  10 + character (b : ZMod 97)

variable {character : MulChar (ZMod 97) ℂ}

lemma sum_sampleMixture (nontrivial : character ≠ 1) (r s : (ZMod 97)ˣ) :
    ∑ b, sampleMixture character (r * b) * conj (sampleMixture character (s * b)) =
      96 * (100 + character (r : ZMod 97) * conj (character (s : ZMod 97))) := by
  classical
  have term (b : (ZMod 97)ˣ) : sampleMixture character (r * b) *
      conj (sampleMixture character (s * b)) = 100 +
        10 * character (r : ZMod 97) * character (b : ZMod 97) +
          10 * conj (character (s : ZMod 97)) * character⁻¹ (b : ZMod 97) +
            character (r : ZMod 97) * conj (character (s : ZMod 97)) *
              (character (b : ZMod 97) * conj (character (b : ZMod 97))) := by
    simp only [sampleMixture, Units.val_mul, map_mul, map_add, ← conj_character]
    rw [show conj (10 : ℂ) = 10 from Complex.conj_ofNat 10]
    ring
  simp only [term, sum_add_distrib, ← mul_sum, sum_character, sum_character_mul_conj_character,
    ite_eq_right nontrivial, ite_eq_right (inv_ne_one.mpr nontrivial), sum_const, card_univ,
    card_nonzero, nsmul_eq_mul, ite_true]
  push_cast
  ring

lemma size_sampleMixture (nontrivial : character ≠ 1) :
    size (sampleMixture character) ^ 2 = 9696 := by
  refine Complex.ofReal_injective ?_
  have h := sum_sampleMixture nontrivial 1 1
  simp only [one_mul, Units.val_one, map_one, mul_one, Complex.mul_conj'] at h
  rw [size_sq_eq_sum]
  push_cast
  rw [h]
  norm_num

lemma sampleMixture_service_eq (nontrivial : character ≠ 1) (r : (ZMod 97)ˣ) :
    service (waveAt r) (partner (waveAt six) (sampleMixture character))
      (sampleMixture character) = (‖100 + character (r : ZMod 97) *
        conj (character (six : ZMod 97))‖ / 101) ^ 2 := by
  rw [service_partner_eq, sum_sampleMixture nontrivial, ← sq, size_sampleMixture nontrivial,
    norm_mul, Complex.norm_ofNat]
  congr 1
  ring

/-- **A mean service of `10051 / 10201`**, for a blur of `1 / 2`. -/
theorem sampleMixture_service (even : character (six : ZMod 97) ^ 6 = 1)
    (differs : character (six : ZMod 97) ^ 4 ≠ 1) :
    meanService sampleWaves (partner (waveAt six) (sampleMixture character))
      (sampleMixture character) = 10051 / 10201 := by
  have nontrivial : character ≠ 1 := fun one => differs (by
    rw [one, MulChar.one_apply_coe, one_pow])
  have unit := character_mul_conj character six
  have none := sum_powers_of_cube (by rw [← pow_mul]; exact character_six_pow_twelve character)
    differs
  rw [meanService_sampleWaves]
  simp only [sampleMixture_service_eq nontrivial, character_six_pow]
  set root := character (six : ZMod 97) with hroot
  have seventh : root ^ 7 * conj root = 1 := by linear_combination root ^ 6 * unit + even
  have fifth : root ^ 5 * conj root = root ^ 4 := by linear_combination root ^ 4 * unit
  have eleventh : root ^ 11 * conj root = root ^ 4 := by
    linear_combination root ^ 10 * unit + root ^ 4 * even
  have turned : ‖(100 : ℂ) + root ^ 4‖ ^ 2 = 9901 := by
    refine Complex.ofReal_injective ?_
    have cube : root ^ 4 * root ^ 8 = 1 := by
      rw [← pow_add]; exact character_six_pow_twelve character
    have back : conj (root ^ 4) = root ^ 8 := by
      have length : root ^ 4 * conj (root ^ 4) = 1 := by
        rw [map_pow, ← mul_pow, unit, one_pow]
      linear_combination root ^ 8 * length - conj (root ^ 4) * cube
    rw [Complex.ofReal_pow, ← Complex.mul_conj', map_add, back, Complex.conj_ofNat]
    push_cast
    linear_combination cube + 100 * none
  rw [unit, seventh, fifth, eleventh, div_pow, div_pow, turned]
  norm_num

/-- `characters_of_near_service` with an error above `0` and a blur above `0`: more than `94` parts
of `100` of the denominators lie in characters that agree at the ratios. -/
example : ∃ (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ), 0 < blur sampleWaves ∧
    meanService sampleWaves numerator denominator < 1 ∧
      ∃ character, 94 / 100 < characterShare denominator (agreeing sampleWaves character) := by
  obtain ⟨character, even, differs⟩ := exists_even_character
  have nontrivial : character ≠ 1 := fun one => differs (by
    rw [one, MulChar.one_apply_coe, one_pow])
  have nonzero : sampleMixture character ≠ 0 := size_ne_zero.mp fun zero => by
    have h := size_sampleMixture nontrivial
    rw [zero] at h
    norm_num at h
  have mean := sampleMixture_service even differs
  obtain ⟨best, share⟩ := le_characterShare_of_service (waves := sampleWaves)
    (numerator := partner (waveAt six) (sampleMixture character)) sampleWaves_nonempty nonzero
  rw [mean, blur_sampleWaves] at share
  refine ⟨_, sampleMixture character, ?_, mean.trans_lt (by norm_num), best,
    lt_of_lt_of_le (by norm_num) share⟩
  rw [blur_sampleWaves]
  norm_num

end Transformer.TwoBases.SelfFound
