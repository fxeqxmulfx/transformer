module

public import Transformer.TwoBases.SelfFound.EndsServedSampleMixture

/-!
# A real unit that serves four waves as well as a real unit can

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for the real weights of a trained network. The waves are the `sampleWaves`, with the
blur `1 / 2`.

* `sampleReal_service`: the real denominators `χ + conj χ`, for an odd character `χ` that the waves
  tell from its conjugate, with real numerators serve each of the four waves with `3 / 4`.

`EndsServedSampleReaches` compares this with the most that a real unit can serve.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

/-- Some character is odd and not the same at `6` and `16`. -/
lemma exists_odd_character : ∃ character : MulChar (ZMod 97) ℂ,
    character (six : ZMod 97) ^ 6 = -1 ∧ character (six : ZMod 97) ^ 4 ≠ 1 := by
  obtain ⟨character, even, differs⟩ := exists_even_character
  obtain ⟨odd, minus⟩ := MulChar.exists_apply_ne_one_of_hasEnoughRootsOfUnity (ZMod 97) ℂ
    (a := ((six ^ 6 : (ZMod 97)ˣ) : ZMod 97)) (by decide)
  rw [character_six_pow] at minus
  have sign := (character_six_pow_six odd).resolve_left minus
  have whole := character_six_pow_twelve odd
  refine ⟨character * odd ^ 3, ?_, ?_⟩ <;>
    rw [MulChar.mul_apply, MulChar.pow_apply_coe, mul_pow, ← pow_mul]
  · rw [even, one_mul, show 3 * 6 = 6 + 12 from rfl, pow_add, sign, whole, mul_one]
  · rwa [show 3 * 4 = 12 from rfl, whole, mul_one]

/-- A character with its conjugate. -/
def sampleReal (character : MulChar (ZMod 97) ℂ) (b : (ZMod 97)ˣ) : ℂ :=
  character (b : ZMod 97) + conj (character (b : ZMod 97))

/-- The best numerators for the first wave, turned by `i`, which makes them real for an odd
character. -/
noncomputable def sampleNumerators (character : MulChar (ZMod 97) ℂ) : ZMod 97 → ℂ :=
  partner (waveAt 1) fun b => Complex.I * sampleReal character b

variable {character : MulChar (ZMod 97) ℂ}

lemma sampleReal_real (b : (ZMod 97)ˣ) :
    conj (sampleReal character b) = sampleReal character b := by
  rw [sampleReal, map_add, Complex.conj_conj, add_comm]

lemma sampleNumerators_real (odd : character (six : ZMod 97) ^ 6 = -1) (a : ZMod 97) :
    conj (sampleNumerators character a) = sampleNumerators character a := by
  have mirrored (b : (ZMod 97)ˣ) : sampleReal character (-b) = -sampleReal character b := by
    have minus : character ((-b : (ZMod 97)ˣ) : ZMod 97) = -character (b : ZMod 97) := by
      rw [show -b = six ^ 6 * b by rw [show six ^ 6 = -1 by decide, neg_one_mul], Units.val_mul,
        map_mul, character_six_pow, odd, neg_one_mul]
    rw [sampleReal, minus, map_neg, sampleReal]
    ring
  simp only [sampleNumerators, partner, map_mul, map_inv₀, Complex.conj_ofReal, map_sum,
    sampleReal_real, Complex.conj_I]
  refine congrArg _ ((sum_congr rfl fun b _ => ?_).trans (Equiv.sum_comp (Equiv.neg (ZMod 97)ˣ)
    fun b => waveAt 1 (a / (b : ZMod 97)) * (-Complex.I * sampleReal character b)))
  rw [Equiv.neg_apply, mirrored, Units.val_neg, div_neg, AddChar.map_neg_eq_conj, map_neg,
    Complex.conj_I]
  ring

lemma sum_sampleReal (square : character ^ 2 ≠ 1) (r : (ZMod 97)ˣ) :
    ∑ b, sampleReal character (r * b) * sampleReal character b = 96 * sampleReal character r := by
  classical
  have differs : character ≠ character⁻¹ := fun same => square (by
    rw [sq]; nth_rewrite 2 [same]; exact mul_inv_cancel character)
  have term (b : (ZMod 97)ˣ) : sampleReal character (r * b) * sampleReal character b =
      character (r : ZMod 97) * (character (b : ZMod 97) * conj (character⁻¹ (b : ZMod 97))) +
        character (r : ZMod 97) * (character (b : ZMod 97) * conj (character (b : ZMod 97))) +
        conj (character (r : ZMod 97)) *
          (character (b : ZMod 97) * conj (character (b : ZMod 97))) +
        conj (character (r : ZMod 97)) *
          (character⁻¹ (b : ZMod 97) * conj (character (b : ZMod 97))) := by
    simp only [sampleReal, Units.val_mul, map_mul, ← conj_character, Complex.conj_conj]
    ring
  rw [sum_congr rfl fun b _ => term b]
  simp only [sum_add_distrib, ← mul_sum, sum_character_mul_conj_character, ite_true,
    ite_eq_right differs, ite_eq_right differs.symm]
  rw [sampleReal]
  ring

lemma size_sampleReal (square : character ^ 2 ≠ 1) : size (sampleReal character) ^ 2 = 192 := by
  refine Complex.ofReal_injective ?_
  have h := sum_sampleReal square 1
  rw [size_sq_eq_sum]
  push_cast
  simp only [← Complex.mul_conj', sampleReal_real]
  simp only [one_mul] at h
  rw [h, sampleReal, Units.val_one, map_one, map_one]
  norm_num

lemma sampleReal_service_eq (square : character ^ 2 ≠ 1) (r : (ZMod 97)ˣ) :
    service (waveAt r) (sampleNumerators character) (sampleReal character) =
      (‖sampleReal character r‖ / 2) ^ 2 := by
  have wanted : size (fun b => Complex.I * sampleReal character b) =
      size (sampleReal character) := by
    simp only [size, norm_mul, Complex.norm_I, one_mul]
  have value : ∑ b, sampleReal character (r * b) * conj (Complex.I * sampleReal character (1 * b)) =
      -Complex.I * (96 * sampleReal character r) := by
    rw [← sum_sampleReal square, mul_sum]
    refine sum_congr rfl fun b _ => ?_
    rw [map_mul, Complex.conj_I, sampleReal_real, one_mul]
    ring
  rw [sampleNumerators, service_partner_eq, value, wanted, ← sq, size_sampleReal square, norm_mul,
    norm_neg, Complex.norm_I, norm_mul, Complex.norm_ofNat]
  refine congrArg (· ^ 2) ?_
  ring

lemma square_ne_one (differs : character (six : ZMod 97) ^ 4 ≠ 1) :
    character ^ 2 ≠ 1 := fun one => differs (by
  have h := congrArg (fun value : MulChar (ZMod 97) ℂ => value (six : ZMod 97)) one
  simp only [MulChar.pow_apply_coe, MulChar.one_apply_coe] at h
  linear_combination (character (six : ZMod 97) ^ 2 + 1) * h)

/-- **Each of the four waves is served with `3 / 4`.** -/
theorem sampleReal_service (odd : character (six : ZMod 97) ^ 6 = -1)
    (differs : character (six : ZMod 97) ^ 4 ≠ 1) {r : (ZMod 97)ˣ} (member : r ∈ sampleWaves) :
    service (waveAt r) (sampleNumerators character) (sampleReal character) = 3 / 4 := by
  have unit := character_mul_conj character six
  have whole := character_six_pow_twelve character
  have none := sum_powers_of_cube (by rw [← pow_mul]; exact whole) differs
  set root := character (six : ZMod 97) with hroot
  have back : conj root = -root ^ 5 := by linear_combination -root ^ 5 * unit + conj root * odd
  have near : (root + conj root) ^ 2 = 3 := by
    rw [back]
    linear_combination -none + (root ^ 4 + root ^ 2 - 2) * odd
  have fifth : conj root ^ 5 = -root := by
    rw [← map_pow, show root ^ 5 = -conj root by rw [back, neg_neg], map_neg, Complex.conj_conj]
  have sixth : conj root ^ 6 = -1 := by rw [← map_pow, odd, map_neg, map_one]
  have turned (power : ℕ) (same : (root ^ power + conj root ^ power) ^ 2 = 3) :
      (‖sampleReal character (six ^ power)‖ / 2) ^ 2 = 3 / 4 := by
    have length : ‖sampleReal character (six ^ power)‖ ^ 2 = 3 := by
      rw [← norm_pow, sampleReal, character_six_pow, map_pow, same, Complex.norm_ofNat]
    rw [div_pow, length]
    norm_num
  rw [sampleReal_service_eq (square_ne_one differs)]
  simp only [sampleWaves, mem_insert, mem_singleton] at member
  rcases member with rfl | rfl | rfl | rfl
  · simpa only [pow_one] using turned 1 (by rw [pow_one, pow_one]; exact near)
  · refine turned 5 ?_
    rw [fifth, show root ^ 5 = -conj root by rw [back, neg_neg]]
    linear_combination near
  · refine turned 7 ?_
    rw [pow_succ root 6, pow_succ (conj root) 6, odd, sixth]
    linear_combination near
  · refine turned 11 ?_
    rw [pow_add root 5 6, pow_add (conj root) 5 6, odd, sixth, fifth,
      show root ^ 5 = -conj root by rw [back, neg_neg]]
    linear_combination near

end Transformer.TwoBases.SelfFound
