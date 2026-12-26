module

public import Transformer.TwoBases.SelfFound.EndsServedCases

/-!
# Four waves with a blur, and a unit that serves them nearly well

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`). The theorems there have an error and a blur. Here is a closed example in which both
are above `0` and the theorems still say something: this file has the waves,
`EndsServedSampleMixture` and `EndsServedSampleReal` have the units.

* `sampleWaves`: the waves `6`, `16`, `-6` and `-16`. As in a network with real weights each comes
  with its mirror image. Their blur is `1 / 2` (`blur_sampleWaves`).
* `service_partner_eq`: the service of the best numerators for other denominators.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

/-- The residue `6`, whose sixth power is `-1`. -/
def six : (ZMod 97)ˣ := ZMod.unitOfCoprime 6 (by norm_num)

/-- The waves `6`, `16`, `-6` and `-16`. -/
def sampleWaves : Finset (ZMod 97)ˣ := {six, six ^ 5, six ^ 7, six ^ 11}

example : ((six ^ 5 : (ZMod 97)ˣ) : ZMod 97) = 16 ∧ six ^ 7 = -six ∧ six ^ 11 = -six ^ 5 := by
  decide

lemma sampleWaves_nonempty : sampleWaves.Nonempty := ⟨six, by decide⟩

lemma card_sampleWaves : sampleWaves.card = 4 := by decide

lemma sum_sampleWaves {M : Type*} [AddCommMonoid M] (value : (ZMod 97)ˣ → M) :
    ∑ r ∈ sampleWaves, value r =
      value six + (value (six ^ 5) + (value (six ^ 7) + value (six ^ 11))) := by
  rw [sampleWaves, sum_insert (by decide), sum_insert (by decide), sum_insert (by decide),
    sum_singleton]

/-- The waves come with their mirror images. -/
lemma conj_sum_sampleWaves (c : ZMod 97) :
    ∑ r ∈ sampleWaves, conj (waveAt r c) = ∑ r ∈ sampleWaves, waveAt r c := by
  have mirror (r : (ZMod 97)ˣ) : conj (waveAt r c) = waveAt (-r) c := by
    rw [waveAt_apply, waveAt_apply, Units.val_neg, neg_mul, AddChar.map_neg_eq_conj]
  simp only [sum_sampleWaves, mirror]
  rw [show -six = six ^ 7 by decide, show -six ^ 5 = six ^ 11 by decide,
    show -six ^ 7 = six by decide, show -six ^ 11 = six ^ 5 by decide]
  ring

lemma character_six_pow (character : MulChar (ZMod 97) ℂ) (power : ℕ) :
    character ((six ^ power : (ZMod 97)ˣ) : ZMod 97) = character (six : ZMod 97) ^ power := by
  rw [Units.val_pow_eq_pow_val, map_pow]

lemma character_six_pow_twelve (character : MulChar (ZMod 97) ℂ) :
    character (six : ZMod 97) ^ 12 = 1 := by
  rw [← character_six_pow, show six ^ 12 = 1 by decide, Units.val_one, map_one]

lemma character_six_pow_six (character : MulChar (ZMod 97) ℂ) :
    character (six : ZMod 97) ^ 6 = 1 ∨ character (six : ZMod 97) ^ 6 = -1 :=
  sq_eq_one_iff.mp (by rw [← pow_mul]; exact character_six_pow_twelve character)

/-- A cube root of one that is not one. -/
lemma sum_powers_of_cube {root : ℂ} (cube : root ^ 3 = 1) (differs : root ≠ 1) :
    1 + root + root ^ 2 = 0 :=
  (mul_eq_zero.mp (by linear_combination cube :
    (root - 1) * (1 + root + root ^ 2) = 0)).resolve_left (sub_ne_zero.mpr differs)

/-- An even character that is not the same at `6` and `16` has the mean `1 / 2` in modulus. -/
lemma norm_sum_sampleWaves {character : MulChar (ZMod 97) ℂ}
    (even : character (six : ZMod 97) ^ 6 = 1) (differs : character (six : ZMod 97) ^ 4 ≠ 1) :
    ‖∑ r ∈ sampleWaves, character (r : ZMod 97)‖ = 2 := by
  have none := sum_powers_of_cube (by rw [← pow_mul]; exact character_six_pow_twelve character)
    differs
  have unit := norm_character character six
  rw [sum_sampleWaves]
  simp only [character_six_pow]
  set root := character (six : ZMod 97) with hroot
  have value : root + (root ^ 5 + (root ^ 7 + root ^ 11)) = -2 * root ^ 9 := by
    linear_combination 2 * root * none + root * (1 + root ^ 4) * even
  rw [value, norm_mul, norm_pow, unit, one_pow, mul_one, norm_neg, Complex.norm_ofNat]

/-- Some character is even and not the same at `6` and `16`. -/
lemma exists_even_character : ∃ character : MulChar (ZMod 97) ℂ,
    character (six : ZMod 97) ^ 6 = 1 ∧ character (six : ZMod 97) ^ 4 ≠ 1 := by
  obtain ⟨character, differs⟩ := MulChar.exists_apply_ne_one_of_hasEnoughRootsOfUnity (ZMod 97) ℂ
    (a := ((six ^ 4 : (ZMod 97)ˣ) : ZMod 97)) (by decide)
  rw [character_six_pow] at differs
  have whole := character_six_pow_twelve character
  refine ⟨character ^ 4, ?_, ?_⟩ <;> rw [MulChar.pow_apply_coe]
  · linear_combination (character (six : ZMod 97) ^ 12 + 1) * whole
  · refine fun one => differs ?_
    linear_combination one - character (six : ZMod 97) ^ 4 * whole

/-- **The blur of these four waves is `1 / 2`.** -/
lemma blur_sampleWaves : blur sampleWaves = 1 / 2 := by
  refine le_antisymm (Real.iSup_le ?_ (by norm_num)) ?_
  · rintro ⟨character, r, hr, s, hs, differs⟩
    rw [card_sampleWaves, Nat.cast_ofNat, div_le_iff₀ (by norm_num)]
    rcases character_six_pow_six character with even | odd
    · refine (norm_sum_sampleWaves even fun same => differs ?_).trans_le (by norm_num)
      have value (t : (ZMod 97)ˣ) (ht : t ∈ sampleWaves) :
          character (t : ZMod 97) = character (six : ZMod 97) := by
        simp only [sampleWaves, mem_insert, mem_singleton] at ht
        rcases ht with rfl | rfl | rfl | rfl <;> simp only [character_six_pow]
        · linear_combination character (six : ZMod 97) * same
        · linear_combination character (six : ZMod 97) * even
        · linear_combination character (six : ZMod 97) * even +
            character (six : ZMod 97) ^ 7 * same
      rw [value r hr, value s hs]
    · rw [sum_sampleWaves]
      simp only [character_six_pow]
      rw [show character (six : ZMod 97) + (character (six : ZMod 97) ^ 5 +
        (character (six : ZMod 97) ^ 7 + character (six : ZMod 97) ^ 11)) = 0 by
          linear_combination (character (six : ZMod 97) + character (six : ZMod 97) ^ 5) * odd,
        norm_zero]
      norm_num
  · obtain ⟨character, even, differs⟩ := exists_even_character
    have h := norm_sum_character_le (waves := sampleWaves) (character := character)
      (r := six ^ 5) (s := six) (by decide) (by decide) fun same => differs (by
        rw [character_six_pow] at same
        have root_ne : character (six : ZMod 97) ≠ 0 :=
          norm_pos_iff.mp (by rw [norm_character]; exact one_pos)
        exact mul_left_cancel₀ root_ne (by linear_combination same))
    rw [norm_sum_sampleWaves even differs, card_sampleWaves] at h
    push_cast at h
    linarith

/-- The service of the best numerators for the denominators `wanted` at the wave `s`. -/
lemma service_partner_eq (r s : (ZMod 97)ˣ) (wanted denominator : (ZMod 97)ˣ → ℂ) :
    service (waveAt r) (partner (waveAt s) wanted) denominator =
      (‖∑ b, denominator (r * b) * conj (wanted (s * b))‖ /
        (size wanted * size denominator)) ^ 2 := by
  have size_eq : size (partner (waveAt s) wanted) = size wanted := by
    rw [← norm_partner (waveAt_ne s), EuclideanSpace.norm_eq, size]
  have pairing : wavePairing (waveAt r) (partner (waveAt s) wanted) denominator =
      ((√97 : ℝ) : ℂ) * ∑ b, denominator (r * b) * conj (wanted (s * b)) := by
    rw [wavePairing_eq, ← inner_partner stdAddChar_ne, ← partner_mulShift, ← partner_mulShift]
    rfl
  rw [service, pairing, size_eq, norm_mul, Complex.norm_real,
    Real.norm_of_nonneg (Real.sqrt_nonneg _), mul_div_mul_left _ _ (by positivity)]

open scoped Classical in
lemma sum_character_mul_conj_character (character another : MulChar (ZMod 97) ℂ) :
    ∑ b : (ZMod 97)ˣ, character (b : ZMod 97) * conj (another (b : ZMod 97)) =
      if character = another then 96 else 0 := by
  simp only [conj_character, ← MulChar.mul_apply, sum_character, mul_inv_eq_one]

end Transformer.TwoBases.SelfFound
