module

public import Transformer.TwoBases.SelfFound.EndsServedRealLayer
public import Transformer.TwoBases.SelfFound.EndsServedSampleReal

/-!
# The most that a real unit can serve is reached

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for the real weights of a trained network.

* `sampleReal_reaches`: the real unit of `EndsServedSampleReal` has the mean service
  `(1 + blur) / 2`, for waves that tell its characters from their conjugates. So
  `meanService_le_of_told` cannot be improved for these waves, and more than the half that all `96`
  waves allow is possible for a real unit.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {character : MulChar (ZMod 97) ℂ}

/-- **A real unit reaches `(1 + blur) / 2`** at waves that tell all of its characters from their
conjugates: the hypotheses of `meanService_le_of_told` hold, with equality in its conclusion. -/
theorem sampleReal_reaches (odd : character (six : ZMod 97) ^ 6 = -1)
    (differs : character (six : ZMod 97) ^ 4 ≠ 1) :
    (∀ another, characterPart (sampleReal character) another ≠ 0 →
      ¬AgreeOn sampleWaves another another⁻¹) ∧
    meanService sampleWaves (sampleNumerators character) (sampleReal character) = 3 / 4 ∧
      (1 + blur sampleWaves) / 2 = 3 / 4 := by
  classical
  have told : ¬AgreeOn sampleWaves character character⁻¹ := fun agree => differs (by
    have h := agree (six ^ 5) (by decide) six (by decide)
    rw [show six ^ 5 / six = six ^ 4 by rw [pow_succ six 4, mul_div_cancel_right],
      ← conj_character, character_six_pow] at h
    have unit := character_mul_conj character (six ^ 4)
    rw [character_six_pow, ← h, ← pow_add] at unit
    linear_combination character_six_pow_twelve character - character (six : ZMod 97) ^ 4 * unit)
  refine ⟨fun another part agree => ?_, ?_, by rw [blur_sampleWaves]; norm_num⟩
  · have one : another = character ∨ another = character⁻¹ := by
      by_contra! none
      refine part ?_
      have term (b : (ZMod 97)ˣ) : sampleReal character b * conj (another (b : ZMod 97)) =
          character (b : ZMod 97) * conj (another (b : ZMod 97)) +
            character⁻¹ (b : ZMod 97) * conj (another (b : ZMod 97)) := by
        rw [sampleReal, conj_character character, add_mul]
      rw [characterPart, sum_congr rfl fun b _ => term b, sum_add_distrib,
        sum_character_mul_conj_character, sum_character_mul_conj_character,
        ite_eq_right none.1.symm, ite_eq_right none.2.symm, add_zero, mul_zero]
    rcases one with rfl | rfl
    · exact told agree
    · exact told (agreeOn_inv.mp agree)
  · rw [meanService_sampleWaves]
    rw [sampleReal_service odd differs (by decide), sampleReal_service odd differs (by decide),
      sampleReal_service odd differs (by decide), sampleReal_service odd differs (by decide)]
    norm_num

/-- `meanService_le_of_told` and `pair_of_near_service` for this unit. All of its denominators lie
in one class and that of the conjugates, and none in a class that is its own conjugate. -/
example : ∃ (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ),
    1 / 2 < meanService sampleWaves numerator denominator ∧
      ownHolding sampleWaves numerator denominator = 0 ∧
        ∃ character, 1 ≤ characterShare denominator (agreeingPair sampleWaves character) := by
  obtain ⟨character, odd, differs⟩ := exists_odd_character
  obtain ⟨told, mean, most⟩ := sampleReal_reaches odd differs
  have none := ownHolding_eq_zero (numerator := sampleNumerators character) told
  have nonzero : sampleReal character ≠ 0 := size_ne_zero.mp fun zero => by
    have h := size_sampleReal (square_ne_one differs)
    rw [zero] at h
    norm_num at h
  obtain ⟨best, share⟩ := pair_of_near_service (waves := sampleWaves)
    (sampleNumerators_real odd) sampleReal_real sampleWaves_nonempty nonzero
      (none.trans_le (by norm_num))
  rw [most, mean, sub_self, mul_zero, zero_div, sub_zero] at share
  exact ⟨_, _, by rw [mean]; norm_num, none, best, share⟩

open scoped Classical in
/-- The second case of `real_unit_of_service`, with its bound `1 / 2` reached: nothing of this unit
lies in a class that is its own conjugate, so that the first case cannot hold. -/
example : ∃ (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ),
    (meanService sampleWaves numerator denominator - blur sampleWaves) / (1 - blur sampleWaves) =
      1 / 2 ∧ ∀ character, AgreeOn sampleWaves character character⁻¹ →
        ∑ another with AgreeOn sampleWaves character another,
          ‖characterPart denominator another‖ ^ 2 = 0 := by
  obtain ⟨character, odd, differs⟩ := exists_odd_character
  obtain ⟨told, mean, -⟩ := sampleReal_reaches odd differs
  refine ⟨sampleNumerators character, sampleReal character, ?_, fun first own => ?_⟩
  · rw [mean, blur_sampleWaves]
    norm_num
  · refine sum_eq_zero fun another member => ?_
    have agree := (mem_filter.mp member).2
    have none : characterPart (sampleReal character) another = 0 := by
      by_contra part
      exact told another part fun r hr s hs => (agree r hr s hs).symm.trans
        ((own r hr s hs).trans (agreeOn_inv.mpr agree r hr s hs))
    rw [none, norm_zero, zero_pow two_ne_zero]

end Transformer.TwoBases.SelfFound
