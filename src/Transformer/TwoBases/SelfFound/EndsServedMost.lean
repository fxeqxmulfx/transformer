module

public import Transformer.TwoBases.SelfFound.EndsServedReal

/-!
# The most service that a unit with real weights can have

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for the real weights of a trained network.

* `meanService_le_of_told`: a real unit whose characters the waves all tell from their conjugates
  has a mean service of at most `(1 + blur) / 2`. `sampleReal_reaches` (`EndsServedSampleReaches`)
  has a unit and four waves where this is `3 / 4` and is reached.
* `mostService`: the same bound for any real unit, by what it holds of characters that the waves do
  not tell from their conjugates (`ownHolding`).
* `pair_of_near_service`: a real unit with a mean service near `(1 + blur) / 2` and little of those
  characters holds mostly one class of characters and the class of their conjugates.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {waves : Finset (ZMod 97)ˣ} {numerator : ZMod 97 → ℂ} {denominator : (ZMod 97)ˣ → ℂ}

open scoped Classical in
/-- What a unit holds of the characters that agree with their own conjugates at all ratios. -/
noncomputable def ownHolding (waves : Finset (ZMod 97)ˣ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : ℝ :=
  ∑ another with AgreeOn waves another another⁻¹, ‖holding numerator denominator another‖

/-- The most mean service that a real unit with this `ownHolding` can have. -/
noncomputable def mostService (waves : Finset (ZMod 97)ˣ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : ℝ :=
  blur waves + (1 - blur waves) * max (1 / 2) (ownHolding waves numerator denominator)

lemma mostService_eq (few : ownHolding waves numerator denominator ≤ 1 / 2) :
    mostService waves numerator denominator = (1 + blur waves) / 2 := by
  rw [mostService, max_eq_left few]
  ring

lemma mostService_le_one : mostService waves numerator denominator ≤ 1 := by
  have own : ownHolding waves numerator denominator ≤ 1 := by
    classical
    exact (sum_le_univ_sum_of_nonneg fun another => norm_nonneg _).trans
      (sum_norm_holding_le numerator denominator)
  have room : 0 ≤ 1 - blur waves := (sub_pos.mpr blur_lt_one).le
  have := mul_le_mul_of_nonneg_left (max_le (by norm_num : (1 / 2 : ℝ) ≤ 1) own) room
  rw [mostService]
  linarith

/-- The class that agrees with its own conjugates is a part of `ownHolding`. -/
lemma sum_class_le_ownHolding {character : MulChar (ZMod 97) ℂ}
    (own : AgreeOn waves character character⁻¹) :
    ∑ another ∈ agreeing waves character, ‖holding numerator denominator another‖ ≤
      ownHolding waves numerator denominator := by
  classical
  refine sum_le_sum_of_subset_of_nonneg (fun another member => ?_) fun _ _ _ => norm_nonneg _
  have agree := (mem_filter.mp member).2
  exact mem_filter.mpr ⟨mem_univ _, fun r hr s hs => (agree r hr s hs).symm.trans
    ((own r hr s hs).trans (agreeOn_inv.mpr agree r hr s hs))⟩

/-- **No real unit has more.** -/
theorem meanService_le_mostService (first : ∀ a, conj (numerator a) = numerator a)
    (second : ∀ b, conj (denominator b) = denominator b) (nonempty : waves.Nonempty) :
    meanService waves numerator denominator ≤ mostService waves numerator denominator := by
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  rw [mostService, ← sub_le_iff_le_add']
  obtain ⟨character, ⟨own, reach⟩ | ⟨-, reach⟩⟩ := exists_real_class_holding
    (waves := waves) first second nonempty
  · refine reach.trans (mul_le_mul_of_nonneg_left (le_max_of_le_right ?_) room.le)
    refine le_of_eq_of_le (sum_congr ?_ fun _ _ => rfl) (sum_class_le_ownHolding own)
    ext another
    simp [agreeing]
  · have whole := reach.trans (mul_le_of_le_one_right room.le
      ((sum_le_univ_sum_of_nonneg fun another => norm_nonneg _).trans
        (sum_norm_holding_le numerator denominator)))
    have := mul_le_mul_of_nonneg_left (le_max_left (1 / 2)
      (ownHolding waves numerator denominator)) room.le
    linarith

lemma ownHolding_eq_zero (told : ∀ character, characterPart denominator character ≠ 0 →
    ¬AgreeOn waves character character⁻¹) : ownHolding waves numerator denominator = 0 := by
  classical
  refine sum_eq_zero fun another member => ?_
  have empty : characterPart denominator another = 0 := by
    by_contra part
    exact told another part (mem_filter.mp member).2
  rw [holding, empty, zero_mul, zero_div, norm_zero]

/-- **A real unit whose characters the waves tell from their conjugates has at most the service
`(1 + blur) / 2`.** The half that one expects belongs to a blur of `0`, as that of all `96` waves.

**What it does not say.** For a set of few waves `(1 + blur) / 2` can be near `1`. So a real unit
can serve its waves better than by a half, and above their blur. -/
theorem meanService_le_of_told (first : ∀ a, conj (numerator a) = numerator a)
    (second : ∀ b, conj (denominator b) = denominator b) (nonempty : waves.Nonempty)
    (told : ∀ character, characterPart denominator character ≠ 0 →
      ¬AgreeOn waves character character⁻¹) :
    meanService waves numerator denominator ≤ (1 + blur waves) / 2 :=
  (meanService_le_mostService first second nonempty).trans_eq
    (mostService_eq ((ownHolding_eq_zero told).trans_le (by norm_num)))

open scoped Classical in
/-- The characters that agree at all ratios with one character or with its conjugate. -/
noncomputable def agreeingPair (waves : Finset (ZMod 97)ˣ) (character : MulChar (ZMod 97) ℂ) :
    Finset (MulChar (ZMod 97) ℂ) :=
  {another | AgreeOn waves character another ∨ AgreeOn waves character⁻¹ another}

/-- **A real unit near the most that it can serve holds one class and its conjugates.** Take a real
unit that holds at most `1 / 4` of the characters that agree with their own conjugates at all
ratios of the waves. The characters that agree with one character or with its conjugate have all of
the square of its denominators but the share `4 * ((1 + blur) / 2 - service) / (1 - blur)`.

**What it does not say.** Nothing is said if the service is not above `(1 + 3 * blur) / 4`. -/
theorem pair_of_near_service (first : ∀ a, conj (numerator a) = numerator a)
    (second : ∀ b, conj (denominator b) = denominator b) (nonempty : waves.Nonempty)
    (nonzero : denominator ≠ 0) (few : ownHolding waves numerator denominator ≤ 1 / 4) :
    ∃ character, 1 - 4 * ((1 + blur waves) / 2 - meanService waves numerator denominator) /
      (1 - blur waves) ≤ characterShare denominator (agreeingPair waves character) := by
  classical
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  have size_pos := (zero_le_size denominator).lt_of_ne' (size_ne_zero.mpr nonzero)
  set served := meanService waves numerator denominator with hserved
  have promise : 1 - 4 * ((1 + blur waves) / 2 - served) / (1 - blur waves) =
      2 * (2 * (served - blur waves) / (1 - blur waves)) - 1 := by
    field_simp
    ring
  have empty (low : 2 * (2 * (served - blur waves) / (1 - blur waves)) ≤ 1)
      (characters : Finset (MulChar (ZMod 97) ℂ)) :
      1 - 4 * ((1 + blur waves) / 2 - served) / (1 - blur waves) ≤
        characterShare denominator characters := by
    rw [promise]
    exact (sub_nonpos.mpr low).trans (characterShare_nonneg _)
  obtain ⟨character, ⟨own, reach⟩ | ⟨-, reach⟩⟩ := exists_real_class_holding
    (waves := waves) (numerator := numerator) first second nonempty
  · refine ⟨character, empty ?_ _⟩
    have part : served - blur waves ≤ (1 - blur waves) * (1 / 4) := by
      refine reach.trans (mul_le_mul_of_nonneg_left (le_trans ?_ few) room.le)
      refine le_of_eq_of_le (sum_congr ?_ fun _ _ => rfl) (sum_class_le_ownHolding own)
      ext another
      simp [agreeing]
    rw [← mul_div_assoc, div_le_one room]
    linarith
  · refine ⟨character, ?_⟩
    by_cases low : 2 * (2 * (served - blur waves) / (1 - blur waves)) ≤ 1
    · exact empty low _
    have double := (sq_mul_le_of_holding (by linarith) ((div_le_iff₀' room).mpr reach)).1
    rw [promise, characterShare, le_div_iff₀ (pow_pos size_pos 2)]
    refine le_trans (mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)) (double.trans_eq
      (sum_congr ?_ fun _ _ => rfl))
    · nlinarith [sq_nonneg (2 * (served - blur waves) / (1 - blur waves) - 1)]
    · ext another
      simp [agreeingPair]

end Transformer.TwoBases.SelfFound
