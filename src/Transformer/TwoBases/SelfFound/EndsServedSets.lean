module

public import Transformer.TwoBases.SelfFound.EndsServed

/-!
# Which characters a unit can hold, for a given set of waves

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`).

* `characters_of_near_service`: a unit that serves the waves of a set with at least
  `1 - error` in the mean holds characters that agree at all ratios of the waves, up to the share
  `2 * error / (1 - blur)` of the square of its denominators.
* `characterShare`: the share that some characters have in the square of a function of the
  denominator. For the characters that agree with one at all ratios, `agreeing`, this gives the same
  statement without the sizes (`le_characterShare_of_service`).
* `exists_full_service_iff`: with no error this is all there is to say. A function of the
  denominator has numerators that serve all waves of the set with `1` if and only if its characters
  agree at all ratios.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {waves : Finset (ZMod 97)ˣ} {numerator : ZMod 97 → ℂ} {denominator : (ZMod 97)ˣ → ℂ}

/-- A unit that serves each wave with at least `low` does so in the mean. -/
lemma le_meanService (nonempty : waves.Nonempty) {low : ℝ}
    (served : ∀ r ∈ waves, low ≤ service (waveAt r) numerator denominator) :
    low ≤ meanService waves numerator denominator := by
  rw [meanService, le_div_iff₀ (Nat.cast_pos.mpr (card_pos.mpr nonempty))]
  refine le_of_eq_of_le ?_ (sum_le_sum served)
  rw [sum_const, nsmul_eq_mul, mul_comm]

open scoped Classical in
/-- **Nearly as well as possible, with an explicit error.** Let a unit serve the waves of a nonempty
set with at least `1 - error` in the mean. Then the characters that agree with one character at all
ratios of the waves hold all of the square of its denominators but the share
`2 * error / (1 - blur)`.

**What it does not say.** The error has to be below `(1 - blur) / 2`, or nothing is said. That a
unit of a trained network serves its waves so well is a hypothesis. For real weights it fails if the
waves tell all characters of the unit from their conjugates: the service is at most
`(1 + blur) / 2` there, and `pair_of_near_service` in `EndsServedMost` takes the place of this. -/
theorem characters_of_near_service (nonempty : waves.Nonempty) {error : ℝ}
    (mean : 1 - error ≤ meanService waves numerator denominator) :
    ∃ character, (1 - 2 * error / (1 - blur waves)) * size denominator ^ 2 ≤
      ∑ another with AgreeOn waves character another, ‖characterPart denominator another‖ ^ 2 := by
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  by_cases large : 1 ≤ 2 * error / (1 - blur waves)
  · refine ⟨1, le_trans ?_ (sum_nonneg fun _ _ => sq_nonneg _)⟩
    exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (sq_nonneg _)
  have small : 2 * error < 1 - blur waves := (div_lt_one room).mp (not_le.mp large)
  have error_nonneg : 0 ≤ error := by
    have := meanService_le_one (waves := waves) (numerator := numerator)
      (denominator := denominator)
    linarith
  obtain ⟨character, share, -⟩ := exists_class_of_service (numerator := numerator)
    (denominator := denominator) nonempty (by linarith)
  refine ⟨character, le_trans (mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)) share⟩
  have low : 1 - error / (1 - blur waves) ≤
      (meanService waves numerator denominator - blur waves) / (1 - blur waves) := by
    rw [le_div_iff₀ room, sub_mul, div_mul_cancel₀ _ room.ne']
    linarith
  have part : error / (1 - blur waves) ≤ 1 := (div_le_one room).mpr (by linarith)
  refine le_trans ?_ (pow_le_pow_left₀ (by linarith) low 2)
  have : 2 * error / (1 - blur waves) = 2 * (error / (1 - blur waves)) := mul_div_assoc _ _ _
  nlinarith [sq_nonneg (error / (1 - blur waves))]

open scoped Classical in
/-- The characters that agree with one character at all ratios of the waves. -/
noncomputable def agreeing (waves : Finset (ZMod 97)ˣ) (character : MulChar (ZMod 97) ℂ) :
    Finset (MulChar (ZMod 97) ℂ) := {another | AgreeOn waves character another}

/-- The share that some characters have in the square of a function of the denominator. -/
noncomputable def characterShare (denominator : (ZMod 97)ˣ → ℂ)
    (characters : Finset (MulChar (ZMod 97) ℂ)) : ℝ :=
  (∑ another ∈ characters, ‖characterPart denominator another‖ ^ 2) / size denominator ^ 2

lemma characterShare_nonneg (characters : Finset (MulChar (ZMod 97) ℂ)) :
    0 ≤ characterShare denominator characters :=
  div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)

lemma characterShare_le_one (characters : Finset (MulChar (ZMod 97) ℂ)) :
    characterShare denominator characters ≤ 1 :=
  div_le_one_of_le₀ ((sum_le_univ_sum_of_nonneg fun another =>
    sq_nonneg ‖characterPart denominator another‖).trans_eq (sum_characterPart_sq denominator))
      (sq_nonneg _)

/-- What the characters outside of the best class have, by what the mean service lacks. -/
lemma le_characterShare_of_service (nonempty : waves.Nonempty) (nonzero : denominator ≠ 0) :
    ∃ character, 1 - 2 * (1 - meanService waves numerator denominator) / (1 - blur waves) ≤
      characterShare denominator (agreeing waves character) := by
  classical
  obtain ⟨character, share⟩ := characters_of_near_service (waves := waves)
    (numerator := numerator) (denominator := denominator) nonempty (sub_sub_cancel _ _).le
  have size_pos := (zero_le_size denominator).lt_of_ne' (size_ne_zero.mpr nonzero)
  refine ⟨character, (le_div_iff₀ (pow_pos size_pos 2)).mpr (share.trans_eq ?_)⟩
  exact sum_congr (by ext another; simp [agreeing]) fun _ _ => rfl

/-- **Full service leaves only characters that agree at the ratios.** -/
theorem agree_of_full_service (nonempty : waves.Nonempty)
    (full : 1 ≤ meanService waves numerator denominator) {character another : MulChar (ZMod 97) ℂ}
    (part : characterPart denominator character ≠ 0)
    (other : characterPart denominator another ≠ 0) : AgreeOn waves character another := by
  classical
  obtain ⟨middle, share⟩ := characters_of_near_service (error := 0) nonempty
    ((sub_zero (1 : ℝ)).trans_le full)
  rw [mul_zero, zero_div, sub_zero, one_mul, ← sum_characterPart_sq denominator] at share
  have inside (character) (part : characterPart denominator character ≠ 0) :
      AgreeOn waves middle character := by
    by_contra outside
    have both := sum_le_univ_sum_of_nonneg
      (s := insert character ({another | AgreeOn waves middle another} : Finset _))
      fun another => sq_nonneg ‖characterPart denominator another‖
    rw [sum_insert fun member => outside (mem_filter.mp member).2] at both
    have := pow_pos (norm_pos_iff.mpr part) 2
    linarith
  exact fun r hr s hs => (inside character part r hr s hs).symm.trans
    (inside another other r hr s hs)

/-- **Denominators that the ratio of two waves turns by a constant, with the best numerators for one
of them, serve the other one as well as is possible.** -/
theorem service_partner (nonzero : denominator ≠ 0) {r s : (ZMod 97)ˣ} {factor : ℂ}
    (turned : ∀ b, denominator (r / s * b) = factor * denominator b) :
    service (waveAt r) (partner (waveAt s) denominator) denominator = 1 := by
  have size_pos := (zero_le_size denominator).lt_of_ne' (size_ne_zero.mpr nonzero)
  have both : partner (waveAt r) denominator =
      conj factor • partner (waveAt s) denominator := by
    rw [waveAt, waveAt, partner_mulShift, partner_mulShift]
    have moved (b : (ZMod 97)ˣ) : denominator (r * b) = factor * denominator (s * b) := by
      rw [← turned, ← mul_assoc, div_mul_cancel]
    ext a
    simp only [moved, partner, PiLp.smul_apply, smul_eq_mul, map_mul, mul_sum]
    exact sum_congr rfl fun b _ => by ring
  have unit : ‖conj factor‖ = 1 := by
    have h := congrArg norm both
    rw [norm_smul, norm_partner (waveAt_ne r), norm_partner (waveAt_ne s)] at h
    exact (mul_eq_right₀ size_pos.ne').mp h.symm
  have own := wavePairing_partner (waveAt_ne r) denominator
  have scaled : wavePairing (waveAt r) (partner (waveAt r) denominator) denominator =
      conj factor * wavePairing (waveAt r) (partner (waveAt s) denominator) denominator := by
    rw [wavePairing_eq, wavePairing_eq, both, mul_left_comm]
    exact congrArg _ (inner_smul_right _ _ _)
  have norms : ‖wavePairing (waveAt r) (partner (waveAt s) denominator) denominator‖ =
      √97 * size denominator ^ 2 := by
    rw [scaled] at own
    have h := congrArg norm own
    rwa [norm_mul, unit, one_mul, Complex.norm_real, Real.norm_of_nonneg (by positivity)] at h
  have size_eq : size (partner (waveAt s) denominator) = size denominator := by
    rw [← norm_partner (waveAt_ne s), EuclideanSpace.norm_eq, size]
  rw [service, norms, size_eq, sq (size denominator), div_self (by positivity), one_pow]

/-- **Full service, characters that agree.** A function of the denominator that is not zero has
numerators with which it serves every wave of a set as well as is possible if and only if all
characters with a share in it agree at the ratios of these waves. -/
theorem exists_full_service_iff (nonempty : waves.Nonempty) (nonzero : denominator ≠ 0) :
    (∃ numerator, ∀ r ∈ waves, service (waveAt r) numerator denominator = 1) ↔
      ∀ character another, characterPart denominator character ≠ 0 →
        characterPart denominator another ≠ 0 → AgreeOn waves character another := by
  constructor
  · rintro ⟨numerator, full⟩ character another part other
    exact agree_of_full_service nonempty (le_meanService nonempty fun r member =>
      (full r member).ge) part other
  · intro agree
    obtain ⟨s, hs⟩ := nonempty
    obtain ⟨character, part⟩ : ∃ character, characterPart denominator character ≠ 0 := by
      by_contra! none
      refine nonzero (funext fun b => ?_)
      rw [← sum_characterPart denominator b]
      simp [none]
    refine ⟨partner (waveAt s) denominator, fun r hr => service_partner nonzero
      (factor := character ((r / s : (ZMod 97)ˣ) : ZMod 97)) fun b => ?_⟩
    rw [← sum_characterPart denominator, ← sum_characterPart denominator, mul_sum]
    refine sum_congr rfl fun another _ => ?_
    by_cases other : characterPart denominator another = 0
    · rw [other]; ring
    · rw [agree character another part other r hr s hs, Units.val_mul, map_mul]
      ring

end Transformer.TwoBases.SelfFound
