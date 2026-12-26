module

public import Transformer.TwoBases.SelfFound.EndsServedSets

/-!
# One character, two characters, and what an equal service does not say

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`).

* `one_character_of_service`: if the ratios of the waves generate all nonzero residues, a unit that
  serves the waves well holds mostly one Dirichlet character.
* `one_character_of_all_waves`: for all `96` waves the share is at least the square of the service.
* `two_characters_of_service`: for the waves of the `48` squares the same share is held by a
  character and its product with the Legendre symbol. The mixtures of `EndsMixtures` serve these
  waves as well as is possible, so one character is not enough here (`squares_need_two`).
* `equal_service_is_not_enough`: a unit that is not zero at one pair `(a, b)` only serves all waves
  equally well, and holds all `96` characters evenly.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {waves : Finset (ZMod 97)ˣ} {numerator : ZMod 97 → ℂ} {denominator : (ZMod 97)ˣ → ℂ}

/-- **Waves whose ratios generate all nonzero residues leave one character.** If the mean service of
a unit over such waves is at least their blur, one Dirichlet character has at least the share
`((service - blur) / (1 - blur)) ^ 2` of the square of its denominators. -/
theorem one_character_of_service (nonempty : waves.Nonempty) (generates : ratioGroup waves = ⊤)
    (served : blur waves ≤ meanService waves numerator denominator) :
    ∃ character,
      ((meanService waves numerator denominator - blur waves) / (1 - blur waves)) ^ 2 *
        size denominator ^ 2 ≤ ‖characterPart denominator character‖ ^ 2 := by
  classical
  obtain ⟨character, share, -⟩ := exists_class_of_service nonempty served
  refine ⟨character, share.trans ?_⟩
  refine (sum_le_sum_of_subset_of_nonneg (t := {character}) (fun another member =>
    mem_singleton.mpr ((mem_filter.mp member).2.eq_of_closure generates))
      fun _ _ _ => sq_nonneg _).trans_eq (sum_singleton _ _)

/-- **All waves leave one character**, with at least the square of the mean service as its share. -/
theorem one_character_of_all_waves (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ) :
    ∃ character, meanService univ numerator denominator ^ 2 * size denominator ^ 2 ≤
      ‖characterPart denominator character‖ ^ 2 := by
  have h := one_character_of_service (numerator := numerator) (denominator := denominator)
    univ_nonempty (ratioGroup_eq_top (by rw [card_univ, card_nonzero]; norm_num))
      (blur_univ.trans_le meanService_nonneg)
  simpa only [blur_univ, sub_zero, div_one] using h

/-- **The waves of the squares leave two characters**: one and its product with the Legendre symbol
together have at least the square of the mean service as their share. -/
theorem two_characters_of_service (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ) :
    ∃ character, meanService squares numerator denominator ^ 2 * size denominator ^ 2 ≤
      ‖characterPart denominator character‖ ^ 2 +
        ‖characterPart denominator (character * legendre)‖ ^ 2 := by
  classical
  have nonempty : squares.Nonempty := card_pos.mp (by rw [card_squares]; norm_num)
  obtain ⟨character, share, -⟩ := exists_class_of_service (numerator := numerator)
    (denominator := denominator) nonempty (blur_squares.trans_le meanService_nonneg)
  rw [blur_squares, sub_zero, sub_zero, div_one] at share
  refine ⟨character, share.trans ?_⟩
  refine (sum_le_sum_of_subset_of_nonneg (t := {character, character * legendre})
    (fun another member => ?_) fun _ _ _ => sq_nonneg _).trans_eq
      (sum_pair (mul_legendre_ne character).symm)
  rcases agreeOn_squares (mem_filter.mp member).2 with same | other
  · exact mem_insert.mpr (Or.inl same)
  · exact mem_insert.mpr (Or.inr (mem_singleton.mpr other))

/-- **One character is not enough for the squares.** Some unit serves every wave of the squares as
well as is possible, and no character has more than a half of the square of its denominators. -/
theorem squares_need_two : ∃ (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ),
    size denominator = 1 ∧ (∀ r ∈ squares, service (waveAt r) numerator denominator = 1) ∧
      ∀ character, ‖characterPart denominator character‖ ^ 2 ≤ 1 / 2 := by
  have lines := sharedLines_mixed proportions_even
  have unit : size (mixedLine (fun _ => √(1 / 2)) (fun _ => √(1 / 2)) 1) = 1 := by
    have self := lines.orthonormal 1 1
    rw [ite_eq_left rfl] at self
    simp only [Complex.mul_conj'] at self
    refine (pow_eq_one_iff_of_nonneg (zero_le_size _) two_ne_zero).mp ?_
    rw [size_sq_eq_sum]
    exact_mod_cast self
  refine ⟨partner (waveAt 1) (mixedLine (fun _ => √(1 / 2)) (fun _ => √(1 / 2)) 1),
    mixedLine (fun _ => √(1 / 2)) (fun _ => √(1 / 2)) 1, unit, fun r member => ?_,
      fun character => ?_⟩
  · refine service_partner (size_ne_zero.mp (by rw [unit]; exact one_ne_zero))
      (factor := characterOf 1 (r : ZMod 97)) fun b => ?_
    rw [div_one]
    exact lines.turned 1 r member b
  · have h := norm_sq_mixedLine_le (fun _ => √(1 / 2)) (fun _ => √(1 / 2)) 1 character
    beta_reduce at h
    rw [max_self, Real.sq_sqrt (by norm_num)] at h
    rw [characterPart, norm_mul, mul_pow, norm_inv, Complex.norm_real, inv_pow, Real.norm_eq_abs,
      sq_abs, Real.sq_sqrt (by norm_num)]
    linarith

/-- A function that is `1` at one place and `0` elsewhere has the size `1`. -/
lemma size_single_one {X : Type*} [Fintype X] [DecidableEq X] (x : X) :
    size (Pi.single x 1 : X → ℂ) = 1 := by
  simp [size, Pi.single_apply, apply_ite norm, ite_pow]

/-- **Equal service is not enough.** A unit that is `1` at `a = 1`, `b = 1` and `0` at all other
pairs serves all `96` waves equally well, with `1 / 97`, and every Dirichlet character has the same
share `1 / 96` of its denominators. So the hypothesis of the theorems has to be that the waves are
served *well*. -/
theorem equal_service_is_not_enough : ∃ (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ),
    size denominator = 1 ∧ (∀ r, service (waveAt r) numerator denominator = 1 / 97) ∧
      ∀ character, ‖characterPart denominator character‖ ^ 2 = 1 / 96 := by
  classical
  refine ⟨Pi.single 1 1, Pi.single 1 1, size_single_one 1, fun r => ?_, fun character => ?_⟩
  · have pairing : wavePairing (waveAt r) (Pi.single 1 1) (Pi.single 1 1) =
        conj (waveAt r 1) := by
      rw [wavePairing, sum_eq_single_of_mem 1 (mem_univ _) fun a _ differs => ?_,
        sum_eq_single_of_mem 1 (mem_univ _) fun b _ differs => ?_]
      · rw [Pi.single_eq_same, Pi.single_eq_same, one_mul, one_mul, Units.val_one, div_one]
      · rw [Pi.single_eq_of_ne differs, mul_zero, zero_mul]
      · refine sum_eq_zero fun b _ => ?_
        rw [Pi.single_eq_of_ne differs, zero_mul, zero_mul]
    rw [service, pairing, size_single_one, size_single_one, RCLike.norm_conj, AddChar.norm_apply,
      mul_one, mul_one, div_pow, one_pow, Real.sq_sqrt (by norm_num)]
  · rw [characterPart, sum_eq_single_of_mem 1 (mem_univ _) fun b _ differs => by
      rw [Pi.single_eq_of_ne differs, zero_mul], Pi.single_eq_same, one_mul, norm_mul,
      RCLike.norm_conj, norm_character, mul_one, norm_inv, Complex.norm_real, inv_pow,
      Real.norm_eq_abs, sq_abs, Real.sq_sqrt (by norm_num), one_div]

/-- The unit with one character and its best numerators, for all waves. -/
example (character : MulChar (ZMod 97) ℂ) : ∃ numerator, ∀ r,
    service (waveAt r) numerator (fun b => character (b : ZMod 97)) = 1 :=
  ⟨partner (waveAt 1) fun b => character (b : ZMod 97), fun r =>
    service_partner (fun zero => one_ne_zero (α := ℂ) (by simpa using congrFun zero 1))
      (factor := character ((r / 1 : (ZMod 97)ˣ) : ZMod 97)) fun b => by
        rw [Units.val_mul, map_mul]⟩

/-- The unit with one character satisfies the hypotheses of `one_character_of_service`. -/
example (character : MulChar (ZMod 97) ℂ) := one_character_of_service (waves := univ)
  (numerator := partner (waveAt 1) fun b => character (b : ZMod 97))
  (denominator := fun b => character (b : ZMod 97)) univ_nonempty
  (ratioGroup_eq_top (by rw [card_univ, card_nonzero]; norm_num))
  (blur_univ.trans_le meanService_nonneg)

/-- The unit of `squares_need_two` satisfies the hypotheses of `exists_class_of_service`,
`characters_of_near_service` and `agree_of_full_service` for the waves of the squares. -/
example : ∃ (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ), squares.Nonempty ∧
    size denominator = 1 ∧ blur squares ≤ meanService squares numerator denominator ∧
      1 - 0 ≤ meanService squares numerator denominator := by
  obtain ⟨numerator, denominator, unit, full, -⟩ := squares_need_two
  have nonempty : squares.Nonempty := card_pos.mp (by rw [card_squares]; norm_num)
  exact ⟨numerator, denominator, nonempty, unit, blur_squares.trans_le meanService_nonneg,
    le_meanService nonempty fun r member => (sub_zero (1 : ℝ)).trans_le (full r member).ge⟩

end Transformer.TwoBases.SelfFound
