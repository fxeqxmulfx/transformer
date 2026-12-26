module

public import Transformer.TwoBases.SelfFound.EndsAgreeOn

/-!
# How far a set of waves takes two characters that it tells apart for one

Source: the question which characters a unit of the first layer can hold beside a given set of
additive waves (`EndsServed`).

* `blur`: the largest mean over the waves of a character that is not the same at all of them. It is
  below `1` (`blur_lt_one`), and `0` for all waves and for the waves of the squares (`blur_univ`,
  `blur_squares`).
* `norm_sum_mul_conj_le`: so characters that do not agree at the ratios are orthogonal on the waves
  up to the blur, which can be near `1`.

The blur says nothing of the characters that agree at all ratios. For one wave it is `0`, and that
wave tells no two characters apart (`blur_singleton`, `agreeOn_singleton`). Which characters are
told apart is said by `AgreeOn`.
-/


@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {waves : Finset (ZMod 97)ˣ} {character another : MulChar (ZMod 97) ℂ}

/-- **How near a set of waves comes to taking two characters that it tells apart for one**: the
largest modulus of the mean over the waves of a character that is not the same at all of them, `0`
if there is none. A small blur does not say that many characters are told apart. -/
noncomputable def blur (waves : Finset (ZMod 97)ˣ) : ℝ :=
  ⨆ character : {character : MulChar (ZMod 97) ℂ // ∃ r ∈ waves, ∃ s ∈ waves,
      character (r : ZMod 97) ≠ character (s : ZMod 97)},
    ‖∑ r ∈ waves, character.1 (r : ZMod 97)‖ / waves.card

lemma blur_nonneg : 0 ≤ blur waves :=
  Real.iSup_nonneg fun _ => div_nonneg (norm_nonneg _) (Nat.cast_nonneg _)

/-- The sum over the waves of a character that is not the same at all of them, by the blur. -/
lemma norm_sum_character_le {r s : (ZMod 97)ˣ} (hr : r ∈ waves) (hs : s ∈ waves)
    (differs : character (r : ZMod 97) ≠ character (s : ZMod 97)) :
    ‖∑ r ∈ waves, character (r : ZMod 97)‖ ≤ blur waves * waves.card := by
  have card_pos : (0 : ℝ) < waves.card := Nat.cast_pos.mpr (card_pos.mpr ⟨r, hr⟩)
  rw [← div_le_iff₀ card_pos]
  exact le_ciSup (f := fun character : {character : MulChar (ZMod 97) ℂ // ∃ r ∈ waves,
      ∃ s ∈ waves, character (r : ZMod 97) ≠ character (s : ZMod 97)} =>
    ‖∑ r ∈ waves, character.1 (r : ZMod 97)‖ / waves.card) (Set.finite_range _).bddAbove
      ⟨character, r, hr, s, hs, differs⟩

/-- **A character that is not the same at all waves has a mean over them below `1` in modulus**, and
so has the largest of these means. -/
theorem blur_lt_one : blur waves < 1 := by
  rw [blur]
  rcases isEmpty_or_nonempty {character : MulChar (ZMod 97) ℂ // ∃ r ∈ waves, ∃ s ∈ waves,
    character (r : ZMod 97) ≠ character (s : ZMod 97)} with _ | _
  · rw [Real.iSup_of_isEmpty]
    exact one_pos
  obtain ⟨⟨character, r, hr, s, hs, differs⟩, attained⟩ := exists_eq_ciSup_of_finite
    (f := fun character : {character : MulChar (ZMod 97) ℂ // ∃ r ∈ waves, ∃ s ∈ waves,
      character (r : ZMod 97) ≠ character (s : ZMod 97)} =>
        ‖∑ r ∈ waves, character.1 (r : ZMod 97)‖ / waves.card)
  rw [← attained, div_lt_one (Nat.cast_pos.mpr (card_pos.mpr ⟨r, hr⟩))]
  have apart : r ≠ s := fun same => differs (by rw [same])
  have both : ‖character (r : ZMod 97) + character (s : ZMod 97)‖ < 2 := by
    have h := parallelogram_law_with_norm ℝ (character (r : ZMod 97)) (character (s : ZMod 97))
    rw [norm_character, norm_character] at h
    have := norm_pos_iff.mpr (sub_ne_zero.mpr differs)
    nlinarith [norm_nonneg (character (r : ZMod 97) + character (s : ZMod 97))]
  have rest : ‖∑ t ∈ (waves.erase r).erase s, character (t : ZMod 97)‖ ≤
      ((waves.erase r).erase s).card := by
    refine (norm_sum_le _ _).trans_eq ?_
    simp only [norm_character, sum_const, nsmul_eq_mul, mul_one]
  have hs' : s ∈ waves.erase r := mem_erase.mpr ⟨apart.symm, hs⟩
  have count : (waves.card : ℝ) = 2 + ((waves.erase r).erase s).card := by
    have first := card_erase_add_one hr
    have second := card_erase_add_one hs'
    rw [← first, ← second]
    push_cast
    ring
  rw [← add_sum_erase _ _ hr, ← add_sum_erase _ _ hs', ← add_assoc, count]
  exact (norm_add_le _ _).trans_lt (add_lt_add_of_lt_of_le both rest)

/-- **Characters that do not agree at the ratios are orthogonal on the waves up to the blur.** -/
lemma norm_sum_mul_conj_le (differ : ¬AgreeOn waves character another) :
    ‖∑ r ∈ waves, character (r : ZMod 97) * conj (another (r : ZMod 97))‖ ≤
      blur waves * waves.card := by
  have h : ¬∀ r ∈ waves, ∀ s ∈ waves,
      (character * another⁻¹) (r : ZMod 97) = (character * another⁻¹) (s : ZMod 97) :=
    fun same => differ (agreeOn_of_quotient same)
  push Not at h
  obtain ⟨r, hr, s, hs, differs⟩ := h
  simpa only [MulChar.mul_apply, conj_character] using norm_sum_character_le hr hs differs

/-- Whether they agree or not, their product has at most the modulus `1` at each wave. -/
lemma norm_sum_mul_conj_le_card : ‖∑ r ∈ waves, character (r : ZMod 97) *
    conj (another (r : ZMod 97))‖ ≤ waves.card := by
  refine (norm_sum_le _ _).trans_eq ?_
  simp only [norm_mul, RCLike.norm_conj, norm_character, mul_one, sum_const, nsmul_eq_mul]

/-- One wave tells no two characters apart. -/
lemma agreeOn_singleton (r : (ZMod 97)ˣ) (character another : MulChar (ZMod 97) ℂ) :
    AgreeOn {r} character another := fun t ht s hs => by
  rw [mem_singleton.mp ht, mem_singleton.mp hs, div_self', Units.val_one, map_one, map_one]

/-- Its blur is `0` all the same. -/
lemma blur_singleton (r : (ZMod 97)ˣ) : blur {r} = 0 := by
  refine le_antisymm (Real.iSup_le ?_ le_rfl) blur_nonneg
  rintro ⟨character, t, ht, s, hs, differs⟩
  exact absurd (by rw [mem_singleton.mp ht, mem_singleton.mp hs]) differs

/-- All waves together do not blur the characters. -/
lemma blur_univ : blur univ = 0 := by
  refine le_antisymm (Real.iSup_le ?_ le_rfl) blur_nonneg
  rintro ⟨character, r, -, s, -, differs⟩
  have nontrivial : character ≠ 1 := fun one => differs (by
    rw [one, MulChar.one_apply_coe, MulChar.one_apply_coe])
  rw [Transformer.Grokking.FlatSpectrum.sum_units_mulChar_eq_zero nontrivial, norm_zero, zero_div]

/-- **The waves of the squares do not blur the characters**, up to the Legendre symbol, which is the
same at all of them. -/
lemma blur_squares : blur squares = 0 := by
  refine le_antisymm (Real.iSup_le ?_ le_rfl) blur_nonneg
  rintro ⟨character, r, hr, s, hs, differs⟩
  have nontrivial : character ≠ 1 := fun one => differs (by
    rw [one, MulChar.one_apply_coe, MulChar.one_apply_coe])
  have other : character * legendre ≠ 1 := fun one => differs (by
    have h : character = legendre := by
      rw [← mul_one character, ← legendre_mul_self, ← mul_assoc, one, one_mul]
    rw [h, legendre_of_mem hr, legendre_of_mem hs])
  have half : ∑ r ∈ squares, character (r : ZMod 97) =
      1 / 2 * (∑ r : (ZMod 97)ˣ, character (r : ZMod 97) +
        ∑ r : (ZMod 97)ˣ, (character * legendre) (r : ZMod 97)) := by
    have term (r : (ZMod 97)ˣ) : (if r ∈ squares then character (r : ZMod 97) else 0) =
        1 / 2 * (character (r : ZMod 97) + (character * legendre) (r : ZMod 97)) := by
      rw [MulChar.mul_apply]
      split_ifs with member
      · rw [legendre_of_mem member]; ring
      · rw [(legendre_eq r).resolve_left fun one => member ((mem_squares r).mpr one)]; ring
    rw [← sum_add_distrib, mul_sum, ← sum_congr rfl fun r _ => term r, sum_ite_mem, univ_inter]
  rw [half, Transformer.Grokking.FlatSpectrum.sum_units_mulChar_eq_zero nontrivial,
    Transformer.Grokking.FlatSpectrum.sum_units_mulChar_eq_zero other]
  simp

end Transformer.TwoBases.SelfFound
