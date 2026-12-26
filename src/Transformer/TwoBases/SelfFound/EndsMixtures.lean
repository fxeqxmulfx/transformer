module

public import Transformer.TwoBases.SelfFound.EndsSquares

/-!
# Mixtures of two characters, which half of the waves share

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`).

A Dirichlet character and its product with the Legendre symbol agree on the squares and have
opposite signs on the other residues. The ratio of two squares is a square, so the waves of the
squares cannot tell the two apart.

* `mixture`: `own` times a character plus or minus `other` times this partner.
* `sharedLines_mixed`: for `own ^ 2 + other ^ 2 = 1` the `96` mixtures, over `√96`, are orthonormal,
  and the waves of the squares share them. With `other = 0` they are the characters. With
  `own ^ 2 = 1 / 2` each is a character on the squares and zero on the other residues, or the other
  way round.
* `norm_sq_mixedLine_le`: no character has a larger share of such a line than the larger one of
  `own ^ 2` and `other ^ 2`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- One of the two signs, the other one for a character times the Legendre symbol. -/
noncomputable def side (character : MulChar (ZMod 97) ℂ) : ℂ :=
  if characterOf.symm.trans (Fintype.equivFin _) character <
    characterOf.symm.trans (Fintype.equivFin _) (character * legendre) then 1 else -1

lemma side_mul_self (character : MulChar (ZMod 97) ℂ) : side character * side character = 1 := by
  unfold side
  split_ifs <;> norm_num

lemma mul_legendre_ne (character : MulChar (ZMod 97) ℂ) : character * legendre ≠ character :=
  fun same => legendre_ne (mul_eq_left.mp same)

lemma side_mul_legendre (character : MulChar (ZMod 97) ℂ) :
    side (character * legendre) = -side character := by
  have back : character * legendre * legendre = character := by
    rw [mul_assoc, legendre_mul_self, mul_one]
  have differs := (characterOf.symm.trans (Fintype.equivFin _)).injective.ne
    (mul_legendre_ne character)
  unfold side
  rw [back]
  rcases lt_or_gt_of_ne differs with less | more
  · rw [ite_eq_left less, ite_eq_right less.not_gt, neg_neg]
  · rw [ite_eq_right more.not_gt, ite_eq_left more]

/-- **A mixture of two characters**: `own` times a character, and `other` times its product with the
Legendre symbol, with the sign `side`. -/
noncomputable def mixture (own other : ℝ) (character : MulChar (ZMod 97) ℂ) (b : (ZMod 97)ˣ) : ℂ :=
  character (b : ZMod 97) * (own + side character * other * legendre (b : ZMod 97))

/-- The `96` mixtures, over `√96`. -/
noncomputable def mixedLine (own other : ℝ) (i b : (ZMod 97)ˣ) : ℂ :=
  ((√96 : ℝ) : ℂ)⁻¹ * mixture own other (characterOf i) b

lemma inv_root_mul_self : ((√96 : ℝ) : ℂ)⁻¹ * ((√96 : ℝ) : ℂ)⁻¹ = 96⁻¹ := by
  rw [← mul_inv, ← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
  norm_num

open scoped Classical in
/-- What a mixture has of a character. -/
lemma sum_mixedLine_conj (own other : ℝ) (i : (ZMod 97)ˣ) (character : MulChar (ZMod 97) ℂ) :
    ∑ b, mixedLine own other i b * conj (character (b : ZMod 97)) = ((√96 : ℝ) : ℂ)⁻¹ *
      (own * (if characterOf i = character then 96 else 0) + side (characterOf i) * other *
        if characterOf i * legendre = character then 96 else 0) := by
  have term (b : (ZMod 97)ˣ) : mixedLine own other i b * conj (character (b : ZMod 97)) =
      ((√96 : ℝ) : ℂ)⁻¹ * (own * (characterOf i * character⁻¹) (b : ZMod 97) +
        side (characterOf i) * other *
          (characterOf i * legendre * character⁻¹) (b : ZMod 97)) := by
    rw [conj_character, mixedLine, mixture]
    simp only [MulChar.mul_apply]
    ring
  simp only [term, ← mul_sum, sum_add_distrib, sum_character, mul_inv_eq_one]

lemma side_conj (character : MulChar (ZMod 97) ℂ) : conj (side character) = side character := by
  unfold side
  split_ifs <;> simp

/-- **The waves of the squares share the mixtures**, for any two weights `own` and `other` with
squares that add up to `1`. -/
theorem sharedLines_mixed {own other : ℝ} (whole : own ^ 2 + other ^ 2 = 1) :
    SharedLines squares (mixedLine own other) fun i r => characterOf i (r : ZMod 97) where
  orthonormal i j := by
    classical
    have whole : (own : ℂ) ^ 2 + (other : ℂ) ^ 2 = 1 := by exact_mod_cast whole
    have term (b : (ZMod 97)ˣ) : mixedLine own other i b * conj (mixedLine own other j b) =
        ((√96 : ℝ) : ℂ)⁻¹ * (own * (mixedLine own other i b * conj (characterOf j (b : ZMod 97))) +
          side (characterOf j) * other *
            (mixedLine own other i b * conj ((characterOf j * legendre) (b : ZMod 97)))) := by
      have line : mixedLine own other j b = ((√96 : ℝ) : ℂ)⁻¹ *
          (own * characterOf j (b : ZMod 97) + side (characterOf j) * other *
            (characterOf j * legendre) (b : ZMod 97)) := by
        rw [mixedLine, mixture, MulChar.mul_apply]
        ring
      rw [line]
      simp only [map_mul, map_add, map_inv₀, Complex.conj_ofReal, side_conj]
      ring
    simp only [term, ← mul_sum, sum_add_distrib, sum_mixedLine_conj]
    have twice : characterOf i * legendre = characterOf j * legendre ↔ i = j := by
      rw [mul_left_inj, characterOf.injective.eq_iff]
    simp only [twice, characterOf.injective.eq_iff]
    by_cases same : i = j
    · subst same
      have first := mul_legendre_ne (characterOf i)
      simp only [first, first.symm, ite_true, ite_false]
      linear_combination (96 * ((own : ℂ) ^ 2 + side (characterOf i) * side (characterOf i) *
        (other : ℂ) ^ 2)) * inv_root_mul_self + (other : ℂ) ^ 2 * side_mul_self (characterOf i) +
          whole
    · by_cases partner : characterOf i * legendre = characterOf j
      · have back : characterOf i = characterOf j * legendre := by
          rw [← partner, mul_assoc, legendre_mul_self, mul_one]
        have opposite : side (characterOf j) = -side (characterOf i) := by
          rw [← partner, side_mul_legendre]
        simp only [same, ite_false, partner, back.symm, ite_true, opposite]
        ring
      · have apart : characterOf i ≠ characterOf j * legendre := fun h => partner (by
          rw [h, mul_assoc, legendre_mul_self, mul_one])
        simp only [same, partner, apart, ite_false]
        ring
  turned j r member b := by
    simp only [mixedLine, mixture, Units.val_mul, map_mul, legendre_of_mem member]
    ring

/-- **No character has a larger share in a mixture** than the larger one of `own ^ 2` and
`other ^ 2`. The square of the line is `1`, and a multiple of a character of the same size has `96`
in the place of the right side. -/
theorem norm_sq_mixedLine_le (own other : ℝ) (i : (ZMod 97)ˣ) (character : MulChar (ZMod 97) ℂ) :
    ‖∑ b, mixedLine own other i b * conj (character (b : ZMod 97))‖ ^ 2 ≤
      96 * max (own ^ 2) (other ^ 2) := by
  classical
  have unit : ‖side (characterOf i)‖ = 1 := by
    unfold side
    split_ifs <;> simp
  have root : ‖((√96 : ℝ) : ℂ)⁻¹‖ ^ 2 = 96⁻¹ := by
    rw [norm_inv, Complex.norm_real, inv_pow, Real.norm_eq_abs, sq_abs, Real.sq_sqrt (by norm_num)]
  rw [sum_mixedLine_conj, norm_mul, mul_pow, root]
  by_cases first : characterOf i = character
  · have second : characterOf i * legendre ≠ character := first ▸ mul_legendre_ne _
    simp only [first, ite_true, first ▸ second, ite_false, mul_zero, add_zero, norm_mul, mul_pow,
      Complex.norm_ofNat, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    linarith [le_max_left (own ^ 2) (other ^ 2)]
  · simp only [first, ite_false, mul_zero, zero_add, norm_mul, unit, one_mul]
    split_ifs
    · simp only [mul_pow, Complex.norm_ofNat, Complex.norm_real, Real.norm_eq_abs, sq_abs]
      linarith [le_max_right (own ^ 2) (other ^ 2)]
    · rw [norm_zero]
      linarith [le_max_left (own ^ 2) (other ^ 2), sq_nonneg own]

/-- Every mixture has a value of modulus at least `1`, on the squares or on the other residues. -/
lemma exists_one_le_norm_mixture {own other : ℝ} (whole : own ^ 2 + other ^ 2 = 1)
    (character : MulChar (ZMod 97) ℂ) : ∃ b, 1 ≤ ‖mixture own other character b‖ := by
  obtain ⟨sign, sign_eq, square⟩ : ∃ sign : ℝ, side character = sign ∧ sign ^ 2 = 1 := by
    unfold side
    split_ifs
    · exact ⟨1, by simp, by norm_num⟩
    · exact ⟨-1, by simp, by norm_num⟩
  have size (b : (ZMod 97)ˣ) {value : ℝ} (legendre_value : legendre (b : ZMod 97) = value) :
      ‖mixture own other character b‖ = |own + sign * other * value| := by
    have unit : ‖character (b : ZMod 97)‖ = 1 := by
      have h := MulChar.mul_apply character character⁻¹ (b : ZMod 97)
      rw [mul_inv_cancel, MulChar.one_apply_coe, ← conj_character, Complex.mul_conj'] at h
      have square : ‖character (b : ZMod 97)‖ ^ 2 = 1 := by exact_mod_cast h.symm
      exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).mp square
    rw [mixture, norm_mul, unit, one_mul, sign_eq, legendre_value, ← Complex.ofReal_mul,
      ← Complex.ofReal_mul, ← Complex.ofReal_add, Complex.norm_real, Real.norm_eq_abs]
  obtain ⟨odd, minus⟩ : ∃ odd : (ZMod 97)ˣ, legendre (odd : ZMod 97) = -1 := by
    by_contra! none
    exact legendre_ne (MulChar.ext fun b => by
      rw [(legendre_eq b).resolve_right (none b), MulChar.one_apply_coe])
  by_cases large : 1 ≤ |own + sign * other * 1|
  · exact ⟨1, (size 1 (value := 1) (by simp)).symm ▸ large⟩
  · refine ⟨odd, (size odd (value := -1) (by rw [minus]; norm_num)).symm ▸ ?_⟩
    have less := (sq_lt_one_iff_abs_lt_one _).mpr (not_le.mp large)
    exact (one_le_sq_iff_one_le_abs _).mp (by nlinarith)

/-- The two weights of an even mixture. -/
lemma half_add_half : (√(1 / 2) : ℝ) ^ 2 + √(1 / 2) ^ 2 = 1 := by
  rw [Real.sq_sqrt (by norm_num)]
  norm_num

/-- Even mixtures. -/
example := sharedLines_mixed half_add_half

end Transformer.TwoBases.SelfFound
