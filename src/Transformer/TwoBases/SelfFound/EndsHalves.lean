module

public import Transformer.TwoBases.SelfFound.EndsSquares

/-!
# Lines that half of the waves share, and that are not characters

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`).

* `halfLine`: a Dirichlet character on the squares alone, or on the other residues alone. For a
  character and its product with the Legendre symbol one takes the squares and the other the rest,
  so the `96` lines are orthonormal.
* `sharedLines_halves`: the waves of the squares share these lines, for the ratio of two squares
  moves neither half.
* `norm_sq_halfLine_le`: no character has more than half of the square of such a line. Two
  characters have one half each.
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

/-- **A character on half of the denominators**: on the squares or on the others, by its `side`. -/
noncomputable def halfLine (i b : (ZMod 97)ˣ) : ℂ :=
  ((√192 : ℝ) : ℂ)⁻¹ * (characterOf i (b : ZMod 97) *
    (1 + side (characterOf i) * legendre (b : ZMod 97)))

lemma inv_root_mul_self : ((√192 : ℝ) : ℂ)⁻¹ * ((√192 : ℝ) : ℂ)⁻¹ = 192⁻¹ := by
  rw [← mul_inv, ← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
  norm_num

open scoped Classical in
/-- What a half line has of a character. -/
lemma sum_halfLine_conj (i : (ZMod 97)ˣ) (character : MulChar (ZMod 97) ℂ) :
    ∑ b, halfLine i b * conj (character (b : ZMod 97)) = ((√192 : ℝ) : ℂ)⁻¹ *
      ((if characterOf i = character then 96 else 0) +
        side (characterOf i) * if characterOf i * legendre = character then 96 else 0) := by
  have term (b : (ZMod 97)ˣ) : halfLine i b * conj (character (b : ZMod 97)) =
      ((√192 : ℝ) : ℂ)⁻¹ * ((characterOf i * character⁻¹) (b : ZMod 97) +
        side (characterOf i) * (characterOf i * legendre * character⁻¹) (b : ZMod 97)) := by
    rw [conj_character, halfLine]
    simp only [MulChar.mul_apply]
    ring
  simp only [term, ← mul_sum, sum_add_distrib, sum_character, mul_inv_eq_one]

lemma side_conj (character : MulChar (ZMod 97) ℂ) : conj (side character) = side character := by
  unfold side
  split_ifs <;> simp

/-- **The waves of the squares share the half lines.** -/
theorem sharedLines_halves :
    SharedLines squares halfLine fun i r => characterOf i (r : ZMod 97) where
  orthonormal i j := by
    classical
    have term (b : (ZMod 97)ˣ) : halfLine i b * conj (halfLine j b) = ((√192 : ℝ) : ℂ)⁻¹ *
        (halfLine i b * conj (characterOf j (b : ZMod 97)) + side (characterOf j) *
          (halfLine i b * conj ((characterOf j * legendre) (b : ZMod 97)))) := by
      have own : halfLine j b = ((√192 : ℝ) : ℂ)⁻¹ * (characterOf j (b : ZMod 97) +
          side (characterOf j) * (characterOf j * legendre) (b : ZMod 97)) := by
        rw [halfLine, MulChar.mul_apply]
        ring
      rw [own]
      simp only [map_mul, map_add, map_inv₀, Complex.conj_ofReal, side_conj]
      ring
    simp only [term, ← mul_sum, sum_add_distrib, sum_halfLine_conj]
    have twice : characterOf i * legendre = characterOf j * legendre ↔ i = j := by
      rw [mul_left_inj, characterOf.injective.eq_iff]
    simp only [twice, characterOf.injective.eq_iff]
    by_cases same : i = j
    · subst same
      have first := mul_legendre_ne (characterOf i)
      simp only [first, first.symm, ite_true, ite_false]
      linear_combination (96 * (1 + side (characterOf i) * side (characterOf i))) *
        inv_root_mul_self + 96 / 192 * side_mul_self (characterOf i)
    · by_cases partner : characterOf i * legendre = characterOf j
      · have back : characterOf i = characterOf j * legendre := by
          rw [← partner, mul_assoc, legendre_mul_self, mul_one]
        have opposite : side (characterOf j) = -side (characterOf i) := by
          rw [← partner, side_mul_legendre]
        simp only [same, ite_false, partner, back.symm, ite_true, opposite]
        ring
      · have other : characterOf i ≠ characterOf j * legendre := fun h => partner (by
          rw [h, mul_assoc, legendre_mul_self, mul_one])
        simp only [same, partner, other, ite_false]
        ring
  turned j r member b := by
    simp only [halfLine, Units.val_mul, map_mul, legendre_of_mem member]
    ring

/-- **No character has more than half of the square of a half line**, which is `1`. A multiple of a
character of the same size has `96` in the place of `48`. -/
theorem norm_sq_halfLine_le (i : (ZMod 97)ˣ) (character : MulChar (ZMod 97) ℂ) :
    ‖∑ b, halfLine i b * conj (character (b : ZMod 97))‖ ^ 2 ≤ 48 := by
  classical
  have unit : ‖side (characterOf i)‖ = 1 := by
    unfold side
    split_ifs <;> simp
  have root : ‖((√192 : ℝ) : ℂ)⁻¹‖ ^ 2 = 192⁻¹ := by
    rw [norm_inv, Complex.norm_real, inv_pow, Real.norm_eq_abs, sq_abs, Real.sq_sqrt (by norm_num)]
  rw [sum_halfLine_conj, norm_mul, mul_pow, root]
  by_cases own : characterOf i = character
  · have other : characterOf i * legendre ≠ character := own ▸ mul_legendre_ne _
    simp only [own, ite_true, own ▸ other, ite_false, mul_zero, add_zero, Complex.norm_ofNat]
    norm_num
  · simp only [own, ite_false, zero_add, norm_mul, unit, one_mul]
    split_ifs
    · rw [Complex.norm_ofNat]; norm_num
    · rw [norm_zero]; norm_num

end Transformer.TwoBases.SelfFound
