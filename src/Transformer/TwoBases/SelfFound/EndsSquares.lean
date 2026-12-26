module

public import Transformer.TwoBases.SelfFound.EndsLines
public import Transformer.TwoBases.SelfFound.JointCharacterBasis
public import Mathlib.Analysis.Complex.Polynomial.Basic
public import Mathlib.NumberTheory.LegendreSymbol.QuadraticChar.Basic
public import Mathlib.NumberTheory.MulChar.Duality
public import Mathlib.RingTheory.RootsOfUnity.AlgebraicallyClosed

/-!
# The squares modulo 97, and the characters as shared lines

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`).

* `squares`: the `48` squares among the nonzero residues modulo 97 (`card_squares`). The ratio of
  two of them is a square again.
* `characterOf`: the `96` Dirichlet characters, numbered by the nonzero residues.
* `sharedLines_characters`: the characters are lines that any waves share.
* `side`: a sign for each character, the opposite one for its product with the Legendre symbol.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- The Legendre symbol modulo 97, with complex values. -/
noncomputable def legendre : MulChar (ZMod 97) ℂ :=
  (quadraticChar (ZMod 97)).ringHomComp (Int.castRingHom ℂ)

lemma legendre_ne : legendre ≠ 1 := by
  have odd : ringChar (ZMod 97) ≠ 2 := by rw [ZMod.ringChar_zmod_n]; norm_num
  exact (MulChar.ringHomComp_ne_one_iff (RingHom.injective_int _)).mpr (quadraticChar_ne_one odd)

lemma legendre_eq (b : (ZMod 97)ˣ) :
    legendre (b : ZMod 97) = 1 ∨ legendre (b : ZMod 97) = -1 := by
  rcases quadraticChar_dichotomy b.ne_zero with h | h
  · left; simp [legendre, h]
  · right; simp [legendre, h]

lemma legendre_mul_self : legendre * legendre = 1 := by
  refine MulChar.ext fun b => ?_
  rw [MulChar.mul_apply, MulChar.one_apply_coe]
  rcases legendre_eq b with h | h <;> rw [h] <;> norm_num

/-- The `48` squares among the nonzero residues. -/
@[irreducible] noncomputable def squares : Finset (ZMod 97)ˣ := {r | legendre (r : ZMod 97) = 1}

lemma mem_squares (r : (ZMod 97)ˣ) : r ∈ squares ↔ legendre (r : ZMod 97) = 1 := by
  unfold squares
  simp only [mem_filter, mem_univ, true_and]

lemma legendre_of_mem {r : (ZMod 97)ˣ} (member : r ∈ squares) : legendre (r : ZMod 97) = 1 :=
  (mem_squares r).mp member

lemma card_squares : squares.card = 48 := by
  have total := Transformer.Grokking.FlatSpectrum.sum_units_mulChar_eq_zero legendre_ne
  have each (b : (ZMod 97)ˣ) : legendre (b : ZMod 97) =
      2 * (if legendre (b : ZMod 97) = 1 then 1 else 0) - 1 := by
    rcases legendre_eq b with h | h <;> rw [h] <;> norm_num
  rw [sum_congr rfl fun b _ => each b, sum_sub_distrib, ← mul_sum, sum_boole, sum_const, card_univ,
    card_nonzero] at total
  have count : (2 * squares.card : ℂ) = 96 := by
    unfold squares
    linear_combination total
  have : (2 * squares.card : ℕ) = 96 := by exact_mod_cast count
  omega

/-- The characters, one for each unit of the first layer. -/
noncomputable def characterOf : (ZMod 97)ˣ ≃ MulChar (ZMod 97) ℂ :=
  (MulChar.mulEquiv_units (ZMod 97) ℂ).some.toEquiv.symm

open scoped Classical in
/-- The values of a character add up to `96` for the trivial one and to `0` for the others. -/
lemma sum_character (character : MulChar (ZMod 97) ℂ) :
    ∑ b : (ZMod 97)ˣ, character (b : ZMod 97) = if character = 1 then 96 else 0 := by
  split_ifs with trivial
  · subst trivial
    simp only [MulChar.one_apply_coe, sum_const, card_univ, card_nonzero, nsmul_eq_mul, mul_one]
    norm_num
  · exact Transformer.Grokking.FlatSpectrum.sum_units_mulChar_eq_zero trivial

lemma conj_character (character : MulChar (ZMod 97) ℂ) (b : (ZMod 97)ˣ) :
    conj (character (b : ZMod 97)) = character⁻¹ (b : ZMod 97) := by
  rw [← MulChar.star_eq_inv, MulChar.star_apply, RCLike.star_def]

/-- **The Dirichlet characters are lines that any waves share.** -/
theorem sharedLines_characters (waves : Finset (ZMod 97)ˣ) :
    SharedLines waves (fun i b => ((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b : ZMod 97))
      fun i r => characterOf i (r : ZMod 97) where
  orthonormal i j := by
    classical
    have root : ((√96 : ℝ) : ℂ)⁻¹ * ((√96 : ℝ) : ℂ)⁻¹ = 96⁻¹ := by
      rw [← mul_inv, ← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]
      norm_num
    have term (b : (ZMod 97)ˣ) : ((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b : ZMod 97) *
        conj (((√96 : ℝ) : ℂ)⁻¹ * characterOf j (b : ZMod 97)) =
          96⁻¹ * (characterOf i * (characterOf j)⁻¹) (b : ZMod 97) := by
      rw [MulChar.mul_apply, ← conj_character, map_mul, map_inv₀, Complex.conj_ofReal, ← root]
      ring
    simp only [term, ← mul_sum, sum_character, mul_inv_eq_one, characterOf.injective.eq_iff]
    split_ifs <;> norm_num
  turned j r _ b := by
    rw [Units.val_mul, map_mul]
    ring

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

lemma side_conj (character : MulChar (ZMod 97) ℂ) : conj (side character) = side character := by
  unfold side
  split_ifs <;> simp

/-- The characters make the wave `ψ (a / b)`. -/
example (a : ZMod 97) (b : (ZMod 97)ˣ) :=
  (sharedLines_characters {1}).sum_partner (mem_singleton_self 1) a b

end Transformer.TwoBases.SelfFound
