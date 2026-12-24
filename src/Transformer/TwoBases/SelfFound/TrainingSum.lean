module

public import Transformer.TwoBases.SelfFound.TrainingLayer

/-!
# The labels of a sum, seen by the training

Source: the question whether product units find the additive waves of a sum by themselves, for the
training of `TrainingDefs`. Here `G` is any finite commutative group, `ZMod 97` in the second layer
of `a / b + c`.

The plain labels of `first + second`, `1` at the right answer and `0` elsewhere, are a table of
`TrainingForm` (`formTable_sum`): the characters `ψ` of `G` in the second input, and for each of
them the projection onto the line of `ψ`. Each line has one dimension, so each character is found
by exactly one unit. The characters stand in the proof only: they describe what the training does
with the labels, and no part of the model or of the training refers to them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The projection onto the line of a character. -/
noncomputable def sumPart (character : AddChar G ℂ) : Matrix G G ℂ :=
  Matrix.of fun first answer =>
    (Fintype.card G : ℂ)⁻¹ * (character first * conj (character answer))

lemma sum_conj_mul_character (first second : AddChar G ℂ) :
    ∑ x, conj (first x) * second x = if first = second then (Fintype.card G : ℂ) else 0 := by
  have h (x : G) : conj (first x) * second x = (second - first) x := by
    rw [AddChar.sub_apply', ← AddChar.map_neg_eq_conj, AddChar.map_neg_eq_inv, div_eq_mul_inv,
      mul_comm]
  simp_rw [h]
  rw [AddChar.sum_eq_ite]
  simp only [sub_eq_zero, eq_comm]

lemma card_ne_zero_complex : (Fintype.card G : ℂ) ≠ 0 :=
  Nat.cast_ne_zero.mpr Fintype.card_ne_zero

/-- The characters are orthogonal functions. -/
lemma isOrthogonal_character : IsOrthogonal (fun (character : AddChar G ℂ) (x : G) => character x)
    (Fintype.card G : ℝ) where
  mass_pos := Nat.cast_pos.mpr Fintype.card_pos
  inner first second := by simpa using sum_conj_mul_character first second

/-- The projections onto the lines of the characters are orthogonal. -/
lemma isParts_sum : IsParts (sumPart (G := G)) where
  adjoint character := by
    ext a c
    simp only [sumPart, conjTranspose_apply, of_apply, RCLike.star_def, map_mul, map_inv₀,
      Complex.conj_natCast, Complex.conj_conj]
    ring
  product first second := by
    have card_ne := card_ne_zero_complex (G := G)
    ext a c
    rw [Matrix.mul_apply]
    simp only [sumPart, of_apply]
    calc _ = (Fintype.card G : ℂ)⁻¹ * (Fintype.card G : ℂ)⁻¹ * first a * conj (second c) *
          ∑ x, conj (first x) * second x := by
          rw [mul_sum]
          exact sum_congr rfl fun x _ => by ring
      _ = _ := by
          rw [sum_conj_mul_character]
          split_ifs with h
          · simp only [h, of_apply]
            field_simp
          · simp

/-- Each line has one dimension. -/
lemma trace_sumPart (character : AddChar G ℂ) : (sumPart character).trace = 1 := by
  have h := sum_conj_mul_character character character
  rw [ite_eq_left rfl] at h
  simp only [trace, diag_apply, sumPart, of_apply, ← mul_sum]
  simp_rw [mul_comm (character _), h]
  exact inv_mul_cancel₀ card_ne_zero_complex

/-- **The labels of a sum are a table of characters.** -/
theorem formTable_sum [DecidableEq G] (first second answer : G) :
    formTable (fun (character : AddChar G ℂ) (x : G) => character x) sumPart first second answer =
      if answer = first + second then 1 else 0 := by
  have h (character : AddChar G ℂ) : character second * sumPart character first answer =
      (Fintype.card G : ℂ)⁻¹ * character (first + second - answer) := by
    rw [sumPart, of_apply, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
      AddChar.map_neg_eq_conj]
    ring
  simp only [formTable, h, ← mul_sum]
  rw [AddChar.sum_apply_eq_ite]
  simp only [sub_eq_zero, eq_comm (a := first + second)]
  split_ifs
  · exact inv_mul_cancel₀ card_ne_zero_complex
  · exact mul_zero _

/-- A function in the line of a character is a multiple of the character. -/
lemma eq_mul_of_sumPart {character : AddChar G ℂ} {function : G → ℂ}
    (within : sumPart character *ᵥ function = function) :
    ∃ scale : ℂ, ∀ x, function x = scale * character x := by
  refine ⟨(Fintype.card G : ℂ)⁻¹ * ∑ y, conj (character y) * function y, fun x => ?_⟩
  rw [← congrFun within x]
  simp only [sumPart, mulVec, dotProduct, of_apply]
  rw [mul_assoc, sum_mul, mul_sum]
  exact sum_congr rfl fun y _ => by ring

/-- **What a unit with a single character of a sum computes.** -/
lemma SingleWave.sum {B : Type*} {wave : AddChar G ℂ → B → ℂ} {character : AddChar G ℂ}
    {unit : ProductUnit G B G} (single : SingleWave wave sumPart character unit) :
    (∃ scale : ℂ, scale ≠ 0 ∧ ∀ x, unit.1 x = scale * character x) ∧
    (∃ scale : ℂ, scale ≠ 0 ∧ ∀ x, unit.2.1 x = scale * wave character x) ∧
    ∃ scale : ℂ, scale ≠ 0 ∧ ∀ x, unit.2.2 x = scale * conj (character x) := by
  obtain ⟨leftScale, left⟩ := eq_mul_of_sumPart single.within
  have leftScale_ne : leftScale ≠ 0 := fun zero =>
    single.nonzero (funext fun x => by rw [left, zero, zero_mul, Pi.zero_apply])
  obtain ⟨rightScale, rightScale_ne, right⟩ := single.right
  obtain ⟨outScale, outScale_ne, out⟩ := single.out
  refine ⟨⟨leftScale, leftScale_ne, left⟩, ⟨rightScale, rightScale_ne, fun x => by rw [right]; rfl⟩,
    ⟨outScale * conj leftScale, mul_ne_zero outScale_ne ((map_ne_zero _).mpr leftScale_ne),
      fun x => ?_⟩⟩
  rw [out, Pi.smul_apply, Pi.star_apply, left, RCLike.star_def, map_mul, smul_eq_mul, mul_assoc]

/-- The unit whose three functions are one character of the group. -/
example (character : AddChar G ℂ) := SingleWave.sum
  (wave := fun (character : AddChar G ℂ) (x : G) => character x) (character := character)
  (unit := (fun x => character x, fun x => character x, star fun x => character x))
  ⟨by
    funext x
    have total := sum_conj_mul_character character character
    rw [ite_eq_left rfl] at total
    simp only [sumPart, mulVec, dotProduct, of_apply, mul_assoc, ← mul_sum, total]
    field_simp [card_ne_zero_complex (G := G)],
    fun zero => one_ne_zero (character.map_zero_eq_one.symm.trans (congrFun zero 0)),
    ⟨1, one_ne_zero, (one_smul _ _).symm⟩, ⟨1, one_ne_zero, (one_smul _ _).symm⟩⟩

end Transformer.TwoBases.SelfFound
