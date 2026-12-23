module

public import Mathlib.NumberTheory.DirichletCharacter.Orthogonality
public import Transformer.TwoBases.SelfFound.TrainingSum

/-!
# The labels of a quotient, seen by the training

Source: the question whether product units find the Dirichlet characters of `a / b` modulo 97 by
themselves, for the training of `TrainingDefs`.

The plain labels of `a / b`, `1` at the right answer and `0` elsewhere, are a table of
`TrainingForm` (`formTable_quotient`): the conjugate Dirichlet characters in the denominator, and
for each of them a projection on the functions of the numerator. The numerator `0` is a tie. Every
character is `0` there, and the indicator of `a = 0` goes with the trivial character, since
`0 / b = 0` does not depend on `b`. So the space of the trivial character has two dimensions
(`trace_quotientPart`), the constants on `a ≠ 0` and the indicator of `a = 0`, and two units share
it; every other character belongs to one unit. In each case the function of the denominator is one
character, and off `a = 0` the function of the numerator is a multiple of the same character
(`SingleWave.quotient`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

local instance fact97Division : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The projection of the functions of the numerator that belongs to a character. -/
noncomputable def quotientPart (character : MulChar (ZMod 97) ℂ) : Matrix (ZMod 97) (ZMod 97) ℂ :=
  Matrix.of fun numerator answer =>
    (96 : ℂ)⁻¹ * (character numerator * conj (character answer)) +
      if character = 1 ∧ numerator = 0 ∧ answer = 0 then 1 else 0

lemma sum_conj_mul_mulChar (first second : MulChar (ZMod 97) ℂ) :
    ∑ x, conj (first x) * second x = if first = second then 96 else 0 := by
  have h (x : ZMod 97) : conj (first x) * second x = (first⁻¹ * second) x := by
    rw [MulChar.mul_apply, ← MulChar.star_eq_inv, MulChar.star_apply, RCLike.star_def]
  simp_rw [h]
  split_ifs with same
  · rw [same, inv_mul_cancel, MulChar.sum_one_eq_card_units, ZMod.card_units]
    norm_num
  · exact MulChar.sum_eq_zero_of_ne_one fun one => same (inv_mul_eq_one.mp one)

/-- A function of a remainder that is `0` at `0` has the same sum over the units. -/
lemma sum_units_eq {function : ZMod 97 → ℂ} (zero : function 0 = 0) :
    ∑ unit : (ZMod 97)ˣ, function unit = ∑ x, function x := by
  rw [Fintype.sum_eq_add_sum_subtype_ne function 0, zero, zero_add]
  exact Fintype.sum_equiv unitsEquivNeZero _ _ fun _ => rfl

/-- The conjugate characters are orthogonal functions of the denominator. -/
lemma isOrthogonal_denominator : IsOrthogonal
    (fun (character : MulChar (ZMod 97) ℂ) (denominator : (ZMod 97)ˣ) =>
      conj (character (denominator : ZMod 97))) (96 : ℝ) where
  mass_pos := by norm_num
  inner first second := by
    have h := sum_units_eq (function := fun x => conj (second x) * first x)
      (by simp [MulChar.map_zero])
    simp only [Complex.conj_conj, sum_conj_mul_mulChar] at h ⊢
    simp_rw [mul_comm (first _)]
    rw [h]
    simp [eq_comm]

lemma isParts_quotient : IsParts quotientPart where
  adjoint character := by
    ext a c
    simp only [quotientPart, conjTranspose_apply, of_apply, RCLike.star_def, map_add, map_mul,
      map_inv₀, Complex.conj_conj, Complex.conj_ofNat]
    congr 1
    · ring
    · by_cases h1 : character = 1 <;> by_cases ha : a = 0 <;> by_cases hc : c = 0 <;>
        simp [h1, ha, hc]
  product first second := by
    ext a c
    rw [Matrix.mul_apply]
    have main : ∑ x, (96 : ℂ)⁻¹ * (first a * conj (first x)) *
        ((96 : ℂ)⁻¹ * (second x * conj (second c))) =
          if first = second then (96 : ℂ)⁻¹ * (first a * conj (first c)) else 0 := by
      calc _ = (96 : ℂ)⁻¹ * (96 : ℂ)⁻¹ * first a * conj (second c) *
            ∑ x, conj (first x) * second x := by
            rw [mul_sum]
            exact sum_congr rfl fun x _ => by ring
        _ = _ := by
            rw [sum_conj_mul_mulChar]
            split_ifs with h
            · rw [h]; ring
            · ring
    have corner : ∑ x : ZMod 97, (if first = 1 ∧ a = 0 ∧ x = 0 then (1 : ℂ) else 0) *
        (if second = 1 ∧ x = 0 ∧ c = 0 then 1 else 0) =
          if first = second then if first = 1 ∧ a = 0 ∧ c = 0 then 1 else 0 else 0 := by
      rw [sum_eq_single 0 (fun x _ hx => by simp [hx]) (by simp)]
      by_cases h1 : first = 1 <;> by_cases h2 : second = 1 <;> by_cases ha : a = 0 <;>
        by_cases hc : c = 0 <;> simp [h1, h2, ha, hc, eq_comm]
    have left : ∑ x : ZMod 97, (96 : ℂ)⁻¹ * (first a * conj (first x)) *
        (if second = 1 ∧ x = 0 ∧ c = 0 then 1 else 0) = 0 :=
      sum_eq_zero fun x _ => by by_cases hx : x = 0 <;> simp [hx, MulChar.map_zero]
    have right : ∑ x : ZMod 97, (if first = 1 ∧ a = 0 ∧ x = 0 then (1 : ℂ) else 0) *
        ((96 : ℂ)⁻¹ * (second x * conj (second c))) = 0 :=
      sum_eq_zero fun x _ => by by_cases hx : x = 0 <;> simp [hx, MulChar.map_zero]
    simp only [quotientPart, of_apply, add_mul, mul_add, sum_add_distrib]
    rw [main, corner, left, right]
    split_ifs with h h' <;> simp_all

/-- The trivial character has two dimensions, for the numerator `0` stands apart, and every other
character one. -/
lemma trace_quotientPart (character : MulChar (ZMod 97) ℂ) :
    (quotientPart character).trace = if character = 1 then 2 else 1 := by
  have h := sum_conj_mul_mulChar character character
  rw [ite_eq_left rfl] at h
  simp only [trace, diag_apply, quotientPart, of_apply, sum_add_distrib, ← mul_sum]
  simp_rw [mul_comm (character _), h]
  rw [sum_eq_single 0 (fun x _ hx => by simp [hx]) (by simp)]
  split_ifs <;> simp_all
  norm_num

/-- **The labels of a quotient are a table of characters.** -/
theorem formTable_quotient (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) (answer : ZMod 97) :
    formTable (fun (character : MulChar (ZMod 97) ℂ) (denominator : (ZMod 97)ˣ) =>
      conj (character (denominator : ZMod 97))) quotientPart numerator denominator answer =
      if answer = numerator / (denominator : ZMod 97) then 1 else 0 := by
  have denominator_ne : (denominator : ZMod 97) ≠ 0 := denominator.ne_zero
  have conj_eq (character : MulChar (ZMod 97) ℂ) (x : ZMod 97) :
      conj (character x) = character x⁻¹ := by
    rw [← MulChar.inv_apply' character, ← MulChar.star_eq_inv, MulChar.star_apply, RCLike.star_def]
  have corner : ∑ character : MulChar (ZMod 97) ℂ, conj (character (denominator : ZMod 97)) *
      (if character = 1 ∧ numerator = 0 ∧ answer = 0 then 1 else 0) =
        if numerator = 0 ∧ answer = 0 then 1 else 0 := by
    rw [sum_eq_single 1 (fun character _ h => by simp [h]) (by simp)]
    simp
  have main : ∑ character : MulChar (ZMod 97) ℂ, conj (character (denominator : ZMod 97)) *
      ((96 : ℂ)⁻¹ * (character numerator * conj (character answer))) =
        if answer ≠ 0 ∧ denominator * answer = numerator then 1 else 0 := by
    by_cases answer_ne : answer = 0
    · simp [answer_ne, MulChar.map_zero]
    · have unit : IsUnit ((denominator : ZMod 97) * answer) :=
        (mul_ne_zero denominator_ne answer_ne).isUnit
      have h := DirichletCharacter.sum_char_inv_mul_char_eq ℂ unit numerator
      calc _ = (96 : ℂ)⁻¹ * ∑ character : MulChar (ZMod 97) ℂ,
            character ((denominator : ZMod 97) * answer)⁻¹ * character numerator := by
            rw [mul_sum]
            refine sum_congr rfl fun character _ => ?_
            rw [conj_eq, conj_eq, mul_inv, map_mul]
            ring
        _ = _ := by
            have order : (Nat.totient 97 : ℂ) = 96 := by
              rw [Nat.totient_prime Fact.out]
              norm_num
            rw [h, order]
            simp only [ne_eq, answer_ne, not_false_iff, true_and]
            split_ifs
            · exact inv_mul_cancel₀ (by norm_num)
            · exact mul_zero _
  simp only [formTable, quotientPart, of_apply, mul_add, sum_add_distrib]
  rw [main, corner]
  by_cases answer_zero : answer = 0
  · by_cases numerator_zero : numerator = 0
    · simp [answer_zero, numerator_zero]
    · have : (0 : ZMod 97) ≠ numerator / (denominator : ZMod 97) :=
        (div_ne_zero numerator_zero denominator_ne).symm
      simpa [answer_zero, numerator_zero] using this
  · simp only [answer_zero, and_false, ite_false, add_zero, ne_eq, not_false_iff, true_and]
    congr 1
    rw [eq_div_iff denominator_ne, mul_comm]

/-- **What a unit with a single character of a quotient computes**: the conjugate of the character
in the denominator, the character in the numerator, and for the answer the conjugate of what it
computes for the numerator. Only the trivial character leaves the numerator `0` free. -/
lemma SingleWave.quotient {character : MulChar (ZMod 97) ℂ}
    {unit : ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97)}
    (single : SingleWave (fun (character : MulChar (ZMod 97) ℂ) (denominator : (ZMod 97)ˣ) =>
      conj (character (denominator : ZMod 97))) quotientPart character unit) :
    (∃ scale : ℂ, scale ≠ 0 ∧ ∀ denominator : (ZMod 97)ˣ,
      unit.2.1 denominator = scale * conj (character (denominator : ZMod 97))) ∧
    (∃ scale : ℂ, (character = 1 ∨ scale ≠ 0 ∧ unit.1 0 = 0) ∧
      ∀ numerator ≠ 0, unit.1 numerator = scale * character numerator) ∧
    ∃ scale : ℂ, scale ≠ 0 ∧ ∀ answer, unit.2.2 answer = scale * conj (unit.1 answer) := by
  refine ⟨?_, ⟨(96 : ℂ)⁻¹ * ∑ x, conj (character x) * unit.1 x, ?_⟩, ?_⟩
  · obtain ⟨scale, scale_ne, right⟩ := single.right
    exact ⟨scale, scale_ne, fun denominator => by rw [right]; rfl⟩
  · have values (numerator : ZMod 97) (nonzero : numerator ≠ 0) : unit.1 numerator =
        (96 : ℂ)⁻¹ * (∑ x, conj (character x) * unit.1 x) * character numerator := by
      rw [← congrFun single.within numerator]
      simp only [quotientPart, mulVec, dotProduct, of_apply, nonzero, false_and, and_false,
        ite_false, add_zero]
      rw [mul_assoc, sum_mul, mul_sum]
      exact sum_congr rfl fun x _ => by ring
    refine ⟨or_iff_not_imp_left.mpr fun nontrivial => ?_, values⟩
    have zero : unit.1 0 = 0 := by
      rw [← congrFun single.within 0]
      simp [quotientPart, mulVec, dotProduct, nontrivial, MulChar.map_zero]
    refine ⟨fun scale_zero => single.nonzero (funext fun numerator => ?_), zero⟩
    obtain rfl | nonzero := eq_or_ne numerator 0
    · exact zero
    · rw [values numerator nonzero, scale_zero, zero_mul]
      rfl
  · obtain ⟨scale, scale_ne, out⟩ := single.out
    exact ⟨scale, scale_ne, fun answer => by rw [out]; rfl⟩

end Transformer.TwoBases.SelfFound
