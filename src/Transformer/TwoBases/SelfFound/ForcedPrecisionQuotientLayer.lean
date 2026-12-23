module

public import Transformer.TwoBases.SelfFound.ForcedPrecisionQuotient
public import Transformer.TwoBases.SelfFound.ForcedQuotientLayer

/-!
# Scores close to the labels of a quotient: how close the units are to Dirichlet characters

Source: the first half of the claim T8c of the question whether product units find their bases by
themselves, for scores within some precision `δ` of the labels of `a / b` modulo 97.

`quotient_units_within_precision`: in a layer of 97 units with weights at most `r ≥ 1` and
`208 · 97⁶ r¹² δ < 1` each denominator function is within `8 · 97³ r⁴ δ` of a multiple of the
conjugate of a Dirichlet character, off `a = 0` each numerator function is within `24 · 97⁴ r⁷ δ` of
a multiple of the character, and every character occurs. If a character were missing, its sum
against the table would be `1` on the one hand and at most `25 · 97⁶ r⁹ δ` on the other.

The constants are derived and not sharp. They are those of `units_within_precision` at `n = 97`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

local instance fact97PrecisionLayer : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The weights of the explicit layer for the quotient are at most `1`. -/
lemma quotientLayer_bounded (j : Option (MulChar (ZMod 97) ℂ)) :
    (∀ a, ‖quotientNumerator j a‖ ≤ 1) ∧ (∀ b, ‖quotientDenominator j b‖ ≤ 1) ∧
      ∀ y, ‖quotientOut j y‖ ≤ 1 := by
  rcases j with _ | character
  · refine ⟨fun a => ?_, fun b => ?_, fun y => ?_⟩
    · rw [quotientNumerator]; split_ifs <;> simp
    · rw [quotientDenominator, norm_one]
    · rw [quotientOut]; split_ifs <;> simp
  · refine ⟨norm_mulChar_le character, fun b => ?_, fun y => ?_⟩
    · rw [quotientDenominator, RCLike.norm_conj]
      exact norm_mulChar_le character b
    · rw [quotientOut, norm_div, RCLike.norm_conj]
      have h := norm_mulChar_le character y
      norm_num
      linarith

/-- **A layer of 97 units close to the labels of `a / b`** computes in Dirichlet characters, up to
distances linear in the precision `δ` of its scores, and every character occurs. The weights are at
most `r ≥ 1` and `208 · 97⁶ r¹² δ < 1`. -/
theorem quotient_units_within_precision {k : Type*} [Fintype k] (width : Fintype.card k = 97)
    {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {out : k → ZMod 97 → ℂ}
    {weightBound precision : ℝ} (one_le : 1 ≤ weightBound)
    (numerator_le : ∀ j a, ‖numerator j a‖ ≤ weightBound)
    (denominator_le : ∀ j b, ‖denominator j b‖ ≤ weightBound)
    (out_le : ∀ j y, ‖out j y‖ ≤ weightBound)
    (small : 208 * 97 ^ 6 * weightBound ^ 12 * precision < 1)
    (near : ∀ (a : ZMod 97) (b : (ZMod 97)ˣ) (y : ZMod 97),
      ‖∑ j, numerator j a * denominator j b * out j y - (if y = a / b then 1 else 0)‖ ≤
        precision) :
    ∃ character : k → MulChar (ZMod 97) ℂ, Function.Surjective character ∧ ∀ j,
      1 ≤ 2 * 97 * weightBound ^ 2 * ‖denominator j 1‖ ∧
      (∀ b, ‖denominator j b - denominator j 1 * conj (character j b)‖ ≤
        8 * 97 ^ 3 * weightBound ^ 4 * precision) ∧
      ∀ a ≠ 0, ‖numerator j a - numerator j 1 * character j a‖ ≤
        24 * 97 ^ 4 * weightBound ^ 7 * precision := by
  classical
  have hprecision : 0 ≤ precision := (norm_nonneg _).trans (near 0 1 0)
  set r := weightBound with hr
  have hr0 : 0 ≤ r := zero_le_one.trans one_le
  have width' : Fintype.card k = Fintype.card (ZMod 97) := by rw [width, ZMod.card]
  have hcard : ((Fintype.card (ZMod 97) : ℕ) : ℝ) = 97 := by rw [ZMod.card]; norm_num
  have unmoved : ∀ a : ZMod 97, a / ((1 : (ZMod 97)ˣ) : ZMod 97) = a := fun a => by
    rw [Units.val_one, div_one]
  have hsmall : 2 * Fintype.card (ZMod 97) * precision ≤ 1 := by
    refine le_trans ?_ small.le
    rw [hcard]
    calc 2 * 97 * precision = 2 * 97 ^ 1 * r ^ 0 * precision := by ring
      _ ≤ 208 * 97 ^ 6 * r ^ 12 * precision := by gcongr <;> norm_num
  have hproduct : ∀ j a, ‖numerator j a * denominator j 1‖ ≤ r * r := fun j a => by
    rw [norm_mul]
    exact mul_le_mul (numerator_le j a) (denominator_le j 1) (norm_nonneg _) hr0
  choose character hlarge hdenominator hnumerator using fun j =>
    quotient_unit_near one_le hprecision (numerator_le j) (denominator_le j)
      (fun a b => by
        have h := unit_nearly_moves (target := fun (a : ZMod 97) (b : (ZMod 97)ˣ) => a / b)
          (base := 1) width' unmoved hsmall near (hproduct j) a b
        rwa [hcard] at h)
      (by
        have h := unit_not_small (target := fun (a : ZMod 97) (b : (ZMod 97)ˣ) => a / b)
          (base := 1) width' unmoved hsmall near (out_le j)
        rwa [hcard] at h)
  refine ⟨character, fun wanted => ?_, fun j => ⟨hlarge j, hdenominator j, hnumerator j⟩⟩
  by_contra! missing
  have hphase : ∀ a, ‖conj (wanted a)‖ ≤ 1 := fun a => by
    rw [RCLike.norm_conj]
    exact norm_mulChar_le wanted a
  have hoverlap : ∀ j, ‖∑ a, numerator j a * conj (wanted a)‖ ≤
      24 * 97 ^ 5 * r ^ 7 * precision := fun j => by
    have h : ∑ a, numerator j a * conj (wanted a) =
        ∑ a, ((numerator j a - numerator j 1 * character j a) * if a = 0 then 0 else 1) *
          conj (wanted a) := by
      have hzero : ∑ a, numerator j 1 * (conj (wanted a) * character j a) = 0 := by
        rw [← Finset.mul_sum, sum_conj_mulChar_mul (missing j).symm, mul_zero]
      rw [← sub_zero (∑ a, numerator j a * conj (wanted a)), ← hzero, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun a _ => ?_
      by_cases ha : a = 0
      · simp [ha, MulChar.map_zero]
      · simp only [ha, ite_false]
        ring
    rw [h]
    refine (norm_errors_le (errorBound := 24 * 97 ^ 4 * r ^ 7 * precision) (fun a => ?_)
      hphase).trans (le_of_eq (by rw [hcard]; ring))
    by_cases ha : a = 0
    · rw [ite_eq_left ha, mul_zero, norm_zero]
      positivity
    · rw [ite_eq_right ha, mul_one]
      exact hnumerator j a ha
  have hone : (1 : ℂ) = ∑ j, (∑ a, numerator j a * conj (wanted a)) * (denominator j 1 * out j 1) -
      ∑ a, (∑ j, numerator j a * denominator j 1 * out j 1 -
        if 1 = a / ((1 : (ZMod 97)ˣ) : ZMod 97) then 1 else 0) * conj (wanted a) := by
    simp_rw [sub_mul, Finset.sum_sub_distrib, unmoved, Finset.sum_mul]
    rw [Finset.sum_comm]
    have h : ∀ a j, numerator j a * conj (wanted a) * (denominator j 1 * out j 1) =
        numerator j a * denominator j 1 * out j 1 * conj (wanted a) := fun a j => by ring
    simp [h]
  have hbound : (1 : ℝ) ≤ 97 * (24 * 97 ^ 5 * r ^ 7 * precision * (r * r)) +
      97 * (precision * 1) := by
    calc (1 : ℝ) = ‖(1 : ℂ)‖ := norm_one.symm
      _ ≤ _ := by
        rw [hone]
        refine (norm_sub_le _ _).trans (add_le_add ?_ ?_)
        · refine (norm_errors_le (weightBound := r * r) hoverlap fun j => ?_).trans
            (le_of_eq (by rw [width]; norm_num))
          rw [norm_mul]
          exact mul_le_mul (denominator_le j 1) (out_le j 1) (norm_nonneg _) hr0
        · exact (norm_errors_le (fun a => near a 1 1) hphase).trans (le_of_eq (by rw [hcard]))
  refine absurd hbound (not_le.mpr (lt_of_le_of_lt ?_ small))
  calc _ = 24 * 97 ^ 6 * r ^ 9 * precision + 1 * 97 ^ 1 * r ^ 0 * precision := by ring
    _ ≤ 24 * 97 ^ 6 * r ^ 12 * precision + 184 * 97 ^ 6 * r ^ 12 * precision := by
        gcongr <;> norm_num
    _ = 208 * 97 ^ 6 * r ^ 12 * precision := by ring

example := quotient_units_within_precision (weightBound := 1) (precision := 1 / 10 ^ 15)
  card_quotientLayer le_rfl (fun j => (quotientLayer_bounded j).1)
  (fun j => (quotientLayer_bounded j).2.1) (fun j => (quotientLayer_bounded j).2.2) (by norm_num)
  fun a b y => by rw [quotientLayer_fits, sub_self, norm_zero]; positivity

end Transformer.TwoBases.SelfFound
