module

public import Transformer.TwoBases.SelfFound.ForcedPrecisionUnit

/-!
# Two units of a layer close to the labels do not share a character

Source: the claim T8a of the question whether product units find their bases by themselves, for
scores within some precision `δ` of the labels.

`units_do_not_share`: in a layer of `n = |G|` units with weights at most `r ≥ 1`, scores within `δ`
of the labels of a sum and `208 n⁶ r¹² δ < 1`, no two units are close to multiples of the same
character. With `n` units and `n` characters, every character is then taken once.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {weightBound precision : ℝ}

/-- **Two units of a layer close to the labels do not share a character.** Otherwise the function
`out` of the first, paired with both dual functions, would give almost the same number up to the
sizes of the units, and the two numbers are `1` and `0`. -/
theorem units_do_not_share (width : Fintype.card k = Fintype.card G) (one_le : 1 ≤ weightBound)
    (bounded : ∀ j x, ‖left j x‖ ≤ weightBound ∧ ‖right j x‖ ≤ weightBound ∧
      ‖out j x‖ ≤ weightBound)
    (small : 208 * Fintype.card G ^ 6 * weightBound ^ 12 * precision < 1)
    (near : ∀ x y q, ‖unitScores left right out x y q - (if q = x + y then 1 else 0)‖ ≤ precision)
    {character : k → AddChar G ℂ}
    (large : ∀ j, 1 ≤ 4 * Fintype.card G * weightBound * ‖left j 0 * right j 0‖)
    (leftNear : ∀ j x, ‖left j x - left j 0 * character j x‖ ≤
      24 * Fintype.card G ^ 4 * weightBound ^ 7 * precision) :
    Function.Injective character := by
  classical
  intro i j hij
  by_contra hne
  have hprecision : 0 ≤ precision := (norm_nonneg _).trans (near 0 0 0)
  have hcard : (1 : ℝ) ≤ Fintype.card G := Nat.one_le_cast.mpr Fintype.card_pos
  set count : ℝ := (Fintype.card G : ℝ) with hcount
  set r := weightBound with hr
  have hr0 : 0 ≤ r := zero_le_one.trans one_le
  have hsmall : 2 * count * precision ≤ 1 := by
    refine le_trans ?_ small.le
    calc 2 * count * precision = 2 * count ^ 1 * r ^ 0 * precision := by ring
      _ ≤ 208 * count ^ 6 * r ^ 12 * precision := by gcongr <;> norm_num
  have hproduct : ∀ m x, ‖left m x * right m 0‖ ≤ r * r := fun m x => by
    rw [norm_mul]
    exact mul_le_mul (bounded m x).1 (bounded m 0).2.1 (norm_nonneg _) hr0
  obtain ⟨dual, duality⟩ := exists_dual (target := fun x y : G => x + y) (base := 0) width add_zero
    hsmall near
  have hdual : ∀ m y, ‖dual y m - left m 0 * right m 0 * character m y‖ ≤
      26 * count ^ 4 * r ^ 8 * precision := fun m y => by
    have hvalue := product_eq_dual (target := fun x y : G => x + y) (left := left) (right := right)
      duality m y 0
    have herror := norm_errors_le (near y 0) fun q => norm_dual_le (target := fun x y : G => x + y)
      add_zero duality hsmall near (hproduct m) q
    have hsplit : dual y m - left m 0 * right m 0 * character m y =
        (left m y - left m 0 * character m y) * right m 0 -
          ∑ q, (unitScores left right out y 0 q - if q = y + 0 then 1 else 0) * dual q m := by
      simp only [add_zero] at hvalue ⊢
      rw [sub_mul, hvalue]
      simp only [unitScores]
      ring
    rw [hsplit]
    calc _ ≤ 24 * count ^ 4 * r ^ 7 * precision * r + count * (precision * (2 * (r * r))) := by
          refine (norm_sub_le _ _).trans (add_le_add ?_ herror)
          rw [norm_mul]
          exact mul_le_mul (leftNear m y) (bounded m 0).2.1 (norm_nonneg _) (by positivity)
      _ = 24 * count ^ 4 * r ^ 8 * precision + 2 * count ^ 1 * r ^ 2 * precision := by ring
      _ ≤ 24 * count ^ 4 * r ^ 8 * precision + 2 * count ^ 4 * r ^ 8 * precision := by
          gcongr <;> norm_num
      _ = 26 * count ^ 4 * r ^ 8 * precision := by ring
  set overlap := ∑ y, out i y * character i y with hoverlap
  have hpairing : ∀ m, character m = character i →
      ‖(if i = m then 1 else 0) - left m 0 * right m 0 * overlap‖ ≤
        26 * count ^ 5 * r ^ 9 * precision := fun m hm => by
    have h : (if i = m then 1 else 0) - left m 0 * right m 0 * overlap =
        ∑ y, out i y * (dual y m - left m 0 * right m 0 * character m y) := by
      simp_rw [mul_sub, Finset.sum_sub_distrib, duality, hoverlap, Finset.mul_sum, hm]
      congr 1
      exact Finset.sum_congr rfl fun y _ => by ring
    rw [h]
    refine (norm_errors_le (fun y => (bounded i y).2.2) (hdual m)).trans (le_of_eq ?_)
    ring
  have hself := hpairing i rfl
  have hother := hpairing j hij.symm
  rw [ite_eq_left rfl] at hself
  rw [ite_eq_right hne, zero_sub, norm_neg] at hother
  have hvalue : ‖left j 0 * right j 0‖ ≤ 52 * count ^ 5 * r ^ 11 * precision := by
    have hsplit : left j 0 * right j 0 = left j 0 * right j 0 * (1 - left i 0 * right i 0 * overlap)
        + left i 0 * right i 0 * (left j 0 * right j 0 * overlap) := by ring
    rw [hsplit]
    calc _ ≤ r * r * (26 * count ^ 5 * r ^ 9 * precision) +
          r * r * (26 * count ^ 5 * r ^ 9 * precision) := by
          refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
          · rw [norm_mul]
            exact mul_le_mul (hproduct j 0) hself (norm_nonneg _) (by positivity)
          · rw [norm_mul (left i 0 * right i 0)]
            exact mul_le_mul (hproduct i 0) hother (norm_nonneg _) (by positivity)
      _ = 52 * count ^ 5 * r ^ 11 * precision := by ring
  apply absurd (large j) (not_le.mpr _)
  calc 4 * count * r * ‖left j 0 * right j 0‖ ≤
        4 * count * r * (52 * count ^ 5 * r ^ 11 * precision) := by gcongr
    _ = 208 * count ^ 6 * r ^ 12 * precision := by ring
    _ < 1 := small

example := units_do_not_share (G := ZMod 97) (weightBound := 1) (precision := 1 / 10 ^ 15)
  (character := fun character : AddChar (ZMod 97) ℂ => character) AddChar.card_eq le_rfl
  characterLayer_bounded (by rw [ZMod.card]; norm_num) (characterLayer_near (by positivity))
  (fun character => by simp [ZMod.card]; norm_num) fun character x => by
    simp only [AddChar.map_zero_eq_one, one_mul, sub_self, norm_zero]
    positivity

end Transformer.TwoBases.SelfFound
