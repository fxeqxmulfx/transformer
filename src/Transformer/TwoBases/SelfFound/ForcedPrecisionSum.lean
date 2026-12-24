module

public import Transformer.TwoBases.SelfFound.ForcedPrecisionDistinct

/-!
# Scores close to the labels of a sum: how close the units are to characters

Source: the claim T8a of the question whether product units find their bases by themselves. A
trained layer does not reproduce the labels exactly; its scores come within some precision `δ` of
them.

`units_within_precision`: in a layer of `n = |G|` units with weights at most `r ≥ 1` and
`208 n⁶ r¹² δ < 1`, each unit is close to a character, each character is taken once, and the
distances are linear in `δ`:

| function | distance to a multiple of the character of the unit |
|---|---|
| `left j` | `24 n⁴ r⁷ δ` |
| `right j` | `8 n³ r⁴ δ` |
| `out j` | `100 n⁶ r¹⁰ δ`, to a multiple of the conjugate |

The constants are derived, not fitted, and they are not sharp. At `δ = 0` the theorem is
`units_are_characters`. The condition on `δ` is only used to keep two units from sharing one
character and to keep a unit from fading away.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {weightBound precision : ℝ}

/-- **T8a with a computed precision.** A layer of `n = |G|` product units with weights at most
`r ≥ 1` and scores within `δ` of the labels of a sum, where `208 n⁶ r¹² δ < 1`, has one character in
each unit and each character once, up to distances linear in `δ`. The multiples of the two inputs
are the values at `0`, their product is at least `1 / (4 n r)`, and the multiple of the output is
the inverse of `n` times that product. -/
theorem units_within_precision (width : Fintype.card k = Fintype.card G) (one_le : 1 ≤ weightBound)
    (bounded : ∀ j x, ‖left j x‖ ≤ weightBound ∧ ‖right j x‖ ≤ weightBound ∧
      ‖out j x‖ ≤ weightBound)
    (small : 208 * Fintype.card G ^ 6 * weightBound ^ 12 * precision < 1)
    (near : ∀ x y q, ‖unitScores left right out x y q - (if q = x + y then 1 else 0)‖ ≤
      precision) :
    ∃ frequency : k ≃ AddChar G ℂ, ∀ j,
      1 ≤ 4 * Fintype.card G * weightBound * ‖left j 0 * right j 0‖ ∧
      (∀ x, ‖left j x - left j 0 * frequency j x‖ ≤
        24 * Fintype.card G ^ 4 * weightBound ^ 7 * precision) ∧
      (∀ x, ‖right j x - right j 0 * frequency j x‖ ≤
        8 * Fintype.card G ^ 3 * weightBound ^ 4 * precision) ∧
      ∀ x, ‖out j x - (Fintype.card G * (left j 0 * right j 0))⁻¹ * conj (frequency j x)‖ ≤
        100 * Fintype.card G ^ 6 * weightBound ^ 10 * precision := by
  classical
  have hprecision : 0 ≤ precision := (norm_nonneg _).trans (near 0 0 0)
  have hcard : (1 : ℝ) ≤ Fintype.card G := Nat.one_le_cast.mpr Fintype.card_pos
  have hr0 : 0 ≤ weightBound := zero_le_one.trans one_le
  have hsmall : 96 * Fintype.card G ^ 5 * weightBound ^ 9 * precision ≤ 1 := by
    refine le_trans ?_ small.le
    gcongr <;> norm_num
  choose character large leftNear rightNear using
    unit_near_character width one_le bounded hsmall near
  have injective := units_do_not_share width one_le bounded small near large leftNear
  refine ⟨Equiv.ofBijective character ((Fintype.bijective_iff_injective_and_card character).mpr
    ⟨injective, width.trans AddChar.card_eq.symm⟩), fun j =>
    ⟨large j, leftNear j, rightNear j, fun y => ?_⟩⟩
  rw [Equiv.ofBijective_apply]
  set count : ℝ := (Fintype.card G : ℝ) with hcount
  set r := weightBound with hr
  have hidentity : Fintype.card G * (left j 0 * right j 0) * out j y - conj (character j y) =
      ∑ x, (unitScores left right out x 0 y - if y = x + 0 then 1 else 0) * conj (character j x) -
        ∑ x, (∑ i, (left i x - left i 0 * character i x) * (right i 0 * out i y)) *
          conj (character j x) := by
    have hlabels : ∑ x, (if y = x + 0 then (1 : ℂ) else 0) * conj (character j x) =
        conj (character j y) := by simp
    have hmain : ∑ x, (∑ i, left i 0 * character i x * (right i 0 * out i y)) *
        conj (character j x) = Fintype.card G * (left j 0 * right j 0) * out j y := by
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      have hterm : ∀ i, ∑ x, left i 0 * character i x * (right i 0 * out i y) *
          conj (character j x) =
          left i 0 * right i 0 * out i y * if j = i then (Fintype.card G : ℂ) else 0 := by
        intro i
        have hsum := sum_conj_mul (character j) (character i)
        simp only [injective.eq_iff] at hsum
        rw [← hsum, Finset.mul_sum]
        exact Finset.sum_congr rfl fun x _ => by ring
      simp_rw [hterm]
      simp
      ring
    rw [← hlabels, ← hmain, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    simp only [unitScores, sub_mul _ _ (right _ 0 * out _ y), Finset.sum_sub_distrib, mul_assoc]
    ring
  have hscaled : ‖Fintype.card G * (left j 0 * right j 0) * out j y - conj (character j y)‖ ≤
      25 * count ^ 6 * r ^ 9 * precision := by
    have hphase : ∀ x, ‖conj (character j x)‖ ≤ 1 := fun x => by
      rw [RCLike.norm_conj, AddChar.norm_apply]
    have hinner : ∀ x, ‖∑ i, (left i x - left i 0 * character i x) * (right i 0 * out i y)‖ ≤
        count * (24 * count ^ 4 * r ^ 7 * precision * (r * r)) := fun x => by
      rw [hcount, ← width]
      refine norm_errors_le (fun i => width ▸ leftNear i x) fun i => ?_
      rw [norm_mul]
      exact mul_le_mul (bounded i 0).2.1 (bounded i y).2.2 (norm_nonneg _) hr0
    rw [hidentity]
    calc _ ≤ count * (precision * 1) +
          count * (count * (24 * count ^ 4 * r ^ 7 * precision * (r * r)) * 1) :=
          (norm_sub_le _ _).trans (add_le_add
            (norm_errors_le (fun x => near x 0 y) hphase) (norm_errors_le hinner hphase))
      _ = 1 * count ^ 1 * r ^ 0 * precision + 24 * count ^ 6 * r ^ 9 * precision := by ring
      _ ≤ 1 * count ^ 6 * r ^ 9 * precision + 24 * count ^ 6 * r ^ 9 * precision := by
          gcongr <;> norm_num
      _ = 25 * count ^ 6 * r ^ 9 * precision := by ring
  have hlarge : 1 ≤ 4 * r * ‖(Fintype.card G : ℂ) * (left j 0 * right j 0)‖ := by
    rw [norm_mul, Complex.norm_natCast]
    refine (large j).trans (le_of_eq ?_)
    ring
  have hne : (Fintype.card G : ℂ) * (left j 0 * right j 0) ≠ 0 := fun h => by
    rw [h, norm_zero, mul_zero] at hlarge
    exact absurd hlarge (by norm_num)
  calc _ ≤ 4 * r * ‖(Fintype.card G : ℂ) * (left j 0 * right j 0)‖ *
        ‖out j y - (Fintype.card G * (left j 0 * right j 0))⁻¹ * conj (character j y)‖ :=
        le_mul_of_one_le_left (norm_nonneg _) hlarge
    _ = 4 * r * ‖Fintype.card G * (left j 0 * right j 0) * out j y - conj (character j y)‖ := by
        rw [mul_assoc, ← norm_mul, mul_sub, mul_inv_cancel_left₀ hne]
    _ ≤ 4 * r * (25 * count ^ 6 * r ^ 9 * precision) := by gcongr
    _ = 100 * count ^ 6 * r ^ 10 * precision := by ring

example := units_within_precision (G := ZMod 97) (weightBound := 1) (precision := 1 / 10 ^ 15)
  AddChar.card_eq le_rfl characterLayer_bounded (by rw [ZMod.card]; norm_num)
  (characterLayer_near (by positivity))

end Transformer.TwoBases.SelfFound
