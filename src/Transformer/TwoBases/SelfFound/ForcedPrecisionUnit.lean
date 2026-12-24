module

public import Transformer.TwoBases.SelfFound.ForcedCharacters
public import Transformer.TwoBases.SelfFound.ForcedPrecision

/-!
# A unit that almost moves with a sum is almost a character

Source: the claim T8a of the question whether product units find their bases by themselves, for
scores within some precision `δ` of the labels.

* `exists_near_character`: if `first (x + y) · second 0` and `first x · second y` differ by at most
  `ε` on a group with `n` elements, there is a character `ψ` with
  `|first x| · |second y - second 0 · ψ y| ≤ n ε` for all `x` and `y`. The character is the one that
  `first` contains the most of: the product rule, summed against `ψ`, says that `second y` is
  `second 0 · ψ y` times that amount, up to `n ε`.
* `unit_near_character`: a unit with weights at most `r ≥ 1` in a layer of `n` units with scores
  within `δ` of the labels of a sum. Its functions `left` and `right` are within `24 n⁴ r⁷ δ` and
  `8 n³ r⁴ δ` of multiples of one character, and `|left 0 · right 0|` is at least `1 / (4 n r)`.

Every constant is derived in the proof. The deviations are linear in `δ`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **A function that almost turns sums into products is almost a character.** The largest amount
`∑ x, first x · conj (ψ x)` over the characters `ψ` is at least every value of `first`, because the
`n` amounts average to that value up to phases. -/
theorem exists_near_character {first second : G → ℂ} {error : ℝ}
    (moves : ∀ x y, ‖first (x + y) * second 0 - first x * second y‖ ≤ error) :
    ∃ character : AddChar G ℂ, ∀ x y,
      ‖first x‖ * ‖second y - second 0 * character y‖ ≤ Fintype.card G * error := by
  classical
  let amount : AddChar G ℂ → ℂ := fun character => ∑ x, first x * conj (character x)
  obtain ⟨character, -, hlargest⟩ := Finset.exists_max_image Finset.univ (fun c => ‖amount c‖)
    ⟨0, Finset.mem_univ (0 : AddChar G ℂ)⟩
  have hcard : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have hvalue : ∀ x, ‖first x‖ ≤ ‖amount character‖ := fun x => by
    have hsum : ∑ c : AddChar G ℂ, amount c * c x = Fintype.card G * first x := by
      simp_rw [amount, Finset.sum_mul]
      rw [Finset.sum_comm]
      have hterm : ∀ y, ∑ c : AddChar G ℂ, first y * conj (c y) * c x =
          first y * if x - y = 0 then (Fintype.card G : ℂ) else 0 := fun y => by
        rw [← AddChar.sum_apply_eq_ite, Finset.mul_sum]
        refine Finset.sum_congr rfl fun c _ => ?_
        rw [sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
        ring
      simp_rw [hterm, sub_eq_zero]
      simp [mul_comm]
    have hnorm : Fintype.card G * ‖first x‖ ≤ Fintype.card G * ‖amount character‖ := by
      calc Fintype.card G * ‖first x‖ = ‖∑ c : AddChar G ℂ, amount c * c x‖ := by
            rw [hsum, norm_mul, Complex.norm_natCast]
        _ ≤ ∑ c : AddChar G ℂ, ‖amount c * c x‖ := norm_sum_le _ _
        _ ≤ ∑ _c : AddChar G ℂ, ‖amount character‖ := Finset.sum_le_sum fun c hc => by
            rw [norm_mul, AddChar.norm_apply, mul_one]
            exact hlargest c hc
        _ = Fintype.card G * ‖amount character‖ := by
            rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ, AddChar.card_eq]
    exact le_of_mul_le_mul_left hnorm hcard
  refine ⟨character, fun x y => ?_⟩
  have hshift : ∑ x, first (x + y) * conj (character x) = character y * amount character := by
    rw [← (Equiv.subRight y).sum_comp, Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Equiv.subRight_apply, sub_add_cancel, sub_eq_add_neg, AddChar.map_add_eq_mul, map_mul,
      AddChar.map_neg_eq_conj, Complex.conj_conj]
    ring
  have hproduct : amount character * (second y - second 0 * character y) =
      -∑ x, (first (x + y) * second 0 - first x * second y) * conj (character x) := by
    have h : ∑ x, (first (x + y) * second 0 - first x * second y) * conj (character x) =
        second 0 * ∑ x, first (x + y) * conj (character x) - second y * amount character := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun x _ => by ring
    rw [h, hshift]
    ring
  calc ‖first x‖ * ‖second y - second 0 * character y‖ ≤
        ‖amount character‖ * ‖second y - second 0 * character y‖ :=
        mul_le_mul_of_nonneg_right (hvalue x) (norm_nonneg _)
    _ = ‖∑ x, (first (x + y) * second 0 - first x * second y) * conj (character x)‖ := by
        rw [← norm_mul, hproduct, norm_neg]
    _ ≤ Fintype.card G * (error * 1) :=
        norm_errors_le (fun x => moves x y) fun x => by
          rw [RCLike.norm_conj, AddChar.norm_apply]
    _ = Fintype.card G * error := by rw [mul_one]

example (character : AddChar (ZMod 97) ℂ) :=
  exists_near_character (first := character) (second := character) (error := 0) fun x y => by
    simp [AddChar.map_add_eq_mul]

/-- **One unit of a layer close to the labels.** With `n = |G|` units, weights at most `r ≥ 1` and
scores within `δ` of the labels of a sum, where `96 n⁵ r⁹ δ ≤ 1`, the functions `left j` and
`right j` are within `24 n⁴ r⁷ δ` and `8 n³ r⁴ δ` of multiples of one character, and the product of
the two multiples is at least `1 / (4 n r)`. -/
theorem unit_near_character [DecidableEq G] {k : Type*} [Fintype k]
    (width : Fintype.card k = Fintype.card G) {left right out : k → G → ℂ}
    {weightBound precision : ℝ} (one_le : 1 ≤ weightBound)
    (bounded : ∀ j x, ‖left j x‖ ≤ weightBound ∧ ‖right j x‖ ≤ weightBound ∧
      ‖out j x‖ ≤ weightBound)
    (small : 96 * Fintype.card G ^ 5 * weightBound ^ 9 * precision ≤ 1)
    (near : ∀ x y q, ‖unitScores left right out x y q - (if q = x + y then 1 else 0)‖ ≤ precision)
    (j : k) :
    ∃ character : AddChar G ℂ,
      1 ≤ 4 * Fintype.card G * weightBound * ‖left j 0 * right j 0‖ ∧
      (∀ x, ‖left j x - left j 0 * character x‖ ≤
        24 * Fintype.card G ^ 4 * weightBound ^ 7 * precision) ∧
      ∀ x, ‖right j x - right j 0 * character x‖ ≤
        8 * Fintype.card G ^ 3 * weightBound ^ 4 * precision := by
  classical
  have hprecision : 0 ≤ precision := (norm_nonneg _).trans (near 0 0 0)
  have hcard : (1 : ℝ) ≤ Fintype.card G := Nat.one_le_cast.mpr Fintype.card_pos
  set count : ℝ := (Fintype.card G : ℝ) with hcount
  set r := weightBound with hr
  have hr0 : 0 ≤ r := zero_le_one.trans one_le
  have hsmall : 2 * count * precision ≤ 1 := by
    refine le_trans ?_ small
    calc 2 * count * precision = 2 * count ^ 1 * r ^ 0 * precision := by ring
      _ ≤ 96 * count ^ 5 * r ^ 9 * precision := by gcongr <;> norm_num
  have hproduct : ∀ x, ‖left j x * right j 0‖ ≤ r * r := fun x => by
    rw [norm_mul]
    exact mul_le_mul (bounded j x).1 (bounded j 0).2.1 (norm_nonneg _) hr0
  have hmoves := unit_nearly_moves (target := fun x y : G => x + y) (base := 0) width add_zero
    hsmall near hproduct
  obtain ⟨large, hlarge⟩ := unit_not_small (target := fun x y : G => x + y) (base := 0) width
    add_zero hsmall near fun y => (bounded j y).2.2
  obtain ⟨character, hcharacter⟩ := exists_near_character hmoves
  rw [norm_mul] at hlarge
  have hleft : 1 ≤ 2 * count * r ^ 2 * ‖left j large‖ := hlarge.trans <| by
    calc 2 * count * r * (‖left j large‖ * ‖right j 0‖) ≤ 2 * count * r * (‖left j large‖ * r) := by
          gcongr
          exact (bounded j 0).2.1
      _ = 2 * count * r ^ 2 * ‖left j large‖ := by ring
  have hright : 1 ≤ 2 * count * r ^ 2 * ‖right j 0‖ := hlarge.trans <| by
    calc 2 * count * r * (‖left j large‖ * ‖right j 0‖) ≤ 2 * count * r * (r * ‖right j 0‖) := by
          gcongr
          exact (bounded j large).1
      _ = 2 * count * r ^ 2 * ‖right j 0‖ := by ring
  have rightNear : ∀ x, ‖right j x - right j 0 * character x‖ ≤
      8 * count ^ 3 * r ^ 4 * precision := fun x => by
    calc ‖right j x - right j 0 * character x‖ ≤
          2 * count * r ^ 2 * ‖left j large‖ * ‖right j x - right j 0 * character x‖ :=
          le_mul_of_one_le_left (norm_nonneg _) hleft
      _ = 2 * count * r ^ 2 * (‖left j large‖ * ‖right j x - right j 0 * character x‖) := by ring
      _ ≤ 2 * count * r ^ 2 * (count * (4 * count * precision * (r * r))) :=
          mul_le_mul_of_nonneg_left (hcharacter large x) (by positivity)
      _ = 8 * count ^ 3 * r ^ 4 * precision := by ring
  have leftNear : ∀ x, ‖left j x - left j 0 * character x‖ ≤
      24 * count ^ 4 * r ^ 7 * precision := fun x => by
    have hsplit : right j 0 * (left j x - left j 0 * character x) =
        (left j (0 + x) * right j 0 - left j 0 * right j x) +
          left j 0 * (right j x - right j 0 * character x) := by
      rw [zero_add]
      ring
    have hterm : ‖right j 0‖ * ‖left j x - left j 0 * character x‖ ≤
        12 * count ^ 3 * r ^ 5 * precision := by
      rw [← norm_mul, hsplit]
      calc _ ≤ 4 * count * precision * (r * r) + r * (8 * count ^ 3 * r ^ 4 * precision) := by
            refine (norm_add_le _ _).trans (add_le_add (hmoves 0 x) ?_)
            rw [norm_mul]
            exact mul_le_mul (bounded j 0).1 (rightNear x) (norm_nonneg _) hr0
        _ = 4 * count ^ 1 * r ^ 2 * precision + 8 * count ^ 3 * r ^ 5 * precision := by ring
        _ ≤ 4 * count ^ 3 * r ^ 5 * precision + 8 * count ^ 3 * r ^ 5 * precision := by
            gcongr <;> norm_num
        _ = 12 * count ^ 3 * r ^ 5 * precision := by ring
    calc ‖left j x - left j 0 * character x‖ ≤
          2 * count * r ^ 2 * ‖right j 0‖ * ‖left j x - left j 0 * character x‖ :=
          le_mul_of_one_le_left (norm_nonneg _) hright
      _ = 2 * count * r ^ 2 * (‖right j 0‖ * ‖left j x - left j 0 * character x‖) := by ring
      _ ≤ 2 * count * r ^ 2 * (12 * count ^ 3 * r ^ 5 * precision) := by gcongr
      _ = 24 * count ^ 4 * r ^ 7 * precision := by ring
  refine ⟨character, ?_, leftNear, rightNear⟩
  have hvalue : ‖left j large‖ ≤ ‖left j 0‖ + 24 * count ^ 4 * r ^ 7 * precision := by
    have h := norm_le_norm_add_norm_sub' (left j large) (left j 0 * character large)
    rw [norm_mul, AddChar.norm_apply, mul_one] at h
    exact h.trans (add_le_add_right (leftNear large) _)
  have hchain : 1 ≤ 2 * count * r * ‖left j 0 * right j 0‖ +
      (96 * count ^ 5 * r ^ 9 * precision) / 2 := hlarge.trans <| by
    calc 2 * count * r * (‖left j large‖ * ‖right j 0‖) ≤
          2 * count * r * ((‖left j 0‖ + 24 * count ^ 4 * r ^ 7 * precision) * ‖right j 0‖) := by
          gcongr
      _ = 2 * count * r * (‖left j 0‖ * ‖right j 0‖) +
          48 * count ^ 5 * r ^ 8 * precision * ‖right j 0‖ := by ring
      _ ≤ 2 * count * r * (‖left j 0‖ * ‖right j 0‖) +
          48 * count ^ 5 * r ^ 8 * precision * r := by
          gcongr
          exact (bounded j 0).2.1
      _ = 2 * count * r * ‖left j 0 * right j 0‖ +
          (96 * count ^ 5 * r ^ 9 * precision) / 2 := by rw [norm_mul]; ring
  linarith

example := unit_near_character (G := ZMod 97) (weightBound := 1) (precision := 1 / 10 ^ 15)
  AddChar.card_eq le_rfl characterLayer_bounded (by rw [ZMod.card]; norm_num)
  (characterLayer_near (by positivity))

end Transformer.TwoBases.SelfFound
