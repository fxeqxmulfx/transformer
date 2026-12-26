module

public import Transformer.TwoBases.HiddenPairs.DecayCost
public import Transformer.TwoBases.HiddenPairs.FewSeenRight

/-!
# Weight decay: with very few seen pairs on a line the clock is not the least

Source: the question of `FewSeen` for the ordinary weight decay, `experiments/hidden_pair_margin/README.md`,
§ *What it found*: "a whole row is too much". A line is a row, a column or the pairs with one answer.

* `exists_even_layer`: every layer has another one with the same scores whose units have three functions
  of one size each. Its weight decay is `3` times the sum of the powers `2/3` of the products.
* `exists_less_decay_of_few_seen`: **if some line has `s` seen pairs with `3 s < |G| ^ (1/3)`, some layer
  fits the seen pairs with less weight decay than the clock.** It is the clock turned off on the line, with
  a unit for each seen pair of it. On the hidden pairs of the line all its scores are `0`.
* `not_fitsLabels_of_least_weightDecay`: so a layer of least weight decay does not reproduce the labels.

Modulo 97 this is a line with at most one seen pair. For the cost of `Defs` the bound is `√|G|`. The clock
is harder to beat here, because a new unit of a small size `t` costs `t ^ (2/3)`, much more than `t`.

**What it does not say.** What happens with more seen pairs. The clock is the least when `s` pairs of the line
are seen, `6 |G| ≤ s²`, and all pairs off it (`le_weightDecay_of_hidden_line` in `DecayLeastSets`): modulo 97
with `25`. From `2` to `24` the question is open. Nor does it say that the least layer has no answers on
the line, only that this one has none. For a line without a seen pair `DecaySilentLine` says so, and it
has the witness of the last theorem.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

section Even

variable {G : Type*} [Fintype G] {k : Type*} [Fintype k]

lemma size_sq_scaled (scale : ℝ) (function : G → ℂ) :
    size (fun x => (scale : ℂ) * function x) ^ 2 = scale ^ 2 * size function ^ 2 := by
  simp only [size_sq_eq_sum, norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs, mul_sum]

/-- **The same scores with units of three equal sizes.** -/
theorem exists_even_layer (left right out : k → G → ℂ) : ∃ left' right' out' : k → G → ℂ,
    (∀ x y z, unitScores left' right' out' x y z = unitScores left right out x y z) ∧
      weightDecay left' right' out' = 3 * ∑ j, unitRoot left right out j ^ 2 := by
  set scaled : (k → G → ℂ) → k → G → ℂ := fun function j x =>
    ((unitRoot left right out j / size (function j) : ℝ) : ℂ) * function j x with scaled_eq
  have cube (j : k) := unitRoot_cube left right out j
  refine ⟨scaled left, scaled right, scaled out, fun x y z => sum_congr rfl fun j _ => ?_, ?_⟩
  · by_cases zero : size (left j) * size (right j) * size (out j) = 0
    · rw [product_eq_zero_of_size zero]
      calc _ = ((unitRoot left right out j / size (left j) : ℝ) : ℂ) *
            ((unitRoot left right out j / size (right j) : ℝ) : ℂ) *
            ((unitRoot left right out j / size (out j) : ℝ) : ℂ) *
              (left j x * right j y * out j z) := by simp only [scaled_eq]; ring
        _ = 0 := by rw [product_eq_zero_of_size zero, mul_zero]
    · have product : unitRoot left right out j / size (left j) *
          (unitRoot left right out j / size (right j)) * (unitRoot left right out j / size (out j)) =
            1 := by
        rw [div_mul_div_comm, div_mul_div_comm, ← sq, ← pow_succ, cube, unitSize, div_self zero]
      calc _ = ((unitRoot left right out j / size (left j) *
            (unitRoot left right out j / size (right j)) *
            (unitRoot left right out j / size (out j)) : ℝ) : ℂ) *
              (left j x * right j y * out j z) := by simp only [scaled_eq]; push_cast; ring
        _ = _ := by rw [product, Complex.ofReal_one, one_mul]
  · have one (function : k → G → ℂ) (j : k) (kept : size (function j) = 0 →
        unitRoot left right out j = 0) :
        size (scaled function j) ^ 2 = unitRoot left right out j ^ 2 := by
      rw [scaled_eq, size_sq_scaled, div_pow]
      by_cases zero : size (function j) = 0
      · rw [kept zero, zero]
        simp
      · exact div_mul_cancel₀ _ (pow_ne_zero 2 zero)
    have none (j : k) (zero : unitSize left right out j = 0) : unitRoot left right out j = 0 :=
      pow_eq_zero_iff three_ne_zero |>.mp ((cube j).trans zero)
    rw [weightDecay, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [one left j fun zero => none j (by simp [unitSize, zero]),
      one right j fun zero => none j (by simp [unitSize, zero]),
      one out j fun zero => none j (by simp [unitSize, zero])]
    ring

end Even

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {direction : Fin 3} {line : G}

/-- The squares of the cube roots of the units, for the clock turned off on a line. -/
lemma sum_unitRoot_sq_dimmed (seen : Finset (G × G)) (direction : Fin 3) (line : G) :
    ∑ j, unitRoot (dimmedLeft direction line 0) (dimmedRight direction line 0)
        (dimmedOut seen direction line 0) j ^ 2 =
      Fintype.card G * (Fintype.card G - 1 : ℝ) ^ (1 / 3 : ℝ) + #(seenOn seen direction line) := by
  have card_ge : (0 : ℝ) ≤ Fintype.card G - 1 :=
    sub_nonneg.mpr (Nat.one_le_cast.mpr Fintype.card_pos)
  have pair_root (pair : G × G) : unitRoot (dimmedLeft direction line 0) (dimmedRight direction line 0)
      (dimmedOut seen direction line 0) (.inr pair) ^ 2 =
        if pair ∈ seenOn seen direction line then 1 else 0 := by
    rw [unitRoot, unitSize, size_dimmed_pair seen direction line zero_le_one]
    split_ifs <;> norm_num
  have character_root (character : AddChar G ℂ) : unitRoot (dimmedLeft direction line 0)
      (dimmedRight direction line 0) (dimmedOut seen direction line 0) (.inl character) ^ 2 =
        (Fintype.card G - 1 : ℝ) ^ (1 / 3 : ℝ) := by
    rw [unitRoot, unitSize, size_dimmed_character, zero_pow two_ne_zero, add_zero, ← Real.rpow_natCast,
      ← Real.rpow_mul (Real.sqrt_nonneg _), Real.sqrt_eq_rpow, ← Real.rpow_mul card_ge]
    norm_num
  rw [Fintype.sum_sum_type, sum_congr rfl fun character _ => character_root character,
    sum_congr rfl fun pair _ => pair_root pair, sum_const, card_univ, AddChar.card_eq, nsmul_eq_mul,
    sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul, mul_one]

/-- **Very few seen pairs on a line, and the clock has not the least weight decay**: `s` of them with
`3 s < |G| ^ (1/3)`. The lighter layer has only the score `0` on the hidden pairs of the line. -/
theorem exists_less_decay_of_few_seen
    (few : 3 * (#(seenOn seen direction line) : ℝ) < (Fintype.card G : ℝ) ^ (1 / 3 : ℝ)) :
    ∃ left right out : AddChar G ℂ ⊕ G × G → G → ℂ, FitsSeen seen left right out ∧
      weightDecay left right out < 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) ∧
      ∀ x y, (x, y) ∉ seen → place direction (x, y) = line → ∀ z,
        unitScores left right out x y z = 0 := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have card_ge : (0 : ℝ) ≤ Fintype.card G - 1 :=
    sub_nonneg.mpr (Nat.one_le_cast.mpr Fintype.card_pos)
  obtain ⟨left, right, out, same, decay⟩ := exists_even_layer (dimmedLeft direction line 0)
    (dimmedRight direction line 0) (dimmedOut seen direction line 0)
  refine ⟨left, right, out, fun x y mem z => (same x y z).trans
    (fitsSeen_dimmed seen direction line 0 x y mem z), ?_, fun x y outside on_line z => ?_⟩
  · rw [decay, sum_unitRoot_sq_dimmed, rpow_four_thirds card_pos]
    have whole := rpow_third_cube card_pos.le
    have less := rpow_third_cube card_ge
    have whole_pos := Real.rpow_pos_of_pos card_pos (1 / 3 : ℝ)
    have less_nonneg := Real.rpow_nonneg card_ge (1 / 3 : ℝ)
    have order : (Fintype.card G - 1 : ℝ) ^ (1 / 3 : ℝ) ≤ (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) :=
      Real.rpow_le_rpow card_ge (by linarith) (by norm_num)
    generalize (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) = root at *
    generalize (Fintype.card G - 1 : ℝ) ^ (1 / 3 : ℝ) = smaller at *
    have apart : 1 ≤ 3 * root ^ 2 * (root - smaller) := by
      have factor : (root - smaller) * (root ^ 2 + root * smaller + smaller ^ 2) = 1 := by
        linear_combination whole - less
      have sum_le : root ^ 2 + root * smaller + smaller ^ 2 ≤ 3 * root ^ 2 := by nlinarith
      calc (1 : ℝ) = (root - smaller) * (root ^ 2 + root * smaller + smaller ^ 2) := factor.symm
        _ ≤ (root - smaller) * (3 * root ^ 2) :=
            mul_le_mul_of_nonneg_left sum_le (sub_nonneg.mpr order)
        _ = _ := by ring
    have saved : root ≤ 3 * (Fintype.card G * (root - smaller)) := by
      rw [← whole]
      nlinarith [mul_le_mul_of_nonneg_left apart whole_pos.le]
    linarith
  · rw [same, unitScores_dimmed_of_hidden outside]
    split_ifs with answer
    · subst answer
      fin_cases direction <;> simp_all [dimmed, place]
    · exact mul_zero _

/-- **Then a layer of least weight decay does not reproduce the labels of all pairs.** -/
theorem not_fitsLabels_of_least_weightDecay
    (few : 3 * (#(seenOn seen direction line) : ℝ) < (Fintype.card G : ℝ) ^ (1 / 3 : ℝ))
    {k : Type*} [Fintype k] {left right out : k → G → ℂ}
    (least : ∀ left' right' out' : AddChar G ℂ ⊕ G × G → G → ℂ, FitsSeen seen left' right' out' →
      weightDecay left right out ≤ weightDecay left' right' out') : ¬ FitsLabels left right out := by
  intro fits
  obtain ⟨left', right', out', fits', lighter, -⟩ := exists_less_decay_of_few_seen few
  exact ((least_decay fits).trans (least left' right' out' fits')).not_gt lighter

/-- The witness: modulo 97 one pair of the row `0` is seen, and all pairs of the other rows. -/
example := exists_less_decay_of_few_seen (seen := rowWith (0 : ZMod 97) {0}) (direction := 0) (line := 0)
  (by
    have one : (#(seenOn (rowWith (0 : ZMod 97) {0}) 0 0) : ℝ) ≤ 1 :=
      (Nat.cast_le.mpr ((card_seenOn_rowWith_le (0 : ZMod 97) {0}).trans_eq
        (card_singleton _))).trans_eq Nat.cast_one
    have root : (4 : ℝ) ≤ (Fintype.card (ZMod 97) : ℝ) ^ (1 / 3 : ℝ) := by
      refine le_of_pow_le_pow_left₀ three_ne_zero (by positivity) ?_
      rw [rpow_third_cube (Nat.cast_nonneg _), ZMod.card]
      norm_num
    linarith)

end Transformer.TwoBases.HiddenPairs
