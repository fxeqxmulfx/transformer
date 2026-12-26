module

public import Transformer.TwoBases.HiddenPairs.DecayLevels
public import Transformer.TwoBases.HiddenPairs.DecayPowers
public import Transformer.TwoBases.HiddenPairs.FewHidden
public import Transformer.TwoBases.SelfFound.SizeFourier

/-!
# What the seen pairs cost in weight decay

Source: the argument for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*. The `cost` of `Defs` adds the
products of the three sizes of the units. Weight decay adds the squares of all weights, as in training.
For one unit it is at least `3` times the power `2/3` of the product, and equal to this when the three
sizes agree.

* `sum_seen_le_weightDecay`: **a layer that fits the seen pairs has a weight decay of at least
  `3 ∑ (n z) ^ (1/3)`**, where `n z` is the number of seen pairs with the answer `z`. With every pair
  seen this is `3 |G| ^ (4/3)`, what the clock has (`SelfFound.least_decay`).
* `card_mul_le_weightDecay`: so with at most a tenth of each answer hidden every layer that fits the seen
  pairs has at least `0.965` times the weight decay of the clock.

`DecayExcess` compares weight decay with the cost of `Defs`.

**What it does not say.** That the bound is reached when pairs are hidden. With `500` of `9409` pairs hidden it
is about 2% below the clock, and under a condition on the hidden pairs, which the recorded ones satisfy, the
least weight decay is that of the clock (`DecayLeast`, `DecayLeastSets`).
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {k : Type*} [Fintype k] {left right out : k → G → ℂ}

/-- The cube root of the product of the three sizes of a unit. -/
noncomputable def unitRoot (left right out : k → G → ℂ) (j : k) : ℝ :=
  unitSize left right out j ^ (1 / 3 : ℝ)

omit [AddCommGroup G] [Fintype k] in
lemma unitRoot_nonneg (left right out : k → G → ℂ) (j : k) : 0 ≤ unitRoot left right out j :=
  Real.rpow_nonneg (unitSize_nonneg _ _ _ _) _

omit [AddCommGroup G] [Fintype k] in
lemma unitRoot_cube (left right out : k → G → ℂ) (j : k) :
    unitRoot left right out j ^ 3 = unitSize left right out j :=
  rpow_third_cube (unitSize_nonneg _ _ _ _)

omit [AddCommGroup G] in
lemma sum_unitRoot_cube (left right out : k → G → ℂ) :
    ∑ j, unitRoot left right out j ^ 3 = cost left right out :=
  sum_congr rfl fun j _ => unitRoot_cube left right out j

/-- The mean of three squares is at least the square of the cube root of the product. -/
lemma three_mul_sq_le {first second third root : ℝ} (cube : root ^ 3 = first * second * third) :
    3 * root ^ 2 ≤ first ^ 2 + second ^ 2 + third ^ 2 := by
  have mean : 27 * (first ^ 2 * second ^ 2 * third ^ 2) ≤ (first ^ 2 + second ^ 2 + third ^ 2) ^ 3 := by
    nlinarith [mul_nonneg (sq_nonneg first) (sq_nonneg (second ^ 2 - third ^ 2)),
      mul_nonneg (sq_nonneg second) (sq_nonneg (first ^ 2 - third ^ 2)),
      mul_nonneg (sq_nonneg third) (sq_nonneg (first ^ 2 - second ^ 2)),
      mul_nonneg (add_nonneg (add_nonneg (sq_nonneg first) (sq_nonneg second)) (sq_nonneg third))
        (add_nonneg (add_nonneg (sq_nonneg (first ^ 2 - second ^ 2))
          (sq_nonneg (second ^ 2 - third ^ 2))) (sq_nonneg (first ^ 2 - third ^ 2)))]
  refine le_of_pow_le_pow_left₀ three_ne_zero (by positivity) (le_trans (le_of_eq ?_) mean)
  calc (3 * root ^ 2) ^ 3 = 27 * (root ^ 3) ^ 2 := by ring
    _ = _ := by rw [cube]; ring

omit [AddCommGroup G] in
/-- **Weight decay is at least three times the squares of the cube roots.** -/
theorem sum_unitRoot_sq_le (left right out : k → G → ℂ) :
    3 * ∑ j, unitRoot left right out j ^ 2 ≤ weightDecay left right out := by
  rw [mul_sum, weightDecay]
  exact sum_le_sum fun j _ => three_mul_sq_le (unitRoot_cube left right out j)

variable [DecidableEq G] {seen : Finset (G × G)}

/-- The cube root of `√(n z)`, for the number `n z` of seen pairs with the answer `z`. -/
noncomputable def answerRoot (seen : Finset (G × G)) (z : G) : ℝ :=
  √(#(seenOn seen 2 z)) ^ (1 / 3 : ℝ)

lemma answerRoot_nonneg (seen : Finset (G × G)) (z : G) : 0 ≤ answerRoot seen z :=
  Real.rpow_nonneg (Real.sqrt_nonneg _) _

lemma answerRoot_cube (seen : Finset (G × G)) (z : G) :
    answerRoot seen z ^ 3 = √(#(seenOn seen 2 z)) := rpow_third_cube (Real.sqrt_nonneg _)

lemma answerRoot_sq (seen : Finset (G × G)) (z : G) :
    answerRoot seen z ^ 2 = (#(seenOn seen 2 z) : ℝ) ^ (1 / 3 : ℝ) := by
  have count := Nat.cast_nonneg (α := ℝ) #(seenOn seen 2 z)
  rw [answerRoot, ← Real.rpow_natCast, ← Real.rpow_mul (Real.sqrt_nonneg _), Real.sqrt_eq_rpow,
    ← Real.rpow_mul count]
  norm_num

/-- `sum_min_level_le` for the cube roots. -/
lemma levels_of_fits (fits : FitsSeen seen left right out) (level : ℝ) (level_nonneg : 0 ≤ level) :
    1 * ∑ z, min (answerRoot seen z ^ 3) level ≤ ∑ j, min (unitRoot left right out j ^ 3) level := by
  simp only [answerRoot_cube, unitRoot_cube, one_mul]
  exact sum_min_level_le fits level_nonneg

/-- **What the seen pairs cost in weight decay**: at least `3 ∑ (n z) ^ (1/3)`, at any width, with the
number `n z` of seen pairs with the answer `z`. -/
theorem sum_seen_le_weightDecay (fits : FitsSeen seen left right out) :
    3 * ∑ z, (#(seenOn seen 2 z) : ℝ) ^ (1 / 3 : ℝ) ≤ weightDecay left right out := by
  refine le_trans ?_ (sum_unitRoot_sq_le left right out)
  simp only [← answerRoot_sq]
  exact mul_le_mul_of_nonneg_left ((one_mul _).symm.trans_le (sum_sq_le_of_levels
    (answerRoot_nonneg seen) (unitRoot_nonneg left right out) (levels_of_fits fits))) zero_le_three

/-- **With at most a tenth of each answer hidden no layer has less than `0.965` times the weight decay of
the clock**, which is `3 |G| ^ (4/3)`. -/
theorem card_mul_le_weightDecay (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G)
    (fits : FitsSeen seen left right out) :
    965 / 1000 * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) ≤ weightDecay left right out := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_nonneg : 0 ≤ (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) := Real.rpow_nonneg card_pos.le _
  have answer (z : G) : 965 / 1000 * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) ≤
      (#(seenOn seen 2 z) : ℝ) ^ (1 / 3 : ℝ) := by
    have count : (#(seenOn seen 2 z) : ℝ) + #(hiddenOn seen 2 z) = Fintype.card G := by
      exact_mod_cast card_seen_add_card_hidden seen 2 z
    have tenth : (10 : ℝ) * #(hiddenOn seen 2 z) ≤ Fintype.card G := by exact_mod_cast few z
    refine le_of_pow_le_pow_left₀ three_ne_zero (Real.rpow_nonneg (Nat.cast_nonneg _) _) ?_
    rw [mul_pow, rpow_third_cube card_pos.le, rpow_third_cube (Nat.cast_nonneg _)]
    norm_num
    linarith
  refine le_trans ?_ (sum_seen_le_weightDecay fits)
  have total := card_nsmul_le_sum univ _ _ fun z _ => answer z
  rw [card_univ, nsmul_eq_mul] at total
  rw [rpow_four_thirds card_pos]
  linarith

/-! The witness: modulo 11 the pair `(0, 0)` is hidden, and the layer is the clock. -/

example := sum_seen_le_weightDecay (seen := {((0 : ZMod 11), (0 : ZMod 11))}ᶜ)
  (fitsSeen_of_fitsLabels fitsLabels_clock _)

example := card_mul_le_weightDecay (few_hidden_eleven 2) (fitsSeen_of_fitsLabels fitsLabels_clock _)

end Transformer.TwoBases.HiddenPairs
