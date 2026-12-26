module

public import Transformer.TwoBases.HiddenPairs.DecayRoots

/-!
# With no more weight decay than the clock the cost is close to the least

Source: the argument for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*. The `cost` of `Defs` adds the
products of the three sizes of the units, and `Least` and `NearFewHidden` speak of it. Training counts the
squares of all weights. Few large units have little weight decay for their cost, so a bound on the weight
decay alone does not bound the cost. For a layer that fits the seen pairs it does.

`cost_le_of_decay`: let at most a tenth of each answer be hidden, `h` pairs in all, and let the weight
decay be at most `3 |G| ^ (4/3)`, that of the clock. **Then the cost is at most
`|G| ^ (3/2) + h² / (5 |G| ^ (3/2))`.** The clock has the cost `|G| ^ (3/2)`. `cost_le_of_near_decay` has a
little more for a little more weight decay and for a layer that does not quite fit.

The reason is in `DecayLevels`: a unit larger than those of the clock has to be paid for by the others.
What is left is of the second order in the hidden pairs, for to the first order the clock is at rest.
`DecayRoots` has the steps.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {seen : Finset (G × G)}

/-- **The cost of a layer with little more weight decay than the clock and a small misfit.** At most a
tenth of each answer is hidden, `#seenᶜ` pairs in all, and the weight decay is at most
`3 (|G| + extra) |G| ^ (1/3)`, which is that of the clock for `extra = 0`. -/
theorem cost_le_of_near_decay (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G)
    {extra more : ℝ} (extra_nonneg : 0 ≤ extra) (decay : weightDecay left right out ≤
      3 * ((Fintype.card G + extra) * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ)))
    (more_eq : more = extra + 10 / 9 * √(misfit seen left right out)) :
    cost left right out ≤ (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) + √(Fintype.card G) *
      ((#seenᶜ / Fintype.card G : ℝ) ^ 2 / 5 +
        more * (3 / 2 + 3 / 4 * (#seenᶜ / Fintype.card G + more))) := by
  have more_nonneg : 0 ≤ more := by rw [more_eq]; positivity
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_card_pos := Real.sqrt_pos.mpr card_pos
  set base : ℝ := √(Fintype.card G) ^ (1 / 3 : ℝ) with base_eq
  have base_pos : 0 < base := Real.rpow_pos_of_pos root_card_pos _
  have base_cube : base ^ 3 = √(Fintype.card G) := rpow_third_cube (Real.sqrt_nonneg _)
  have base_six : base ^ 6 = Fintype.card G := by
    rw [show base ^ 6 = (base ^ 3) ^ 2 by ring, base_cube, Real.sq_sqrt card_pos.le]
  have base_square : (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) = base ^ 2 := by
    rw [base_eq, ← Real.rpow_natCast, ← Real.rpow_mul (Real.sqrt_nonneg _), Real.sqrt_eq_rpow,
      ← Real.rpow_mul card_pos.le]
    norm_num
  set share : G → ℝ := fun z => #(hiddenOn seen 2 z) / Fintype.card G with share_eq
  have share_nonneg (z : G) : 0 ≤ share z := by positivity
  have share_le (z : G) : share z ≤ 1 / 10 := by
    rw [share_eq, div_le_div_iff₀ card_pos (by norm_num)]
    have : (10 : ℝ) * #(hiddenOn seen 2 z) ≤ Fintype.card G := by exact_mod_cast few z
    linarith
  have bounds (z : G) := roots_bounds base_pos.le (answerRoot_nonneg seen z) (share_nonneg z)
    (share_le z) (by
      have count : (#(seenOn seen 2 z) : ℝ) + #(hiddenOn seen 2 z) = Fintype.card G := by
        exact_mod_cast card_seen_add_card_hidden seen 2 z
      rw [show answerRoot seen z ^ 6 = (answerRoot seen z ^ 3) ^ 2 by ring, answerRoot_cube,
        Real.sq_sqrt (Nat.cast_nonneg _), base_six, share_eq, mul_sub, mul_div_cancel₀ _ card_pos.ne']
      linarith)
  set lost : ℝ := #seenᶜ / Fintype.card G with lost_eq
  have lost_sum : ∑ z, share z = lost := by
    rw [share_eq, ← sum_div, lost_eq]
    congr 1
    exact_mod_cast sum_card_hiddenOn seen 2
  set squares : ℝ := ∑ z, share z ^ 2 with squares_eq
  have squares_nonneg : 0 ≤ squares := sum_nonneg fun _ _ => sq_nonneg _
  have squares_le : squares ≤ lost ^ 2 := by
    rw [← lost_sum]
    exact sum_sq_le_sq_sum_of_nonneg fun z _ => share_nonneg z
  have squares_small : squares ≤ lost / 10 := by
    rw [← lost_sum, sum_div]
    exact sum_le_sum fun z _ => by nlinarith [share_nonneg z, share_le z]
  have lost_nonneg : 0 ≤ lost := by positivity
  have cubes_low : base ^ 3 * (Fintype.card G - lost / 2 - squares / 7) ≤
      ∑ z, answerRoot seen z ^ 3 := by
    refine le_of_eq_of_le ?_ (sum_le_sum fun z _ => (bounds z).1)
    rw [← mul_sum, sum_second_order, lost_sum]
  have cubes_high : ∑ z, answerRoot seen z ^ 3 ≤
      base ^ 3 * (Fintype.card G - lost / 2 - squares / 8) := by
    refine (sum_le_sum fun z _ => (bounds z).2.1).trans_eq ?_
    rw [← mul_sum, sum_second_order, lost_sum]
  have squares_low : base ^ 2 * (Fintype.card G - lost / 3 - squares / 8) ≤
      ∑ z, answerRoot seen z ^ 2 := by
    refine le_of_eq_of_le ?_ (sum_le_sum fun z _ => (bounds z).2.2)
    rw [← mul_sum, sum_second_order, lost_sum]
  have root_le (z : G) : answerRoot seen z ≤ base := by
    refine le_of_pow_le_pow_left₀ three_ne_zero base_pos.le ((bounds z).2.1.trans ?_)
    exact mul_le_of_le_one_right (by positivity) (by nlinarith [share_nonneg z])
  have budget : ∑ j, unitRoot left right out j ^ 2 ≤ base ^ 2 * (Fintype.card G + extra) := by
    have := sum_unitRoot_sq_le left right out
    rw [base_square] at decay
    linarith
  have part_nonneg := lostPart_nonneg seen left right out
  have part_mul : lostPart seen left right out * Fintype.card G = more - extra := by
    rw [lostPart, div_mul_cancel₀ _ card_pos.ne', more_eq]
    ring
  have cubes_lost : lostPart seen left right out * ∑ z, answerRoot seen z ^ 3 ≤
      base ^ 3 * (more - extra) := by
    refine (mul_le_mul_of_nonneg_left (cubes_high.trans (mul_le_mul_of_nonneg_left
      (show _ ≤ (Fintype.card G : ℝ) by linarith) (by positivity))) part_nonneg).trans_eq ?_
    rw [mul_left_comm, part_mul]
  have squares_lost : lostPart seen left right out * ∑ z, answerRoot seen z ^ 2 ≤
      base ^ 2 * (more - extra) := by
    refine (mul_le_mul_of_nonneg_left (sum_le_card_nsmul univ _ _ fun z _ =>
      pow_le_pow_left₀ (answerRoot_nonneg seen z) (root_le z) 2) part_nonneg).trans_eq ?_
    rw [card_univ, nsmul_eq_mul, ← mul_assoc, part_mul, mul_comm]
  have cubes_kept : 0 ≤ lostPart seen left right out * ∑ z, answerRoot seen z ^ 3 :=
    mul_nonneg part_nonneg (sum_nonneg fun z _ => pow_nonneg (answerRoot_nonneg seen z) 3)
  set stretch := lost / 2 + squares / 7 + more with stretch_eq
  have stretch_nonneg : 0 ≤ stretch := by positivity
  have unit_le (j : k) : unitRoot left right out j ≤ base * (1 + stretch / 2) := by
    refine le_of_sq_le_sq (le_of_mul_le_mul_left
      ((unitRoot_sq_le few base_pos root_le left right out j).trans ?_) base_pos) (by positivity)
    have scaled := mul_le_mul_of_nonneg_left budget base_pos.le
    have wide : base ^ 3 * (1 + stretch) ≤ base ^ 3 * (1 + stretch / 2) ^ 2 :=
      mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg stretch]) (by positivity)
    calc _ ≤ base ^ 3 * (1 + stretch) := by rw [stretch_eq]; linarith
      _ ≤ _ := wide.trans_eq (by ring)
  have excess := sum_cube_sub_le (top := base * (1 + stretch / 2)) (by positivity)
    (answerRoot_nonneg seen) (unitRoot_nonneg left right out)
    (fun z => (root_le z).trans (le_mul_of_one_le_right base_pos.le (by linarith))) unit_le
    (levels_of_misfit few left right out)
  rw [sum_unitRoot_cube] at excess
  have apart : ∑ j, unitRoot left right out j ^ 2 -
      (1 - lostPart seen left right out) * ∑ z, answerRoot seen z ^ 2 ≤
        base ^ 2 * (more + lost / 3 + squares / 8) := by linarith
  have final := mul_le_mul_of_nonneg_left (excess_bound lost_nonneg squares_nonneg squares_le
    squares_small more_nonneg) (pow_nonneg base_pos.le 3)
  have scaled := mul_le_mul_of_nonneg_left apart
    (show 0 ≤ 3 / 2 * (base * (1 + stretch / 2)) by positivity)
  rw [stretch_eq] at scaled excess
  rw [card_rpow_three_halves, ← base_cube]
  linarith

/-- **A layer that fits the seen pairs with no more weight decay than the clock costs hardly more than
the clock**: `h² / (5 |G| ^ (3/2))` more at most, for `h` hidden pairs in all and at most a tenth of each
answer. -/
theorem cost_le_of_decay (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G)
    (fits : FitsSeen seen left right out)
    (decay : weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) :
    cost left right out ≤ (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) +
      (#seenᶜ : ℝ) ^ 2 / (5 * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos := Real.sqrt_pos.mpr card_pos
  have bound := cost_le_of_near_decay few (seen := seen) le_rfl
    (by rwa [add_zero, ← rpow_four_thirds card_pos]) (more := 0) (by simp [misfit_eq_zero fits])
  refine bound.trans_eq ?_
  rw [zero_mul, add_zero, card_rpow_three_halves]
  congr 1
  have square := Real.sq_sqrt card_pos.le
  field_simp
  linear_combination (#seenᶜ : ℝ) ^ 2 * square

end Transformer.TwoBases.HiddenPairs
