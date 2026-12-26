module

public import Transformer.TwoBases.HiddenPairs.LeastDecay

/-!
# A small coefficient on the ordinary weight decay

Source: the hidden pairs of `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden
pairs*, and the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units. `LeastDecay` speaks of layers that fit the seen pairs exactly. Training lowers a sum:
half the squared errors of the seen pairs plus `decay` times the squares of all weights. Every layer that
is best for this sum has at most the value of the clock, `decay · 3 |G| ^ (4/3)`.

* `weightDecay_ge_of_misfit`: the lower bound of `DecayCost` for a layer with a misfit.
* `sqrt_misfit_le`: so with a small `decay` such a layer has a small misfit.
* `norm_error_le_of_misfit`: and then its errors at a hidden pair are small.

`SmallWeightDecayRight` draws the conclusion about right answers. `DecayObjective` bounds the errors without a
condition on the number of hidden pairs, and covers the `500` of the runs.

**What it does not say.** That training gets the sum as low as the clock does. The loss is the sum of the
squared errors and not the cross-entropy, and the decay is in the loss and not taken off the weights as
AdamW does.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {k : Type*} [Fintype k] {left right out : k → G → ℂ} {pair : G × G} {decay target factor : ℝ}

/-- The value of the clock bounds the weight decay. -/
lemma weightDecay_le_of_objective (decay_pos : 0 < decay)
    (objective : misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ))) :
    weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) :=
  le_of_mul_le_mul_left (by linarith [misfit_nonneg seen left right out]) decay_pos

/-- **What the seen pairs cost in weight decay, for a layer with a misfit.** -/
theorem weightDecay_ge_of_misfit (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G)
    (left right out : k → G → ℂ) : 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) -
      3 * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) * (7 / 20 * (#seenᶜ / Fintype.card G) +
        10 / 9 * √(misfit seen left right out)) ≤ weightDecay left right out := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have cube := rpow_third_cube card_pos.le
  have root_pos := Real.rpow_pos_of_pos card_pos (1 / 3 : ℝ)
  rw [rpow_four_thirds card_pos]
  set root : ℝ := (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) with root_eq
  have square_eq (z : G) := answerRoot_sq seen z
  have answer (z : G) : root * (1 - 7 / 20 * (#(hiddenOn seen 2 z) / Fintype.card G)) ≤
      answerRoot seen z ^ 2 := by
    have count : (#(seenOn seen 2 z) : ℝ) = Fintype.card G * (1 - #(hiddenOn seen 2 z) /
        Fintype.card G) := by
      rw [mul_sub, mul_div_cancel₀ _ card_pos.ne', mul_one, eq_sub_iff_add_eq]
      exact_mod_cast card_seen_add_card_hidden seen 2 z
    have tenth : (#(hiddenOn seen 2 z) : ℝ) / Fintype.card G ≤ 1 / 10 := by
      rw [div_le_div_iff₀ card_pos (by norm_num)]
      have : (10 : ℝ) * #(hiddenOn seen 2 z) ≤ Fintype.card G := by exact_mod_cast few z
      linarith
    have share_nonneg : 0 ≤ (#(hiddenOn seen 2 z) : ℝ) / Fintype.card G := by positivity
    rw [square_eq]
    refine le_of_pow_le_pow_left₀ three_ne_zero (Real.rpow_nonneg (Nat.cast_nonneg _) _) ?_
    rw [rpow_third_cube (Nat.cast_nonneg _), mul_pow, cube, count]
    refine mul_le_mul_of_nonneg_left ?_ card_pos.le
    generalize (#(hiddenOn seen 2 z) : ℝ) / Fintype.card G = share at *
    nlinarith [pow_nonneg share_nonneg 3, mul_nonneg share_nonneg (sub_nonneg.mpr tenth)]
  have low : root * (Fintype.card G - 7 / 20 * (#seenᶜ / Fintype.card G)) ≤
      ∑ z, answerRoot seen z ^ 2 := by
    refine le_of_eq_of_le ?_ (sum_le_sum fun z _ => answer z)
    have total : ∑ z, (#(hiddenOn seen 2 z) : ℝ) = #seenᶜ := by
      exact_mod_cast sum_card_hiddenOn seen 2
    rw [← mul_sum, sum_sub_distrib, ← mul_sum, ← sum_div, total, sum_const, card_univ, nsmul_eq_mul,
      mul_one]
  have high : ∑ z, answerRoot seen z ^ 2 ≤ Fintype.card G * root := by
    refine (sum_le_card_nsmul univ _ root fun z _ => ?_).trans_eq (by rw [card_univ, nsmul_eq_mul])
    rw [square_eq, root_eq]
    refine Real.rpow_le_rpow (Nat.cast_nonneg _) (Nat.cast_le.mpr ?_) (by norm_num)
    exact (card_filter_le _ _).trans_eq (card_onLine 2 z)
  have levels := sum_sq_le_of_levels (answerRoot_nonneg seen) (unitRoot_nonneg left right out)
    (levels_of_misfit few left right out)
  have lost : lostPart seen left right out * ∑ z, answerRoot seen z ^ 2 ≤
      10 / 9 * √(misfit seen left right out) * root := by
    refine (mul_le_mul_of_nonneg_left high (lostPart_nonneg seen left right out)).trans_eq ?_
    rw [← mul_assoc, lostPart, div_mul_cancel₀ _ card_pos.ne']
  have units := sum_unitRoot_sq_le left right out
  linarith

/-- **A small `decay` leaves a small misfit**, for a layer that is no worse than the clock. -/
theorem sqrt_misfit_le (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G) (decay_pos : 0 < decay)
    (target_pos : 0 < target)
    (first : 20 / 3 * decay * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) ≤ target / 2)
    (second : 21 / 10 * decay * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) * (#seenᶜ / Fintype.card G) ≤
      target ^ 2 / 2)
    (objective : misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ))) :
    √(misfit seen left right out) ≤ target := by
  have bound := mul_le_mul_of_nonneg_left (weightDecay_ge_of_misfit few left right out) decay_pos.le
  have square := Real.sq_sqrt (misfit_nonneg seen left right out)
  have nonneg := Real.sqrt_nonneg (misfit seen left right out)
  by_contra! large
  generalize √(misfit seen left right out) = miss at *
  have linear := mul_le_mul_of_nonneg_right first nonneg
  nlinarith

/-- **The error at a hidden pair of a layer with a small misfit** and no more weight decay than the
clock. -/
theorem norm_error_le_of_misfit (factor_pos : 0 < factor)
    (few : ∀ z, 10 * #(hiddenOn seen 2 z) ≤ Fintype.card G) (outside : pair ∉ seen)
    (readable : Readable seen pair factor)
    (light : weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ))
    (small : √(misfit seen left right out) ≤ target) (candidate : G) :
    ‖error left right out pair.1 pair.2 candidate‖ ≤ factor * (√(Fintype.card G) *
      ((#seenᶜ / Fintype.card G : ℝ) ^ 2 / 5 + 10 / 9 * target *
        (3 / 2 + 3 / 4 * (#seenᶜ / Fintype.card G + 10 / 9 * target)) + √2 * target)) := by
  obtain ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg, steady, room⟩ :=
    readable
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos := Real.sqrt_pos.mpr card_pos
  have square := Real.mul_self_sqrt card_pos.le
  have bound := mul_norm_error_le balanced traded outside spread_nonneg reach_nonneg (by positivity)
    room steady left right out (candidate - (pair.1 + pair.2))
  rw [add_sub_cancel, div_mul_eq_mul_div, div_le_iff₀ factor_pos] at bound
  have price := cost_le_of_near_decay (extra := 0) few le_rfl
    (by rwa [add_zero, ← rpow_four_thirds card_pos]) (zero_add _).symm
  rw [card_rpow_three_halves] at price
  have nonneg := Real.sqrt_nonneg (misfit seen left right out)
  have target_nonneg := nonneg.trans small
  have share_nonneg : (0 : ℝ) ≤ #seenᶜ / Fintype.card G := by positivity
  refine le_of_mul_le_mul_left (bound.trans ?_) root_pos
  generalize (#seenᶜ : ℝ) / Fintype.card G = share at *
  have worse : 10 / 9 * √(misfit seen left right out) * (3 / 2 + 3 / 4 * (share + 10 / 9 *
      √(misfit seen left right out))) + √2 * √(misfit seen left right out) ≤
        10 / 9 * target * (3 / 2 + 3 / 4 * (share + 10 / 9 * target)) + √2 * target := by gcongr
  have scaled := mul_le_mul_of_nonneg_left price root_pos.le
  have wide := mul_le_mul_of_nonneg_left worse card_pos.le
  calc _ ≤ (Fintype.card G * (share ^ 2 / 5 + 10 / 9 * target *
        (3 / 2 + 3 / 4 * (share + 10 / 9 * target)) + √2 * target)) * factor := by
        refine mul_le_mul_of_nonneg_right ?_ factor_pos.le
        have expand (rest : ℝ) : √(Fintype.card G) * (√(Fintype.card G) * Fintype.card G +
            √(Fintype.card G) * rest) = Fintype.card G ^ 2 + Fintype.card G * rest := by
          linear_combination (Fintype.card G + rest) * square
        rw [expand] at scaled
        linarith
    _ = _ := by linear_combination -(share ^ 2 / 5 + 10 / 9 * target *
        (3 / 2 + 3 / 4 * (share + 10 / 9 * target)) + √2 * target) * factor * square

end Transformer.TwoBases.HiddenPairs
