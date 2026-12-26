module

public import Transformer.TwoBases.HiddenPairs.Clock
public import Transformer.TwoBases.HiddenPairs.Margin
public import Transformer.TwoBases.HiddenPairs.NearLeast

/-!
# Near the least layer, and with a small decay

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units, carried from the least layer to layers near it. The conditions are those of `NearLeast`:
balanced weights on the seen pairs, a `Trade` for the hidden pair, and
`spread + part · reach ≤ √2 - 1`.

* `norm_error_le_of_fitsSeen`: **a layer that fits the seen pairs at the cost `|G| ^ (3/2) + more` has
  at the hidden pair, for every candidate, an error of at most `√|G| · more / part`.**
* `norm_error_le_of_decay`: **a layer for which half the misfit plus `decay` times the cost is no more
  than for the clock has there an error of at most `decay · |G| ^ (3/2) / part`.** The clock has the
  value `decay · |G| ^ (3/2)` (`objective_clock`), so this holds for every layer that is best for the
  sum of loss and decay.
* `lead_pos_of_norm_error_lt`: errors below `1/2` leave the right answer in front.

**What it promises.** The error at a hidden pair goes to `0` with the decay, in proportion to it, and
nothing of the hidden pair has to be told. **What it does not.** It does not say that training finds a
layer that is as good as the clock for this sum. The decay is on the products of the three sizes, and
not on their squares as Capri-Milli's. `NearFewHidden` has sets
of pairs that satisfy the conditions, and numbers.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach part : ℝ} {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {pair : G × G}

/-- **Near the least cost the hidden pair is nearly right**: a layer that fits the seen pairs. -/
theorem norm_error_le_of_fitsSeen (balanced : Balanced seen weight) (traded : Trade seen pair trade)
    (outside : pair ∉ seen) (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach)
    (part_nonneg : 0 ≤ part)
    (small : (spread + part * reach) ^ 2 + 2 * (spread + part * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) (fits : FitsSeen seen left right out)
    (candidate : G) : part * ‖error left right out pair.1 pair.2 candidate‖ ≤
      √(Fintype.card G) * (cost left right out - (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) := by
  have bound := mul_norm_error_le balanced traded outside spread_nonneg reach_nonneg part_nonneg small
    steady left right out (candidate - (pair.1 + pair.2))
  rw [misfit_eq_zero fits, Real.sqrt_zero, mul_zero, add_zero, add_sub_cancel] at bound
  rw [mul_sub, sqrt_mul_rpow]
  exact bound

/-- **With a small decay the hidden pair is nearly right**: a layer for which half the misfit of the
seen pairs plus `decay` times the cost is at most the value of the clock. -/
theorem norm_error_le_of_decay (balanced : Balanced seen weight) (traded : Trade seen pair trade)
    (outside : pair ∉ seen) (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach)
    (part_nonneg : 0 ≤ part)
    (small : (spread + part * reach) ^ 2 + 2 * (spread + part * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) {decay : ℝ} (decay_pos : 0 < decay)
    (objective : misfit seen left right out / 2 + decay * cost left right out ≤
      decay * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) (candidate : G) :
    part * ‖error left right out pair.1 pair.2 candidate‖ ≤
      decay * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have bound := mul_norm_error_le balanced traded outside spread_nonneg reach_nonneg part_nonneg small
    steady left right out (candidate - (pair.1 + pair.2))
  rw [add_sub_cancel] at bound
  refine bound.trans ?_
  have least := sqrt_mul_rpow (G := G)
  have misfit_root := Real.sq_sqrt (misfit_nonneg seen left right out)
  have two := Real.sq_sqrt (zero_le_two (α := ℝ))
  have card_root := Real.sq_sqrt card_pos.le
  have root_pos := Real.sqrt_pos.mpr card_pos
  generalize √(misfit seen left right out) = wrong at *
  generalize (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) = lowest at *
  generalize √(Fintype.card G : ℝ) = root at *
  rw [← misfit_root] at objective
  have lowest_eq : lowest = root ^ 3 := by
    refine mul_left_cancel₀ root_pos.ne' (least.trans ?_)
    rw [← card_root]
    ring
  rw [lowest_eq] at objective ⊢
  rw [← card_root]
  -- Half the misfit, less the cost it saves, is the square of `wrong - √2 · decay · root`.
  have square : 0 ≤ wrong ^ 2 - 2 * (√2 * decay * root * wrong) + 2 * decay ^ 2 * root ^ 2 :=
    (sq_nonneg (wrong - √2 * decay * root)).trans_eq
      (by linear_combination decay ^ 2 * root ^ 2 * two)
  refine le_of_mul_le_mul_left ?_ decay_pos
  have scaled := mul_le_mul_of_nonneg_left objective root_pos.le
  nlinarith [mul_nonneg root_pos.le square]

/-- The value of the clock: it has no misfit, and `decay` times the least cost. -/
theorem objective_clock (seen : Finset (G × G)) (decay : ℝ) :
    misfit seen (clockRead (G := G)) clockRead clockWrite / 2 +
      decay * cost (clockRead (G := G)) clockRead clockWrite =
        decay * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) := by
  rw [misfit_eq_zero (fitsSeen_of_fitsLabels fitsLabels_clock seen), zero_div, zero_add, cost_clock]

omit [Fintype G] in
/-- Errors below `1/2` leave the right answer in front. -/
theorem lead_pos_of_norm_error_lt {x y : G}
    (errors : ∀ candidate, ‖error left right out x y candidate‖ < 1 / 2) {candidate : G}
    (wrong : candidate ≠ x + y) : 0 < lead left right out x y candidate := by
  have right_part := neg_le_of_abs_le (Complex.abs_re_le_norm (error left right out x y (x + y)))
  have wrong_part := (Complex.re_le_norm _).trans (errors candidate).le
  have := errors (x + y)
  have := errors candidate
  have := Complex.re_le_norm (error left right out x y candidate)
  simp only [error, ite_true, wrong, ite_false, Complex.sub_re, Complex.one_re, Complex.zero_re] at *
  rw [lead, Complex.sub_re]
  linarith

end Transformer.TwoBases.HiddenPairs
