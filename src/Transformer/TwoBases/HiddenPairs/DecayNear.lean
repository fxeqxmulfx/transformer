module

public import Transformer.TwoBases.HiddenPairs.DecayChange

/-!
# What an error at a hidden pair costs in weight decay and in errors of the seen pairs

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*, and the argument
for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units. `DecayLeast`
speaks of layers that fit the seen pairs exactly. This is the bound for any other layer.

* `price_of_error`: **a small error at a hidden pair is paid for by errors of the seen pairs or by weight decay
  above that of the clock**, `3 |G| ^ (4/3)`. The conditions on the hidden set are those of `NearLeast`:
  balanced weights on the seen pairs, a `Trade` for the hidden pair, and `spread + part · reach ≤ √2 - 1`.
* `min_error_le_of_fitsSeen`: for a layer that fits the seen pairs an error of any size at a hidden pair is
  paid for by weight decay above that of the clock.

**What it does not say.** `price_of_error` has a term of second order, and the error stands in it too. Let the
seen pairs be fitted exactly. Then the price is `2 wrong / |G|` for `wrong`, the error times `part`, and the
term gives back `5 wrong² / |G|`. So something is left to pay only when `wrong < 2 / 5`. From there on the
inequality says no more than `le_weightDecay_of_fitsSeen`. For a larger error it has to be used with a
smaller `part`, which it allows. `min_error_le_of_fitsSeen` does this, and `DecayObjective`, with the
arithmetic of `wrong_le`, for a layer that is trained with weight decay.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach part : ℝ} {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {pair : G × G}

/-- **What a small error at a hidden pair costs**, up to a term of second order. `best` is the candidate with
the largest error there. The seen pairs pay by their misfit, or the layer pays by weight decay above that of
the clock. The last term contains the error itself. With no misfit it is smaller than the price only while
`part` times the error is below `2 / 5`. For a larger error take a smaller `part`. -/
theorem price_of_error (balanced : Balanced seen weight) (traded : Trade seen pair trade)
    (outside : pair ∉ seen) (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach)
    (part_nonneg : 0 ≤ part)
    (small : (spread + part * reach) ^ 2 + 2 * (spread + part * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) (best : G)
    (largest : ∀ candidate, ‖error left right out pair.1 pair.2 candidate‖ ≤
      ‖error left right out pair.1 pair.2 best‖)
    (near : √2 * √(misfit seen left right out) +
      part * ‖error left right out pair.1 pair.2 best‖ / √(Fintype.card G) ≤ 1 / 5) :
    2 * (part * ‖error left right out pair.1 pair.2 best‖ / Fintype.card G) + 3 * Fintype.card G ≤
      weightDecay left right out / (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) +
        2 * (√2 * √(misfit seen left right out)) + 5 * (√2 * √(misfit seen left right out) +
          part * ‖error left right out pair.1 pair.2 best‖ / √(Fintype.card G)) ^ 2 := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos := Real.sqrt_pos.mpr card_pos
  obtain ⟨scale, scale_norm, scale_mul⟩ := exists_phase part_nonneg
    (error left right out pair.1 pair.2 best)
  have level : spread + ‖scale‖ * reach ≤ spread + part * reach := by gcongr
  have level_nonneg : 0 ≤ spread + ‖scale‖ * reach := by positivity
  have small_scale : (spread + ‖scale‖ * reach) ^ 2 + 2 * (spread + ‖scale‖ * reach) ≤ 1 := by
    nlinarith
  obtain ⟨change, table, size_le, trace_eq⟩ := exists_change balanced traded outside spread_nonneg
    reach_nonneg small_scale steady left right out (best - (pair.1 + pair.2))
  rw [add_sub_cancel, scale_mul] at trace_eq
  have rest := norm_seenPart_le balanced spread_nonneg reach_nonneg small_scale steady left right out
    (best - (pair.1 + pair.2))
  set top := ‖error left right out pair.1 pair.2 best‖ with top_eq
  set miss := √(misfit seen left right out) with miss_eq
  have top_nonneg : 0 ≤ top := norm_nonneg _
  have row : √(∑ candidate, ‖error left right out pair.1 pair.2 candidate‖ ^ 2) ≤
      √(Fintype.card G) * top := by
    refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
    refine (sum_le_card_nsmul univ _ _ fun candidate _ =>
      pow_le_pow_left₀ (norm_nonneg _) (largest candidate) 2).trans_eq ?_
    rw [card_univ, nsmul_eq_mul, mul_pow, Real.sq_sqrt card_pos.le]
  have size_scaled : √(frobeniusSq change) ≤
      Fintype.card G * (√2 * miss + part * top / √(Fintype.card G)) := by
    refine size_le.trans ?_
    calc _ ≤ √2 * Fintype.card G * miss + part * (√(Fintype.card G) * top) := by gcongr
      _ = Fintype.card G * (√2 * miss) + Fintype.card G / √(Fintype.card G) * (part * top) := by
        rw [Real.div_sqrt]
        ring
      _ = _ := by ring
  have near_nonneg : 0 ≤ √2 * miss + part * top / √(Fintype.card G) := by positivity
  have squares : frobeniusSq change / Fintype.card G ^ 2 ≤
      (√2 * miss + part * top / √(Fintype.card G)) ^ 2 := by
    have := pow_le_pow_left₀ (Real.sqrt_nonneg _) size_scaled 2
    rw [Real.sq_sqrt (frobeniusSq_nonneg change), mul_pow] at this
    exact (div_le_iff₀' (by positivity)).mpr this
  have paid := trace_le_weightDecay (left := left) (right := right) (out := out) (fun j =>
    size_disturbedMeeting_le balanced traded.toZeroSums spread_nonneg reach_nonneg small_scale steady
      (best - (pair.1 + pair.2)) (left j) (right j)) table (squares.trans (by nlinarith))
  have trace_low : part * top - √2 * Fintype.card G * miss ≤ change.trace.re := by
    rw [trace_eq, Complex.add_re, Complex.ofReal_re]
    have := neg_le_of_abs_le (Complex.abs_re_le_norm
      (seenPart seen weight trade scale left right out (best - (pair.1 + pair.2))))
    linarith
  have trace_scaled : part * top / Fintype.card G - √2 * miss ≤ change.trace.re / Fintype.card G := by
    rw [le_div_iff₀ card_pos, sub_mul, div_mul_cancel₀ _ card_pos.ne']
    linarith
  linarith

/-- **What an error at a hidden pair costs a layer that fits the seen pairs**: weight decay above that of the
clock. `|G| ^ (2/3)` times this excess is at least the smaller one of `1/5` and `part` times the error. So an
error of any size has a price, and the bound does not grow once `part` times the error is above `1/5`. It says
nothing when `part` is `0`. -/
theorem min_error_le_of_fitsSeen (balanced : Balanced seen weight) (traded : Trade seen pair trade)
    (outside : pair ∉ seen) (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach)
    (part_nonneg : 0 ≤ part)
    (small : (spread + part * reach) ^ 2 + 2 * (spread + part * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) (fits : FitsSeen seen left right out)
    (candidate : G) :
    min (1 / 5) (part * ‖error left right out pair.1 pair.2 candidate‖) ≤
      (Fintype.card G : ℝ) ^ (2 / 3 : ℝ) *
        (weightDecay left right out - 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) := by
  have card_ge : (1 : ℝ) ≤ Fintype.card G := Nat.one_le_cast.mpr Fintype.card_pos
  have card_pos : (0 : ℝ) < Fintype.card G := by linarith
  have root_ge : 1 ≤ √(Fintype.card G) := Real.one_le_sqrt.mpr card_ge
  have third_pos := Real.rpow_pos_of_pos card_pos (1 / 3 : ℝ)
  have power : (Fintype.card G : ℝ) ^ (2 / 3 : ℝ) = Fintype.card G / (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) := by
    rw [show (2 / 3 : ℝ) = 1 - 1 / 3 by norm_num, Real.rpow_sub card_pos, Real.rpow_one]
  obtain ⟨best, largest⟩ := Finite.exists_max fun candidate =>
    ‖error left right out pair.1 pair.2 candidate‖
  refine (min_le_min_left _ (mul_le_mul_of_nonneg_left (largest candidate) part_nonneg)).trans ?_
  set top := ‖error left right out pair.1 pair.2 best‖ with top_eq
  have top_nonneg : 0 ≤ top := norm_nonneg _
  -- A smaller part, at which the share of the error is the minimum.
  obtain ⟨less, less_nonneg, less_le, share⟩ :
      ∃ less, 0 ≤ less ∧ less ≤ part ∧ less * top = min (1 / 5) (part * top) := by
    by_cases tame : part * top ≤ 1 / 5
    · exact ⟨part, part_nonneg, le_rfl, (min_eq_right tame).symm⟩
    · rw [not_le] at tame
      have top_pos : 0 < top := pos_of_mul_pos_right (by linarith) part_nonneg
      exact ⟨1 / 5 / top, by positivity, (div_le_iff₀ top_pos).mpr tame.le, by
        rw [div_mul_cancel₀ _ top_pos.ne', min_eq_left tame.le]⟩
  have product_nonneg := mul_nonneg less_nonneg top_nonneg
  have product_le : less * top ≤ 1 / 5 := share.trans_le (min_le_left _ _)
  have none := misfit_eq_zero fits
  have paid := price_of_error (left := left) (right := right) (out := out) balanced traded outside
    spread_nonneg reach_nonneg less_nonneg (by
      have : less * reach ≤ part * reach := mul_le_mul_of_nonneg_right less_le reach_nonneg
      have := mul_nonneg less_nonneg reach_nonneg
      nlinarith) steady best largest (by
      rw [none, Real.sqrt_zero, mul_zero, zero_add]
      exact (div_le_self product_nonneg root_ge).trans product_le)
  rw [none, Real.sqrt_zero, mul_zero, mul_zero, zero_add, add_zero, div_pow, Real.sq_sqrt card_pos.le,
    ← top_eq] at paid
  have second : 5 * ((less * top) ^ 2 / Fintype.card G) ≤ less * top / Fintype.card G := by
    rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right (by nlinarith) card_pos.le
  rw [← share, power, rpow_four_thirds card_pos, div_mul_eq_mul_div, le_div_iff₀ third_pos]
  have scaled : less * top / Fintype.card G ≤
      weightDecay left right out / (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) - 3 * Fintype.card G := by linarith
  rw [div_le_iff₀ card_pos] at scaled
  have := mul_le_mul_of_nonneg_right scaled third_pos.le
  refine this.trans_eq ?_
  field_simp

/-- The arithmetic of `norm_error_le_of_objective` in `DecayObjective`: `rate` is the coefficient times
`|G| ^ (1/3)`, `wrong` the error times `part`, and `price` the weight decay over `|G| ^ (1/3)`. -/
lemma wrong_le {count rate miss wrong price : ℝ} (count_pos : 0 < count) (rate_pos : 0 < rate)
    (rate_small : 40 * rate ≤ 8 / 150) (wrong_nonneg : 0 ≤ wrong)
    (wrong_small : wrong ≤ 1 / 100) (objective : miss ^ 2 ≤ 4 * rate * (3 * count - price))
    (paid : 2 * (wrong / count) + 3 * count ≤ price + 2 * miss + 5 * (miss + wrong / √count) ^ 2) :
    wrong ≤ 9 / 4 * (count * rate) := by
  have share_square : (wrong / √count) ^ 2 = wrong ^ 2 / count := by
    rw [div_pow, Real.sq_sqrt count_pos.le]
  have spread : (miss + wrong / √count) ^ 2 ≤ 2 * miss ^ 2 + 2 * (wrong ^ 2 / count) := by
    rw [← share_square]
    nlinarith [sq_nonneg (miss - wrong / √count)]
  have tiny : wrong ^ 2 / count ≤ 1 / 100 * (wrong / count) := by
    rw [← mul_div_assoc]
    gcongr
    nlinarith
  have scaled := mul_le_mul_of_nonneg_left (paid.trans (add_le_add_right
    (mul_le_mul_of_nonneg_left spread (by norm_num : (0 : ℝ) ≤ 5)) _)) (by positivity : 0 ≤ 4 * rate)
  have tiny_scaled := mul_le_mul_of_nonneg_left tiny (by positivity : 0 ≤ 4 * rate)
  have large := mul_le_mul_of_nonneg_right rate_small (sq_nonneg miss)
  have bound : 19 / 10 * (wrong / count) ≤ 171 / 40 * rate := by
    refine le_of_mul_le_mul_left ?_ (by positivity : 0 < 4 * rate)
    nlinarith [sq_nonneg (142 / 150 * miss - 4 * rate)]
  rw [← mul_div_assoc, div_le_iff₀ count_pos] at bound
  linarith

end Transformer.TwoBases.HiddenPairs
