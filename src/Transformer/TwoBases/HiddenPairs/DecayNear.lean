module

public import Transformer.TwoBases.HiddenPairs.DecayChange

/-!
# What an error at a hidden pair costs in weight decay and in errors of the seen pairs

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*, and the argument
for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units. `DecayLeast`
speaks of layers that fit the seen pairs exactly. This is the bound for any other layer.

`price_of_error`: **an error at a hidden pair is paid for by errors of the seen pairs or by weight decay
above that of the clock**, `3 |G| ^ (4/3)`. The conditions on the hidden set are those of `NearLeast`:
balanced weights on the seen pairs, a `Trade` for the hidden pair, and `spread + part · reach ≤ √2 - 1`. The
errors have to be small enough for the second order (`near`).

`DecayObjective` draws the conclusion for a layer that is trained with weight decay, with the arithmetic of
`wrong_le`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach part : ℝ} {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {pair : G × G}

/-- **What an error at a hidden pair costs**, for any layer: `best` is the candidate with the largest error
there. The seen pairs pay by their misfit, or the layer pays by weight decay above that of the clock. -/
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
