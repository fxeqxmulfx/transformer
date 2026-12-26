module

public import Transformer.TwoBases.HiddenPairs.Trade

/-!
# The error at a hidden pair, from the cost and the misfit

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units. `Least` speaks of the least layer alone, and training ends near one at best. Let the
seen pairs carry balanced weights, let a hidden pair have a `Trade`, and let the two be steady together
with `spread + part · reach ≤ √2 - 1`.

`mul_norm_error_le`: for every layer whatever and every candidate, `part` times the error at the hidden
pair is at most what the cost is above the least, times `√|G|`, and `√2 |G|` times the root of the
misfit of the seen pairs. `SmallDecay` draws the conclusions for a layer that fits and for a small
decay.

The proof lays the trade on the labels with a phase that makes the error count in full. The units
then give `|G|² + part · error` and errors of seen pairs, and `norm_disturbed_le` bounds what they give
by `√|G|` times the cost.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach part : ℝ} {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {pair : G × G}

/-- Numbers of the seen pairs with their errors, one candidate for each pair: Cauchy–Schwarz. -/
lemma norm_sum_mul_error_le (numbers : G → G → ℝ) (seen : Finset (G × G)) (left right out : k → G → ℂ)
    (candidate : G × G → G) {bound : ℝ} (bound_nonneg : 0 ≤ bound)
    (squares : ∑ index : G × G, numbers index.1 index.2 ^ 2 ≤ bound ^ 2) :
    ‖∑ index ∈ seen, (numbers index.1 index.2 : ℂ) *
      error left right out index.1 index.2 (candidate index)‖ ≤
        bound * √(misfit seen left right out) := by
  refine (norm_sum_le _ _).trans ?_
  simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs]
  refine (Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans ?_
  refine mul_le_mul ?_ (Real.sqrt_le_sqrt (sum_le_sum fun index _ => ?_)) (Real.sqrt_nonneg _)
    bound_nonneg
  · simp only [sq_abs]
    refine Real.sqrt_le_iff.mpr ⟨bound_nonneg, le_trans ?_ squares⟩
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => sq_nonneg _
  · exact single_le_sum (f := fun z => ‖error left right out index.1 index.2 z‖ ^ 2)
      (fun _ _ => sq_nonneg _) (mem_univ (candidate index))

omit [DecidableEq G] in
/-- What holds on every line of a direction, added up over the lines. -/
lemma sum_sq_le_of_steadyTogether (balanced : Balanced seen weight)
    (steady : SteadyTogether spread reach weight trade) :
    ∑ index : G × G, weight index.1 index.2 ^ 2 ≤ (1 + spread ^ 2) * Fintype.card G ^ 2 ∧
      ∑ index : G × G, trade index.1 index.2 ^ 2 ≤ reach ^ 2 * Fintype.card G ^ 2 := by
  classical
  have lines (direction : Fin 3) {function : G × G → ℝ} {bound : ℝ}
      (small : ∀ line, ∑ index ∈ onLine direction line, function index ≤ bound * Fintype.card G) :
      ∑ index, function index ≤ bound * Fintype.card G ^ 2 := by
    rw [← sum_lines direction]
    refine (sum_le_card_nsmul univ _ _ fun line _ => small line).trans_eq ?_
    rw [card_univ, nsmul_eq_mul]
    ring
  have weights (near : ∑ index : G × G, (weight index.1 index.2 - 1) ^ 2 ≤
      spread ^ 2 * Fintype.card G ^ 2) :
      ∑ index : G × G, weight index.1 index.2 ^ 2 ≤ (1 + spread ^ 2) * Fintype.card G ^ 2 := by
    have total : ∑ index : G × G, weight index.1 index.2 = (Fintype.card G : ℝ) ^ 2 := by
      rw [Fintype.sum_prod_type]
      exact balanced.sum
    have expand : ∑ index : G × G, (weight index.1 index.2 - 1) ^ 2 =
        ∑ index : G × G, weight index.1 index.2 ^ 2 - (Fintype.card G : ℝ) ^ 2 := by
      simp only [sub_sq, sum_add_distrib, sum_sub_distrib, mul_one, one_pow, ← mul_sum, total,
        sum_const, card_univ, Fintype.card_prod, nsmul_eq_mul]
      push_cast
      ring
    linarith
  rcases steady with answers | columns | rows
  · exact ⟨weights (lines 2 fun z => (sum_onLine_two _ z).trans_le (answers z).1),
      lines 2 fun z => (sum_onLine_two _ z).trans_le (answers z).2⟩
  · exact ⟨weights (lines 1 fun y => (sum_onLine_one _ y).trans_le (columns y).1),
      lines 1 fun y => (sum_onLine_one _ y).trans_le (columns y).2⟩
  · exact ⟨weights (lines 0 fun x => (sum_onLine_zero _ x).trans_le (rows x).1),
      lines 0 fun x => (sum_onLine_zero _ x).trans_le (rows x).2⟩

omit [AddCommGroup G] [Fintype G] [DecidableEq G] in
/-- A multiple of at most the size `part` that turns a number to the positive reals. -/
lemma exists_phase (part_nonneg : 0 ≤ part) (wrong : ℂ) :
    ∃ scale : ℂ, ‖scale‖ ≤ part ∧ scale * wrong = (part * ‖wrong‖ : ℝ) := by
  by_cases zero : wrong = 0
  · exact ⟨0, by simpa using part_nonneg, by simp [zero]⟩
  · have norm_ne : (‖wrong‖ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (norm_ne_zero_iff.mpr zero)
    refine ⟨part * (conj wrong / ‖wrong‖), ?_, ?_⟩
    · rw [norm_mul, norm_div, RCLike.norm_conj, Complex.norm_real, Complex.norm_real, norm_norm,
        div_self (norm_ne_zero_iff.mpr zero), mul_one, Real.norm_of_nonneg part_nonneg]
    · rw [mul_assoc, div_mul_eq_mul_div, Complex.conj_mul']
      push_cast
      field_simp

/-- What the errors of the seen pairs add to the disturbed sum. -/
lemma norm_seenPart_le (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (reach_nonneg : 0 ≤ reach) {scale : ℂ}
    (small : (spread + ‖scale‖ * reach) ^ 2 + 2 * (spread + ‖scale‖ * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) (left right out : k → G → ℂ) (shift : G) :
    ‖seenPart seen weight trade scale left right out shift‖ ≤
      √2 * Fintype.card G * √(misfit seen left right out) := by
  have card_nonneg : (0 : ℝ) ≤ Fintype.card G := Nat.cast_nonneg _
  obtain ⟨weights, trades⟩ := sum_sq_le_of_steadyTogether balanced steady
  have first := norm_sum_mul_error_le weight seen left right out (fun index => index.1 + index.2)
    (bound := (1 + spread) * Fintype.card G) (by positivity) (weights.trans (by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right (by nlinarith) (sq_nonneg _)))
  have second := norm_sum_mul_error_le trade seen left right out
    (fun index => index.1 + index.2 + shift) (bound := reach * Fintype.card G) (by positivity)
    (trades.trans_eq (mul_pow _ _ _).symm)
  have root : 1 + (spread + ‖scale‖ * reach) ≤ √2 := Real.le_sqrt_of_sq_le (by linarith)
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul]
  calc _ ≤ (1 + spread) * Fintype.card G * √(misfit seen left right out) +
        ‖scale‖ * (reach * Fintype.card G * √(misfit seen left right out)) := by gcongr
    _ = (1 + (spread + ‖scale‖ * reach)) * Fintype.card G * √(misfit seen left right out) := by
        ring
    _ ≤ _ := by gcongr

/-- **The error at a hidden pair, from the cost and the misfit.** -/
theorem mul_norm_error_le (balanced : Balanced seen weight) (traded : Trade seen pair trade)
    (outside : pair ∉ seen) (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach)
    (part_nonneg : 0 ≤ part)
    (small : (spread + part * reach) ^ 2 + 2 * (spread + part * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) (left right out : k → G → ℂ) (shift : G) :
    part * ‖error left right out pair.1 pair.2 (pair.1 + pair.2 + shift)‖ ≤
      √(Fintype.card G) * cost left right out - Fintype.card G ^ 2 +
        √2 * Fintype.card G * √(misfit seen left right out) := by
  set wrong := error left right out pair.1 pair.2 (pair.1 + pair.2 + shift)
  obtain ⟨scale, scale_norm, scale_mul⟩ := exists_phase part_nonneg wrong
  have level : spread + ‖scale‖ * reach ≤ spread + part * reach := by gcongr
  have level_nonneg : 0 ≤ spread + ‖scale‖ * reach := by positivity
  have small_scale : (spread + ‖scale‖ * reach) ^ 2 + 2 * (spread + ‖scale‖ * reach) ≤ 1 := by
    nlinarith
  have units := norm_sum_le univ fun j => weightedPairing weight (left j) (right j) (out j) +
    scale * weightedPairing trade (left j) (right j) fun z => out j (z + shift)
  rw [sum_disturbed balanced traded outside, scale_mul] at units
  have above : ∑ j, ‖weightedPairing weight (left j) (right j) (out j) +
      scale * weightedPairing trade (left j) (right j) fun z => out j (z + shift)‖ ≤
        √(Fintype.card G) * cost left right out := by
    rw [cost, mul_sum]
    exact sum_le_sum fun j _ => norm_disturbed_le balanced traded.toZeroSums spread_nonneg
      reach_nonneg small_scale steady _ _ _ _
  have rest := norm_seenPart_le balanced spread_nonneg reach_nonneg small_scale steady left right out
    shift
  have main : (Fintype.card G : ℝ) ^ 2 + part * ‖wrong‖ ≤
      ‖(Fintype.card G : ℂ) ^ 2 + (part * ‖wrong‖ : ℝ)‖ := by
    refine le_of_eq_of_le ?_ (Complex.re_le_norm _)
    rw [Complex.add_re, Complex.ofReal_re, ← Complex.ofReal_natCast, ← Complex.ofReal_pow,
      Complex.ofReal_re]
  have triangle := norm_sub_le ((Fintype.card G : ℂ) ^ 2 + (part * ‖wrong‖ : ℝ) +
    seenPart seen weight trade scale left right out shift)
      (seenPart seen weight trade scale left right out shift)
  rw [add_sub_cancel_right] at triangle
  linarith

end Transformer.TwoBases.HiddenPairs
