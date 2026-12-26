module

public import Transformer.TwoBases.HiddenPairs.Disturbed

/-!
# A unit paired with disturbed labels, in the three directions

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units, carried from the least layer to layers near it.

`norm_disturbed_le`: let the weights of the seen pairs be balanced. Let a multiple of a trade be laid on
the candidates `x + y + shift`. If the spread of the weights and that of the disturbance, measured in
the same direction, are together at most `√2 - 1`, a unit still gives at most `√|G|` times the product of
its three sizes.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum (norm_sum_star_mul_le)
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach : ℝ}

/-- In one of the three directions the weights are near `1` on every line, and the trade is small on
every line. -/
def SteadyTogether (spread reach : ℝ) (weight trade : G → G → ℝ) : Prop :=
  (∀ z, ∑ x, (weight x (z - x) - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G ∧
      ∑ x, trade x (z - x) ^ 2 ≤ reach ^ 2 * Fintype.card G) ∨
    (∀ y, ∑ x, (weight x y - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G ∧
      ∑ x, trade x y ^ 2 ≤ reach ^ 2 * Fintype.card G) ∨
    ∀ x, ∑ y, (weight x y - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G ∧
      ∑ y, trade x y ^ 2 ≤ reach ^ 2 * Fintype.card G

lemma ZeroSums.turned (zero : ZeroSums trade) : ZeroSums (HiddenPairs.turned trade) where
  row x := (Equiv.sum_comp ((Equiv.addLeft x).trans (Equiv.neg G)) (trade x)).trans (zero.row x)
  column y := by
    rw [← zero.answer (-y)]
    exact sum_congr rfl fun x _ => by rw [HiddenPairs.turned, neg_add']; congr 1; abel
  answer z := by
    rw [← zero.column (-z)]
    exact sum_congr rfl fun x _ => by rw [HiddenPairs.turned, add_sub_cancel]

lemma ZeroSums.swap (zero : ZeroSums trade) : ZeroSums fun x y => trade y x where
  row := zero.column
  column := zero.row
  answer z := by
    rw [← zero.answer z, ← Equiv.sum_comp (Equiv.subLeft z)]
    exact sum_congr rfl fun x _ => by simp

/-- The bound along the answers, with the second input and the output moved. -/
theorem norm_disturbed_le_of_answers (balanced : Balanced seen weight) (zero : ZeroSums trade)
    (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach) {scale : ℂ}
    (small : (spread + ‖scale‖ * reach) ^ 2 + 2 * (spread + ‖scale‖ * reach) ≤ 1)
    (steady : ∀ z, ∑ x, (weight x (z - x) - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G)
    (short : ∀ z, ∑ x, trade x (z - x) ^ 2 ≤ reach ^ 2 * Fintype.card G)
    (left right out : G → ℂ) (first second : G) :
    ‖weightedPairing weight left right out + scale * weightedPairing trade left
        (fun y => right (y + first)) fun z => out (z + second)‖ ≤
      √(Fintype.card G) * (size left * size right * size out) := by
  set disturbed : G → ℂ := fun z => weightedMeeting weight left right z +
    scale * weightedMeeting trade left (fun y => right (y + first)) (z + -second) with disturbed_eq
  have square := size_sq_disturbed_le balanced zero spread_nonneg reach_nonneg steady short left right
    scale first (-second)
  have loss := mul_nonneg (show 0 ≤ 1 - 2 * (spread + ‖scale‖ * reach) -
    (spread + ‖scale‖ * reach) ^ 2 by linarith) (gap_nonneg left right)
  have left_nonneg := zero_le_size left
  have right_nonneg := zero_le_size right
  have bound : size disturbed ≤ √(Fintype.card G) * (size left * size right) := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), mul_pow]
    linarith
  have sorted : weightedPairing weight left right out + scale * weightedPairing trade left
      (fun y => right (y + first)) (fun z => out (z + second)) = ∑ z, disturbed z * out z := by
    have moved : weightedPairing trade left (fun y => right (y + first)) (fun z => out (z + second)) =
        ∑ z, weightedMeeting trade left (fun y => right (y + first)) (z + -second) * out z := by
      rw [weightedPairing_eq, ← Equiv.sum_comp (Equiv.addRight (-second))]
      simp only [Equiv.coe_addRight, neg_add_cancel_right]
    rw [weightedPairing_eq, moved, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun z _ => ?_
    rw [disturbed_eq]
    ring
  have product := norm_sum_star_mul_le univ (fun z => star (disturbed z)) out
  simp only [star_star, norm_star] at product
  calc _ ≤ size disturbed * size out := by rw [sorted]; exact product
    _ ≤ √(Fintype.card G) * (size left * size right) * size out :=
        mul_le_mul_of_nonneg_right bound (zero_le_size out)
    _ = _ := by ring

/-- **A small trade does not move the bound of a unit**: with balanced weights and a trade that are
steady together, and `spread + ‖scale‖ · reach ≤ √2 - 1`. The trade is laid on the candidates
`x + y + shift`. -/
theorem norm_disturbed_le (balanced : Balanced seen weight) (zero : ZeroSums trade)
    (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach) {scale : ℂ}
    (small : (spread + ‖scale‖ * reach) ^ 2 + 2 * (spread + ‖scale‖ * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) (left right out : G → ℂ) (shift : G) :
    ‖weightedPairing weight left right out +
        scale * weightedPairing trade left right fun z => out (z + shift)‖ ≤
      √(Fintype.card G) * (size left * size right * size out) := by
  have columns {weight trade : G → G → ℝ} (balanced : Balanced univ weight) (zero : ZeroSums trade)
      (steady : ∀ y, ∑ x, (weight x y - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G)
      (short : ∀ y, ∑ x, trade x y ^ 2 ≤ reach ^ 2 * Fintype.card G) (left right : G → ℂ) :
      ‖weightedPairing weight left right out +
          scale * weightedPairing trade left right fun z => out (z + shift)‖ ≤
        √(Fintype.card G) * (size left * size right * size out) := by
    have bound := norm_disturbed_le_of_answers balanced.turned zero.turned spread_nonneg reach_nonneg
      small (steady_turned steady) (fun z => by simpa only [turned, add_sub_cancel] using short (-z))
      left (fun x => out (-x)) (fun x => right (-x)) (-shift) 0
    have moved : (fun y => out (-(y + -shift))) = fun y => out (-y + shift) :=
      funext fun y => by rw [neg_add, neg_neg]
    have last := weightedPairing_turned trade left right fun z => out (z + shift)
    simp only [add_zero] at bound
    rw [moved, last, weightedPairing_turned, size_neg, size_neg] at bound
    exact bound.trans_eq (by ring)
  rcases steady with answers | steady_columns | rows
  · have bound := norm_disturbed_le_of_answers balanced zero spread_nonneg reach_nonneg small
      (fun z => (answers z).1) (fun z => (answers z).2) left right out 0 shift
    simpa only [add_zero] using bound
  · exact columns balanced.swap.swap zero (fun y => (steady_columns y).1)
      (fun y => (steady_columns y).2) left right
  · have bound := columns balanced.swap zero.swap (fun x => (rows x).1) (fun x => (rows x).2) right left
    rw [weightedPairing_swap weight, weightedPairing_swap trade] at bound
    exact bound.trans_eq (by ring)

/-! The witness, with every pair seen and nothing traded. -/

example (left right out : ZMod 5 → ℂ) := norm_disturbed_le (G := ZMod 5) (spread := 0) (reach := 0)
  (scale := 1) balanced_one zeroSums_zero le_rfl le_rfl (by norm_num) (.inl fun _ => by simp)
  left right out 2

end Transformer.TwoBases.HiddenPairs
