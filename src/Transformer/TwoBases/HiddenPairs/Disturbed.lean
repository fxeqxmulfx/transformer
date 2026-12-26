module

public import Transformer.TwoBases.HiddenPairs.Direction

/-!
# The bound of a unit with a disturbance added

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units, carried from the least layer to layers near it.

`Direction` bounds a unit paired with the labels of the seen pairs. Here a second table is added, a
small multiple of a `trade`: numbers for the pairs that add up to `0` on every row, every column and
every answer, laid not on the right candidate `x + y` but on `x + y + shift`.

`size_sq_disturbed_le` bounds what a unit gives at each answer. `DisturbedPairing` concludes that **the
bound stays the same** as long as the spread of the weights and that of the disturbance together are at
most `√2 - 1`.

A wave gives nothing with a trade, whatever the shift. A unit near a wave gives so little that the
loss of `size_sq_weighted_le` pays for it. `NearLeast` reads the scores of a hidden pair with such a
disturbance.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum (norm_sum_star_mul_le)
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach : ℝ}

/-- Numbers for the pairs that add up to `0` on every row, every column and every answer. -/
structure ZeroSums (trade : G → G → ℝ) : Prop where
  /-- The pairs with the first input `x`. -/
  row : ∀ x, ∑ y, trade x y = 0
  /-- The pairs with the second input `y`. -/
  column : ∀ y, ∑ x, trade x y = 0
  /-- The pairs with the answer `z`. -/
  answer : ∀ z, ∑ x, trade x (z - x) = 0

omit [AddCommGroup G] in
/-- The squared size of a sum of two functions. -/
lemma size_sq_add (main added : G → ℂ) : size (fun z => main z + added z) ^ 2 =
    size main ^ 2 + 2 * (∑ z, star (main z) * added z).re + size added ^ 2 := by
  simp only [size_sq_eq_sum, Complex.re_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun z _ => ?_
  rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq,
    Complex.normSq_add, ← Complex.conj_re, map_mul, Complex.conj_conj, Complex.star_def]
  ring

omit [AddCommGroup G] in
lemma size_scaled (scale : ℂ) (function : G → ℂ) (move : G ≃ G) :
    size (fun z => scale * function (move z)) = ‖scale‖ * size function := by
  rw [← size_comp_equiv function move, size, size]
  simp only [norm_mul, mul_pow, ← mul_sum]
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (norm_nonneg _)]

lemma meeting_moved (left right : G → ℂ) (shift z : G) :
    meeting left (fun y => right (y + shift)) z = meeting left right (z + shift) :=
  sum_congr rfl fun x _ => by dsimp only; rw [sub_add_eq_add_sub]

lemma gap_moved (left right : G → ℂ) (shift : G) :
    gap left (fun y => right (y + shift)) = gap left right := by
  have first : size (fun y => right (y + shift)) = size right :=
    size_comp_equiv right (Equiv.addRight shift)
  have second : size (meeting left fun y => right (y + shift)) = size (meeting left right) := by
    rw [funext (meeting_moved left right shift)]
    exact size_comp_equiv (meeting left right) (Equiv.addRight shift)
  rw [gap, gap, first, second]

/-- **The squared size of a disturbed meeting**: at most what the sizes allow, less a multiple of the
gap, and the two spreads add up. -/
theorem size_sq_disturbed_le (balanced : Balanced seen weight) (zero : ZeroSums trade)
    (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach)
    (steady : ∀ z, ∑ x, (weight x (z - x) - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G)
    (short : ∀ z, ∑ x, trade x (z - x) ^ 2 ≤ reach ^ 2 * Fintype.card G) (left right : G → ℂ)
    (scale : ℂ) (first second : G) :
    size (fun z => weightedMeeting weight left right z +
        scale * weightedMeeting trade left (fun y => right (y + first)) (z + second)) ^ 2 ≤
      Fintype.card G * (size left ^ 2 * size right ^ 2) -
        (1 - 2 * (spread + ‖scale‖ * reach) - (spread + ‖scale‖ * reach) ^ 2) * gap left right := by
  set deviation : G → G → ℝ := fun x y => weight x y - 1 with deviation_eq
  have row_zero (x : G) : ∑ y, deviation x y = 0 := by
    simp [deviation_eq, sum_sub_distrib, balanced.row]
  have column_zero (y : G) : ∑ x, deviation x y = 0 := by
    simp [deviation_eq, sum_sub_distrib, balanced.column]
  have answer_zero (z : G) : ∑ x, deviation x (z - x) = 0 := by
    simp [deviation_eq, sum_sub_distrib, balanced.answer]
  have gap_same := gap_moved left right first
  set moved : G → ℂ := fun y => right (y + first) with moved_eq
  set old := weightedMeeting deviation left right with old_eq
  set new : G → ℂ := fun z => scale * weightedMeeting trade left moved (z + second) with new_eq
  have gap_nonneg := gap_nonneg left right
  have root := Real.sq_sqrt gap_nonneg
  have old_size : size old ≤ spread * √(gap left right) := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, root]
    exact size_sq_weightedMeeting_le answer_zero steady left right
  have new_size : size new ≤ ‖scale‖ * reach * √(gap left right) := by
    rw [show size new = _ from size_scaled scale _ (Equiv.addRight second), mul_assoc]
    refine mul_le_mul_of_nonneg_left (le_of_sq_le_sq ?_ (by positivity)) (norm_nonneg _)
    rw [mul_pow, root, ← gap_same]
    exact size_sq_weightedMeeting_le zero.answer short left moved
  have both_size : size (fun z => old z + new z) ^ 2 ≤
      ((spread + ‖scale‖ * reach) * √(gap left right)) ^ 2 := by
    have cross : (∑ z, star (old z) * new z).re ≤ size old * size new :=
      (Complex.re_le_norm _).trans (norm_sum_star_mul_le univ old new)
    have := zero_le_size old
    have := zero_le_size new
    rw [size_sq_add]
    calc _ ≤ (size old + size new) ^ 2 := by linarith
      _ ≤ _ := pow_le_pow_left₀ (by positivity) (by linarith) 2
  have old_cross := norm_cross_le row_zero column_zero answer_zero spread_nonneg steady left right
  have new_cross : ‖∑ z, star (meeting left right z) * new z‖ ≤
      ‖scale‖ * (reach * gap left right) := by
    have bound := norm_cross_shift_le zero.row zero.column zero.answer reach_nonneg short left moved
      (-first - second)
    rw [gap_same, ← Equiv.sum_comp (Equiv.addRight second)] at bound
    have same : ∑ z, star (meeting left right z) * new z = scale * ∑ z,
        star (meeting left moved (z + second + (-first - second))) *
          weightedMeeting trade left moved (z + second) := by
      rw [mul_sum]
      refine sum_congr rfl fun z _ => ?_
      rw [moved_eq, meeting_moved, show z + second + (-first - second) + first = z by abel]
      ring
    rw [same, norm_mul]
    exact mul_le_mul_of_nonneg_left bound (norm_nonneg _)
  have split : (fun z => weightedMeeting weight left right z + new z) =
      fun z => meeting left right z + (old z + new z) := by
    funext z
    rw [← add_assoc]
    congr 1
    simp only [old_eq, weightedMeeting, meeting, deviation_eq, ← sum_add_distrib]
    exact sum_congr rfl fun x _ => by push_cast; ring
  have cross : (∑ z, star (meeting left right z) * (old z + new z)).re ≤
      (spread + ‖scale‖ * reach) * gap left right := by
    simp only [mul_add, sum_add_distrib, Complex.add_re]
    linarith [(Complex.re_le_norm _).trans old_cross, (Complex.re_le_norm _).trans new_cross]
  rw [split, size_sq_add]
  rw [mul_pow, root] at both_size
  rw [show size (meeting left right) ^ 2 =
    Fintype.card G * (size left ^ 2 * size right ^ 2) - gap left right by rw [gap]; ring]
  linarith

/-! The witnesses, with every pair seen and nothing traded. `FewTrades` has trades for hidden pairs. -/

lemma zeroSums_zero : ZeroSums (G := G) fun _ _ => 0 where
  row _ := sum_const_zero
  column _ := sum_const_zero
  answer _ := sum_const_zero

example (left right : ZMod 5 → ℂ) := size_sq_disturbed_le (G := ZMod 5) balanced_one zeroSums_zero
  le_rfl le_rfl (by simp) (by simp) left right 1 2 3

end Transformer.TwoBases.HiddenPairs
