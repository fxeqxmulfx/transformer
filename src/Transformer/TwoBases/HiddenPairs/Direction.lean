module

public import Transformer.TwoBases.HiddenPairs.Pairing

/-!
# The bound of the pairing in all three directions, and the units that attain it

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units.
The pairing of a unit with the labels treats `x`, `c` and the answer alike, up to a sign: with
`c' = -(x + c)` in place of `c` the answers become the columns. So it is enough that the weights are
steady in one of the three directions.

* `norm_weightedPairing_le`: with balanced and steady weights and `spread² + 2 spread ≤ 1` no unit
  pairs with the seen labels to more than `√|G|` times the product of its sizes.
* `exists_character_of_weightedPairing_eq`: with `spread² + 2 spread < 1` a unit that attains the
  bound, none of its functions zero, is a single character: `left` and `right` are multiples of it
  and `out` of its conjugate.

`spread² + 2 spread ≤ 1` means `spread ≤ √2 - 1`, so `spread² ≤ 0.1715`. A line with `h` hidden pairs
has at least `h |G| / (|G| - h)` for the sum of the squared distances, so the condition asks that
`h ≤ 0.146 |G|` pairs are hidden on each line of one direction.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {seen : Finset (G × G)}
  {weight : G → G → ℝ} {spread : ℝ}

/-- Along the answers: a unit that attains the bound meets the weighted labels as it meets the plain
ones. -/
lemma weightedPairing_eq_unitPairing_of_answers (balanced : Balanced seen weight)
    (spread_nonneg : 0 ≤ spread) (small : spread ^ 2 + 2 * spread < 1)
    (steady : ∀ z, ∑ x, (weight x (z - x) - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G)
    {left right out : G → ℂ} (out_ne : out ≠ 0)
    (attained : √(Fintype.card G) * (size left * size right * size out) ≤
      ‖weightedPairing weight left right out‖) :
    weightedPairing weight left right out = unitPairing left right out := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have out_pos : 0 < size out := (zero_le_size out).lt_of_ne (size_ne_zero.mpr out_ne).symm
  have large : √(Fintype.card G) * (size left * size right) ≤
      size (weightedMeeting weight left right) := by
    refine le_of_mul_le_mul_right ?_ out_pos
    calc _ = √(Fintype.card G) * (size left * size right * size out) := by ring
      _ ≤ _ := attained.trans (norm_weightedPairing_le_size weight left right out)
  have left_nonneg := zero_le_size left
  have right_nonneg := zero_le_size right
  have square := pow_le_pow_left₀ (by positivity) large 2
  rw [mul_pow, Real.sq_sqrt card_pos.le, mul_pow] at square
  have none : gap left right = 0 := by
    have below := size_sq_weighted_le balanced spread_nonneg steady left right
    have factor : 0 < 1 - 2 * spread - spread ^ 2 := by linarith
    exact le_antisymm (nonpos_of_mul_nonpos_right (by linarith) factor) (gap_nonneg left right)
  have constant (z x : G) :
      left x * right (z - x) = meeting left right z / Fintype.card G := by
    rw [gap_eq, sum_eq_zero_iff_of_nonneg fun _ _ => by positivity] at none
    have at_answer := (mul_eq_zero.mp (none z (mem_univ z))).resolve_left card_pos.ne'
    rw [sum_eq_zero_iff_of_nonneg fun _ _ => by positivity] at at_answer
    exact sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp (at_answer x (mem_univ x))))
  rw [weightedPairing_eq, unitPairing_eq]
  refine sum_congr rfl fun z _ => ?_
  have total : ∑ x, (weight x (z - x) : ℂ) = Fintype.card G := by
    exact_mod_cast balanced.answer z
  rw [weightedMeeting, sum_congr rfl fun x _ => by rw [constant z x], ← sum_mul, total,
    mul_div_cancel₀ _ card_complex_ne_zero]

/-! ## The other two directions -/

/-- The weights with the second input and the answer in each other's place. -/
def turned (weight : G → G → ℝ) (x y : G) : ℝ := weight x (-(x + y))

lemma Balanced.turned (balanced : Balanced seen weight) :
    Balanced univ (HiddenPairs.turned weight) where
  hidden _ _ outside := absurd (mem_univ _) outside
  row x := (Equiv.sum_comp ((Equiv.addLeft x).trans (Equiv.neg G)) (weight x)).trans
    (balanced.row x)
  column y := by
    rw [← balanced.answer (-y)]
    exact sum_congr rfl fun x _ => by rw [HiddenPairs.turned, neg_add']; congr 1; abel
  answer z := by
    rw [← balanced.column (-z)]
    exact sum_congr rfl fun x _ => by rw [HiddenPairs.turned, add_sub_cancel]

/-- The weights with the two inputs in each other's place. -/
lemma Balanced.swap (balanced : Balanced seen weight) :
    Balanced univ fun x y => weight y x where
  hidden _ _ outside := absurd (mem_univ _) outside
  row := balanced.column
  column := balanced.row
  answer z := by
    rw [← balanced.answer z, ← Equiv.sum_comp (Equiv.subLeft z)]
    exact sum_congr rfl fun x _ => by simp

lemma weightedPairing_turned (weight : G → G → ℝ) (left right out : G → ℂ) :
    weightedPairing (turned weight) left (fun x => out (-x)) (fun x => right (-x)) =
      weightedPairing weight left right out := by
  refine sum_congr rfl fun x _ => ?_
  rw [← Equiv.sum_comp ((Equiv.addLeft x).trans (Equiv.neg G))]
  refine sum_congr rfl fun y _ => ?_
  simp only [turned, Equiv.trans_apply, Equiv.coe_addLeft, Equiv.neg_apply, neg_neg]
  rw [show -(x + -(x + y)) = y by abel]
  ring

lemma weightedPairing_swap (weight : G → G → ℝ) (left right out : G → ℂ) :
    weightedPairing (fun x y => weight y x) right left out =
      weightedPairing weight left right out := by
  rw [weightedPairing, sum_comm]
  refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
  rw [add_comm y x]
  ring

lemma unitPairing_comm (left right out : G → ℂ) :
    unitPairing right left out = unitPairing left right out := by
  rw [unitPairing, sum_comm]
  refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
  rw [add_comm y x]
  ring

/-- Steady along the columns means steady along the answers once these are exchanged. -/
lemma steady_turned (steady : ∀ y, ∑ x, (weight x y - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G)
    (z : G) : ∑ x, (turned weight x (z - x) - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G := by
  simpa only [turned, add_sub_cancel] using steady (-z)

/-- **No unit meets the seen labels better than a wave** (`experiments/hidden_pair_margin/README.md`,
§ *The theorem to aim at*, for product units): with balanced and steady weights a unit pairs with
the weighted labels to at most `√|G|` times the product of its three sizes. -/
theorem norm_weightedPairing_le (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread ≤ 1) (steady : Steady spread weight)
    (left right out : G → ℂ) : ‖weightedPairing weight left right out‖ ≤
      √(Fintype.card G) * (size left * size right * size out) := by
  have columns {weight : G → G → ℝ} (balanced : Balanced univ weight)
      (steady : ∀ y, ∑ x, (weight x y - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G)
      (left right : G → ℂ) : ‖weightedPairing weight left right out‖ ≤
        √(Fintype.card G) * (size left * size right * size out) := by
    have bound := norm_weightedPairing_le_of_answers balanced.turned spread_nonneg small
      (steady_turned steady) left (fun x => out (-x)) (fun x => right (-x))
    rw [weightedPairing_turned, size_neg, size_neg] at bound
    exact bound.trans_eq (by ring)
  have all : Balanced univ weight := balanced.swap.swap
  rcases steady with answers | steady_columns | rows
  · exact norm_weightedPairing_le_of_answers balanced spread_nonneg small answers left right out
  · exact columns all steady_columns left right
  · have bound := columns balanced.swap rows right left
    rw [weightedPairing_swap] at bound
    exact bound.trans_eq (by ring)

/-- **A unit that attains the bound is a single character**, when `spread < √2 - 1` and none of its
functions is zero: `left` and `right` are multiples of it and `out` of its conjugate. -/
theorem exists_character_of_weightedPairing_eq (balanced : Balanced seen weight)
    (spread_nonneg : 0 ≤ spread) (small : spread ^ 2 + 2 * spread < 1)
    (steady : Steady spread weight) {left right out : G → ℂ} (left_ne : left ≠ 0)
    (right_ne : right ≠ 0) (out_ne : out ≠ 0)
    (attained : √(Fintype.card G) * (size left * size right * size out) ≤
      ‖weightedPairing weight left right out‖) : ∃ character : AddChar G ℂ,
      (∃ scale ≠ 0, ∀ x, left x = scale * character x) ∧
      (∃ scale ≠ 0, ∀ x, right x = scale * character x) ∧
      ∃ scale ≠ 0, ∀ x, out x = scale * conj (character x) := by
  have neg_ne {function : G → ℂ} (nonzero : function ≠ 0) : (fun x => function (-x)) ≠ 0 :=
    fun zero => nonzero (funext fun x => by simpa using congrFun zero (-x))
  have columns {weight : G → G → ℝ} (balanced : Balanced univ weight)
      (steady : ∀ y, ∑ x, (weight x y - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G)
      {left right : G → ℂ} (right_ne : right ≠ 0)
      (attained : √(Fintype.card G) * (size left * size right * size out) ≤
        ‖weightedPairing weight left right out‖) :
      weightedPairing weight left right out = unitPairing left right out := by
    have same := weightedPairing_eq_unitPairing_of_answers balanced.turned spread_nonneg small
      (steady_turned steady) (left := left) (right := fun x => out (-x))
      (out := fun x => right (-x)) (neg_ne right_ne) (by
        rw [weightedPairing_turned, size_neg, size_neg]
        exact le_of_eq_of_le (by ring) attained)
    rwa [weightedPairing_turned, unitPairing_swap] at same
  have all : Balanced univ weight := balanced.swap.swap
  refine exists_character_of_unitPairing_eq left_ne right_ne out_ne (attained.trans_eq ?_)
  congr 1
  rcases steady with answers | steady_columns | rows
  · exact weightedPairing_eq_unitPairing_of_answers balanced spread_nonneg small answers out_ne
      attained
  · exact columns all steady_columns right_ne attained
  · have same := columns (left := right) (right := left) balanced.swap rows left_ne (by
      rw [weightedPairing_swap]
      exact le_of_eq_of_le (by ring) attained)
    rwa [weightedPairing_swap, unitPairing_comm] at same

/-! The witness: every pair of the group of one element is seen, and three ones attain the bound. -/

example := exists_character_of_weightedPairing_eq (G := ZMod 1) balanced_one le_rfl (by norm_num)
  steady_one (left := 1) (right := 1) (out := 1) one_ne_zero one_ne_zero one_ne_zero
  (by simp [size, weightedPairing])

example (left right out : ZMod 5 → ℂ) := norm_weightedPairing_le (G := ZMod 5) balanced_one le_rfl
  (by norm_num) steady_one left right out

end Transformer.TwoBases.HiddenPairs
