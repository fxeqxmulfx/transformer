module

public import Transformer.TwoBases.HiddenPairs.Defs

/-!
# Balanced weights that deviate on one row

Source: the construction for `experiments/hidden_pair_margin/README.md`, § *What it found*, the row
`x = 0`. The pairs of the row `x₀` get the weights `1 + f(c)`, where `f` adds up to `0`. Then the
weights `1 - (f(c) + f(x + c - x₀)) / (|G| - 2)` of all other pairs `(x, c)` make every row, every
column and every answer add up to `|G|` (`balanced_rowWeight`).

A column and an answer meet the row once. So the squared distances from `1` add up on an answer to
little more than the one of its pair on the row (`sum_sq_rowWeight`), and the weights are steady along
the answers even when most pairs of the row are hidden. `HiddenLine` uses this.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The weights that a given deviation on the row `top` asks of the other rows. -/
noncomputable def rowWeight (top : G) (deviation : G → ℝ) (x y : G) : ℝ :=
  if x = top then 1 + deviation y
  else 1 - (deviation y + deviation (x + y - top)) / (Fintype.card G - 2)

variable {top : G} {deviation : G → ℝ}

/-- **The weights are balanced** when the deviation on the row adds up to `0`. -/
theorem balanced_rowWeight (large : 2 < Fintype.card G) (zero : ∑ y, deviation y = 0) :
    Balanced univ (rowWeight top deviation) where
  hidden _ _ outside := absurd (mem_univ _) outside
  row x := by
    by_cases same : x = top
    · simp [rowWeight, same, sum_add_distrib, zero]
    · have moved : ∑ y, deviation (x + y - top) = 0 := by
        rw [← zero, ← Equiv.sum_comp (Equiv.addLeft (x - top)) deviation]
        exact sum_congr rfl fun y _ => congrArg deviation (by simp; abel)
      simp only [rowWeight, same, ite_false, sum_sub_distrib, ← sum_div, sum_add_distrib, zero, moved]
      simp
  column y := by
    have count : (Fintype.card G : ℝ) - 2 ≠ 0 := by
      have : (2 : ℝ) < Fintype.card G := by exact_mod_cast large
      linarith
    have moved : ∑ x, deviation (x + y - top) = 0 := by
      rw [← zero, ← Equiv.sum_comp (Equiv.addRight (y - top)) deviation]
      exact sum_congr rfl fun x _ => congrArg deviation (by simp; abel)
    have split := add_sum_erase univ (fun x => deviation (x + y - top)) (mem_univ top)
    rw [← add_sum_erase univ _ (mem_univ top), sum_congr rfl fun x mem => by
      rw [rowWeight, ite_eq_right (ne_of_mem_erase mem)]]
    simp only [sum_sub_distrib, ← sum_div, sum_add_distrib, sum_const,
      card_erase_of_mem (mem_univ top), card_univ, nsmul_eq_mul, mul_one,
      Nat.cast_sub (Nat.one_le_of_lt large), Nat.cast_one, rowWeight, ite_true]
    rw [moved, add_sub_cancel_left] at split
    rw [show ∑ x ∈ univ.erase top, deviation (x + y - top) = -deviation y by linarith]
    field_simp
    ring
  answer z := by
    have count : (Fintype.card G : ℝ) - 2 ≠ 0 := by
      have : (2 : ℝ) < Fintype.card G := by exact_mod_cast large
      linarith
    have moved : ∑ x, deviation (z - x) = 0 := by
      rw [← zero, ← Equiv.sum_comp (Equiv.subLeft z) deviation]
      rfl
    have split := add_sum_erase univ (fun x => deviation (z - x)) (mem_univ top)
    rw [← add_sum_erase univ _ (mem_univ top), sum_congr rfl fun x mem => by
      rw [rowWeight, ite_eq_right (ne_of_mem_erase mem), add_sub_cancel]]
    simp only [sum_sub_distrib, ← sum_div, sum_add_distrib, sum_const,
      card_erase_of_mem (mem_univ top), card_univ, nsmul_eq_mul, mul_one,
      Nat.cast_sub (Nat.one_le_of_lt large), Nat.cast_one, rowWeight, ite_true]
    rw [moved] at split
    rw [show ∑ x ∈ univ.erase top, deviation (z - x) = -deviation (z - top) by linarith]
    field_simp
    ring

/-- The squared distances of the weights from `1` on an answer. -/
theorem sum_sq_rowWeight (large : 2 < Fintype.card G) (zero : ∑ y, deviation y = 0) (z : G) :
    ∑ x, (rowWeight top deviation x (z - x) - 1) ^ 2 = deviation (z - top) ^ 2 +
      (∑ y, deviation y ^ 2 + (Fintype.card G - 4) * deviation (z - top) ^ 2) /
        (Fintype.card G - 2) ^ 2 := by
  have moved : ∑ x, deviation (z - x) = 0 := by
    rw [← zero, ← Equiv.sum_comp (Equiv.subLeft z) deviation]
    rfl
  have moved_squares : ∑ x, deviation (z - x) ^ 2 = ∑ y, deviation y ^ 2 :=
    Equiv.sum_comp (Equiv.subLeft z) fun y => deviation y ^ 2
  have split := add_sum_erase univ (fun x => deviation (z - x)) (mem_univ top)
  have split_squares := add_sum_erase univ (fun x => deviation (z - x) ^ 2) (mem_univ top)
  rw [← add_sum_erase univ _ (mem_univ top), sum_congr rfl fun x mem => by
    rw [rowWeight, ite_eq_right (ne_of_mem_erase mem), add_sub_cancel, sub_sub_cancel_left, neg_sq,
      div_pow, add_sq]]
  rw [← sum_div, sum_add_distrib, sum_add_distrib, ← sum_mul, sum_const,
    card_erase_of_mem (mem_univ top), card_univ, nsmul_eq_mul, ← mul_sum,
    Nat.cast_sub (Nat.one_le_of_lt large), Nat.cast_one]
  rw [show ∑ x ∈ univ.erase top, deviation (z - x) = -deviation (z - top) by linarith,
    show ∑ x ∈ univ.erase top, deviation (z - x) ^ 2 =
      ∑ y, deviation y ^ 2 - deviation (z - top) ^ 2 by linarith]
  simp only [rowWeight, ite_true]
  congr 1
  · ring
  · congr 1
    ring

/-! The witness: on the row `0` of `ZMod 5` two pairs trade half of their weight. -/

lemma sum_trade : ∑ y : ZMod 5, ((if y = 0 then (1 / 2 : ℝ) else 0) - if y = 1 then 1 / 2 else 0) = 0 := by
  simp [sum_sub_distrib]

example := balanced_rowWeight (top := (0 : ZMod 5)) (by norm_num [ZMod.card]) sum_trade

example := sum_sq_rowWeight (top := (0 : ZMod 5)) (by norm_num [ZMod.card]) sum_trade

end Transformer.TwoBases.HiddenPairs
