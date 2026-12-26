module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity

/-!
# Two inequalities on numbers for the hidden pairs

Source: the arithmetic behind `experiments/hidden_pair_margin/README.md`, § *The theorem to aim
at*, for product units. The inequalities are not in that file.

* `exists_common_large`: let two lists of numbers `≥ 0` have the sums `a` and `b`. If the products
  add up to more than `a b / 2`, one place holds more than half of each list. For the squared
  amounts of the waves in the two functions of a unit this says: a unit that meets the table with
  more than half of its square leans to one wave, the same in both functions.
* `cross_le_gap`: with `left_in` and `right_in` in that place and `left_out`, `right_out` left over,
  what the weights can add to the pairing is at most what the unit lacks to be a single wave.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

/-- **One place holds more than half of both lists** when the products are more than half of the
product of the sums. -/
theorem exists_common_large {ι : Type*} [Fintype ι] {first second : ι → ℝ}
    (first_nonneg : ∀ i, 0 ≤ first i) (second_nonneg : ∀ i, 0 ≤ second i)
    (large : (∑ i, first i) * ∑ i, second i < 2 * ∑ i, first i * second i) :
    ∃ i, ∑ j, first j < 2 * first i ∧ ∑ j, second j < 2 * second i := by
  classical
  by_contra! none
  by_cases exists_first : ∃ i, ∑ j, first j < 2 * first i
  · obtain ⟨top, top_large⟩ := exists_first
    have low := none top top_large
    have split_first := add_sum_erase univ first (mem_univ top)
    have split_second := add_sum_erase univ second (mem_univ top)
    have split_product := add_sum_erase univ (fun i => first i * second i) (mem_univ top)
    have rest : ∑ i ∈ univ.erase top, first i * second i ≤
        (∑ i ∈ univ.erase top, first i) * ∑ i ∈ univ.erase top, second i := by
      rw [sum_mul]
      refine sum_le_sum fun i mem => mul_le_mul_of_nonneg_left ?_ (first_nonneg i)
      exact single_le_sum (fun j _ => second_nonneg j) mem
    rw [← split_product, ← split_first, ← split_second] at large
    rw [← split_first] at top_large
    rw [← split_second] at low
    nlinarith [mul_nonneg (sub_nonneg.mpr top_large.le) (sub_nonneg.mpr low)]
  · push Not at exists_first
    have bound : ∑ i, 2 * (first i * second i) ≤ ∑ i, (∑ j, first j) * second i :=
      sum_le_sum fun i _ => by
        rw [← mul_assoc]
        exact mul_le_mul_of_nonneg_right (exists_first i) (second_nonneg i)
    rw [← mul_sum, ← mul_sum] at bound
    linarith

example : ∃ i, ∑ j, (![3, 1] : Fin 2 → ℝ) j < 2 * ![3, 1] i ∧
    ∑ j, (![5, 1] : Fin 2 → ℝ) j < 2 * ![5, 1] i :=
  exists_common_large (Fin.forall_fin_two.mpr (by simp)) (Fin.forall_fin_two.mpr (by simp))
    (by norm_num [Fin.sum_univ_two])

/-- **What the weights can add is at most what the unit lacks.** Here `left_in` and
`right_in` are the shares of the common wave, `left_out ≤ left_in` and `right_out ≤ right_in` what else
the two functions hold, and `both_out ≤ left_out · right_out` what else their product holds. -/
theorem cross_le_gap {left_in right_in left_out right_out both_out : ℝ}
    (left_out_nonneg : 0 ≤ left_out) (right_out_nonneg : 0 ≤ right_out)
    (both_out_nonneg : 0 ≤ both_out) (left_out_le : left_out ≤ left_in)
    (right_out_le : right_out ≤ right_in) (both_out_le : both_out ≤ left_out * right_out) :
    √(left_in * right_in) * √(left_out * right_out - both_out) +
        √both_out * √((left_in + left_out) * (right_in + right_out) - left_in * right_in - both_out) ≤
      (left_in + left_out) * (right_in + right_out) - left_in * right_in - both_out := by
  have left_in_nonneg : 0 ≤ left_in := left_out_nonneg.trans left_out_le
  have right_in_nonneg : 0 ≤ right_in := right_out_nonneg.trans right_out_le
  have first_product : 0 ≤ left_in * right_out := mul_nonneg left_in_nonneg right_out_nonneg
  have second_product : 0 ≤ right_in * left_out := mul_nonneg right_in_nonneg left_out_nonneg
  have gap_ge : left_in * right_out + right_in * left_out ≤
      (left_in + left_out) * (right_in + right_out) - left_in * right_in - both_out := by nlinarith
  set gap := (left_in + left_out) * (right_in + right_out) - left_in * right_in - both_out with gap_eq
  have gap_nonneg : 0 ≤ gap := by linarith
  have total : left_in * right_in + gap ≤ 4 * (left_in * right_in) := by
    have : (left_in + left_out) * (right_in + right_out) ≤ (left_in + left_in) * (right_in + right_in) :=
      mul_le_mul (by linarith) (by linarith) (by linarith) (by linarith)
    linarith
  have square : (√(left_in * right_in) * √(left_out * right_out - both_out) +
      √both_out * √gap) ^ 2 ≤ gap ^ 2 := by
    calc (√(left_in * right_in) * √(left_out * right_out - both_out) + √both_out * √gap) ^ 2
        ≤ (√(left_in * right_in) ^ 2 + √gap ^ 2) *
            (√(left_out * right_out - both_out) ^ 2 + √both_out ^ 2) := by
          nlinarith [sq_nonneg (√(left_in * right_in) * √both_out -
            √gap * √(left_out * right_out - both_out))]
      _ = (left_in * right_in + gap) * (left_out * right_out) := by
          rw [Real.sq_sqrt (by positivity), Real.sq_sqrt gap_nonneg,
            Real.sq_sqrt (by linarith), Real.sq_sqrt both_out_nonneg]
          ring
      _ ≤ 4 * (left_in * right_in) * (left_out * right_out) :=
          mul_le_mul_of_nonneg_right total (mul_nonneg left_out_nonneg right_out_nonneg)
      _ ≤ (left_in * right_out + right_in * left_out) ^ 2 := by
          nlinarith [sq_nonneg (left_in * right_out - right_in * left_out)]
      _ ≤ gap ^ 2 := pow_le_pow_left₀ (by linarith) gap_ge 2
  exact le_of_sq_le_sq square gap_nonneg

example : √(1 * 1) * √(1 * 1 - 1 / 2) + √(1 / 2) * √((1 + 1) * (1 + 1) - 1 * 1 - 1 / 2) ≤
    ((1 + 1) * (1 + 1) - 1 * 1 - 1 / 2 : ℝ) :=
  cross_le_gap (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end Transformer.TwoBases.HiddenPairs
