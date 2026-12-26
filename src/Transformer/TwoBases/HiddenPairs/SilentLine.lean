module

public import Transformer.TwoBases.HiddenPairs.FewSeen

/-!
# A line without a seen pair: the least layer has no answer there

Source: `experiments/hidden_pair_margin/README.md`, § *What it found*: "a whole row is out of reach:
nothing then says what `u(0)` is". Here for product units and the least cost, with the same for
columns and answers.

`score_eq_zero_of_hidden_line`: let all pairs of a line be hidden, and let a layer of any width be of
least cost among the layers of that width that fit the seen pairs. If the line is a row or a column,
every candidate has the score `0` at each of its pairs, so none is ahead. If it is the answer `z`, the
candidate `z` has the score `0` at every pair, also where it is right.

This is `|G|` hidden pairs, `97` of `9409`. So hidden pairs in number do not decide: `97` on one line
are too many, and `873` spread evenly, nine on each line, are not (`FewHidden`).

The reason is that the weights that only a hidden line reads cost something and change no score that
is asked for. For matrices the same is `Grokking.FlatSpectrum.eq_zero_of_isMinOn_productCost`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {seen : Finset (G × G)} {direction : Fin 3} {line : G}

omit [AddCommGroup G] [Fintype G] in
lemma norm_dimmed_zero_mul_le (direction : Fin 3) (line : G) (role : Fin 3) (function : G → ℂ)
    (x : G) : ‖dimmed direction line 0 role x * function x‖ ≤ ‖function x‖ := by
  rw [dimmed]
  split_ifs <;> simp

omit [AddCommGroup G] in
lemma size_dimmed_zero_le (direction : Fin 3) (line : G) (role : Fin 3) (function : G → ℂ) :
    size (fun x => dimmed direction line 0 role x * function x) ≤ size function :=
  Real.sqrt_le_sqrt (sum_le_sum fun x _ =>
    pow_le_pow_left₀ (norm_nonneg _) (norm_dimmed_zero_mul_le direction line role function x) 2)

omit [AddCommGroup G] in
/-- A function that keeps its size without the line is `0` on it. -/
lemma eq_zero_of_size_le {function : G → ℂ} (kept : size function ≤
    size fun x => dimmed direction line 0 direction x * function x) : function line = 0 := by
  have squares := pow_le_pow_left₀ (zero_le_size _) kept 2
  rw [size_sq_eq_sum, size_sq_eq_sum] at squares
  have same := (sum_eq_sum_iff_of_le fun x _ => pow_le_pow_left₀ (norm_nonneg _)
    (norm_dimmed_zero_mul_le direction line direction function x) 2).mp
    (le_antisymm (sum_le_sum fun x _ => pow_le_pow_left₀ (norm_nonneg _)
      (norm_dimmed_zero_mul_le direction line direction function x) 2) squares) line (mem_univ _)
  simpa [dimmed] using same.symm

/-- Without the weights on a hidden line the layer still fits the seen pairs. -/
lemma fitsSeen_dimmed_zero (hidden : seenOn seen direction line = ∅)
    (fits : FitsSeen seen left right out) :
    FitsSeen seen (fun j x => dimmed direction line 0 0 x * left j x)
      (fun j y => dimmed direction line 0 1 y * right j y)
      fun j z => dimmed direction line 0 2 z * out j z := by
  intro x y mem z
  have elsewhere : place direction (x, y) ≠ line := fun on_line =>
    notMem_empty (x, y) (hidden ▸ mem_filter.mpr ⟨mem_onLine.mpr on_line, mem⟩)
  have factor : unitScores (fun j x => dimmed direction line 0 0 x * left j x)
      (fun j y => dimmed direction line 0 1 y * right j y)
      (fun j z => dimmed direction line 0 2 z * out j z) x y z =
        dimmed direction line 0 0 x * dimmed direction line 0 1 y * dimmed direction line 0 2 z *
          unitScores left right out x y z := by
    rw [unitScores, unitScores, mul_sum]
    exact sum_congr rfl fun j _ => by ring
  rw [factor, fits x y mem z]
  split_ifs with same
  · subst same
    fin_cases direction <;> simp_all [dimmed, place]
  · exact mul_zero _

/-- Three factors that are at most three positive numbers and have the same product are equal to
them. -/
lemma factors_full {first second third a b c : ℝ} (first_pos : 0 < first) (second_pos : 0 < second)
    (third_pos : 0 < third) (a_nonneg : 0 ≤ a) (b_nonneg : 0 ≤ b) (c_nonneg : 0 ≤ c)
    (a_le : a ≤ first) (b_le : b ≤ second) (c_le : c ≤ third)
    (product : first * second * third ≤ a * b * c) : first ≤ a ∧ second ≤ b ∧ third ≤ c := by
  refine ⟨?_, ?_, ?_⟩ <;> by_contra! less <;> refine product.not_gt ?_
  · calc a * b * c ≤ a * second * third := by gcongr
      _ < first * second * third := by gcongr
  · calc a * b * c ≤ first * b * third := by gcongr
      _ < first * second * third := by gcongr
  · calc a * b * c ≤ first * second * c := by gcongr
      _ < first * second * third := by gcongr

example : (2 : ℝ) ≤ 2 ∧ (3 : ℝ) ≤ 3 ∧ (4 : ℝ) ≤ 4 :=
  factors_full (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    le_rfl le_rfl le_rfl le_rfl

/-- **The least layer has no answer on a hidden line** (`experiments/hidden_pair_margin/README.md`,
§ *What it found*, for product units and the least cost): on a hidden row or column every score is
`0`, and a hidden answer has the score `0` at every pair. -/
theorem score_eq_zero_of_hidden_line (hidden : seenOn seen direction line = ∅)
    (fits : FitsSeen seen left right out)
    (least : ∀ left' right' out' : k → G → ℂ, FitsSeen seen left' right' out' →
      cost left right out ≤ cost left' right' out') {x y z : G}
    (on_line : ![x, y, z] direction = line) : unitScores left right out x y z = 0 := by
  have cheaper := least _ _ _ (fitsSeen_dimmed_zero hidden fits)
  have smaller (role : Fin 3) (function : G → ℂ) :=
    size_dimmed_zero_le direction line role function
  have unit_le (j : k) : size (fun x => dimmed direction line 0 0 x * left j x) *
      size (fun y => dimmed direction line 0 1 y * right j y) *
      size (fun z => dimmed direction line 0 2 z * out j z) ≤
        size (left j) * size (right j) * size (out j) :=
    mul_le_mul (mul_le_mul (smaller 0 _) (smaller 1 _) (zero_le_size _) (zero_le_size _))
      (smaller 2 _) (zero_le_size _) (mul_nonneg (zero_le_size _) (zero_le_size _))
  have same := (sum_eq_sum_iff_of_le fun j _ => unit_le j).mp
    (le_antisymm (sum_le_sum fun j _ => unit_le j) cheaper)
  refine sum_eq_zero fun j _ => ?_
  by_contra nonzero
  have left_pos : 0 < size (left j) := (zero_le_size _).lt_of_ne
    (size_ne_zero.mpr fun zero => nonzero (by simp [zero])).symm
  have right_pos : 0 < size (right j) := (zero_le_size _).lt_of_ne
    (size_ne_zero.mpr fun zero => nonzero (by simp [zero])).symm
  have out_pos : 0 < size (out j) := (zero_le_size _).lt_of_ne
    (size_ne_zero.mpr fun zero => nonzero (by simp [zero])).symm
  have equal := (same j (mem_univ j)).ge
  have full := factors_full left_pos right_pos out_pos (zero_le_size _) (zero_le_size _)
    (zero_le_size _) (smaller 0 (left j)) (smaller 1 (right j)) (smaller 2 (out j)) equal
  fin_cases direction
  · obtain rfl : x = line := on_line
    exact nonzero (by rw [eq_zero_of_size_le full.1]; ring)
  · obtain rfl : y = line := on_line
    exact nonzero (by rw [eq_zero_of_size_le full.2.1]; ring)
  · obtain rfl : z = line := on_line
    exact nonzero (by rw [eq_zero_of_size_le full.2.2]; ring)

/-- The witness: no pair is seen, and the layer without weights is the least. -/
example : unitScores (G := ZMod 5) (fun _ : Fin 1 => 0) (fun _ => 0) (fun _ => 0) 0 3 4 = 0 :=
  score_eq_zero_of_hidden_line (seen := ∅) (direction := 0) (line := 0) (by simp [seenOn])
    (fun _ _ mem => absurd mem (notMem_empty _))
    (fun left right out _ => le_of_eq_of_le (by simp [cost, size]) (cost_nonneg left right out)) rfl

end Transformer.TwoBases.HiddenPairs
