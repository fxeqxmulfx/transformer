module

public import Transformer.TwoBases.HiddenPairs.Defs

/-!
# Rows, columns and answers as lines

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, "in each row, each
column and each answer". The three directions are treated alike here. `place 0`, `place 1` and
`place 2` give the row `x`, the column `c` and the answer `x + c` of a pair, and `onLine i l` are the
`|G|` pairs whose place in the direction `i` is `l`.

* `sum_onLine_place`: a line meets each line of another direction in one pair.
* `balanced_of_lines`: weights are balanced when they add up to `|G|` on every line.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The row, the column and the answer of a pair. -/
def place (direction : Fin 3) (pair : G × G) : G :=
  ![pair.1, pair.2, pair.1 + pair.2] direction

/-- The pairs on a line: a row, a column or the pairs with one answer. -/
def onLine (direction : Fin 3) (line : G) : Finset (G × G) := {pair | place direction pair = line}

theorem mem_onLine {direction : Fin 3} {line : G} {pair : G × G} :
    pair ∈ onLine direction line ↔ place direction pair = line := by simp [onLine]

theorem sum_onLine_zero {M : Type*} [AddCommMonoid M] (function : G × G → M) (x : G) :
    ∑ pair ∈ onLine 0 x, function pair = ∑ y, function (x, y) := by
  refine sum_bij' (fun pair _ => pair.2) (fun y _ => (x, y)) (fun _ _ => mem_univ _)
    (fun _ _ => mem_onLine.mpr rfl) (fun pair mem => ?_) (fun _ _ => rfl) fun pair mem => ?_
  all_goals
    obtain rfl : pair.1 = x := mem_onLine.mp mem
    rfl

theorem sum_onLine_one {M : Type*} [AddCommMonoid M] (function : G × G → M) (y : G) :
    ∑ pair ∈ onLine 1 y, function pair = ∑ x, function (x, y) := by
  refine sum_bij' (fun pair _ => pair.1) (fun x _ => (x, y)) (fun _ _ => mem_univ _)
    (fun _ _ => mem_onLine.mpr rfl) (fun pair mem => ?_) (fun _ _ => rfl) fun pair mem => ?_
  all_goals
    obtain rfl : pair.2 = y := mem_onLine.mp mem
    rfl

theorem sum_onLine_two {M : Type*} [AddCommMonoid M] (function : G × G → M) (z : G) :
    ∑ pair ∈ onLine 2 z, function pair = ∑ x, function (x, z - x) := by
  refine sum_bij' (fun pair _ => pair.1) (fun x _ => (x, z - x)) (fun _ _ => mem_univ _)
    (fun x _ => mem_onLine.mpr (add_sub_cancel x z)) (fun pair mem => ?_) (fun _ _ => rfl)
    fun pair mem => ?_
  all_goals
    obtain rfl : pair.1 + pair.2 = z := mem_onLine.mp mem
    simp

/-- **A line meets each line of another direction once**: a function of the place in another
direction runs over all its values. -/
theorem sum_onLine_place {M : Type*} [AddCommMonoid M] {direction other : Fin 3}
    (different : other ≠ direction) (line : G) (function : G → M) :
    ∑ pair ∈ onLine direction line, function (place other pair) = ∑ l, function l := by
  fin_cases direction <;> fin_cases other <;> try exact absurd rfl different
  · exact sum_onLine_zero _ line
  · exact (sum_onLine_zero _ line).trans (Equiv.sum_comp (Equiv.addLeft line) function)
  · exact sum_onLine_one _ line
  · exact (sum_onLine_one _ line).trans (Equiv.sum_comp (Equiv.addRight line) function)
  · exact sum_onLine_two _ line
  · exact (sum_onLine_two _ line).trans (Equiv.sum_comp (Equiv.subLeft line) function)

example : ∑ pair ∈ onLine 2 (3 : ZMod 5), place 0 pair = ∑ l, l :=
  sum_onLine_place (function := id) (by decide) 3

/-- A line has `|G|` pairs. -/
theorem card_onLine (direction : Fin 3) (line : G) :
    #(onLine direction line) = Fintype.card G := by
  rw [card_eq_sum_ones, ← card_univ, card_eq_sum_ones]
  fin_cases direction
  · exact sum_onLine_zero _ line
  · exact sum_onLine_one _ line
  · exact sum_onLine_two _ line

/-- The lines of a direction hold every pair once. -/
theorem sum_lines {M : Type*} [AddCommMonoid M] (direction : Fin 3) (function : G × G → M) :
    ∑ line, ∑ pair ∈ onLine direction line, function pair = ∑ pair, function pair :=
  sum_fiberwise univ (place direction) function

/-- **Weights are balanced** when they vanish on the hidden pairs and add up to `|G|` on every
line. -/
theorem balanced_of_lines {seen : Finset (G × G)} {weight : G × G → ℝ}
    (hidden : ∀ pair ∉ seen, weight pair = 0)
    (lines : ∀ direction line, ∑ pair ∈ onLine direction line, weight pair = Fintype.card G) :
    Balanced seen fun x y => weight (x, y) where
  hidden x y outside := hidden (x, y) outside
  row x := (sum_onLine_zero weight x).symm.trans (lines 0 x)
  column y := (sum_onLine_one weight y).symm.trans (lines 1 y)
  answer z := (sum_onLine_two weight z).symm.trans (lines 2 z)

example : Balanced (univ : Finset (ZMod 5 × ZMod 5)) fun _ _ => 1 :=
  balanced_of_lines (weight := fun _ => 1) (fun pair outside => absurd (mem_univ pair) outside)
    fun direction line => by rw [sum_const, card_onLine, nsmul_eq_mul, mul_one]

end Transformer.TwoBases.HiddenPairs
