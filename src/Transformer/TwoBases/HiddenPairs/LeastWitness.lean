module

public import Transformer.TwoBases.HiddenPairs.SilentLine

/-!
# A least layer with a seen row and a hidden one

Source: the witness of `not_fitsLabels_of_least` (`FewSeen`) and `score_eq_zero_of_hidden_line`
(`SilentLine`). Both take a layer of least cost among the layers that fit the seen pairs. Here is one
for which this is proved, with seen pairs and hidden ones: in the group of two elements the row `1` is
seen and the row `0` is hidden. The labels of the row `1` are a table of two ones.

* `two_le_cost_of_row`: every layer that fits the row, of any width, costs at least `2`.
* `cost_rowUnits`, `fitsSeen_rowUnits`: two units, one for each pair of the row, fit it at the cost `2`.

So the least layer is known here. It has no answer on the hidden row.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum (norm_sum_star_mul_le)
open Transformer.TwoBases.SelfFound

/-- The row `1` of the group of two elements is seen, and the row `0` is hidden. -/
def rowOne : Finset (ZMod 2 × ZMod 2) := {(1, 0), (1, 1)}

/-- **Every layer that fits the row costs at least `2`.** -/
theorem two_le_cost_of_row {k : Type*} [Fintype k] {left right out : k → ZMod 2 → ℂ}
    (fits : FitsSeen rowOne left right out) : 2 ≤ cost left right out := by
  have total : ∑ j, left j 1 * ∑ y : ZMod 2, right j y * out j (1 + y) = 2 := by
    have shown (y : ZMod 2) : unitScores left right out 1 y (1 + y) = 1 := by
      rw [fits 1 y (by revert y; decide), ite_eq_left rfl]
    simp only [mul_sum, ← mul_assoc]
    rw [sum_comm]
    refine (sum_congr rfl fun y _ => shown y).trans ?_
    norm_num [ZMod.card]
  have unit (j : k) : ‖left j 1 * ∑ y : ZMod 2, right j y * out j (1 + y)‖ ≤
      size (left j) * size (right j) * size (out j) := by
    have one : ‖left j 1‖ ≤ size (left j) := by
      refine le_of_sq_le_sq ?_ (zero_le_size _)
      rw [size_sq_eq_sum]
      exact single_le_sum (f := fun x => ‖left j x‖ ^ 2) (fun _ _ => sq_nonneg _) (mem_univ 1)
    have product := norm_sum_star_mul_le univ (fun y => star (right j y)) fun y => out j (1 + y)
    simp only [star_star, norm_star] at product
    rw [show √(∑ y : ZMod 2, ‖out j (1 + y)‖ ^ 2) = size (out j) from
      size_comp_equiv (out j) (Equiv.addLeft 1)] at product
    rw [norm_mul, mul_assoc]
    exact mul_le_mul one product (norm_nonneg _) (zero_le_size _)
  have bound := norm_sum_le univ fun j => left j 1 * ∑ y : ZMod 2, right j y * out j (1 + y)
  rw [total, Complex.norm_ofNat] at bound
  exact bound.trans (sum_le_sum fun j _ => unit j)

/-- One unit for each pair of the row: what it reads of `x`, of `c`, and what it writes. -/
def rowUnits : (ZMod 2 → ZMod 2 → ℂ) × (ZMod 2 → ZMod 2 → ℂ) × (ZMod 2 → ZMod 2 → ℂ) :=
  (fun _ => spot 1, fun y => spot y, fun y => spot (1 + y))

lemma fitsSeen_rowUnits : FitsSeen rowOne rowUnits.1 rowUnits.2.1 rowUnits.2.2 := by
  intro x y mem z
  obtain rfl : x = 1 := by
    simp only [rowOne, mem_insert, mem_singleton, Prod.mk.injEq] at mem
    tauto
  rw [unitScores, sum_eq_single y (fun j _ other => by simp [rowUnits, spot, other.symm])
    fun outside => absurd (mem_univ _) outside]
  simp [rowUnits, spot]

lemma cost_rowUnits : cost rowUnits.1 rowUnits.2.1 rowUnits.2.2 = 2 := by
  simp only [cost, rowUnits, size_spot]
  norm_num [ZMod.card]

/-- The two units are of least cost among all layers that fit the row, of any width. -/
theorem rowUnits_least {k : Type*} [Fintype k] {left right out : k → ZMod 2 → ℂ}
    (fits : FitsSeen rowOne left right out) :
    cost rowUnits.1 rowUnits.2.1 rowUnits.2.2 ≤ cost left right out :=
  cost_rowUnits.trans_le (two_le_cost_of_row fits)

lemma seenOn_rowOne : seenOn rowOne 0 0 = ∅ := by decide

/-- The witness of `not_fitsLabels_of_least`. -/
example : ¬ FitsLabels rowUnits.1 rowUnits.2.1 rowUnits.2.2 :=
  not_fitsLabels_of_least (seen := rowOne) (direction := 0) (line := 0)
    (by rw [seenOn_rowOne, card_empty, Nat.cast_zero]; positivity) fun _ _ _ => rowUnits_least

/-- The witness of `score_eq_zero_of_hidden_line`: every score of the row `0` is `0`. -/
example (y z : ZMod 2) : unitScores rowUnits.1 rowUnits.2.1 rowUnits.2.2 0 y z = 0 :=
  score_eq_zero_of_hidden_line (seen := rowOne) (direction := 0) (line := 0) seenOn_rowOne
    fitsSeen_rowUnits (fun _ _ _ => rowUnits_least) rfl

end Transformer.TwoBases.HiddenPairs
