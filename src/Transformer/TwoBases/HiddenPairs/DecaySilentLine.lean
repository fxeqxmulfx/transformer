module

public import Transformer.TwoBases.HiddenPairs.DecayFewSeen
public import Transformer.TwoBases.HiddenPairs.LeastWitness

/-!
# Weight decay: a line without a seen pair gets no answer

Source: the statement of `SilentLine` for the ordinary weight decay,
`experiments/hidden_pair_margin/README.md`, § *What it found*: "a whole row is out of reach: nothing then
says what `u(0)` is".

* `eq_zero_of_least_weightDecay`: let all pairs of a line be hidden, and let a layer have the least weight
  decay among the layers of its width that fit the seen pairs. Then every weight that reads the line is
  `0`.
* `score_eq_zero_of_least_weightDecay`: **so on a hidden row or column every score is `0`, and a hidden
  answer has the score `0` at every pair.**

The witness is the layer of `LeastWitness` in the group of two elements, with one row seen. Its weight decay
is `6`, exactly what `sum_seen_le_weightDecay` asks for, so this bound is attained with pairs hidden too.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {seen : Finset (G × G)} {direction : Fin 3} {line : G}

/-- **At the least weight decay nothing is spent on a hidden line.** -/
theorem eq_zero_of_least_weightDecay (hidden : seenOn seen direction line = ∅)
    (fits : FitsSeen seen left right out)
    (least : ∀ left' right' out' : k → G → ℂ, FitsSeen seen left' right' out' →
      weightDecay left right out ≤ weightDecay left' right' out') (j : k) :
    ![left j, right j, out j] direction line = 0 := by
  have lighter := least _ _ _ (fitsSeen_dimmed_zero hidden fits)
  have smaller (role : Fin 3) (function : G → ℂ) :=
    pow_le_pow_left₀ (zero_le_size _) (size_dimmed_zero_le direction line role function) 2
  have unit_le (j : k) := add_le_add (add_le_add (smaller 0 (left j)) (smaller 1 (right j)))
    (smaller 2 (out j))
  have same := (sum_eq_sum_iff_of_le fun j _ => unit_le j).mp
    (le_antisymm (sum_le_sum fun j _ => unit_le j) lighter) j (mem_univ j)
  have full (role : Fin 3) (function : G → ℂ)
      (kept : size function ^ 2 ≤ size (fun x => dimmed direction line 0 role x * function x) ^ 2) :
      size function ≤ size fun x => dimmed direction line 0 role x * function x :=
    le_of_sq_le_sq kept (zero_le_size _)
  have first := smaller 0 (left j)
  have second := smaller 1 (right j)
  have third := smaller 2 (out j)
  fin_cases direction
  · exact eq_zero_of_size_le (full 0 (left j) (by linarith))
  · exact eq_zero_of_size_le (full 1 (right j) (by linarith))
  · exact eq_zero_of_size_le (full 2 (out j) (by linarith))

/-- **The layer of least weight decay has no answer on a hidden line**: on a hidden row or column every
score is `0`, and a hidden answer has the score `0` at every pair. -/
theorem score_eq_zero_of_least_weightDecay (hidden : seenOn seen direction line = ∅)
    (fits : FitsSeen seen left right out)
    (least : ∀ left' right' out' : k → G → ℂ, FitsSeen seen left' right' out' →
      weightDecay left right out ≤ weightDecay left' right' out') {x y z : G}
    (on_line : ![x, y, z] direction = line) : unitScores left right out x y z = 0 := by
  refine sum_eq_zero fun j _ => ?_
  have none := eq_zero_of_least_weightDecay hidden fits least j
  subst on_line
  fin_cases direction
  · rw [show left j x = 0 from none, zero_mul, zero_mul]
  · rw [show right j y = 0 from none, mul_zero, zero_mul]
  · rw [show out j z = 0 from none, mul_zero]

/-! ## The witness: the row `1` of the group of two elements is seen, and the row `0` is hidden -/

lemma weightDecay_rowUnits : weightDecay rowUnits.1 rowUnits.2.1 rowUnits.2.2 = 6 := by
  simp only [weightDecay, rowUnits, size_spot]
  norm_num [ZMod.card]

/-- The two units of `LeastWitness` have the least weight decay of all layers that fit the row. -/
theorem rowUnits_least_weightDecay {k : Type*} [Fintype k] {left right out : k → ZMod 2 → ℂ}
    (fits : FitsSeen rowOne left right out) :
    weightDecay rowUnits.1 rowUnits.2.1 rowUnits.2.2 ≤ weightDecay left right out := by
  refine weightDecay_rowUnits.trans_le (le_trans (le_of_eq ?_) (sum_seen_le_weightDecay fits))
  have one (z : ZMod 2) : #(seenOn rowOne 2 z) = 1 := by revert z; decide
  simp only [one, Nat.cast_one, Real.one_rpow, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

/-- The witness of `score_eq_zero_of_least_weightDecay`. -/
example (y z : ZMod 2) : unitScores rowUnits.1 rowUnits.2.1 rowUnits.2.2 0 y z = 0 :=
  score_eq_zero_of_least_weightDecay (seen := rowOne) (direction := 0) (line := 0) seenOn_rowOne
    fitsSeen_rowUnits (fun _ _ _ => rowUnits_least_weightDecay) rfl

/-- The witness of `not_fitsLabels_of_least_weightDecay`. -/
example : ¬ FitsLabels rowUnits.1 rowUnits.2.1 rowUnits.2.2 :=
  not_fitsLabels_of_least_weightDecay (seen := rowOne) (direction := 0) (line := 0)
    (by rw [seenOn_rowOne, card_empty, Nat.cast_zero, mul_zero]; positivity)
    fun _ _ _ => rowUnits_least_weightDecay

end Transformer.TwoBases.HiddenPairs
