module

public import Transformer.TwoBases.HiddenPairs.FewHidden
public import Transformer.TwoBases.HiddenPairs.LineWeights

/-!
# The numbers of the lines for one hidden pair

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*. The
witnesses of `Potentials`, `Solution`, `Corrected`, `Irregular`, `Counts` and `LineWeights`: modulo 11
the pair `(0, 0)` is hidden, so each of its three lines has one hidden pair and every other line none.
The numbers of the lines are a solution that `exists_solution` gives, and every statement about such a
solution holds for them.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

/-- Every pair modulo 11 but `(0, 0)` is seen. -/
abbrev allButOne : Finset (ZMod 11 × ZMod 11) := {(0, 0)}ᶜ

lemma fifth_eleven (direction : Fin 3) (line : ZMod 11) :
    5 * #(hiddenOn allButOne direction line) < Fintype.card (ZMod 11) := by
  have := few_hidden_eleven direction line
  have : Fintype.card (ZMod 11) = 11 := ZMod.card 11
  lia

lemma most_eleven (direction : Fin 3) (line : ZMod 11) :
    #(hiddenOn allButOne direction line) ≤ 1 := by
  have := few_hidden_eleven direction line
  have : Fintype.card (ZMod 11) = 11 := ZMod.card 11
  lia

/-- A solution of the equations of the lines. -/
noncomputable def elevenNumbers : Fin 3 → ZMod 11 → ℝ := (exists_solution fifth_eleven).choose

lemma elevenNumbers_solve : ∀ direction line, system allButOne elevenNumbers direction line =
    #(hiddenOn allButOne direction line) := (exists_solution fifth_eleven).choose_spec

lemma small_eleven : 5 * 1 < Fintype.card (ZMod 11) := by
  rw [ZMod.card]
  norm_num

example := solution_bounds most_eleven small_eleven elevenNumbers_solve

example := mean_eq (nonempty_of_few fifth_eleven) elevenNumbers_solve

example := balanced_correctedWeight (nonempty_of_few fifth_eleven) elevenNumbers_solve

example (pair : ZMod 11 × ZMod 11) (mem : pair ∈ allButOne) :=
  correctedWeight_pos most_eleven small_eleven elevenNumbers_solve mem

example := card_mul_deviations (nonempty_of_few fifth_eleven) elevenNumbers_solve

example := sqrt_deviations_le most_eleven (nonempty_of_few fifth_eleven) elevenNumbers_solve

example (direction : Fin 3) (line : ZMod 11) :=
  sum_sq_line_le (least := 1) (nonempty_of_few fifth_eleven) elevenNumbers_solve
    (solution_bounds most_eleven small_eleven elevenNumbers_solve direction line).1
    (most_eleven direction line) (by rw [ZMod.card]; norm_num) le_rfl

end Transformer.TwoBases.HiddenPairs
