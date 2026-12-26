module

public import Transformer.TwoBases.Cooldown.Constant

/-!
# A closed case of the 451,632 triples

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *With the numbers of the recipe*. The
pulls are the whole numbers from `1` to `10`, the kick is `1`, and every place begins at the rest of the
rate `0.01`. All triples hang on the same normal draws. Every margin is `7 / 2` times the spread that its
triple has after 3,058 updates of the cooldown.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Finset MeasureTheory

/-- The pull of a triple. -/
noncomputable def examplePull (triple : Fin 451632) : ℝ := 1 + (triple % 10 : ℕ)

/-- The rest of the rate `0.01` for this pull and the kick `1`. -/
noncomputable def exampleStart (triple : Fin 451632) : NNReal :=
  Real.toNNReal (1 ^ 2 * (1 / 100) / (examplePull triple * (2 - 1 / 100 * examplePull triple)))

/-- The margin, `7 / 2` times the spread after 3,058 updates of the cooldown. -/
noncomputable def exampleMargin (triple : Fin 451632) : ℝ :=
  7 / 2 * √(meanSquare (cooling (1 / 100) 44105) (examplePull triple) 1 (exampleStart triple) 3058)

lemma example_pull_mem (triple : Fin 451632) :
    3 / 4 ≤ examplePull triple ∧ examplePull triple ≤ 30 := by
  have : ((triple % 10 : ℕ) : ℝ) ≤ 9 := by exact_mod_cast (by lia : (triple % 10 : ℕ) ≤ 9)
  have : (0 : ℝ) ≤ (triple % 10 : ℕ) := Nat.cast_nonneg _
  unfold examplePull
  constructor <;> linarith

lemma coe_exampleStart (triple : Fin 451632) : (exampleStart triple : ℝ) =
    1 ^ 2 * (1 / 100) / (examplePull triple * (2 - 1 / 100 * examplePull triple)) := by
  obtain ⟨low, high⟩ := example_pull_mem triple
  exact Real.coe_toNNReal _ (div_nonneg (by norm_num) (mul_nonneg (by linarith) (by linarith)))

/-- All triples hang on the same draws, each with a pull of its own. -/
lemma example_runs (rate : ℕ → ℝ) (triple : Fin 451632) :
    IsNormalRun allDraws (fun time draws => draws (time + 1)) rate (examplePull triple) 1
      (exampleStart triple) (normalPlace rate (examplePull triple) 1 (exampleStart triple)) :=
  isNormalRun_normalPlace _ _ _ _

lemma example_start_mem (triple : Fin 451632) :
    1 ^ 2 * cooling (1 / 100) 44105 0 / (2 * examplePull triple) ≤ exampleStart triple ∧
      (exampleStart triple : ℝ) ≤ 1 ^ 2 * cooling (1 / 100) 44105 0 /
        (examplePull triple * (1 - examplePull triple * (1 / 100))) :=
  recipe_start_mem (example_pull_mem triple).1 (example_pull_mem triple).2 (coe_exampleStart triple)

example := recipe_wrong_file (Fintype.card_fin 451632) (example_runs _) example_pull_mem
  (fun _ => one_pos) (fun triple => (example_start_mem triple).1) (margin := exampleMargin) fun _ => rfl

example := recipe_wrong_end (Fintype.card_fin 451632) (example_runs _) example_pull_mem
  (fun _ => one_pos) (fun triple => (example_start_mem triple).1) (margin := exampleMargin) (fun _ => rfl)
  fun triple => (example_start_mem triple).2

example := constant_wrong (Fintype.card_fin 451632) example_pull_mem (fun _ => one_pos) coe_exampleStart
  (margin := exampleMargin) (fun _ => rfl) (example_runs _)

/-- The cooldown and the constant rate on the same draws. -/
example := cooldown_against_constant (Fintype.card_fin 451632) example_pull_mem (fun _ => one_pos)
  coe_exampleStart (margin := exampleMargin) (fun _ => rfl) (example_runs _) (example_runs _)

/-- The mean number of wrong answers of these triples between the two files, by `card_wrong_mem`. -/
example := card_wrong_mem (first := 3058) (later := 44105) (scale := 57) (margin := exampleMargin)
  (example_runs (cooling (1 / 100) 44105))
  (fun _ => mul_nonneg (by norm_num) (Real.sqrt_nonneg _)) (by norm_num)
  (recipe_spread_pos example_pull_mem (fun _ => one_pos) fun triple => (example_start_mem triple).1)
  (fun triple => by
    have := (recipe_fall (example_pull_mem triple).1 (example_pull_mem triple).2
      (example_start_mem triple).1 (example_start_mem triple).2).1
    have positive := meanSquare_nonneg (rate := cooling (1 / 100) 44105) (pull := examplePull triple)
      (kick := 1) (exampleStart triple).coe_nonneg 44105
    linarith)
  fun triple => by
    have := (recipe_fall (example_pull_mem triple).1 (example_pull_mem triple).2
      (example_start_mem triple).1 (example_start_mem triple).2).2
    have positive := meanSquare_nonneg (rate := cooling (1 / 100) 44105) (pull := examplePull triple)
      (kick := 1) (exampleStart triple).coe_nonneg 44105
    linarith

end Transformer.TwoBases.Cooldown
