module

public import Transformer.CapriMilli.Renaming.Answered

/-!
# Capri-Milli v3: a program that learns `a / b + c` has not the symmetry of the waves

Source: `experiments/capri_milli_convergence/tracks/clock-waves.md`: "So the law of the whole run is
the same after the map, and each of the 48 frequencies wins with one probability";
`experiments/capri_milli_convergence/task.md`: the ten recorded seeds "end with every answer right".
The theorems are not in the source. They put the two sentences side by side.

A network answers at most one of the `96` tasks `m (a / b) + c` right (`Answered`). If the law of
the weights were kept by multiplying the names, each of the tasks would be answered with one chance,
so that of `a / b + c` would be at most `1 / 96`. So for every recipe and after every update one of
two things holds:

* `right_le_or_law_moves`: the training on `a / b + c` ends with all answers right with a chance of
  at most `1 / 96`, or the law of its weights changes when the names are multiplied by some `m`;
* `right_le_or_waves_uneven`: the same, or some rule that reads waves from the weights and moves
  with the names has two waves `k ≠ 0` with different chances.

Ten of ten seeds ended right. If they were independent draws with a chance of at most `1 / 96` each,
that would have a chance of at most `96⁻¹⁰`. So what the recorded runs did speaks against the quoted
symmetry, and no better proof can supply it. The theorems are about real arithmetic, and that the
chance of right answers is large is an observation and not proved.

The rule of the second theorem is `answeredWaves`, made for the proof. Whether the leading waves of
the clock are as likely as each other for the recorded network is open: the names do not say so
(`Tasks`), and nothing here says the contrary.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (analyticAt_silu)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- **The training answers `a / b + c` with a chance of at most `1 / 96`, or its waves are not all
as likely.** For every recipe with an analytic activation and `ε > 0`, and after every update: the
chance that all `903264` answers are right is at most `1 / 96`, or some rule that reads waves from
the weights and moves with the names has two waves `k ≠ 0` with different chances. The rule is made
for the proof, and the theorem does not say that the clock has such waves. -/
theorem right_le_or_waves_uneven (recipe : Recipe position)
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps)
    (step : ℕ) :
    trainedChance (shape := divisionShape shape) recipe (questionLesson answer) step
        (AllRight recipe.activation answer) ≤ 1 / 96 ∨
      ∃ rule : Weights (divisionShape shape) → Set (ZMod 97),
        (∀ multiplier weights frequency,
          frequency ∈ rule (renamed (scaledNames multiplier) weights) ↔
            multiplier * frequency ∈ rule weights) ∧
        ∃ first second : (ZMod 97)ˣ,
          trainedChance recipe (questionLesson answer) step
              (fun weights => (first : ZMod 97) ∈ rule weights) ≠
            trainedChance recipe (questionLesson answer) step
              fun weights => (second : ZMod 97) ∈ rule weights := by
  refine or_iff_not_imp_right.2 fun even => ?_
  push Not at even
  have equal := even (answeredWaves recipe.activation) (mem_answeredWaves_scaled _)
  have total := sum_trainedChance_le_one (shape := divisionShape shape) smooth eps_pos
    (questionLesson answer) step
    (property := fun (frequency : (ZMod 97)ˣ) weights =>
      AllRight recipe.activation (multipliedAnswer frequency) weights)
    (fun frequency => (isOpen_allRight smooth (multipliedAnswer frequency)).measurableSet)
    fun _ _ _ => eq_of_allRight
  have same (factor : (ZMod 97)ˣ) : trainedChance (shape := divisionShape shape) recipe
      (questionLesson answer) step (AllRight recipe.activation (multipliedAnswer factor)) =
        trainedChance (shape := divisionShape shape) recipe (questionLesson answer) step
          (AllRight recipe.activation answer) := by
    have both := equal factor⁻¹ 1
    simp only [mem_answeredWaves, inv_inv, inv_one, multipliedAnswer_one] at both
    exact both
  rw [Finset.sum_congr rfl fun factor _ => same factor, Finset.sum_const, Finset.card_univ,
    TwoBases.card_units97, nsmul_eq_mul, mul_comm] at total
  exact (ENNReal.le_div_iff_mul_le (.inl (by norm_num)) (.inl (by norm_num))).2 total

/-- **The training answers `a / b + c` with a chance of at most `1 / 96`, or the law of its weights
is not kept by the multiplications.** The second case is a property of the weights after the update
that gets another chance when the rows are renamed by some `m`. So the sentence "the law of the
whole run is the same after the map" can only be true of a program that learns the task with a
chance of at most `1 / 96`. -/
theorem right_le_or_law_moves (recipe : Recipe position)
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps)
    (step : ℕ) :
    trainedChance (shape := divisionShape shape) recipe (questionLesson answer) step
        (AllRight recipe.activation answer) ≤ 1 / 96 ∨
      ∃ (multiplier : (ZMod 97)ˣ) (property : Weights (divisionShape shape) → Prop),
        trainedChance recipe (questionLesson answer) step
            (fun weights => property (renamed (scaledNames multiplier) weights)) ≠
          trainedChance recipe (questionLesson answer) step property := by
  refine (right_le_or_waves_uneven (shape := shape) recipe smooth eps_pos step).imp_right ?_
  rintro ⟨rule, moves, first, second, uneven⟩
  refine ⟨second / first, fun weights => (first : ZMod 97) ∈ rule weights, fun same => uneven ?_⟩
  have image : ((second / first : (ZMod 97)ˣ) : ZMod 97) * first = second := by
    rw [← Units.val_mul, div_mul_cancel]
  simp only [moves, image] at same
  exact same.symm

/-! The witness: the recorded shape and the recipe of the ten seeds, after the last update. -/

example (places : ℕ → Fin 2048 → ℕ) := right_le_or_law_moves (shape := trainedShape)
  (recordedRecipe places) analyticAt_silu (by norm_num [recordedRecipe, trainedHyper]) 441047

end Transformer.CapriMilli.Renaming
