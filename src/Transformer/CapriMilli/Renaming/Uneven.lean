module

public import Transformer.CapriMilli.Renaming.Answered

/-!
# Capri-Milli v3: a law that all multiplications keep leaves `a / b + c` a chance of `1 / 96`

Source: `experiments/capri_milli_convergence/tracks/clock-waves.md` (commit `53e4a9965`, branch
`why-clock-waves`): "So the law of the whole run is the same after the map, and each of the 48
frequencies wins with one probability"; `experiments/capri_milli_convergence/task.md`: the ten
recorded seeds "end with every answer right". The theorems are not in the source.

The quoted sentence has two halves. This file is about the first one, "the law of the whole run is
the same after the map", read as: the law of the weights is kept when the rows are multiplied
by `m`.

A network answers at most one of the `96` tasks `m (a / b) + c` right (`Answered`). If the law of
the weights were kept by all multiplications, each of these tasks would be answered with one chance,
so that of `a / b + c` would be at most `1 / 96`. So for every recipe with an analytic activation
and `ε > 0`, and after every update, one of two things holds (`right_le_or_law_moves`): the
training on `a / b + c` has all answers right with a chance of at most `1 / 96`, or the law of its
weights changes when the names are multiplied by some `m`. Before the first update the first holds,
for the law is kept then (`trainedChance_zero_renamed`). After it the law does change, for all first
rates but isolated ones (`FirstUpdate`). For a later update the theorem does not decide.

Ten of ten seeds ended right, by the count of the program, which takes the first of the largest
logits (`RightOn` asks for a strictly largest one). If they were independent draws with a chance of
at most `1 / 96` each, that would have a chance of at most `96⁻¹⁰`. So the recorded runs speak
against the first half of the sentence at the end of training. That is an observation and not
proved, and the theorems are about real arithmetic.

The second half, that each frequency of the clock wins with one probability, is not touched.
`right_le_or_waves_uneven` has a rule that moves with the names and reads two waves with different
chances, but its "wave" is a label for the task that the network answers (`answeredWaves`), so it
says no more than the first theorem. Whether the leading waves of the clock are as likely as each
other for the recorded network is open.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (analyticAt_silu)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- **The training answers `a / b + c` with a chance of at most `1 / 96`, or some rule that moves
with the names is uneven.** For every recipe with an analytic activation and `ε > 0`, and after
every update: the chance that all `903264` answers are right is at most `1 / 96`, or some rule that
reads waves from the weights and moves with the names has two waves `k ≠ 0` with different chances.
The rule is made for the proof: the "wave" `k` that it reads means that the network answers the task
`(1 / k) (a / b) + c`. So the theorem says nothing of the waves of the table or of the clock. -/
theorem right_le_or_waves_uneven (recipe : Recipe position)
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps)
    (step : ℕ) :
    trainedChance (shape := divisionShape shape) recipe (questionLesson answer) step
        (AllRight recipe.activation answer) ≤ 1 / 96 ∨
      ∃ rule : Weights (divisionShape shape) → Set (ZMod 97),
        (∀ frequency, MeasurableSet {weights | frequency ∈ rule weights}) ∧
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
  have equal := even (answeredWaves recipe.activation) (measurableSet_answeredWaves smooth)
    (mem_answeredWaves_scaled _)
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
is not kept by the multiplications.** This holds for every recipe with an analytic activation and
`ε > 0`, after every update. In the second case some measurable property of the weights gets another
chance when the rows are renamed by some `m`. The theorem does not say which case holds, nor that a
run learns the task. -/
theorem right_le_or_law_moves (recipe : Recipe position)
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps)
    (step : ℕ) :
    trainedChance (shape := divisionShape shape) recipe (questionLesson answer) step
        (AllRight recipe.activation answer) ≤ 1 / 96 ∨
      ∃ (multiplier : (ZMod 97)ˣ) (property : Weights (divisionShape shape) → Prop),
        MeasurableSet {weights | property weights} ∧
        trainedChance recipe (questionLesson answer) step
            (fun weights => property (renamed (scaledNames multiplier) weights)) ≠
          trainedChance recipe (questionLesson answer) step property := by
  refine (right_le_or_waves_uneven (shape := shape) recipe smooth eps_pos step).imp_right ?_
  rintro ⟨rule, measurable, moves, first, second, uneven⟩
  refine ⟨second / first, fun weights => (first : ZMod 97) ∈ rule weights, measurable _,
    fun same => uneven ?_⟩
  have image : ((second / first : (ZMod 97)ˣ) : ZMod 97) * first = second := by
    rw [← Units.val_mul, div_mul_cancel]
  simp only [moves, image] at same
  exact same.symm

/-- Before the first update the first case holds: a random start has all answers to `a / b + c`
right with a chance of at most `1 / 96`. -/
theorem chance_right_zero_le (recipe : Recipe position)
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps) :
    trainedChance (shape := divisionShape shape) recipe (questionLesson answer) 0
      (AllRight recipe.activation answer) ≤ 1 / 96 :=
  (right_le_or_law_moves recipe smooth eps_pos 0).resolve_right
    fun ⟨multiplier, property, _, moved⟩ =>
      moved (trainedChance_zero_renamed (scaledNames multiplier) recipe _ property)

/-! The witnesses: the recorded shape and the recipe of the ten seeds, after the last update. -/

example (places : ℕ → Fin 2048 → ℕ) := right_le_or_waves_uneven (shape := trainedShape)
  (recordedRecipe places) analyticAt_silu (by norm_num [recordedRecipe, trainedHyper]) 441047

example (places : ℕ → Fin 2048 → ℕ) := right_le_or_law_moves (shape := trainedShape)
  (recordedRecipe places) analyticAt_silu (by norm_num [recordedRecipe, trainedHyper]) 441047

example (places : ℕ → Fin 2048 → ℕ) := chance_right_zero_le (shape := trainedShape)
  (recordedRecipe places) analyticAt_silu (by norm_num [recordedRecipe, trainedHyper])

end Transformer.CapriMilli.Renaming
