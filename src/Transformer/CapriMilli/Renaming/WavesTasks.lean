module

public import Transformer.CapriMilli.Renaming.Waves

/-!
# Capri-Milli v3: what the names say of the waves of `a / b + c`

Source: the reading 1 of `experiments/capri_milli_convergence/tracks/clock-waves.md` (commit
`53e4a9965`, branch `why-clock-waves`), "No frequency is favoured";
`experiments/capri_milli_v3/capri_milli_v3.cu` and `experiments/capri_milli_mixed/src/data.rs` for
the training. The theorems are not in the source.

A rule reads a set of waves from the weights. It may know the task, as the clock does, and it moves
with the names: `k` is among the waves of the renamed checkpoint, read for `m n (a / b) + c`,
exactly when `m k` was among those of the old one, read for `n (a / b) + c`. The leading waves of
the table and those of the clock are such rules (`Waves`).

For every such rule and after every update:

* `chance_wave_multiplied`: the chance of the wave `k` in the training on `m n (a / b) + c` is that
  of the wave `m k` in the training on `n (a / b) + c`.
* `chance_wave_eq_chance_one`: so the chance of the wave `k` for `a / b + c` is the chance of the
  wave `1` for `k (a / b) + c`. The question whether all waves are as likely for the one task is the
  question whether the `96` tasks find the wave `1` as often as each other. The names leave it open.
* `sum_chance_wave_eq`: over the `96` tasks together all waves but the constant are as likely.

The source counts the waves of the cohort only in the runs that got 90% of the hidden pairs right. A
rule of this file sees the weights and not the draw, so it cannot say which pairs were hidden.
`WavesCounted` has the first two theorems' content for the runs that count.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (answer)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- A rule that reads waves from the weights, knowing the task `n (a / b) + c`, and that moves with
the names. -/
def MovesWithNames (rule : (ZMod 97)ˣ → Weights (divisionShape shape) → Set (ZMod 97)) : Prop :=
  ∀ multiplier factor weights frequency,
    frequency ∈ rule (multiplier * factor) (renamed (scaledNames multiplier) weights) ↔
      multiplier * frequency ∈ rule factor weights

/-- The leading waves of the table are such a rule. -/
theorem movesWithNames_table (share : ℝ) :
    MovesWithNames (shape := shape) fun _ weights => leadingWaves share (tableReading weights) :=
  fun multiplier _ weights => mem_tableWaves_scaled share multiplier weights

/-- **The leading waves of the clock are such a rule.** -/
theorem movesWithNames_clock (activation : ℝ → ℝ) (share : ℝ) :
    MovesWithNames (shape := shape) fun factor weights =>
      leadingWaves share (taskClock activation (multipliedAnswer factor) weights) :=
  mem_clockWaves_scaled activation share

variable {rule : (ZMod 97)ˣ → Weights (divisionShape shape) → Set (ZMod 97)}

/-- **The wave `k` for `m n (a / b) + c` has the chance of the wave `m k` for `n (a / b) + c`**,
after every update, for every recipe and every rule that moves with the names. -/
theorem chance_wave_multiplied (moves : MovesWithNames rule) (multiplier factor : (ZMod 97)ˣ)
    (recipe : Recipe position) (step : ℕ) (frequency : ZMod 97) :
    trainedChance recipe (questionLesson (multipliedAnswer (multiplier * factor))) step
        (fun weights => frequency ∈ rule (multiplier * factor) weights) =
      trainedChance recipe (questionLesson (multipliedAnswer factor)) step
        fun weights => multiplier * frequency ∈ rule factor weights := by
  rw [trainedChance_multiplied]
  simp only [moves multiplier factor]

/-- **The chance of the wave `k` for `a / b + c` is the chance of the wave `1` for
`k (a / b) + c`.** It compares two trainings, and not two waves of one training. -/
theorem chance_wave_eq_chance_one (moves : MovesWithNames rule) (frequency : (ZMod 97)ˣ)
    (recipe : Recipe position) (step : ℕ) :
    trainedChance recipe (questionLesson answer) step
        (fun weights => (frequency : ZMod 97) ∈ rule 1 weights) =
      trainedChance recipe (questionLesson (multipliedAnswer frequency)) step
        fun weights => 1 ∈ rule frequency weights := by
  have law := chance_wave_multiplied moves frequency 1 recipe step 1
  rw [multipliedAnswer_one, mul_one, mul_one] at law
  exact law.symm

/-- **Over the `96` tasks `m (a / b) + c` together all waves are as likely**: the sum of the chances
of the wave `k` does not depend on `k ≠ 0`. So if the multiplier of the task were drawn evenly too,
each wave would have one chance. -/
theorem sum_chance_wave_eq (moves : MovesWithNames rule) (first second : (ZMod 97)ˣ)
    (recipe : Recipe position) (step : ℕ) :
    ∑ multiplier, trainedChance recipe (questionLesson (multipliedAnswer multiplier)) step
        (fun weights => (first : ZMod 97) ∈ rule multiplier weights) =
      ∑ multiplier, trainedChance recipe (questionLesson (multipliedAnswer multiplier)) step
        fun weights => (second : ZMod 97) ∈ rule multiplier weights := by
  have each (frequency : (ZMod 97)ˣ) :
      ∑ multiplier, trainedChance recipe (questionLesson (multipliedAnswer multiplier)) step
          (fun weights => (frequency : ZMod 97) ∈ rule multiplier weights) =
        ∑ other : (ZMod 97)ˣ, trainedChance recipe (questionLesson (multipliedAnswer 1)) step
          fun weights => (other : ZMod 97) ∈ rule 1 weights := by
    rw [← Equiv.sum_comp (Equiv.mulRight frequency) fun other : (ZMod 97)ˣ =>
      trainedChance recipe (questionLesson (multipliedAnswer 1)) step
        fun weights => (other : ZMod 97) ∈ rule 1 weights]
    refine Finset.sum_congr rfl fun multiplier _ => ?_
    have law := chance_wave_multiplied moves multiplier 1 recipe step frequency
    rw [mul_one] at law
    exact law
  rw [each, each]

/-! The witnesses: the clock's waves with 5% of the power, counted as in the source, at the recorded
shape and with the recipe of the ten seeds. The first compares the wave `3` for `- (a / b) + c` with
the wave `-3` for `a / b + c`. -/

example (places : ℕ → Fin 2048 → ℕ) := chance_wave_multiplied
  (movesWithNames_clock (shape := trainedShape) Landscape.Neural.silu (1 / 40)) (-1) 1
  (recordedRecipe places) 441047 3

example (frequency : (ZMod 97)ˣ) (places : ℕ → Fin 2048 → ℕ) := chance_wave_eq_chance_one
  (movesWithNames_clock (shape := trainedShape) Landscape.Neural.silu (1 / 40)) frequency
  (recordedRecipe places) 441047

example (first second : (ZMod 97)ˣ) (places : ℕ → Fin 2048 → ℕ) := sum_chance_wave_eq
  (movesWithNames_table (shape := trainedShape) (1 / 40)) first second (recordedRecipe places)
  441047

end Transformer.CapriMilli.Renaming
