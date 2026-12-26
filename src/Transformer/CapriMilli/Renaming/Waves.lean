module

public import Mathlib.Analysis.Fourier.ZMod
public import Transformer.CapriMilli.Renaming.Multiplied

/-!
# Capri-Milli v3: the waves of a network under new names

Source: `experiments/capri_milli_convergence/tracks/clock-waves.md` (commit `53e4a9965`, branch
`why-clock-waves`): "A wave **wins** if it has 5% or more of the clock's power", for the clock of
the scores of `experiments/capri_milli_mixed/README.md` and for the rows of the table. The theorems
are not in the source.

A reading gives some numbers to each residue: the normalized row of the token (`tableReading`), or
the mean score of the candidate at a distance from the answer (`clockReading`). `wavePower` is the
square of the size of a wave `k` in it, and `leadingWaves share` are the waves `k ≠ 0` with at least
`share` of the power of all of them. As a real reading has the same power at `k` and `-k`, the 5% of
the source, which counts `k` and `-k` as one of 48, is the share `1 / 40` here.

If the reading at `m v` is the old reading at `v`, then the power at `k` is the old power at `m k`
(`wavePower_moved`), and `k` leads exactly when `m k` did (`mem_leadingWaves_moved`). So
multiplication of the names moves the waves of the table (`mem_tableWaves_scaled`), and those of the
clock when the task moves along (`mem_clockWaves_scaled`).
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Channel Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open TwoBases (clockMean)

variable {shape : Shape} {length : ℕ} {channel : Type*} [Fintype channel]

/-- The power of the wave `frequency` in a reading: the sum over its numbers of
`|∑ v, e(-frequency v / 97) reading v|²`. -/
noncomputable def wavePower (reading : ZMod 97 → channel → ℝ) (frequency : ZMod 97) : ℝ :=
  ∑ place, ‖∑ residue, (ZMod.stdAddChar (-(frequency * residue)) : ℂ) *
    reading residue place‖ ^ 2

/-- The waves other than the constant with at least `share` of the power of all these waves. -/
def leadingWaves (share : ℝ) (reading : ZMod 97 → channel → ℝ) : Set (ZMod 97) :=
  {frequency | frequency ≠ 0 ∧
    share * ∑ other with other ≠ 0, wavePower reading other ≤ wavePower reading frequency}

/-- **When the residues are multiplied by `m`, the wave `k` has the power that `m k` had.** -/
theorem wavePower_moved (multiplier : (ZMod 97)ˣ) {first second : ZMod 97 → channel → ℝ}
    (moved : ∀ residue, second (multiplier * residue) = first residue) (frequency : ZMod 97) :
    wavePower second frequency = wavePower first (multiplier * frequency) := by
  refine Finset.sum_congr rfl fun place _ => congrArg (‖·‖ ^ 2) ?_
  rw [← Equiv.sum_comp (Units.mulLeft multiplier)]
  refine Finset.sum_congr rfl fun residue _ => ?_
  rw [Units.mulLeft_apply, moved, mul_left_comm, mul_assoc]

/-- **When the residues are multiplied by `m`, the wave `k` leads exactly when `m k` led.** -/
theorem mem_leadingWaves_moved (multiplier : (ZMod 97)ˣ) {first second : ZMod 97 → channel → ℝ}
    (moved : ∀ residue, second (multiplier * residue) = first residue) (share : ℝ)
    (frequency : ZMod 97) : frequency ∈ leadingWaves share second ↔
      multiplier * frequency ∈ leadingWaves share first := by
  have total : ∑ other with other ≠ 0, wavePower second other =
      ∑ other with other ≠ 0, wavePower first other := by
    simp only [Finset.sum_filter, wavePower_moved multiplier moved]
    rw [← Equiv.sum_comp (Units.mulLeft multiplier) fun other =>
      if other ≠ 0 then wavePower first other else 0]
    exact Finset.sum_congr rfl fun other _ => by
      simp only [Units.mulLeft_apply, ne_eq, Units.mul_right_eq_zero]
  refine and_congr (not_congr (Units.mul_right_eq_zero multiplier).symm) ?_
  rw [total, wavePower_moved multiplier moved]

/-- The normalized row of the table at the token of a residue. -/
noncomputable def tableReading (weights : Weights (divisionShape shape)) :
    ZMod 97 → Channel (divisionShape shape).toShape → ℝ :=
  fun residue => tableRow weights (residueToken residue)

/-- The clock of the scores: the mean over all triples of the logit of the candidate at each
distance from the right answer. `lesson` is the window of each triple, `target` its answer, and
`candidate` the token of each residue as an answer. -/
noncomputable def clockReading (activation : ℝ → ℝ) (lesson : Question → Lesson shape length)
    (candidate : ZMod 97 → Token shape.toShape) (target : Question → ZMod 97)
    (weights : Weights shape) : ZMod 97 → Unit → ℝ :=
  fun distance _ => clockMean target (fun question residue =>
    lessonLogits activation weights (lesson question) (candidate residue)) distance

/-- The clock for a task on the windows `a, b, c`. -/
noncomputable def taskClock (activation : ℝ → ℝ) (target : Question → ZMod 97)
    (weights : Weights (divisionShape shape)) : ZMod 97 → Unit → ℝ :=
  clockReading activation (questionLesson target) residueToken target weights

theorem tableReading_scaled (multiplier : (ZMod 97)ˣ) (weights : Weights (divisionShape shape))
    (residue : ZMod 97) : tableReading (renamed (scaledNames multiplier) weights)
      (multiplier * residue) = tableReading weights residue :=
  (congrArg (tableRow _) (scaledNames_token multiplier residue).symm).trans
    (tableRow_renamed (scaledNames multiplier) weights (residueToken residue))

/-- The clock of scores that a permutation of the questions carries over is the old clock. -/
theorem clockMean_moved {question : Type*} [Fintype question] (move : Equiv.Perm question)
    {first second : question → ZMod 97} {old new : question → ZMod 97 → ℝ}
    {distance other : ZMod 97}
    (same : ∀ one, new (move one) (second (move one) + other) = old one (first one + distance)) :
    clockMean second new other = clockMean first old distance := by
  unfold clockMean
  rw [← Equiv.sum_comp move]
  exact congrArg (· / _) (Finset.sum_congr rfl fun one _ => same one)

/-- **The clock moves with the names**: when the lessons, the answers and the tokens of the
candidates are multiplied by `m`, the clock of the renamed checkpoint has at the distance `m d` the
value that the old one had at `d`. -/
theorem clockReading_moved (activation : ℝ → ℝ) {names : Equiv.Perm (Token shape.toShape)}
    {move : Equiv.Perm Question} (multiplier : (ZMod 97)ˣ)
    {first second : Question → Lesson shape length} {candidate : ZMod 97 → Token shape.toShape}
    {old new : Question → ZMod 97}
    (lessons : ∀ question, second (move question) = (first question).renamed names)
    (candidates : ∀ residue, candidate (multiplier * residue) = names (candidate residue))
    (answers : ∀ question, new (move question) = multiplier * old question)
    (weights : Weights shape) (distance : ZMod 97) :
    clockReading activation second candidate new (renamed names weights) (multiplier * distance) =
      clockReading activation first candidate old weights distance := by
  funext _
  refine clockMean_moved move fun question => ?_
  rw [lessons, answers, ← mul_add, candidates, lessonLogits_renamed]

/-- The leading waves of the table move with the names. -/
theorem mem_tableWaves_scaled (share : ℝ) (multiplier : (ZMod 97)ˣ)
    (weights : Weights (divisionShape shape)) (frequency : ZMod 97) :
    frequency ∈ leadingWaves share (tableReading (renamed (scaledNames multiplier) weights)) ↔
      multiplier * frequency ∈ leadingWaves share (tableReading weights) :=
  mem_leadingWaves_moved multiplier (tableReading_scaled multiplier weights) share frequency

/-- **The leading waves of the clock move with the names and the task**: for `m n (a / b) + c` the
wave `k` leads at the renamed checkpoint exactly when `m k` led at the old one for
`n (a / b) + c`. -/
theorem mem_clockWaves_scaled (activation : ℝ → ℝ) (share : ℝ) (multiplier factor : (ZMod 97)ˣ)
    (weights : Weights (divisionShape shape)) (frequency : ZMod 97) :
    frequency ∈ leadingWaves share (taskClock activation (multipliedAnswer (multiplier * factor))
        (renamed (scaledNames multiplier) weights)) ↔
      multiplier * frequency ∈ leadingWaves share
        (taskClock activation (multipliedAnswer factor) weights) :=
  mem_leadingWaves_moved multiplier (clockReading_moved activation multiplier
    (questionLesson_scaled multiplier factor) (fun _ => (scaledNames_token _ _).symm)
      (multipliedAnswer_scaled multiplier factor) weights) share frequency

/-! The witnesses: a reading that is `1` at the residue `1` and `0` elsewhere, moved by `m`, and two
questions with the answers `1` and `2` that change places, each with the score `1` at the distance
`3` from its answer. -/

example (multiplier : (ZMod 97)ˣ) (frequency : ZMod 97) := mem_leadingWaves_moved multiplier
  (first := fun residue (_ : Unit) => if residue = 1 then (1 : ℝ) else 0)
  (second := fun residue _ => if ↑multiplier⁻¹ * residue = 1 then 1 else 0)
  (fun residue => by simp only [Units.inv_mul_cancel_left]) (1 / 40) frequency

example (multiplier : (ZMod 97)ˣ) (weights : Weights trainedShape) (frequency : ZMod 97) :=
  wavePower_moved multiplier (tableReading_scaled (shape := trainedShape) multiplier weights)
    frequency

example (multiplier factor : (ZMod 97)ˣ) (weights : Weights (divisionShape trainedShape))
    (distance : ZMod 97) :
    taskClock Landscape.Neural.silu (multipliedAnswer (multiplier * factor))
        (renamed (scaledNames multiplier) weights) (multiplier * distance) =
      taskClock Landscape.Neural.silu (multipliedAnswer factor) weights distance :=
  clockReading_moved Landscape.Neural.silu multiplier (questionLesson_scaled multiplier factor)
    (fun residue => (scaledNames_token multiplier residue).symm)
    (multipliedAnswer_scaled multiplier factor) weights distance

example := clockMean_moved (Equiv.swap (0 : Fin 2) 1) (first := ![1, 2]) (second := ![2, 1])
  (old := fun one residue => if residue = ![1, 2] one + 3 then 1 else 0)
  (new := fun one residue => if residue = ![2, 1] one + 3 then 1 else 0) (distance := 3)
  (other := 3) fun one => by fin_cases one <;> simp

end Transformer.CapriMilli.Renaming
