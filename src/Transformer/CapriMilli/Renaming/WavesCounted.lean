module

public import Transformer.CapriMilli.Renaming.WavesTasks

/-!
# Capri-Milli v3: the waves of the runs that got the hidden pairs right

Source: `experiments/capri_milli_convergence/tracks/clock-waves.md` (commit `53e4a9965`, branch
`why-clock-waves`): of the cohort "only seeds with 90% or more of the hidden pairs right count". The
theorems are not in the source.

A rule that reads waves from the weights alone cannot say this, for which pairs are hidden is part
of the draw. Here a rule may read the shuffles too (`MovesWithDraw`). The waves of any rule of
`WavesTasks`, counted only when enough of the triples of the hidden pairs are right, are such a rule
(`movesWithDraw_counted`). So `chance_wave_eq_chance_one` holds for them as well
(`chance_counted_wave_eq_chance_one`): the chance that a run on `a / b + c` counts and has the wave
`k` is the chance that a run on `k (a / b) + c` counts and has the wave `1`. As there, two waves of
one training are not compared.

The source has the share of the hidden pairs from the reports of a run, which look at a part of
these triples. Here it is the share of all of them.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (silu)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- A rule that reads waves from the shuffles and the weights, knowing the task `n (a / b) + c`, and
that moves with the names. -/
def MovesWithDraw (rule : (ZMod 97)ˣ → Shuffle × PairShuffle → Weights (divisionShape shape) →
    Set (ZMod 97)) : Prop :=
  ∀ multiplier factor draw weights frequency,
    frequency ∈ rule (multiplier * factor)
        (movedDraw (scaledQuestion multiplier) (scaledPair multiplier) draw)
          (renamed (scaledNames multiplier) weights) ↔
      multiplier * frequency ∈ rule factor draw weights

/-- The triples of the hidden pairs with a property. -/
noncomputable def hiddenCount (count : ℕ) (pairs : PairShuffle) (property : Question → Prop) : ℕ :=
  open scoped Classical in
  (Finset.univ.filter fun question => isHidden count pairs question = true ∧ property question).card

/-- At least the part `share` of the triples of the hidden pairs is answered right. -/
def HiddenRight (activation : ℝ → ℝ) (count : ℕ) (share : ℝ) (target : Question → ZMod 97)
    (draw : Shuffle × PairShuffle) (weights : Weights (divisionShape shape)) : Prop :=
  share * hiddenCount count draw.2 (fun _ => True) ≤
    hiddenCount count draw.2 fun question =>
      RightOn activation weights (questionLesson target question)

theorem hiddenCount_moved {move : Equiv.Perm Question}
    {pairMove : Equiv.Perm (ZMod 97 × ZMod 97)}
    (pairs : ∀ question, pairOf (move question) = pairMove (pairOf question)) (count : ℕ)
    (draw : Shuffle × PairShuffle) {first second : Question → Prop}
    (same : ∀ question, second (move question) ↔ first question) :
    hiddenCount count (movedDraw move pairMove draw).2 second = hiddenCount count draw.2 first := by
  classical
  refine (Finset.card_equiv move fun question => ?_).symm
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, same, isHidden_moved pairs]

theorem hiddenRight_scaled (multiplier factor : (ZMod 97)ˣ) (activation : ℝ → ℝ) (count : ℕ)
    (share : ℝ) (draw : Shuffle × PairShuffle) (weights : Weights (divisionShape shape)) :
    HiddenRight activation count share (multipliedAnswer (multiplier * factor))
        (movedDraw (scaledQuestion multiplier) (scaledPair multiplier) draw)
          (renamed (scaledNames multiplier) weights) ↔
      HiddenRight activation count share (multipliedAnswer factor) draw weights := by
  unfold HiddenRight
  rw [hiddenCount_moved (pairOf_scaled multiplier) count draw (first := fun _ => True)
      fun _ => Iff.rfl,
    hiddenCount_moved (pairOf_scaled multiplier) count draw
      (first := fun question => RightOn activation weights
        (questionLesson (multipliedAnswer factor) question)) fun question => by
          rw [questionLesson_scaled]
          exact rightOn_renamed _ weights activation _]

/-- The waves of a rule, counted only when enough of the hidden pairs are right. -/
def countedWaves (activation : ℝ → ℝ) (count : ℕ) (share : ℝ)
    (rule : (ZMod 97)ˣ → Weights (divisionShape shape) → Set (ZMod 97)) (factor : (ZMod 97)ˣ)
    (draw : Shuffle × PairShuffle) (weights : Weights (divisionShape shape)) : Set (ZMod 97) :=
  {frequency | HiddenRight activation count share (multipliedAnswer factor) draw weights ∧
    frequency ∈ rule factor weights}

variable {rule : (ZMod 97)ˣ → Weights (divisionShape shape) → Set (ZMod 97)}

/-- **The counted waves move with the names and the shuffles.** -/
theorem movesWithDraw_counted (moves : MovesWithNames rule) (activation : ℝ → ℝ) (count : ℕ)
    (share : ℝ) : MovesWithDraw (countedWaves activation count share rule) :=
  fun multiplier factor draw weights frequency =>
    and_congr (hiddenRight_scaled multiplier factor activation count share draw weights)
      (moves multiplier factor weights frequency)

/-- **The wave `k` for `a / b + c` has the chance of the wave `1` for `k (a / b) + c`**, for every
rule that reads the shuffles and the weights and moves with the names. It compares two trainings,
and not two waves of one training. -/
theorem chance_drawn_wave_eq_chance_one {rule : (ZMod 97)ˣ → Shuffle × PairShuffle →
      Weights (divisionShape shape) → Set (ZMod 97)} (moves : MovesWithDraw rule)
    (frequency : (ZMod 97)ˣ) (recipe : Recipe position) (step : ℕ) :
    evenChance (programStart (divisionShape shape)) (fun draw start => (frequency : ZMod 97) ∈
        rule 1 draw (trainedPath recipe (questionLesson answer) draw start step)) =
      evenChance (programStart (divisionShape shape)) fun draw start => 1 ∈ rule frequency draw
        (trainedPath recipe (questionLesson (multipliedAnswer frequency)) draw start step) := by
  have law := chance_multiplied (shape := shape) frequency 1 recipe fun draw path =>
    1 ∈ rule (frequency * 1) draw (path step)
  rw [mul_one, multipliedAnswer_one] at law
  refine Eq.trans (evenChance_congr _ fun draw start => ?_) law.symm
  have moved := moves frequency 1 draw
    (trainedPath recipe (questionLesson answer) draw start step) 1
  rw [mul_one, mul_one] at moved
  exact moved.symm

/-- **The same for the runs that count**, with at least the part `share` of the hidden pairs
right. -/
theorem chance_counted_wave_eq_chance_one (moves : MovesWithNames rule) (share : ℝ)
    (frequency : (ZMod 97)ˣ) (recipe : Recipe position) (step : ℕ) :
    evenChance (programStart (divisionShape shape)) (fun draw start =>
        (frequency : ZMod 97) ∈ countedWaves recipe.activation recipe.hiddenPairs share rule 1 draw
          (trainedPath recipe (questionLesson answer) draw start step)) =
      evenChance (programStart (divisionShape shape)) fun draw start =>
        1 ∈ countedWaves recipe.activation recipe.hiddenPairs share rule frequency draw
          (trainedPath recipe (questionLesson (multipliedAnswer frequency)) draw start step) :=
  chance_drawn_wave_eq_chance_one (movesWithDraw_counted moves _ _ _) frequency recipe step

/-! The witness: the leading waves of the clock at the update `160000`, in the runs of the recorded
recipe with 90% of the hidden pairs right. -/

example (frequency : (ZMod 97)ˣ) (places : ℕ → Fin 2048 → ℕ) := chance_counted_wave_eq_chance_one
  (movesWithNames_clock (shape := trainedShape) silu (1 / 40)) (9 / 10) frequency
  (recordedRecipe places) 160000

example := movesWithDraw_counted (movesWithNames_table (shape := trainedShape) (1 / 40)) silu 500
  (9 / 10)

example (frequency : (ZMod 97)ˣ) (places : ℕ → Fin 2048 → ℕ) := chance_drawn_wave_eq_chance_one
  (movesWithDraw_counted (movesWithNames_table (shape := trainedShape) (1 / 40)) silu 500 (9 / 10))
  frequency (recordedRecipe places) 160000

example (draw : Shuffle × PairShuffle) := hiddenCount_moved (pairOf_scaled (-1)) 500 draw
  (first := fun question => question.2 = 1) (second := fun question => question.2 = -1)
  fun question => by
    change ((-1 : (ZMod 97)ˣ) : ZMod 97) * question.2 = -1 ↔ _
    rw [Units.val_neg, Units.val_one, neg_one_mul, neg_inj]

end Transformer.CapriMilli.Renaming
