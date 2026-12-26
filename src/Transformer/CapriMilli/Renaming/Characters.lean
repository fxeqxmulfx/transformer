module

public import Transformer.CapriMilli.Renaming.Apart

/-!
# Capri-Milli v3: what the names say of the characters of `a / b`

Source: `experiments/capri_milli_convergence/tracks/clock-waves.md` (commit `53e4a9965`, branch
`why-clock-waves`), item 5: "the map multiplies each character's part by a phase `χ(m)` and leaves
its size"; `experiments/capri_milli_convergence/tracks/characters.md` (commit `d9a5a7d85`, branch
`why-characters`): the state at `b`, its mean over the
windows with one quotient `x`, and its power in the characters of `x`. The theorems are not in the
source.

`quotientReading` is the stream after some of the blocks at one position, as a function of the
quotient `x`: its mean over the windows with this quotient.

With the program's one table the renaming by `m` leaves `x` alone, so this function does not change
at all (`quotientReading_scaled`), and it has one law for all `96` tasks `m (a / b) + c`
(`chance_quotient_multiplied`). So those tasks have the same characters of `x` at `b`, with the same
phases, and the same waves of `x`, each with the same chance. The theorems compare trainings on
different tasks, and no two characters of one training. `CharactersApart` has what a renaming does
when `b` has rows of its own.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Channel Row Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open TwoBases (pairQuestion)

variable {shape : Shape} {length : ℕ} {position : Type*} [Fintype position]

/-- The stream of a window after the first `depth` blocks of the first pass. -/
noncomputable def streamAfter (activation : ℝ → ℝ) (weights : Weights shape) (depth : ℕ)
    (tokens : Fin length → Token shape.toShape) : Fin length → Row shape.toShape ℝ :=
  ((List.finRange (shape.layers : ℕ)).take depth).foldl
    (fun current block => visitWith activation weights block current)
      fun place => tableRow weights (tokens place)

/-- **No stream sees the names.** -/
theorem streamAfter_renamed (names : Equiv.Perm (Token shape.toShape)) (activation : ℝ → ℝ)
    (weights : Weights shape) (depth : ℕ) (tokens : Fin length → Token shape.toShape) :
    streamAfter activation (renamed names weights) depth (names ∘ tokens) =
      streamAfter activation weights depth tokens := by
  have rows : (fun place => tableRow (renamed names weights) ((names ∘ tokens) place)) =
      fun place => tableRow weights (tokens place) :=
    funext fun place => tableRow_renamed names weights (tokens place)
  unfold streamAfter
  rw [rows]
  rfl

/-- The stream at one position as a function of the quotient: the mean over the `96 · 97` windows
with this quotient. -/
noncomputable def quotientReading (activation : ℝ → ℝ) (lesson : Question → Lesson shape length)
    (depth : ℕ) (place : Fin (length + 1)) (weights : Weights shape) :
    ZMod 97 → Channel shape.toShape → ℝ :=
  fun quotient channel => (∑ rest : (ZMod 97)ˣ × ZMod 97, streamAfter activation weights depth
    (lesson (pairQuestion quotient rest.2 rest.1)).tokens place channel) / (96 * 97)

/-- When the lessons of the quotient `x` go to those of the quotient `y`, the renamed checkpoint has
at `y` the reading that the old one had at `x`. -/
theorem quotientReading_moved {names : Equiv.Perm (Token shape.toShape)}
    {first second : Question → Lesson shape length} {old new : ZMod 97}
    (rests : Equiv.Perm ((ZMod 97)ˣ × ZMod 97))
    (lessons : ∀ rest, second (pairQuestion new (rests rest).2 (rests rest).1) =
      (first (pairQuestion old rest.2 rest.1)).renamed names)
    (activation : ℝ → ℝ) (depth : ℕ) (place : Fin (length + 1)) (weights : Weights shape) :
    quotientReading activation second depth place (renamed names weights) new =
      quotientReading activation first depth place weights old := by
  funext channel
  refine congrArg (fun total : ℝ => total / (96 * 97))
    ((Equiv.sum_comp rests _).symm.trans (Finset.sum_congr rfl fun rest _ => ?_))
  rw [lessons]
  exact congrFun (congrFun (streamAfter_renamed names activation weights depth _) place) channel

/-- When all tokens are multiplied by `m`, the windows with the quotient `x` go to windows with the
quotient `x`. -/
theorem questionLesson_pairQuestion_scaled (multiplier factor : (ZMod 97)ˣ) (quotient : ZMod 97)
    (rest : (ZMod 97)ˣ × ZMod 97) :
    questionLesson (shape := shape) (multipliedAnswer (multiplier * factor))
        (pairQuestion quotient (multiplier * rest.2) (multiplier * rest.1)) =
      (questionLesson (multipliedAnswer factor) (pairQuestion quotient rest.2 rest.1)).renamed
        (scaledNames multiplier) := by
  rw [← questionLesson_scaled]
  refine congrArg _ (Prod.ext (Prod.ext ?_ rfl) rfl)
  exact mul_left_comm _ _ _

/-- **With the program's table the function of the quotient does not move with the names.** -/
theorem quotientReading_scaled (multiplier factor : (ZMod 97)ˣ) (activation : ℝ → ℝ) (depth : ℕ)
    (place : Fin 3) (weights : Weights (divisionShape shape)) :
    quotientReading activation (questionLesson (multipliedAnswer (multiplier * factor))) depth place
        (renamed (scaledNames multiplier) weights) =
      quotientReading activation (questionLesson (multipliedAnswer factor)) depth place
        weights := by
  funext quotient
  exact quotientReading_moved ((Equiv.mulLeft multiplier).prodCongr (Units.mulLeft multiplier))
    (questionLesson_pairQuestion_scaled multiplier factor quotient) activation depth place weights

/-- **For all `96` tasks `m (a / b) + c` the function of the quotient has one law**, at every
position, after any number of blocks and of updates: every property of it has the same chance. It
does not compare two characters of one training. -/
theorem chance_quotient_multiplied (multiplier : (ZMod 97)ˣ) (recipe : Recipe position) (step : ℕ)
    (depth : ℕ) (place : Fin 3)
    (property : (ZMod 97 → Channel (divisionShape shape).toShape → ℝ) → Prop) :
    trainedChance (shape := divisionShape shape) recipe
        (questionLesson (multipliedAnswer multiplier)) step (fun weights => property
          (quotientReading recipe.activation (questionLesson (multipliedAnswer multiplier)) depth
            place weights)) =
      trainedChance (shape := divisionShape shape) recipe (questionLesson answer) step
        fun weights => property
          (quotientReading recipe.activation (questionLesson answer) depth place weights) := by
  have law := trainedChance_multiplied (shape := shape) multiplier 1 recipe step fun weights =>
    property (quotientReading recipe.activation
      (questionLesson (multipliedAnswer (multiplier * 1))) depth place weights)
  simp only [quotientReading_scaled] at law
  rwa [mul_one, multipliedAnswer_one] at law

/-! The witnesses: the windows with the quotient `7`, negated, and the state at the position of `b`
before the last of the four blocks, for the recorded shape and recipe, after the last update. -/

example (weights : Weights trainedShape) := quotientReading_moved
  (names := scaledNames (shape := trainedShape) (-1))
  (first := questionLesson (multipliedAnswer 1))
  (second := questionLesson (multipliedAnswer (-1 * 1))) (old := 7) (new := 7)
  ((Equiv.mulLeft (-1)).prodCongr (Units.mulLeft (-1)))
  (questionLesson_pairQuestion_scaled (-1) 1 7) Landscape.Neural.silu 3 1 weights

example (multiplier : (ZMod 97)ˣ) (places : ℕ → Fin 2048 → ℕ)
    (property : (ZMod 97 → Channel trainedShape.toShape → ℝ) → Prop) :=
  chance_quotient_multiplied (shape := trainedShape) multiplier (recordedRecipe places) 441047 3 1
    property

end Transformer.CapriMilli.Renaming
