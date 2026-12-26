module

public import Transformer.CapriMilli.Renaming.Tasks

/-!
# Capri-Milli v3: the tasks `m (a / b) + c` are one task for the program

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, and
`experiments/capri_milli_mixed/src/data.rs`, `Divide::hiding`, for the training. The theorems are
not in the source.

Multiplication by `m` of all four tokens carries `n (a / b) + c` to `m n (a / b) + c` (`Tasks`), and
the pair `(a / b, c)` to `(a / b, m c)`, so hidden pairs go to hidden pairs. So the trainings on
these `96` tasks have one law up to the names of the rows (`chance_multiplied`), and after every
update the same chance to answer everything right (`chance_right_multiplied`). A network that is
trained on `5 (a / b) + c` is as likely to end right as one on `a / b + c`, and as soon.

This compares two trainings. It is no symmetry of the training on `a / b + c`.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- The pairs `(a / b, c)` go to `(a / b, m c)`. -/
def scaledPair (multiplier : (ZMod 97)ˣ) : Equiv.Perm (ZMod 97 × ZMod 97) :=
  (Equiv.refl _).prodCongr (Units.mulLeft multiplier)

theorem pairOf_scaled (multiplier : (ZMod 97)ˣ) (question : Question) :
    pairOf (scaledQuestion multiplier question) = scaledPair multiplier (pairOf question) :=
  Prod.ext (quotientOf_scaled multiplier question) rfl

/-- **For the program the tasks `n (a / b) + c` are one task.** From the program's start and with
even shuffles, for any recipe, hidden pairs included, the weights of the training on
`m n (a / b) + c` have the law of those of the training on `n (a / b) + c` with the row of each
token `v` moved to `m v`: every event about the shuffles and the weights after all updates has the
same chance. It compares two tasks, and gives no symmetry of the training on one of them. -/
theorem chance_multiplied (multiplier factor : (ZMod 97)ˣ) (recipe : Recipe position)
    (event : Shuffle × PairShuffle → (ℕ → Weights (divisionShape shape)) → Prop) :
    evenChance (programStart (divisionShape shape)) (fun draw start => event draw
        (trainedPath recipe (questionLesson (multipliedAnswer (multiplier * factor))) draw start)) =
      evenChance (programStart (divisionShape shape)) fun draw start =>
        event (movedDraw (scaledQuestion multiplier) (scaledPair multiplier) draw) fun step =>
          renamed (scaledNames multiplier)
            (trainedPath recipe (questionLesson (multipliedAnswer factor)) draw start step) :=
  chance_training_renamed (scaledNames multiplier) (pairOf_scaled multiplier)
    (questionLesson_scaled multiplier factor) recipe event

/-- The same for a property of the weights after one update. -/
theorem trainedChance_multiplied (multiplier factor : (ZMod 97)ˣ) (recipe : Recipe position)
    (step : ℕ) (property : Weights (divisionShape shape) → Prop) :
    trainedChance recipe (questionLesson (multipliedAnswer (multiplier * factor))) step property =
      trainedChance recipe (questionLesson (multipliedAnswer factor)) step fun weights =>
        property (renamed (scaledNames multiplier) weights) :=
  trainedChance_renamed (scaledNames multiplier) (pairOf_scaled multiplier)
    (questionLesson_scaled multiplier factor) recipe step property

/-- All `903264` triples of a task are answered right. -/
def AllRight (activation : ℝ → ℝ) (target : Question → ZMod 97)
    (weights : Weights (divisionShape shape)) : Prop :=
  ∀ question, RightOn activation weights (questionLesson target question)

/-- A renamed checkpoint answers all triples of `m n (a / b) + c` right exactly when the old one
answers all triples of `n (a / b) + c`. -/
theorem allRight_scaled (multiplier factor : (ZMod 97)ˣ) (activation : ℝ → ℝ)
    (weights : Weights (divisionShape shape)) :
    AllRight activation (multipliedAnswer (multiplier * factor))
        (renamed (scaledNames multiplier) weights) ↔
      AllRight activation (multipliedAnswer factor) weights := by
  unfold AllRight
  rw [← (scaledQuestion multiplier).forall_congr_right]
  refine forall_congr' fun question => ?_
  rw [questionLesson_scaled]
  exact rightOn_renamed _ _ activation _

/-- **All tasks `m (a / b) + c` are learned with the same chance.** After every update the chance
that all `903264` answers are right is the same for the training on `m (a / b) + c` as for that on
`a / b + c`. The theorem does not say what this chance is. -/
theorem chance_right_multiplied (multiplier : (ZMod 97)ˣ) (recipe : Recipe position) (step : ℕ) :
    trainedChance (shape := divisionShape shape) recipe
        (questionLesson (multipliedAnswer multiplier)) step
        (AllRight recipe.activation (multipliedAnswer multiplier)) =
      trainedChance (shape := divisionShape shape) recipe (questionLesson answer) step
        (AllRight recipe.activation answer) := by
  have law := trainedChance_multiplied (shape := shape) multiplier 1 recipe step
    (AllRight recipe.activation (multipliedAnswer (multiplier * 1)))
  simp only [allRight_scaled] at law
  rwa [mul_one, multipliedAnswer_one] at law

/-! The witness: the recorded shape and the recipe of the ten seeds. -/

example (multiplier : (ZMod 97)ˣ) (places : ℕ → Fin 2048 → ℕ) :=
  chance_right_multiplied (shape := trainedShape) multiplier (recordedRecipe places) 441047

example (multiplier : (ZMod 97)ˣ) (draw : Shuffle × PairShuffle) :=
  seenHalf_movedDraw (pairOf_scaled multiplier) 500 draw

end Transformer.CapriMilli.Renaming
