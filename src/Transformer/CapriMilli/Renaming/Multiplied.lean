module

public import Transformer.CapriMilli.Renaming.Tasks

/-!
# Capri-Milli v3: the tasks `m (a / b) + c` are one task for the program

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, and
`experiments/capri_milli_mixed/src/data.rs`, `Divide::hiding`, for the training. The theorems are
not in the source.

Multiplication by `m` of all four tokens carries `n (a / b) + c` to `m n (a / b) + c` (`Tasks`), and
the pair `(a / b, c)` to `(a / b, m c)`, so the hidden pairs go to hidden pairs. So the trainings on
these `96` tasks have one law up to the names of the rows (`chance_multiplied`), and at every update
the same chance to answer everything right (`chance_right_multiplied`). For the recorded runs: a
network that is trained on `5 (a / b) + c` is as likely to end right as one on `a / b + c`, and as
soon, and the wave `k` of its rows has the law of the wave `5 k` of the other's.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol (Hyper)
open Landscape.Neural (silu)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- The pairs `(a / b, c)` go to `(a / b, m c)`. -/
def scaledPair (multiplier : (ZMod 97)ˣ) : Equiv.Perm (ZMod 97 × ZMod 97) :=
  (Equiv.refl _).prodCongr (Units.mulLeft multiplier)

theorem pairOf_scaled (multiplier : (ZMod 97)ˣ) (question : Question) :
    pairOf (scaledQuestion multiplier question) = scaledPair multiplier (pairOf question) :=
  Prod.ext (quotientOf_scaled multiplier question) rfl

/-- **For the program the tasks `n (a / b) + c` are one task.** From the program's start, on an even
random half with `count` hidden pairs and any places of the windows, the weights of the training on
`m n (a / b) + c` have the law of those of the training on `n (a / b) + c` with the row of each
token `v` moved to `m v`: every event about the shuffles and the weights after all updates has the
same chance. It compares two tasks, and gives no symmetry of the training on one of them. -/
theorem chance_multiplied (multiplier factor : (ZMod 97)ˣ) (activation : ℝ → ℝ) (rates : ℕ → ℝ)
    (hyper : Hyper) (count : ℕ) (places : ℕ → position → ℕ)
    (event : Shuffle × PairShuffle → (ℕ → Weights (divisionShape shape)) → Prop) :
    evenChance (programStart (divisionShape shape)) (fun draw start => event draw
        (weightPath activation rates hyper (trainingBatches (questionLesson
          (multipliedAnswer (multiplier * factor))) count places draw) start)) =
      evenChance (programStart (divisionShape shape)) fun draw start =>
        event (movedDraw (scaledQuestion multiplier) (scaledPair multiplier) draw) fun step =>
          renamed (scaledNames multiplier) (weightPath activation rates hyper (trainingBatches
            (questionLesson (multipliedAnswer factor)) count places draw) start step) :=
  chance_training_renamed (scaledNames multiplier) (pairOf_scaled multiplier)
    (questionLesson_scaled multiplier factor) activation rates hyper count places event

/-- A renamed checkpoint answers all triples of `m n (a / b) + c` right exactly when the old one
answers all triples of `n (a / b) + c`. -/
theorem allRight_scaled (multiplier factor : (ZMod 97)ˣ) (activation : ℝ → ℝ)
    (weights : Weights (divisionShape shape)) :
    (∀ question, RightOn activation (renamed (scaledNames multiplier) weights)
        (questionLesson (multipliedAnswer (multiplier * factor)) question)) ↔
      ∀ question, RightOn activation weights
        (questionLesson (multipliedAnswer factor) question) := by
  rw [← (scaledQuestion multiplier).forall_congr_right]
  refine forall_congr' fun question => ?_
  rw [questionLesson_scaled]
  exact rightOn_renamed _ _ activation _

/-- **All tasks `m (a / b) + c` are learned with the same chance.** After every update the chance
that all `903264` answers are right is the same for the training on `m (a / b) + c` as for that on
`a / b + c`. The theorem does not say what this chance is. -/
theorem chance_right_multiplied (multiplier : (ZMod 97)ˣ) (activation : ℝ → ℝ) (rates : ℕ → ℝ)
    (hyper : Hyper) (count : ℕ) (places : ℕ → position → ℕ) (step : ℕ) :
    evenChance (programStart (divisionShape shape)) (fun draw start => ∀ question,
        RightOn activation (weightPath activation rates hyper (trainingBatches
          (questionLesson (multipliedAnswer multiplier)) count places draw) start step)
            (questionLesson (multipliedAnswer multiplier) question)) =
      evenChance (programStart (divisionShape shape)) fun draw start => ∀ question,
        RightOn activation (weightPath activation rates hyper (trainingBatches
          (questionLesson answer) count places draw) start step)
            (questionLesson answer question) := by
  have law := chance_multiplied (shape := shape) multiplier 1 activation rates hyper count places
    fun _ path => ∀ question, RightOn activation (path step)
      (questionLesson (multipliedAnswer (multiplier * 1)) question)
  simp only [allRight_scaled] at law
  rwa [mul_one, multipliedAnswer_one] at law

/-! The witness: the recorded shape with SiLU, the constants of the runs at the rate `0.01`, `500`
hidden pairs and `2048` windows an update at any places. -/

example (multiplier : (ZMod 97)ˣ) (places : ℕ → Fin 2048 → ℕ) (step : ℕ) :=
  chance_right_multiplied (shape := trainedShape) multiplier silu (fun _ => 1 / 100) (trainedHyper (1 / 100))
    500 places step

end Transformer.CapriMilli.Renaming
