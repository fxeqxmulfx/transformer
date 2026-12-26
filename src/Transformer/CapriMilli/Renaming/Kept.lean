module

public import Transformer.CapriMilli.Renaming.WavesTasks

/-!
# Capri-Milli v3: when the names keep the task, all waves are as likely

Source: `experiments/capri_milli_convergence/tracks/clock-waves.md`, "each of the 48 frequencies
wins with one probability"; `experiments/capri_milli_mixed/src/data.rs` for the training. The
theorems are not in the source.

Here is the condition under which that sentence is true. For every multiplier `m` there have to be
new names of the tokens that carry the lessons of the task to lessons of the same task, and pairs to
pairs. Then the training is symmetric, and all waves `k ≠ 0` are as likely among the waves of the
network after every update (`chance_wave_eq_of_kept`), for every recipe and every rule that moves
with the names. A lesson and its image are answered right with the same chance
(`chance_right_of_kept`).

The windows `a, b, c` with the program's one table do not meet the condition (`Tasks`). Windows with
the quotient in the clear do (`Clear`), and so do the windows `a, b, c` when the denominators have
rows of their own (`Apart`).

The theorem says nothing of how many waves there are, nor whether a run finds any. It speaks of the
chance over starts and shuffles, and not of a single run.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question fact97)

variable {shape : Shape} {length : ℕ} {position : Type*} [Fintype position]
  {names : (ZMod 97)ˣ → Equiv.Perm (Token shape.toShape)}
  {move : (ZMod 97)ˣ → Equiv.Perm Question}
  {pairMove : (ZMod 97)ˣ → Equiv.Perm (ZMod 97 × ZMod 97)}
  {lesson : Question → Lesson shape length}

/-- **When the names keep the task, all waves are as likely.** Let every multiplier rename the
tokens so that lessons of the task go to lessons of the task and pairs to pairs, and let a rule read
waves from the weights and move with these names. Then after every update of the training, over the
start and the shuffles, any two waves other than the constant have the same chance to be read. -/
theorem chance_wave_eq_of_kept
    (pairs : ∀ multiplier question,
      pairOf (move multiplier question) = pairMove multiplier (pairOf question))
    (lessons : ∀ multiplier question,
      lesson (move multiplier question) = (lesson question).renamed (names multiplier))
    {rule : Weights shape → Set (ZMod 97)}
    (moves : ∀ multiplier weights frequency,
      frequency ∈ rule (renamed (names multiplier) weights) ↔ multiplier * frequency ∈ rule weights)
    (recipe : Recipe position) (step : ℕ) {first second : ZMod 97} (first_ne : first ≠ 0)
    (second_ne : second ≠ 0) :
    trainedChance recipe lesson step (fun weights => first ∈ rule weights) =
      trainedChance recipe lesson step fun weights => second ∈ rule weights := by
  let := fact97
  let multiplier := Units.mk0 second second_ne / Units.mk0 first first_ne
  have image : (multiplier : ZMod 97) * first = second := by
    rw [Units.val_div_eq_div_val, Units.val_mk0, Units.val_mk0, div_mul_cancel₀ _ first_ne]
  rw [trainedChance_renamed (names multiplier) (pairs multiplier) (lessons multiplier)]
  simp only [moves, image]

/-- **When the names keep the task, a lesson and its image are right with the same chance**, after
every update. -/
theorem chance_right_of_kept
    (pairs : ∀ multiplier question,
      pairOf (move multiplier question) = pairMove multiplier (pairOf question))
    (lessons : ∀ multiplier question,
      lesson (move multiplier question) = (lesson question).renamed (names multiplier))
    (recipe : Recipe position) (step : ℕ) (multiplier : (ZMod 97)ˣ) (question : Question) :
    trainedChance recipe lesson step (fun weights =>
        RightOn recipe.activation weights (lesson (move multiplier question))) =
      trainedChance recipe lesson step fun weights =>
        RightOn recipe.activation weights (lesson question) := by
  rw [trainedChance_renamed (names multiplier) (pairs multiplier) (lessons multiplier)]
  simp only [lessons, rightOn_renamed]

/-! The witnesses of the first theorem are in `Clear` and `Apart`. For the second, names that stay
the same for every multiplier satisfy the hypotheses. -/

example (lesson : Question → Lesson trainedShape 2) (places : ℕ → Fin 2048 → ℕ) (step : ℕ)
    (multiplier : (ZMod 97)ˣ) (question : Question) :=
  chance_right_of_kept (names := fun _ => Equiv.refl _) (move := fun _ => Equiv.refl _)
    (pairMove := fun _ => Equiv.refl _) (fun _ _ => rfl) (lesson := lesson) (fun _ _ => rfl)
    (recordedRecipe places) step multiplier question

end Transformer.CapriMilli.Renaming
