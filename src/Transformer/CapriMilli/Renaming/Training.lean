module

public import Mathlib.Data.List.GetD
public import Transformer.CapriMilli.Renaming.Data
public import Transformer.CapriMilli.V3.StaysSchedule

/-!
# Capri-Milli v3: two tasks that are one under other names

Source: `experiments/capri_milli_mixed/src/data.rs`, `Divide::hiding` and `drawn`, for the data;
`experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, for the training;
`experiments/capri_milli_convergence/task.md` for the recorded runs. The theorems are not in the
source.

A `Recipe` is what a run fixes before anything is drawn, and `recordedRecipe` that of the ten seeds
with SiLU. `trainedPath` are the weights after each update for a draw and a start, and
`trainedChance` is the chance that the weights after an update have a property, over the start and
the shuffles. The chances are probabilities (`trainedChance_true`), and before the first update they
do not change under new names (`trainedChance_zero_renamed`).

The rearrangement that hides the pairs moves with the names (`seenHalf_movedDraw`): move the
triples in the shuffle and the pairs in their order, and the seen half is the old one, moved. The
places of the windows stay. So `chance_weightPath_renamed` applies to the program's data.

`chance_training_renamed`, `trainedChance_renamed`: when a permutation of the triples carries the
lessons of one task to those of a second under new names, and carries pairs to pairs, the two
trainings have one law up to these names, with hidden pairs or without. When the two tasks are the
same, this is a symmetry of one training. `Tasks` says for which tasks that is so: not for
`a / b + c` with the program's one table.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Grokking.Protocol (Hyper)
open Landscape.Neural (silu)

variable {shape : Shape} {length : ℕ} {position item : Type*} [Fintype position]

/-- What a run fixes before anything is drawn. The rate and the warmup in `hyper` are not used:
`rates` has the rate of every update. -/
structure Recipe (position : Type*) where
  /-- The activation of the feed-forward network. -/
  activation : ℝ → ℝ
  /-- The rate of each update, counted from `1`. -/
  rates : ℕ → ℝ
  /-- The constants of AdamW. -/
  hyper : Hyper
  /-- How many pairs `(a / b, c)` are hidden whole. -/
  hiddenPairs : ℕ
  /-- The place in the seen half of each window of each update. -/
  places : ℕ → position → ℕ

/-- **The recipe of the ten recorded seeds**: SiLU, `441047` updates of the program's schedule at
the peak rate `0.01`, `β₁ = 0.9`, `β₂ = 0.98`, `ε = 10⁻⁸`, decay `0.01`, `500` hidden pairs, and
`2048` windows an update at the given places. The full batch would have a window for each place. -/
noncomputable def recordedRecipe (places : ℕ → Fin 2048 → ℕ) : Recipe (Fin 2048) :=
  ⟨silu, scheduleRate (1 / 100) (programWarmup 441047) (programCooldown 441047) 441047,
    trainedHyper (1 / 100), 500, places⟩

/-- The weights after each update of the training on a task, for a draw and a start. -/
noncomputable def trainedPath (recipe : Recipe position) (lesson : Question → Lesson shape length)
    (draw : Shuffle × PairShuffle) (start : Weights shape) : ℕ → Weights shape :=
  weightPath recipe.activation recipe.rates recipe.hyper
    (trainingBatches lesson recipe.hiddenPairs recipe.places draw) start

/-- The chance that the weights after the update `step` have a property: the start is the
program's, and all orders of the triples and of the pairs are as likely. -/
noncomputable def trainedChance (recipe : Recipe position) (lesson : Question → Lesson shape length)
    (step : ℕ) (property : Weights shape → Prop) : ENNReal :=
  evenChance (programStart shape) fun draw start =>
    property (trainedPath recipe lesson draw start step)

instance : Nonempty (Shuffle × PairShuffle) := by
  have triples : Nonempty Shuffle := ⟨(Fintype.equivFinOfCardEq card_question).symm⟩
  have pairs : Nonempty PairShuffle := ⟨(Fintype.equivFinOfCardEq (by
    rw [Fintype.card_prod, ZMod.card])).symm⟩
  infer_instance

/-- **The chances are probabilities**: that of the sure event is `1`. -/
theorem trainedChance_true (recipe : Recipe position) (lesson : Question → Lesson shape length)
    (step : ℕ) : trainedChance recipe lesson step (fun _ => True) = 1 := by
  simp only [trainedChance, evenChance, Set.ofPred_true, MeasureTheory.measure_univ,
    Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
  exact ENNReal.div_self (Nat.cast_ne_zero.2 Fintype.card_ne_zero) (ENNReal.natCast_ne_top _)

/-- **Before the first update the law is kept by all names**, for every task: the start does not
know the task. -/
theorem trainedChance_zero_renamed (names : Equiv.Perm (Token shape.toShape))
    (recipe : Recipe position) (lesson : Question → Lesson shape length)
    (property : Weights shape → Prop) :
    trainedChance recipe lesson 0 (fun weights => property (renamed names weights)) =
      trainedChance recipe lesson 0 property := by
  refine Eq.trans (evenChance_congr _ fun draw start => ?_)
    (evenChance_moved (measurePreserving_renamed names) (Equiv.refl _) fun _ => property).symm
  rw [renamedEquiv_apply]
  rfl

/-- The rearrangement moves with a bijection that keeps what is chosen. -/
theorem keptHalf_map {other : Type*} (move : item → other) {first : item → Bool}
    {second : other → Bool} (same : ∀ one, second (move one) = first one) (items : List item) :
    keptHalf second (items.map move) = (keptHalf first items).map move := by
  simp only [keptHalf, List.length_map, ← List.map_take, ← List.map_drop, List.filter_map,
    List.map_append, Function.comp_def, same]

/-- The draw with its triples and its pairs moved. -/
def movedDraw (move : Equiv.Perm Question) (pairMove : Equiv.Perm (ZMod 97 × ZMod 97)) :
    Equiv.Perm (Shuffle × PairShuffle) :=
  (Equiv.equivCongr (Equiv.refl _) move).prodCongr (Equiv.equivCongr (Equiv.refl _) pairMove)

/-- The hidden triples move with the draw. -/
theorem isHidden_moved {move : Equiv.Perm Question} {pairMove : Equiv.Perm (ZMod 97 × ZMod 97)}
    (pairs : ∀ question, pairOf (move question) = pairMove (pairOf question)) (count : ℕ)
    (draw : Shuffle × PairShuffle) (question : Question) :
    isHidden count (movedDraw move pairMove draw).2 (move question) =
      isHidden count draw.2 question := by
  have place : (movedDraw move pairMove draw).2.symm (pairOf (move question)) =
      draw.2.symm (pairOf question) := by
    rw [pairs]
    exact congrArg draw.2.symm (pairMove.symm_apply_apply _)
  exact congrArg (fun spot : Fin 9409 => decide (spot.val < count)) place

/-- **The seen triples move with the draw**, if the triples of a pair go to those of the moved
pair. -/
theorem seenHalf_movedDraw {move : Equiv.Perm Question}
    {pairMove : Equiv.Perm (ZMod 97 × ZMod 97)}
    (pairs : ∀ question, pairOf (move question) = pairMove (pairOf question)) (count : ℕ)
    (draw : Shuffle × PairShuffle) :
    seenHalf count (movedDraw move pairMove draw) = (seenHalf count draw).map move := by
  have order : List.ofFn (movedDraw move pairMove draw).1 = (List.ofFn draw.1).map move :=
    (List.map_ofFn (f := draw.1) (g := move)).symm
  rw [seenHalf, order, keptHalf_map move (isHidden_moved pairs count draw)]
  rfl

/-- **Two tasks that are one under other names have the same training.** Let a permutation of the
triples carry the lesson of each triple in the first task to a lesson of the second with all tokens
renamed, and carry pairs `(a / b, c)` to pairs. Then, from the program's start and with even
shuffles, the weights of the second training have the law of the renamed weights of the first: every
event about the shuffles and the weights after all updates has the same chance. The recipe is the
same in both and may be any. -/
theorem chance_training_renamed (names : Equiv.Perm (Token shape.toShape))
    {move : Equiv.Perm Question} {pairMove : Equiv.Perm (ZMod 97 × ZMod 97)}
    (pairs : ∀ question, pairOf (move question) = pairMove (pairOf question))
    {first second : Question → Lesson shape length}
    (lessons : ∀ question, second (move question) = (first question).renamed names)
    (recipe : Recipe position) (event : Shuffle × PairShuffle → (ℕ → Weights shape) → Prop) :
    evenChance (programStart shape) (fun draw start =>
        event draw (trainedPath recipe second draw start)) =
      evenChance (programStart shape) fun draw start =>
        event (movedDraw move pairMove draw) fun step =>
          renamed names (trainedPath recipe first draw start step) :=
  chance_weightPath_renamed names (movedDraw move pairMove) (fun draw step place => by
    rw [trainingBatches, seenHalf_movedDraw pairs]
    exact (congrArg second (List.getD_map _ (draw.1 0) move)).trans (lessons _)) recipe.activation
      recipe.rates recipe.hyper event

/-- The same for a property of the weights after one update. -/
theorem trainedChance_renamed (names : Equiv.Perm (Token shape.toShape))
    {move : Equiv.Perm Question} {pairMove : Equiv.Perm (ZMod 97 × ZMod 97)}
    (pairs : ∀ question, pairOf (move question) = pairMove (pairOf question))
    {first second : Question → Lesson shape length}
    (lessons : ∀ question, second (move question) = (first question).renamed names)
    (recipe : Recipe position) (step : ℕ) (property : Weights shape → Prop) :
    trainedChance recipe second step property =
      trainedChance recipe first step fun weights => property (renamed names weights) :=
  chance_training_renamed names pairs lessons recipe fun _ path => property (path step)

/-! The witnesses: a list of four numbers that are doubled, one event written in two ways, and the
names `0` and `1` exchanged, for any lessons and their renamed ones. `Multiplied` has names that
also move the triples. -/

example := evenChance_congr (MeasureTheory.Measure.dirac (0 : ℝ))
  (first := fun (_ : Bool) point => point = 0) (second := fun _ point => 0 = point)
  fun _ _ => eq_comm

example := keptHalf_map (fun number : ℕ => 2 * number) (first := fun number => number == 1)
  (second := fun number => number == 2) (fun number => by simp only [beq_eq_beq]; omega)
  [0, 1, 2, 3]

example (lesson : Question → Lesson trainedShape 2) (places : ℕ → Fin 2048 → ℕ)
    (event : Shuffle × PairShuffle → (ℕ → Weights trainedShape) → Prop) :=
  chance_training_renamed (Equiv.swap 0 1) (move := Equiv.refl _) (pairMove := Equiv.refl _)
    (fun _ => rfl) (first := lesson)
    (second := fun question => (lesson question).renamed (Equiv.swap 0 1)) (fun _ => rfl)
    (recordedRecipe places) event

example (lesson : Question → Lesson trainedShape 2) (places : ℕ → Fin 2048 → ℕ) (step : ℕ)
    (property : Weights trainedShape → Prop) :=
  trainedChance_renamed (Equiv.swap 0 1) (move := Equiv.refl _) (pairMove := Equiv.refl _)
    (fun _ => rfl) (first := lesson)
    (second := fun question => (lesson question).renamed (Equiv.swap 0 1)) (fun _ => rfl)
    (recordedRecipe places) step property

end Transformer.CapriMilli.Renaming
