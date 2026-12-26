module

public import Mathlib.Data.List.GetD
public import Transformer.CapriMilli.Renaming.Data

/-!
# Capri-Milli v3: two tasks that are one under other names

Source: `experiments/capri_milli_mixed/src/data.rs`, `Divide::hiding` and `drawn`, for the data;
`experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, for the training. The theorems
are not in the source.

The rearrangement that hides the pairs moves with the names (`seenHalf_movedDraw`): move the
triples in the shuffle and the pairs in their order, and the seen half is the old one, moved. The
places of the windows stay. So `chance_weightPath_renamed` applies to the program's data.

`chance_training_renamed`: when a permutation of the triples carries the lessons of one task to
those of a second under new names, and carries pairs to pairs, the two trainings have one law up to
these names, with hidden pairs or without. When the two tasks are the same, this is a symmetry of
one training. `Tasks` says for which tasks that is so: not for `a / b + c` with the program's one
table.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol (Hyper)

variable {shape : Shape} {length : ℕ} {position item : Type*} [Fintype position]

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

/-- **The seen triples move with the draw**, if the triples of a pair go to those of the moved
pair. -/
theorem seenHalf_movedDraw {move : Equiv.Perm Question}
    {pairMove : Equiv.Perm (ZMod 97 × ZMod 97)}
    (pairs : ∀ question, pairOf (move question) = pairMove (pairOf question)) (count : ℕ)
    (draw : Shuffle × PairShuffle) :
    seenHalf count (movedDraw move pairMove draw) = (seenHalf count draw).map move := by
  have order : List.ofFn (movedDraw move pairMove draw).1 = (List.ofFn draw.1).map move :=
    (List.map_ofFn (f := draw.1) (g := move)).symm
  rw [seenHalf, order, keptHalf_map move (first := isHidden count draw.2) (fun question => ?_)]
  · rfl
  · have place : (movedDraw move pairMove draw).2.symm (pairOf (move question)) =
        draw.2.symm (pairOf question) := by
      rw [pairs]
      exact congrArg draw.2.symm (pairMove.symm_apply_apply _)
    exact congrArg (fun spot : Fin 9409 => decide (spot.val < count)) place

/-- **Two tasks that are one under other names have the same training.** Let a permutation of the
triples carry the lesson of each triple in the first task to a lesson of the second with all tokens
renamed, and carry pairs `(a / b, c)` to pairs. Then, from the program's start, with even shuffles
and `count` hidden pairs, the weights of the second training have the law of the renamed weights of
the first: every event about the shuffles and the weights after all updates has the same chance.
The places of the windows in the seen half are the same in both and may be any. -/
theorem chance_training_renamed (names : Equiv.Perm (Token shape.toShape))
    {move : Equiv.Perm Question} {pairMove : Equiv.Perm (ZMod 97 × ZMod 97)}
    (pairs : ∀ question, pairOf (move question) = pairMove (pairOf question))
    {first second : Question → Lesson shape length}
    (lessons : ∀ question, second (move question) = (first question).renamed names)
    (activation : ℝ → ℝ) (rates : ℕ → ℝ) (hyper : Hyper) (count : ℕ) (places : ℕ → position → ℕ)
    (event : Shuffle × PairShuffle → (ℕ → Weights shape) → Prop) :
    evenChance (programStart shape) (fun draw start => event draw
        (weightPath activation rates hyper (trainingBatches second count places draw) start)) =
      evenChance (programStart shape) fun draw start =>
        event (movedDraw move pairMove draw) fun step => renamed names
          (weightPath activation rates hyper (trainingBatches first count places draw) start step) :=
  chance_weightPath_renamed names (movedDraw move pairMove) (fun draw step place => by
    rw [trainingBatches, seenHalf_movedDraw pairs]
    exact (congrArg second (List.getD_map _ (draw.1 0) move)).trans (lessons _)) activation rates hyper event

end Transformer.CapriMilli.Renaming
