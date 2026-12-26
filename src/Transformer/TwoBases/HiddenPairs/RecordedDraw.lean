module

public import Transformer.Rotate90.Reference.ShuffleMaskReplay
public import Transformer.TwoBases.HiddenPairs.FiveHundred

/-!
# The hidden pairs that a run draws from its seed

Source: `experiments/capri_milli_mixed/src/data.rs`, `Divide::hiding` and `Random`: the pairs
`97 x + c` with `x = a / b` are put in the order `0, 1, …, 9408`, shuffled by Fisher–Yates with
SplitMix64 started at `seed ^ 0x6869646570616972`, and the first 500 are hidden.

The shuffle is `Rotate90.Reference.firstShuffle`, which draws an index the same way, words below
`2 ^ 64 mod n` thrown away.

* `IsDrawn seed pair` says that the pair is among the first 500 of the shuffled order, and
  `drawnPairs seed` is the set of these pairs.
* `mem_drawnPairs_of_mask`: the marks of the first 500 places, carried back through the swaps by
  `Reference.replayShuffleMask`, are the bits `97 x + c` of the hidden pairs. Only one bit for each
  pair is needed, and the kernel can compute that.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Rotate90.Reference

/-- The state of the generator before the first word: the seed of the run with the program's mark. -/
def drawSeed (seed : ℕ) : ℕ := seed ^^^ 0x6869646570616972

/-- The pairs in the order of the shuffle. It is `none` if the generator only gives words to throw
away. -/
def drawnOrder (seed : ℕ) : Option (Shuffle 9409) := firstShuffle 9409 (drawSeed seed)

/-- A pair `(x, c)` is hidden by the run when its number `97 x + c` is among the first 500 of the
shuffled order. -/
def IsDrawn (seed : ℕ) (pair : ZMod 97 × ZMod 97) : Prop :=
  ∃ shuffled, drawnOrder seed = some shuffled ∧ ∃ position : Fin 9409, position.val < 500 ∧
    (shuffled.order.get position).val = 97 * pair.1.val + pair.2.val

open scoped Classical in
/-- **The 500 pairs that the run with this seed hides.** -/
noncomputable def drawnPairs (seed : ℕ) : Finset (ZMod 97 × ZMod 97) := {pair | IsDrawn seed pair}

/-- The windows of the replay: `9408 = 73 · 128 + 64` swaps. They bound the depth of the recursion. -/
def drawWindows : List ℕ := List.replicate 73 128 ++ [64]

lemma sum_drawWindows : drawWindows.sum = 9408 := by decide

/-- The marks of the first 500 places, carried back to the numbers of the pairs. -/
def drawnMask (seed : ℕ) : Option ℕ :=
  replayShuffleMask (n := 9409) drawWindows 9409 le_rfl (drawSeed seed) (2 ^ 500 - 1)

lemma drawnMask_eq (seed : ℕ) : drawnMask seed =
    (shuffleTrace 9409 le_rfl (drawSeed seed)).map fun trace =>
      pullShuffleMask trace.swaps (2 ^ 500 - 1) := by
  rw [drawnMask, shuffleTrace, replayShuffleMask_eq drawWindows 9409 le_rfl
    (by rw [sum_drawWindows]), sum_drawWindows]

/-- The number `97 x + c` of a pair. -/
def pairNumber (pair : ZMod 97 × ZMod 97) : Fin 9409 :=
  ⟨97 * pair.1.val + pair.2.val, by
    have first := ZMod.val_lt pair.1
    have second := ZMod.val_lt pair.2
    lia⟩

/-- **The hidden pairs are the bits of the mask**, once the replay has given one. -/
theorem mem_drawnPairs_of_mask {seed mask : ℕ} (replayed : drawnMask seed = some mask)
    (pair : ZMod 97 × ZMod 97) :
    pair ∈ drawnPairs seed ↔ mask.testBit (97 * pair.1.val + pair.2.val) = true := by
  classical
  rw [drawnMask_eq, Option.map_eq_some_iff] at replayed
  obtain ⟨trace, traced, rfl⟩ := replayed
  have reads (position : Fin 9409) : (drawnOrder seed).map (fun shuffled =>
      shuffled.order.get position) = some (trace.swaps.foldr swapPosition position) := by
    rw [drawnOrder, firstShuffle_read_trace, traced, Option.map_some]
  obtain ⟨shuffled, same, -⟩ := Option.map_eq_some_iff.mp (reads 0)
  have read (position : Fin 9409) :
      shuffled.order.get position = trace.swaps.foldr swapPosition position := by
    have := reads position
    rwa [same, Option.map_some, Option.some_inj] at this
  have marked (position : Fin 9409) :
      (2 ^ 500 - 1).testBit position.val = true ↔ position.val < 500 := by
    rw [Nat.testBit_two_pow_sub_one, decide_eq_true_iff]
  simp only [drawnPairs, mem_filter, mem_univ, true_and, IsDrawn, same, Option.some_inj]
  constructor
  · rintro ⟨_, rfl, position, early, number⟩
    rw [← number, read, pullShuffleMask_testBit_at_position]
    exact (marked position).mpr early
  · intro bit
    obtain ⟨position, mark, number⟩ :=
      pullShuffleMask_read trace.swaps (2 ^ 500 - 1) (pairNumber pair) bit
    refine ⟨shuffled, rfl, position, (marked position).mp mark, ?_⟩
    rw [read, number, pairNumber]

end Transformer.TwoBases.HiddenPairs
