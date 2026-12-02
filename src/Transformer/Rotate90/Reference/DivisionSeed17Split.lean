module

public import Transformer.Rotate90.Reference.ShuffleMaskReplay

/-!
# The seed-17 split in original-slot order

Source: the SplitMix64 split in `Reference.FirstHit` and the W16/D4/FFN16
trial described in `review/flat_spectrum.md`, *Minibatch AdamW on the
same split*. The kernel reduces the reverse replay of the fixed split.
The bit set at an original slot implies that it is read somewhere among
the first 4,656 shuffled positions.
-/

@[expose] public section

namespace Transformer.Rotate90.Reference

/-- The independent split stream for seed 17. -/
def divisionSeed17SplitSeed : ℕ := (17 : UInt32).toNat ^^^ 0x73706C6974730002

/-- Mark the first 4,656 positions of the shuffled table. -/
def divisionTrainingPositionMask : ℕ := (1 <<< 4656) - 1

/-- Bounds on the recursion depth of the split replay. -/
def divisionSplitWindows : List ℕ := List.replicate 72 128 ++ [95]

private theorem splitWindows_sum : divisionSplitWindows.sum = 9311 := by decide

/-- The checked bit computation returns the pulled-back positions. -/
def divisionSeed17SplitReplay : Option ℕ :=
  replayShuffleMask (n := 9312) divisionSplitWindows 9312 le_rfl divisionSeed17SplitSeed
    divisionTrainingPositionMask

private theorem splitReplay_eq : divisionSeed17SplitReplay =
    (shuffleTrace 9312 le_rfl divisionSeed17SplitSeed).map
      (fun t => pullShuffleMask t.swaps divisionTrainingPositionMask) := by
  unfold divisionSeed17SplitReplay shuffleTrace
  rw [replayShuffleMask_eq divisionSplitWindows 9312 le_rfl (by rw [splitWindows_sum]),
    splitWindows_sum]

/-- The training slots for seed 17 as a bit mask, in original order. -/
def divisionSeed17TrainingMask : ℕ := divisionSeed17SplitReplay.getD 0

private theorem divisionSeed17TrainingMask_trace {table : Vector (Fin 9312) 9312}
    (htable : splitOrder 17 = some table) :
    ∃ trace : ShuffleTrace 9312,
      shuffleTrace 9312 le_rfl divisionSeed17SplitSeed = some trace ∧
      divisionSeed17TrainingMask = pullShuffleMask trace.swaps divisionTrainingPositionMask := by
  have hread : (splitOrder 17).map (fun order => order.get 0) =
      (shuffleTrace 9312 le_rfl divisionSeed17SplitSeed).map (fun t => t.swaps.foldr swapPosition 0) := by
    rw [splitOrder, Option.map_map]
    exact firstShuffle_read_trace divisionSeed17SplitSeed 0
  rw [htable] at hread
  cases hs : shuffleTrace 9312 le_rfl divisionSeed17SplitSeed with
  | none => simp [hs] at hread
  | some trace =>
    refine ⟨trace, rfl, ?_⟩
    simp only [divisionSeed17TrainingMask, splitReplay_eq, hs, Option.map_some, Option.getD_some]

/-- Every marked original slot appears in the observed half of the
source permutation for seed 17. -/
theorem divisionSeed17TrainingMask_read {table : Vector (Fin 9312) 9312}
    (htable : splitOrder 17 = some table) (slot : Fin 9312)
    (hmark : divisionSeed17TrainingMask.testBit slot.val = true) :
    ∃ pos : Fin 9312, pos.val < 4656 ∧ table.get pos = slot := by
  obtain ⟨trace, htrace, hmask⟩ := divisionSeed17TrainingMask_trace htable
  rw [hmask] at hmark
  obtain ⟨pos, hpos, hslot⟩ := pullShuffleMask_read trace.swaps divisionTrainingPositionMask slot hmark
  have hlt : pos.val < 4656 := by
    simpa only [divisionTrainingPositionMask, Nat.one_shiftLeft, Nat.testBit_two_pow_sub_one,
      decide_eq_true_eq]
      using hpos
  have hread : (splitOrder 17).map (fun order => order.get pos) =
      (shuffleTrace 9312 le_rfl divisionSeed17SplitSeed).map (fun t => t.swaps.foldr swapPosition pos) := by
    rw [splitOrder, Option.map_map]
    exact firstShuffle_read_trace divisionSeed17SplitSeed pos
  rw [htable, htrace, Option.map_some, Option.map_some, hslot] at hread
  exact ⟨pos, hlt, Option.some.inj hread⟩

end Transformer.Rotate90.Reference
