module

public import Transformer.Rotate90.Reference.ShuffleMaskReplay

/-!
# The seeded division split in original-slot order

Source: the SplitMix64 split in `Reference.FirstHit` and the W16/D4/FFN16
trial described in `review/flat_spectrum.md`, *Minibatch AdamW on the
same split*. The kernel reduces the reverse replay of the fixed split.
The bit set at an original slot implies that it is read somewhere among
the first 4,656 shuffled positions.
-/

@[expose] public section

namespace Transformer.Rotate90.Reference

/-- The independent split stream for a division run. -/
def divisionSplitSeed (seed : UInt32) : ℕ := seed.toNat ^^^ 0x73706C6974730002

/-- The independent split stream for seed 17. -/
abbrev divisionSeed17SplitSeed : ℕ := divisionSplitSeed 17

/-- Mark the first 4,656 positions of the shuffled table. -/
def divisionTrainingPositionMask : ℕ := (1 <<< 4656) - 1

/-- Bounds on the recursion depth of the split replay. -/
def divisionSplitWindows : List ℕ := List.replicate 72 128 ++ [95]

private theorem splitWindows_sum : divisionSplitWindows.sum = 9311 := by decide

/-- The checked bit computation returns the pulled-back positions. -/
def divisionSplitReplay (seed : UInt32) : Option ℕ :=
  replayShuffleMask (n := 9312) divisionSplitWindows 9312 le_rfl (divisionSplitSeed seed)
    divisionTrainingPositionMask

/-- Pull back the marked positions using the seed-17 split stream. -/
abbrev divisionSeed17SplitReplay : Option ℕ := divisionSplitReplay 17

private theorem splitReplay_eq (seed : UInt32) : divisionSplitReplay seed =
    (shuffleTrace 9312 le_rfl (divisionSplitSeed seed)).map
      (fun t => pullShuffleMask t.swaps divisionTrainingPositionMask) := by
  unfold divisionSplitReplay shuffleTrace
  rw [replayShuffleMask_eq divisionSplitWindows 9312 le_rfl (by rw [splitWindows_sum]),
    splitWindows_sum]

/-- The training slots for a source seed as a bit mask, in original order. -/
def divisionTrainingMask (seed : UInt32) : ℕ := (divisionSplitReplay seed).getD 0

/-- The training slots for seed 17 as a bit mask, in original order. -/
abbrev divisionSeed17TrainingMask : ℕ := divisionTrainingMask 17

private theorem divisionTrainingMask_trace {seed : UInt32} {table : Vector (Fin 9312) 9312}
    (htable : splitOrder seed = some table) :
    ∃ trace : ShuffleTrace 9312,
      shuffleTrace 9312 le_rfl (divisionSplitSeed seed) = some trace ∧
      divisionTrainingMask seed = pullShuffleMask trace.swaps divisionTrainingPositionMask := by
  have hread : (splitOrder seed).map (fun order => order.get 0) =
      (shuffleTrace 9312 le_rfl (divisionSplitSeed seed)).map (fun t => t.swaps.foldr swapPosition 0) := by
    rw [splitOrder, Option.map_map]
    exact firstShuffle_read_trace (divisionSplitSeed seed) 0
  rw [htable] at hread
  cases hs : shuffleTrace 9312 le_rfl (divisionSplitSeed seed) with
  | none => simp [hs] at hread
  | some trace =>
    refine ⟨trace, rfl, ?_⟩
    simp only [divisionTrainingMask, splitReplay_eq, hs, Option.map_some, Option.getD_some]

/-- Every marked original slot appears in the observed half of its source permutation. -/
theorem divisionTrainingMask_read {seed : UInt32} {table : Vector (Fin 9312) 9312}
    (htable : splitOrder seed = some table) (slot : Fin 9312)
    (hmark : (divisionTrainingMask seed).testBit slot.val = true) :
    ∃ pos : Fin 9312, pos.val < 4656 ∧ table.get pos = slot := by
  obtain ⟨trace, htrace, hmask⟩ := divisionTrainingMask_trace htable
  rw [hmask] at hmark
  obtain ⟨pos, hpos, hslot⟩ := pullShuffleMask_read trace.swaps divisionTrainingPositionMask slot hmark
  have hlt : pos.val < 4656 := by
    simpa only [divisionTrainingPositionMask, Nat.one_shiftLeft, Nat.testBit_two_pow_sub_one,
      decide_eq_true_eq]
      using hpos
  have hread : (splitOrder seed).map (fun order => order.get pos) =
      (shuffleTrace 9312 le_rfl (divisionSplitSeed seed)).map (fun t => t.swaps.foldr swapPosition pos) := by
    rw [splitOrder, Option.map_map]
    exact firstShuffle_read_trace (divisionSplitSeed seed) pos
  rw [htable, htrace, Option.map_some, Option.map_some, hslot] at hread
  exact ⟨pos, hlt, Option.some.inj hread⟩

/-- An original slot at an observed position is marked by its seed's
training mask. This is the converse direction needed for held-out cells. -/
theorem divisionTrainingMask_mark_position {seed : UInt32} {table : Vector (Fin 9312) 9312}
    (htable : splitOrder seed = some table) (pos : Fin 9312) (hpos : pos.val < 4656) :
    (divisionTrainingMask seed).testBit (table.get pos).val = true := by
  obtain ⟨trace, htrace, hmask⟩ := divisionTrainingMask_trace htable
  have hread : (splitOrder seed).map (fun order => order.get pos) =
      (shuffleTrace 9312 le_rfl (divisionSplitSeed seed)).map (fun t => t.swaps.foldr swapPosition pos) := by
    rw [splitOrder, Option.map_map]
    exact firstShuffle_read_trace (divisionSplitSeed seed) pos
  rw [htable, htrace, Option.map_some, Option.map_some] at hread
  rw [hmask, Option.some.inj hread, pullShuffleMask_testBit_at_position]
  simpa only [divisionTrainingPositionMask, Nat.one_shiftLeft, Nat.testBit_two_pow_sub_one,
    decide_eq_true_eq] using hpos

/-- Every seed-17 marked original slot appears in its observed half. -/
theorem divisionSeed17TrainingMask_read {table : Vector (Fin 9312) 9312}
    (htable : splitOrder 17 = some table) (slot : Fin 9312)
    (hmark : divisionSeed17TrainingMask.testBit slot.val = true) :
    ∃ pos : Fin 9312, pos.val < 4656 ∧ table.get pos = slot :=
  divisionTrainingMask_read htable slot hmark

end Transformer.Rotate90.Reference
