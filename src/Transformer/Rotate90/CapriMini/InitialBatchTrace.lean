module

public import Transformer.Rotate90.Reference.ShuffleTrace
public import Transformer.Rotate90.CapriMini.CertifiedSoftmax

/-!
# Read the first CAPRI-mini minibatch from checked shuffle draws

The split and training traces use the same seeded Fisher–Yates draws as
`firstBatch`. The proof relates each batch position to the two shuffles,
including when the first batch uses fewer than 512 training rows.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Transformer.Rotate90 Transformer.Rotate90.Reference

variable {size : TrainingSize} {splitSeed trainingSeed : UInt32}

/-- Read the first minibatch slots from the two checked shuffles. -/
def firstBatchFromTraces (size : TrainingSize) (table : ShuffleTrace 9312)
    (train : ShuffleTrace size.rows) : List (Fin 9312) :=
  List.ofFn fun i : Fin (min batchSize size.rows) =>
    let p := train.swaps.foldr swapPosition (i.castLE (min_le_right _ _))
    table.swaps.foldr swapPosition (p.castLE (by have := size.fits; omega))

/-- Use the entire checked split and training draw traces to identify
all rows of the exact first scheduled minibatch. -/
theorem firstBatch_eq_of_traces {table : ShuffleTrace 9312} {train : ShuffleTrace size.rows}
    (hSplit : shuffleTrace 9312 (by decide) (splitSeed.toNat ^^^ 0x73706C6974730002) = some table)
    (hTrain : shuffleTrace size.rows (Nat.le_refl _) (trainingSeed.toNat ^^^ 0x6261746368657303) = some train) :
    firstBatch size splitSeed trainingSeed = some (firstBatchFromTraces size table train) := by
  have hTableAt (i : Fin 9312) : (splitOrder splitSeed).map (fun order => order.get i) =
      some (table.swaps.foldr swapPosition i) := by
    rw [splitOrder, Option.map_map]
    change (firstShuffle 9312 (splitSeed.toNat ^^^ 0x73706C6974730002)).map (fun out => out.order.get i) = _
    rw [firstShuffle_read_trace, hSplit, Option.map_some]
  have hTrainAt (i : Fin size.rows) :
      (firstShuffle size.rows (trainingSeed.toNat ^^^ 0x6261746368657303)).map (fun out => out.order.get i) =
        some (train.swaps.foldr swapPosition i) := by
    rw [firstShuffle_read_trace, hTrain, Option.map_some]
  unfold firstBatch
  cases hTable : splitOrder splitSeed with
  | none =>
    have h := hTableAt 0
    rw [hTable, Option.map_none] at h
    cases h
  | some order =>
    cases hSampler : firstShuffle size.rows (trainingSeed.toNat ^^^ 0x6261746368657303) with
    | none =>
      have i : Fin size.rows := ⟨0, size.rows.pos⟩
      have h := hTrainAt i
      rw [hSampler, Option.map_none] at h
      cases h
    | some sampler =>
      have hTableGet (i : Fin 9312) : order.get i = table.swaps.foldr swapPosition i := by
        simpa only [hTable, Option.map_some, Option.some.injEq] using hTableAt i
      have hSamplerGet (i : Fin size.rows) : sampler.order.get i = train.swaps.foldr swapPosition i := by
        simpa only [hSampler, Option.map_some, Option.some.injEq] using hTrainAt i
      change some (batchSlots size order sampler 0) = _
      apply congrArg some
      apply List.ext_getElem?
      intro i
      simp only [batchSlots, firstBatchFromTraces, Nat.zero_mul, Nat.zero_add, List.getElem?_map,
        Array.getElem?_toList, List.getElem?_ofFn, Array.getElem?_extract, Vector.size_toArray, Nat.sub_zero]
      by_cases hi : i < min batchSize (size.rows : ℕ)
      · have hj : i < sampler.order.toArray.size := by rw [Vector.size_toArray]; exact hi.trans_le (min_le_right _ _)
        rw [ite_eq_left hi, dite_eq_left hi, Array.getElem?_eq_getElem hj, Option.map_some, Option.some.injEq]
        change order.get ((sampler.order.get ⟨i, hi.trans_le (min_le_right _ _)⟩).castLE _) = _
        rw [hSamplerGet, hTableGet]
        rfl
      · simp only [ite_eq_right hi, dite_eq_right hi, Option.map_none]

end Transformer.Rotate90.CapriMini
