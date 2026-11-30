import CapriMiniReplayCheckpoint
import Transformer.Grokking.FiniteRecovery.CapriMiniFirstStep
import Transformer.Rotate90.CapriMini.PackedGradientBounds

open Transformer.Rotate90 Transformer.Rotate90.CapriMini
open Transformer.Rotate90.CapriMini.Paired

private def maxWidths {bits : Nat} (G : WeightBox 6 8 bits) : Nat × Nat :=
  (List.finRange 2316).foldl (fun (iw, fw) i =>
    let b := G (coordinateAt i)
    let width := (b.hi - b.lo).toNat
    if i.val < 1164 then (max iw width, fw) else (iw, max fw width)) (0, 0)

private def benchCheckpoint (bits terms : Nat) (path : System.FilePath) : IO Unit := do
  let (completed, R) ← CapriMiniReplayCheckpoint.load bits path
  let some (_, slot :: _) := scheduledBatch fullTraining completed R.base.table R.base.sampler
    | throw (IO.userError "checkpoint has no scheduled training row")
  let W := (guardGradientWeights R.base.weights).atCoordinate
  let gain := (DyadicBounds.rational 1 4 bits).padPrecision gradientGuardBits
  let start ← IO.monoMsNow
  let some G := rowGradientBounds W gain terms 5 slot
    | throw (IO.userError s!"row {slot.val} failed")
  let (table, blocks) := maxWidths G
  IO.println s!"After update {completed}, slot {slot.val}, {(← IO.monoMsNow) - start} ms, table {table} ticks, blocks {blocks} ticks at {bits + gradientGuardBits} bits"

def main (args : List String) : IO Unit := do
  if let ["--checkpoint", precision, expTerms, path] := args then
    let some bits := precision.toNat? | throw (IO.userError "expected a natural number for BITS")
    let some terms := expTerms.toNat? | throw (IO.userError "expected a natural number for TERMS")
    return ← benchCheckpoint bits terms ⟨path⟩
  let guards ← match args with
    | [] => pure false
    | ["--guard"] => pure true
    | _ => throw (IO.userError "expected no arguments, --guard, or --checkpoint BITS TERMS FILE")
  let bits := if guards then 96 else 4096
  let W := initialWeightBox (pairs := 6) (depth := 8) bits (bits + 16) 11
  let weights := Vector.ofFn fun i => W (coordinateAt i)
  let W : WeightBox 6 8 bits := fun i => weights.get (coordinateIndex i)
  let some batch := firstBatch fullTraining 11 11
    | throw (IO.userError "seed-11 sampler failed")
  let gain := DyadicBounds.rational 1 4 bits
  for slot in batch.take 3 do
    let start ← IO.monoMsNow
    let some G := rowGradientBounds W gain (if guards then 48 else 600) 5 slot
      | throw (IO.userError s!"row {slot.val} failed")
    let (input, ffn) := maxWidths G
    IO.println s!"slot {slot.val}, {(← IO.monoMsNow) - start} ms, table {input} ticks, blocks {ffn} ticks"
    if guards then
      let some fine := guardedBatchGradientBounds W gain 64 5 [slot]
        | throw (IO.userError s!"guarded row {slot.val} failed")
      let (input, ffn) := maxWidths fine
      IO.println s!"guarded slot {slot.val}, table {input} ticks, blocks {ffn} ticks"
    (← IO.getStdout).flush
