import Transformer.Grokking.FiniteRecovery.CapriMiniFirstStep
import Transformer.Rotate90.CapriMini.PackedGradientBounds

open Transformer.Rotate90 Transformer.Rotate90.CapriMini
open Transformer.Rotate90.CapriMini.Paired

def main : IO Unit := do
  let bits := 4096
  let W := initialWeightBox (pairs := 6) (depth := 8) bits (bits + 16) 11
  let weights := Vector.ofFn fun i => W (coordinateAt i)
  let W : WeightBox 6 8 bits := fun i => weights.get (coordinateIndex i)
  let some batch := firstBatch fullTraining 11 11
    | throw (IO.userError "seed-11 sampler failed")
  let gain := DyadicBounds.rational 1 4 bits
  for slot in batch.take 3 do
    let start ← IO.monoMsNow
    let some G := rowGradientBounds W gain 600 5 slot
      | throw (IO.userError s!"row {slot.val} failed")
    let (input, ffn) := (List.finRange 2316).foldl (fun (iw, fw) i =>
      let b := G (coordinateAt i)
      let width := (b.hi - b.lo).toNat
      if i.val < 1164 then (max iw width, fw) else (iw, max fw width)) (0, 0)
    IO.println s!"slot {slot.val}, {(← IO.monoMsNow) - start} ms, table {input} ticks, blocks {ffn} ticks"
    (← IO.getStdout).flush
