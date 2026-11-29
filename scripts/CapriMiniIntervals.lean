import Transformer.Rotate90.CapriMini.CertifiedSoftmax

/-!
# Evaluate the proof-backed capri-mini initialization and softmax

Run with LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriMiniIntervals.lean BITS.
Pass --first-batch to also evaluate the first 512 training rows of seed 11.
The reported widths are integers in units of 2 to the negative BITS.
-/

open Transformer.Rotate90 Transformer.Rotate90.CapriMini

private def appendWeight {bits : Nat} (weights : Array (DyadicBounds bits))
    (i : Paired.Coordinate 6 8) : IO (Array (DyadicBounds bits)) := do
  let offset := Paired.coordinateOffset i
  unless offset == weights.size do
    throw (IO.userError s!"expected offset {weights.size}, got {offset}")
  match initialWeightBounds bits (bits + 16) 11 i with
  | none => throw (IO.userError s!"initial weight {offset} failed its range test")
  | some b => return weights.push b

private def initialBox (bits : Nat) : IO (Array (DyadicBounds bits)) := do
  let channels : List (Paired.Channel 6) :=
    (List.finRange 6).flatMap fun i => (List.finRange 2).map fun j => (i, j)
  let mut weights := Array.mkEmpty 2316
  for q in List.finRange 97 do
    for i in channels do
      weights ← appendWeight weights (.inl (q, i))
  for layer in List.finRange 8 do
    for i in channels do
      for j in channels do
        weights ← appendWeight weights (.inr (layer, i, j))
  return weights

private def maxWidth {bits : Nat} (bounds : Array (DyadicBounds bits)) : Nat :=
  bounds.foldl (fun largest b => max largest (b.hi - b.lo).toNat) 0

private def probabilityWidth {bits : Nat} (probabilities : Vector (DyadicBounds bits) 97) :
    IO Nat := do
  let total := DyadicBounds.sum probabilities.get
  unless total.lo ≤ DyadicBounds.scaleAt bits && DyadicBounds.scaleAt bits ≤ total.hi do
    throw (IO.userError "sum of softmax bounds does not contain one")
  return maxWidth probabilities.toArray

private def softmaxExample (bits : Nat) : IO Nat := do
  let logits := Vector.ofFn fun i : Fin 97 => DyadicBounds.rational (-(i.val : Int)) 4 bits
  let some probabilities := softmaxBounds logits (bits / 4 + 32) 5
    | throw (IO.userError "softmax row failed its exponential range test")
  probabilityWidth probabilities

private def firstBatchWidth {bits : Nat} (weights : Array (DyadicBounds bits)) : IO Nat := do
  let some batch := firstBatch fullTraining 11 11
    | throw (IO.userError "seed-11 sampler failed")
  unless batch.length == batchSize do
    throw (IO.userError s!"expected {batchSize} training rows, got {batch.length}")
  let gain := DyadicBounds.rational 1 4 bits
  let W : Paired.Coordinate 6 8 → DyadicBounds bits := fun i => weights[Paired.coordinateOffset i]!
  let mut largest := 0
  for slot in batch do
    let (a, b) := SiLU.operands slot
    let some p := rowProbabilityBounds W gain a b (bits / 4 + 32) 5
      | throw (IO.userError s!"training row {slot.val} failed its range test")
    largest := max largest (← probabilityWidth p)
  return largest

def main (args : List String) : IO Unit := do
  let (arg, checkBatch) ← match args with
    | [arg] => pure (arg, false)
    | [arg, "--first-batch"] => pure (arg, true)
    | _ => throw (IO.userError "expected BITS [--first-batch]")
  let some bits := arg.toNat? | throw (IO.userError "expected a natural number for BITS")
  unless 24 ≤ bits do
    throw (IO.userError "expected at least 24 fractional bits")
  let weights ← initialBox bits
  let softmax ← softmaxExample bits
  IO.println s!"2,316 seed-11 initial weights: maximum width {maxWidth weights} × 2^(-{bits})"
  IO.println s!"97-class softmax row: maximum width {softmax} × 2^(-{bits})"
  if checkBatch then
    let width ← firstBatchWidth weights
    IO.println s!"{batchSize} first-batch softmax rows: maximum width {width} × 2^(-{bits})"
