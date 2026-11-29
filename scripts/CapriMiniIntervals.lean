import Transformer.Grokking.FiniteRecovery.CapriMiniFirstStep

/-!
# Evaluate the proof-backed capri-mini initialization and softmax

Run with LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriMiniIntervals.lean BITS.
Pass --first-batch to also evaluate the first 512 training rows of seed 11.
Pass --first-step to bound the gradient and all weights after one AdamW update.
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

private def coordinates : List (Paired.Coordinate 6 8) :=
  let channels : List (Paired.Channel 6) :=
    (List.finRange 6).flatMap fun i => (List.finRange 2).map fun j => (i, j)
  let embedding : List (Paired.Coordinate 6 8) := (List.finRange 97).flatMap fun q => channels.map fun i => .inl (q, i)
  let ffn : List (Paired.Coordinate 6 8) := (List.finRange 8).flatMap fun layer =>
    channels.flatMap fun i => channels.map fun j => .inr (layer, i, j)
  embedding ++ ffn

private def initialBox (bits : Nat) : IO (Array (DyadicBounds bits)) := do
  let mut weights := Array.mkEmpty 2316
  for i in coordinates do
    weights ← appendWeight weights i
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

private def firstStepWidths {bits : Nat} (weights : Array (DyadicBounds bits)) : IO (Nat × Nat) := do
  let W : Paired.WeightBox 6 8 bits := fun i => weights[Paired.coordinateOffset i]!
  let some step := Transformer.Grokking.FiniteRecovery.CapriMini.firstStepBox W (bits / 4 + 32) 5
    | throw (IO.userError "first minibatch gradient failed its range checks")
  let mut maxGradient := 0
  let mut maxParameter := 0
  for i in coordinates do
    let g := step.gradient i
    let some w := step.weights i
      | throw (IO.userError s!"first update failed at parameter {Paired.coordinateOffset i}")
    maxGradient := max maxGradient (g.hi - g.lo).toNat
    maxParameter := max maxParameter (w.hi - w.lo).toNat
  return (maxGradient, maxParameter)

def main (args : List String) : IO Unit := do
  let (arg, mode) ← match args with
    | [arg] => pure (arg, "")
    | [arg, "--first-batch"] => pure (arg, "--first-batch")
    | [arg, "--first-step"] => pure (arg, "--first-step")
    | _ => throw (IO.userError "expected BITS [--first-batch | --first-step]")
  let some bits := arg.toNat? | throw (IO.userError "expected a natural number for BITS")
  unless 24 ≤ bits do
    throw (IO.userError "expected at least 24 fractional bits")
  let weights ← initialBox bits
  let softmax ← softmaxExample bits
  IO.println s!"2,316 seed-11 initial weights: maximum width {maxWidth weights} × 2^(-{bits})"
  IO.println s!"97-class softmax row: maximum width {softmax} × 2^(-{bits})"
  if mode == "--first-batch" then
    let width ← firstBatchWidth weights
    IO.println s!"{batchSize} first-batch softmax rows: maximum width {width} × 2^(-{bits})"
  if mode == "--first-step" then
    let (gradientWidth, weightWidth) ← firstStepWidths weights
    IO.println s!"2,316 first-batch gradients: maximum width {gradientWidth} × 2^(-{bits})"
    IO.println s!"2,316 weights after one AdamW update: maximum width {weightWidth} × 2^(-{bits})"
