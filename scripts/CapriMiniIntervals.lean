import Transformer.Rotate90.CapriMini.InitializationBounds
import Transformer.Rotate90.CapriMini.SoftmaxBounds

/-!
# Evaluate the proof-backed capri-mini initialization and softmax

Run with LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriMiniIntervals.lean BITS.
The reported widths are integers in units of 2 to the negative BITS.
-/

open Transformer.Rotate90.CapriMini

private def weightWidth (bits : Nat) (i : Paired.Coordinate 6 8) : IO Nat := do
  match initialWeightBounds bits (bits + 16) 11 i with
  | none => throw (IO.userError s!"initial weight {Paired.coordinateOffset i} failed its range test")
  | some b => return (b.hi - b.lo).toNat

private def initialWidths (bits : Nat) : IO Nat := do
  let channels : List (Paired.Channel 6) :=
    (List.finRange 6).flatMap fun i => (List.finRange 2).map fun j => (i, j)
  let mut largest := 0
  for q in List.finRange 97 do
    for i in channels do
      largest := max largest (← weightWidth bits (.inl (q, i)))
  for layer in List.finRange 8 do
    for i in channels do
      for j in channels do
        largest := max largest (← weightWidth bits (.inr (layer, i, j)))
  return largest

private def softmaxWidth (bits : Nat) : IO Nat := do
  let logits := Vector.ofFn fun i : Fin 97 => DyadicBounds.rational (-(i.val : Int)) 4 bits
  let some probabilities := softmaxBounds logits (bits / 4 + 32) 5
    | throw (IO.userError "softmax row failed its exponential range test")
  let total := DyadicBounds.sum probabilities.get
  unless total.lo ≤ DyadicBounds.scaleAt bits && DyadicBounds.scaleAt bits ≤ total.hi do
    throw (IO.userError "sum of softmax bounds does not contain one")
  return probabilities.toArray.foldl (fun largest b => max largest (b.hi - b.lo).toNat) 0

def main (args : List String) : IO Unit := do
  let [arg] := args | throw (IO.userError "expected one precision argument BITS")
  let some bits := arg.toNat? | throw (IO.userError "expected a natural number for BITS")
  unless 24 ≤ bits do
    throw (IO.userError "expected at least 24 fractional bits")
  let weights ← initialWidths bits
  let softmax ← softmaxWidth bits
  IO.println s!"2,316 seed-11 initial weights: maximum width {weights} × 2^(-{bits})"
  IO.println s!"97-class softmax row: maximum width {softmax} × 2^(-{bits})"
