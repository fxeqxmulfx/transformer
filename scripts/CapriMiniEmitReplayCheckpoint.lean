import CapriMiniReplayCheckpoint

/-!
# Emit Lean definitions for a native capri-mini replay checkpoint

Run the script with the replay precision and the checkpoint path. Its
standard output is Lean source with the exact endpoints and sampler state
available for staged equality proofs.
-/

open Transformer.Rotate90 Transformer.Rotate90.CapriMini
open Transformer.Grokking.FiniteRecovery.CapriMini

private def collection (left right : String) (entries : List String) : String :=
  left ++ String.intercalate ", " entries ++ right

private def interval {bits : Nat} (B : DyadicBounds bits) : String :=
  s!"⟨{B.lo}, {B.hi}⟩"

private def vectorText {α : Type} (format : α → String) (V : Vector α 3) : String :=
  collection "#v[" "]" (V.toArray.toList.map format)

private def coordinateText {bits : Nat} (B : ScalarStateBounds bits) (H : AdamWHistory bits) : String :=
  let terms := H.terms.map fun (coefficients, source) =>
    s!"({vectorText interval coefficients}, {interval source})"
  let center := vectorText toString H.center
  s!"(⟨{interval B.parameter}, {interval B.moment}, {interval B.variance}⟩, ⟨{center}, {collection "[" "]" terms}⟩)"

private def appendChunks (chunks : Array String) : String := Id.run do
  let mut level := chunks
  while level.size > 1 do
    let mut next := #[]
    for i in [0:level.size:2] do
      let left := level[i]!
      match level[i + 1]? with
      | none => next := next.push left
      | some right => next := next.push s!"({left} ++ {right})"
    level := next
  return level[0]?.getD "#v[]"

private def emitVector (name type sizeText : String) (size chunkSize : Nat) (render : Fin size → String) :
    IO Unit := do
  let mut chunks := #[]
  for n in [0:(size + chunkSize - 1) / chunkSize] do
    let chunkName := s!"{name}_{n}"
    let mut values := []
    for i in [n * chunkSize:min size ((n + 1) * chunkSize)] do
      if h : i < size then values := render ⟨i, h⟩ :: values
    IO.println s!"private def {chunkName} : Vector ({type}) {values.length} :="
    IO.println ("  #v[\n    " ++ String.intercalate ",\n    " values.reverse ++ "\n  ]")
    chunks := chunks.push chunkName
  IO.println s!"private def {name} : Vector ({type}) {sizeText} :="
  IO.println s!"  {appendChunks chunks}"

def main (args : List String) : IO Unit := do
  let [precision, path] := args | throw (IO.userError "expected BITS CHECKPOINT")
  let some bits := precision.toNat? | throw (IO.userError "expected a natural number for BITS")
  let (completed, R) ← CapriMiniReplayCheckpoint.load bits ⟨path⟩
  IO.println "import Transformer.Grokking.FiniteRecovery.CapriMiniReplaySegment"
  IO.println "open Transformer.Rotate90 Transformer.Rotate90.CapriMini"
  IO.println "open Transformer.Grokking.FiniteRecovery.CapriMini"
  IO.println "set_option Elab.async false"
  let scope := s!"CapriMiniReplaySnapshot.Precision{bits}.Update{completed}"
  IO.println s!"namespace {scope}"
  IO.println s!"def bits : Nat := {bits}"
  IO.println s!"def completed : Nat := {completed}"
  emitVector "table" "Fin 9312" "9312" 9312 128 fun i => toString (R.base.table.get i).val
  emitVector "order" "Fin fullTraining.rows" "fullTraining.rows" fullTraining.rows 128
    fun i => toString (R.base.sampler.order.get i).val
  emitVector "coordinates"
    "ScalarStateBounds (bits + optimizerGuardBits) × AdamWHistory (bits + optimizerGuardBits)"
    "2316" 2316 16 fun i => coordinateText (R.base.optimizer.get i) (R.histories.get i)
  IO.println "def state : HistoryReplayState bits :="
  IO.println s!"  ⟨⟨table, ⟨{R.base.sampler.state}, order⟩, coordinates.map Prod.fst⟩, coordinates.map Prod.snd⟩"
  IO.println s!"end {scope}"
