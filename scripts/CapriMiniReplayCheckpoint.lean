import Transformer.Grokking.FiniteRecovery.CapriMiniReplaySegment
import Lean

/-! # Exact integer checkpoints for the native capri-mini history replay -/

namespace CapriMiniReplayCheckpoint

open Lean System
open Transformer.Rotate90 Transformer.Rotate90.CapriMini
open Transformer.Grokking.FiniteRecovery.CapriMini

private abbrev Endpoints := Int × Int

private structure Header where
  format : String
  bits : Nat
  optimizerBits : Nat
  completed : Nat
  table : Array Nat
  samplerState : Nat
  samplerOrder : Array Nat
  deriving FromJson, ToJson

private structure CoordinateRecord where
  parameter : Endpoints
  moment : Endpoints
  variance : Endpoints
  center : Array Int
  terms : List (Array Endpoints × Endpoints)
  deriving FromJson, ToJson

private def format : String := "capri-mini-seed11-wsd-history-1"

private def writeRecord {α : Type} [ToJson α] (file : IO.FS.Handle) (value : α) : IO Unit :=
  file.putStr ((toJson value).compress ++ "\n")

private def readRecord (α : Type) [FromJson α] (file : IO.FS.Handle) (label : String) : IO α := do
  let line ← file.getLine
  match Json.parse line >>= fromJson? with
  | .ok value => return value
  | .error reason => throw (IO.userError s!"invalid checkpoint {label} ({reason})")

private def endpoints {bits : Nat} (b : DyadicBounds bits) : Endpoints := (b.lo, b.hi)

private def interval (bits : Nat) (pair : Endpoints) : IO (DyadicBounds bits) := do
  unless pair.1 ≤ pair.2 do
    throw (IO.userError "checkpoint interval has reversed endpoints")
  return ⟨pair.1, pair.2⟩

private def vector {α : Type} (n : Nat) (label : String) (entries : Array α) : IO (Vector α n) :=
  if h : entries.size = n then pure ⟨entries, h⟩
  else throw (IO.userError s!"expected {n} entries in checkpoint {label}")

private def permutation (n : Nat) (label : String) (entries : Array Nat) :
    IO (Vector (Fin n) n) := do
  let mut seen := Array.replicate n false
  let mut slots := Array.mkEmpty n
  for i in (← vector n label entries).toArray do
    if h : i < n then
      if seen[i]! then throw (IO.userError s!"duplicate slot {i} in checkpoint {label}")
      seen := seen.set! i true
      slots := slots.push ⟨i, h⟩
    else throw (IO.userError s!"slot {i} is out of range in checkpoint {label}")
  vector n label slots

private def coordinateRecord {bits : Nat} (B : ScalarStateBounds bits) (H : AdamWHistory bits) :
    CoordinateRecord :=
  ⟨endpoints B.parameter, endpoints B.moment, endpoints B.variance, H.center.toArray,
    H.terms.map fun (m, d) => (m.toArray.map endpoints, endpoints d)⟩

private def readCoordinate (bits : Nat) (record : CoordinateRecord) :
    IO (ScalarStateBounds bits × AdamWHistory bits) := do
  let parameter ← interval bits record.parameter
  let moment ← interval bits record.moment
  let variance ← interval bits record.variance
  let center ← vector 3 "AdamW center" record.center
  unless 0 ≤ variance.lo && 0 ≤ center.get 2 && record.terms.length ≤ 64 do
    throw (IO.userError "invalid variance or AdamW history length in checkpoint")
  let terms ← record.terms.mapM fun (m, d) => do
    let coefficients ← vector 3 "AdamW coefficients" m
    let result ← coefficients.toArray.mapM (interval bits)
    return (← vector 3 "AdamW coefficients" result, ← interval bits d)
  return (⟨parameter, moment, variance⟩, ⟨center, terms⟩)

/-- Read the packed state without materializing the whole file as JSON. -/
def load (bits : Nat) (path : FilePath) : IO (Nat × HistoryReplayState bits) := do
  let file ← IO.FS.Handle.mk path .read
  let h ← readRecord Header file "header"
  unless h.format == format && h.bits == bits && h.optimizerBits == bits + optimizerGuardBits do
    throw (IO.userError "checkpoint format or grid differs from this replay")
  unless h.completed ≤ 5999 && h.samplerState < 2 ^ 64 do
    throw (IO.userError "invalid update count or sampler state in checkpoint")
  let table ← permutation 9312 "split table" h.table
  let order ← permutation fullTraining.rows "sampler order" h.samplerOrder
  let mut state := Array.mkEmpty 2316
  let mut histories := Array.mkEmpty 2316
  for i in [0:2316] do
    let raw ← readRecord CoordinateRecord file s!"coordinate {i}"
    let (b, history) ← readCoordinate (bits + optimizerGuardBits) raw
    state := state.push b
    histories := histories.push history
  unless (← file.getLine).isEmpty do
    throw (IO.userError "unexpected data after the last checkpoint coordinate")
  let base := ⟨table, ⟨h.samplerState, order⟩, ← vector 2316 "optimizer state" state⟩
  return (h.completed, ⟨base, ← vector 2316 "optimizer history" histories⟩)

/-- Publish a new checkpoint after every coordinate has been written. -/
def save {bits : Nat} (path : FilePath) (completed : Nat) (R : HistoryReplayState bits) : IO Unit := do
  let pending := path.addExtension s!"partial-{← IO.Process.getPID}"
  let file ← IO.FS.Handle.mk pending .writeNew
  try
    let header : Header := ⟨format, bits, bits + optimizerGuardBits, completed,
      R.base.table.toArray.map Fin.val, R.base.sampler.state, R.base.sampler.order.toArray.map Fin.val⟩
    writeRecord file header
    for i in List.finRange 2316 do
      writeRecord file (coordinateRecord (R.base.optimizer.get i) (R.histories.get i))
    file.flush
    IO.FS.renameIfNew pending path
  finally
    if ← pending.pathExists then IO.FS.removeFile pending

end CapriMiniReplayCheckpoint

namespace CapriMiniTerminalTrace

open Transformer.Rotate90 Transformer.Rotate90.CapriMini Transformer.Rotate90.CapriMini.Paired
open Transformer.Grokking.FiniteRecovery.CapriMini

structure Row (bits : Nat) where
  completed : Nat
  slot : Fin 9312
  weights : WeightBox 6 8 (bits + gradientGuardBits)
  state : BoundForwardDifference 6 (bits + gradientGuardBits)
  frame : NormFrame 6 (bits + gradientGuardBits)

structure Exponentials (bits : Nat) where
  shift : Int
  actual : Vector (DyadicBounds bits) 97
  baseline : Option (NormFrame 6 bits × Vector (DyadicBounds bits) 97)
  shared : Bool

def loadRow (bits : Nat) (path : System.FilePath) (position : Nat) : IO (Row bits) := do
  let (completed, R) ← CapriMiniReplayCheckpoint.load bits path
  let some (_, batch) := scheduledBatch fullTraining completed R.base.table R.base.sampler
    | throw (IO.userError "scheduled batch failed")
  let some slot := batch[position]? | throw (IO.userError "POSITION is outside the scheduled batch")
  let W := (guardGradientWeights R.base.weights).atCoordinate
  let gain := (DyadicBounds.rational 1 4 bits).padPrecision gradientGuardBits
  let row := Reference.operands slot
  let mut D := BoundForwardDifference.start (inputBounds W row.1 row.2)
  for t in List.finRange 8 do
    let A : BoundMatrix 6 (bits + gradientGuardBits) := fun i j => W (.inr (t, i, j))
    let some F := blockFrame A D.input | throw (IO.userError s!"block {t.val} frame failed")
    D := D.advanceOrReset gain A F
  let some F := refinedNormFrame D.input | throw (IO.userError "final normalization frame failed")
  return ⟨completed, slot, W, D, F⟩

def exponentials {bits : Nat} (W : WeightBox 6 8 bits) (D : BoundForwardDifference 6 bits)
    (F : NormFrame 6 bits) (terms : Nat) : Option (Exponentials bits) := do
  let Z := Vector.ofFn (readoutBounds W F.value)
  let k := logitShift Z
  let X := shiftedLogitsBy Z.get k
  let baseline := do
    let F₀ ← refinedNormFrame D.center
    let E₀ ← exponentialRowBounds (shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k) terms 5
    some (F₀, E₀)
  let shared := if 1024 ≤ bits then baseline.bind fun (F₀, E₀) =>
    exponentialRowAround X (shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k) E₀ terms 5
    else none
  let E ← shared.orElse (fun _ => exponentialRowBounds X terms 5)
  return ⟨k, E, baseline, shared.isSome⟩

def Row.traceNamespace {bits : Nat} (row : Row bits) (name : String) : String :=
  s!"{name}.Precision{bits}.Update{row.completed}.Slot{row.slot.val}"

def renderInterval {bits : Nat} (X : DyadicBounds bits) : String := s!"⟨{X.lo}, {X.hi}⟩"

def renderVector {α : Type} {n : Nat} (f : α → String) (xs : Vector α n) : String :=
  "#v[" ++ String.intercalate ", " (xs.toArray.toList.map f) ++ "]"

def renderBoundVector {bits : Nat} (V : BoundVector 6 bits) : String :=
  renderVector (renderVector renderInterval) V

end CapriMiniTerminalTrace
