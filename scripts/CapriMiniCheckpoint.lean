import Transformer.Grokking.FiniteRecovery.CapriMiniCertificate

/-!
# Check a saved W12 × 8 checkpoint against the real model's dyadic bounds

Usage from the repository root:
`LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriMiniCheckpoint.lean PATH`.

The input contains one to four little-endian IEEE binary64 words
per coordinate, in the order written by the numerical capri-mini runner.
Multiple words denote their exact dyadic sum.
An optional radius exponent extends the box around each coordinate by
that negative power of two.

Prefix the arguments with `--emit-row-proof` and select a single row
to emit Lean source for a staged proof of that row's interval check.
-/

open Transformer.Rotate90
open Transformer.Rotate90.CapriMini
open Transformer.Grokking.FiniteRecovery.CapriMini (target checkReadout checkRow)

private def wordAt (bytes : ByteArray) (i : Nat) : UInt64 := Id.run do
  let mut word := 0
  for byte in [0:8] do
    word := word ||| (bytes[8 * i + byte]!.toUInt64 <<< (8 * byte).toUInt64)
  return word

/-- Decode a finite binary64 word to its signed numerator and positive
power-of-two denominator, with no floating-point conversions. -/
private def ratio (word : UInt64) : Option (Int × Int) := do
  let biased := ((word >>> 52) &&& 2047).toNat
  if biased == 2047 then none else
    let fraction := (word &&& 0x000fffffffffffff).toNat
    let significand : Int := if biased == 0 then fraction else (2 ^ 52 + fraction : Nat)
    let n := if (word >>> 63) == 0 then significand else -significand
    let exponent : Int := if biased == 0 then -1074 else (biased : Int) - 1075
    if 0 ≤ exponent then some (n * 2 ^ exponent.toNat, 1)
    else some (n, 2 ^ (-exponent).toNat)

private def loadBox (path : System.FilePath) (radius : Int) :
    IO (Paired.Coordinate 6 8 → DyadicBounds) := do
  let bytes ← IO.FS.readBinFile path
  let terms := bytes.size / (2316 * 8)
  unless 1 ≤ terms && terms ≤ 4 && bytes.size == 2316 * 8 * terms do
    throw (IO.userError s!"expected 2,316 parameters with one to four words each, got {bytes.size} bytes")
  let mut bounds := Array.mkEmpty 2316
  for i in [0:2316] do
    let mut bound := DyadicBounds.exact 0
    for j in [0:terms] do
      match ratio (wordAt bytes (terms * i + j)) with
      | none => throw (IO.userError s!"nonfinite word {j} of weight {i}")
      | some (n, d) => bound := bound.add (DyadicBounds.rational n d)
    bounds := bounds.push ⟨bound.lo - radius, bound.hi + radius⟩
  return fun i => bounds[Paired.coordinateOffset i]!

private def channels : List (Paired.Channel 6) :=
  (List.finRange 6).flatMap fun i => (List.finRange 2).map fun j => (i, j)

private def endpointArray (bounds : List DyadicBounds) : String :=
  "#[" ++ String.intercalate ", " (bounds.map fun b => s!"({b.lo}, {b.hi})") ++ "]"

private def endpointGrid (rows : List (List DyadicBounds)) : String :=
  "#[" ++ String.intercalate ", " (rows.map endpointArray) ++ "]"

private def emitVector (name : String) (V : Paired.BoundVector 6 40) : IO Unit :=
  IO.println s!"private def {name} : Paired.BoundVector 6 40 := fromEndpoints {endpointArray (channels.map V.get)}"

private def emitWeights (W : Paired.Coordinate 6 8 → DyadicBounds) : IO Unit := do
  let embeddings := (List.finRange 97).map fun q => channels.map fun i => W (.inl (q, i))
  let matrices := (List.finRange 8).map fun t =>
    channels.flatMap fun i => channels.map fun j => W (.inr (t, i, j))
  IO.println s!"private def embeddings : Array (Array (Int × Int)) := {endpointGrid embeddings}"
  IO.println s!"private def matrices : Array (Array (Int × Int)) := {endpointGrid matrices}"
  IO.println "private def ticks (p : Int × Int) : DyadicBounds 40 := ⟨p.1, p.2⟩"
  IO.println "private def channel (i : Paired.Channel 6) : Nat := 2 * i.1.val + i.2.val"
  IO.println "private def fromEndpoints (E : Array (Int × Int)) : Paired.BoundVector 6 40 :="
  IO.println "  Paired.BoundVector.ofFn fun i => ticks E[channel i]!"
  IO.println "private def W : Paired.Coordinate 6 8 → DyadicBounds 40"
  IO.println "  | .inl (q, i) => ticks (embeddings[q.val]!)[channel i]!"
  IO.println "  | .inr (t, i, j) => ticks (matrices[t.val]!)[channel i * 12 + channel j]!"
  IO.println "private def block (t : Fin 8) : Paired.BoundMatrix 6 40 := fun i j => W (.inr (t, i, j))"

private def emitForward (W : Paired.Coordinate 6 8 → DyadicBounds) (slot : Fin 9312) :
    IO (Paired.BoundVector 6 40) := do
  let (a, b) := Reference.operands slot
  let gain := DyadicBounds.rational 1 4
  let mut X := Paired.inputBounds W a b
  emitVector "x0" X
  IO.println "private theorem input_eq : Paired.inputBounds W (Reference.operands slot).1 (Reference.operands slot).2 = x0 := by rfl"
  for t in List.finRange 8 do
    let some Y := Paired.blockBounds gain (fun i j => W (.inr (t, i, j))) X
      | throw (IO.userError s!"direct forward bounds failed at block {t.val}")
    emitVector s!"x{t.val + 1}" Y
    IO.println s!"private theorem block_{t.val} : Paired.blockBounds gain (block {t.val}) x{t.val} = some x{t.val + 1} := by decide +kernel"
    X := Y
  let some H := Paired.normBounds X | throw (IO.userError "final normalization bounds failed")
  emitVector "H" H
  IO.println "private theorem norm_eq : Paired.normBounds x8 = some H := by decide +kernel"
  IO.println "private theorem hidden_eq :"
  IO.println "    Paired.hiddenBounds W gain (Reference.operands slot).1 (Reference.operands slot).2 false = some H := by"
  IO.println "  unfold Paired.hiddenBounds"
  IO.println "  rw [input_eq]"
  IO.println "  change (Paired.stackBounds gain [block 0, block 1, block 2, block 3, block 4, block 5, block 6, block 7] x0 false).bind _ = _"
  let rewrites := (List.range 8).map fun t => s!"Paired.stackBounds_false_cons block_{t}"
  IO.println s!"  rw [{String.intercalate ", " rewrites}]"
  IO.println "  exact norm_eq"
  return H

private def emitReadout (W : Paired.Coordinate 6 8 → DyadicBounds) (gap : Int) (slot : Fin 9312)
    (H : Paired.BoundVector 6 40) : IO Unit := do
  let q := target slot
  unless checkReadout W gap slot H do
    throw (IO.userError s!"row {slot.val} did not pass using the direct forward bounds")
  let comparisons := (List.finRange 97).map fun k =>
    (k, decide (gap ≤ (Paired.readoutGapBounds W H q k).lo))
  IO.println s!"private theorem target_eq : target slot = {q.val} := by decide +kernel"
  for (k, shared) in comparisons do
    if k != q then
      let claim := if shared then
        s!"gap ≤ (Paired.readoutGapBounds W H {q.val} {k.val}).lo"
      else
        s!"(Paired.readoutBounds W H {k.val}).hi + gap ≤ (Paired.readoutBounds W H {q.val}).lo"
      IO.println s!"private theorem margin_{k.val} : {claim} := by decide +kernel"
  IO.println "private theorem readout_pass : checkReadout W gap slot H = true := by"
  IO.println "  apply checkReadout_eq_true_iff.2"
  IO.println "  rw [target_eq]"
  IO.println "  intro k"
  IO.println "  fin_cases k"
  for (k, shared) in comparisons do
    if k == q then
      IO.println "  · exact Or.inl rfl"
    else if shared then
      IO.println s!"  · exact Or.inr (Or.inr margin_{k.val})"
    else
      IO.println s!"  · exact Or.inr (Or.inl margin_{k.val})"

private def emitRowProof (W : Paired.Coordinate 6 8 → DyadicBounds) (gap : Int) (slot : Fin 9312) : IO Unit := do
  IO.println "import Transformer.Grokking.FiniteRecovery.CapriMiniCertificate"
  IO.println "open Transformer.Rotate90 Transformer.Rotate90.CapriMini"
  IO.println "open Transformer.Grokking.FiniteRecovery.CapriMini"
  IO.println "set_option Elab.async false"
  IO.println "set_option maxRecDepth 100000"
  IO.println "set_option maxHeartbeats 0"
  IO.println "deriving instance DecidableEq for DyadicBounds"
  emitWeights W
  IO.println "private def gain : DyadicBounds 40 := .rational 1 4"
  IO.println s!"private def slot : Fin 9312 := {slot.val}"
  IO.println s!"private def gap : Int := {gap}"
  let H ← emitForward W slot
  emitReadout W gap slot H
  IO.println "theorem capriMiniCheckedRow : checkRow W gain gap slot = true :="
  IO.println "  checkRow_of_hidden hidden_eq readout_pass"
  IO.println "#print axioms capriMiniCheckedRow"

def main (args : List String) : IO Unit := do
  let (emit, args) := match args with
    | "--emit-row-proof" :: rest => (true, rest)
    | _ => (false, args)
  let (path, start, stop, numerator, denominator) ← match args with
    | [path] => pure (path, 0, 9312, 1, 1)
    | [path, start, stop] | [path, start, stop, _, _] | [path, start, stop, _, _, _] =>
      match start.toNat?, stop.toNat?, (args[3]?.getD "1").toNat?,
          (args[4]?.getD "1").toNat? with
      | some a, some b, some n, some d => pure (path, a, b, n, d)
      | _, _, _, _ => throw (IO.userError "expected natural numbers for the row bounds and gap")
    | _ => throw (IO.userError "expected CHECKPOINT [START STOP [GAP_NUM GAP_DEN [RADIUS_BITS]]]")
  unless start < stop && stop ≤ 9312 do
    throw (IO.userError "expected a nonempty half-open row range contained in 0 through 9,312")
  unless 0 < numerator && 0 < denominator do
    throw (IO.userError "expected a positive rational gap")
  let radius : Int ← match args[5]? with
    | none => pure 0
    | some text =>
      match text.toNat? with
      | some n => if n ≤ 40 then pure (2 ^ (40 - n)) else
          throw (IO.userError "expected a radius exponent from 0 through 40")
      | none => throw (IO.userError "expected a radius exponent from 0 through 40")
  let W ← loadBox path radius
  let gain := DyadicBounds.rational 1 4
  let gap := (DyadicBounds.rational numerator denominator).hi
  let rows := ((List.finRange 9312).drop start).take (stop - start)
  if emit then
    let [slot] := rows | throw (IO.userError "expected a single row for --emit-row-proof")
    return ← emitRowProof W gap slot
  for slot in rows do
    unless checkRow W gain gap slot do
      throw (IO.userError s!"row {slot.val} failed the logit-gap enclosure")
  let box := (args[5]?.map fun exponent => s!" with coordinate radius 2^(-{exponent})").getD ""
  IO.println s!"Rows [{start}, {stop}) pass a logit-gap bound of {numerator}/{denominator}{box}."
