import Transformer.Grokking.FiniteRecovery.CapriMiniCertificate

/-!
# Check a saved W12 × 8 checkpoint against the real model's dyadic bounds

Usage from the repository root:
`LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriMiniCheckpoint.lean PATH`.

The file format is little-endian IEEE binary64 in the scalar coordinate
order written by `experiments/rotate90_analytic/lean/Main.lean`.
-/

open Transformer.Rotate90.CapriMini
open Transformer.Grokking.FiniteRecovery.CapriMini (checkRow)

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

private def loadBox (path : System.FilePath) :
    IO (Paired.Coordinate 6 8 → DyadicBounds) := do
  let bytes ← IO.FS.readBinFile path
  unless bytes.size == 2316 * 8 do
    throw (IO.userError s!"expected 2,316 binary64 parameters, got {bytes.size} bytes")
  let mut bounds := Array.mkEmpty 2316
  for i in [0:2316] do
    match ratio (wordAt bytes i) with
    | none => throw (IO.userError s!"nonfinite weight at index {i}")
    | some (n, d) => bounds := bounds.push (DyadicBounds.rational n d)
  return fun i => bounds[Paired.coordinateOffset i]!

def main (args : List String) : IO Unit := do
  let (path, start, stop) ← match args with
    | [path] => pure (path, 0, 9312)
    | [path, start, stop] =>
      match start.toNat?, stop.toNat? with
      | some a, some b => pure (path, a, b)
      | _, _ => throw (IO.userError "expected natural numbers for the row bounds")
    | _ => throw (IO.userError "expected CHECKPOINT [START STOP]")
  unless start < stop && stop ≤ 9312 do
    throw (IO.userError "expected a nonempty half-open row range contained in 0 through 9,312")
  let W ← loadBox path
  let gain := DyadicBounds.rational 1 4
  let rows := ((List.finRange 9312).drop start).take (stop - start)
  for slot in rows do
    unless checkRow W gain DyadicBounds.scale slot do
      throw (IO.userError s!"row {slot.val} failed the unit-margin enclosure")
  IO.println s!"Rows [{start}, {stop}) pass the outward dyadic enclosure with a logit margin of at least one."
