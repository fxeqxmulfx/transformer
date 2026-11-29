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

def main (args : List String) : IO Unit := do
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
  for slot in rows do
    unless checkRow W gain gap slot do
      throw (IO.userError s!"row {slot.val} failed the logit-gap enclosure")
  let box := (args[5]?.map fun exponent => s!" with coordinate radius 2^(-{exponent})").getD ""
  IO.println s!"Rows [{start}, {stop}) pass a logit-gap bound of {numerator}/{denominator}{box}."
