import Transformer.Rotate90.CapriMini.LogFastBounds
import Transformer.Rotate90.Reference.FirstHit

open Transformer.Rotate90 Transformer.Rotate90.CapriMini

private def evaluate (bits count : Nat) (label : String)
    (run : DyadicBounds bits → Nat → Option (DyadicBounds bits)) :
    IO (Array (DyadicBounds bits)) := do
  let start ← IO.monoMsNow
  let mut result := Array.mkEmpty count
  let mut width := 0
  for pair in [0:count] do
    let word := Reference.streamWord (Reference.weightSeed 11) (2 * pair)
    let remaining := 2 ^ 24 - (word >>> 40)
    let doublings := 24 - (remaining.log2 + 1)
    let input := DyadicBounds.rational remaining ((2 : Int) ^ 24) bits
    let some bound := run input doublings
      | throw (IO.userError s!"{label} failed at pair {pair}")
    width := max width (bound.hi - bound.lo).toNat
    result := result.push bound
  IO.println s!"{bits} bits, {label}, {(← IO.monoMsNow) - start} ms, maximum width {width} ticks"
  (← IO.getStdout).flush
  return result

def main (args : List String) : IO Unit := do
  let (bits, count) ← match args with
    | [b, n] =>
      match b.toNat?, n.toNat? with
      | some bits, some count => pure (bits, count)
      | _, _ => throw (IO.userError "expected BITS PAIRS")
    | [] => pure (32768, 8)
    | _ => throw (IO.userError "expected BITS PAIRS")
  unless 24 ≤ bits && 0 < count do
    throw (IO.userError "expected at least 24 bits and at least one pair")
  let original ← evaluate bits count "Taylor" fun x d => x.logBounds (bits + 16) d
  let reduced ← evaluate bits count "repeated roots" fun x d => x.logHighPrecisionBounds d
  unless (original.zip reduced).all (fun (a, b) => max a.lo b.lo ≤ min a.hi b.hi) do
    throw (IO.userError "the two logarithm enclosures failed to intersect")
