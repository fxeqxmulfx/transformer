import Transformer.Rotate90.CapriMini.ExpFastBounds

open Transformer.Rotate90.CapriMini

private def evaluate (bits : Nat) (name : String)
    (run : DyadicBounds bits → Option (DyadicBounds bits)) : IO (Array (DyadicBounds bits)) := do
  let start ← IO.monoMsNow
  let mut output := Array.mkEmpty 97
  let mut width := 0
  for i in [0:97] do
    let x := DyadicBounds.rational (-7 * (i : Int)) 2 bits
    let some y := run x | throw (IO.userError s!"{name} failed at class {i}")
    width := max width (y.hi - y.lo).toNat
    output := output.push y
  IO.println s!"{bits} bits, {name}, {(← IO.monoMsNow) - start} ms, maximum width {width} ticks"
  (← IO.getStdout).flush
  return output

def main : IO Unit := do
  for (bits, terms) in [(4096, 537), (16384, 1755), (32768, 3211)] do
    let original ← evaluate bits "adaptive Taylor" fun x => x.expAdaptiveBounds terms 5
    let current ← evaluate bits "replay Taylor" fun x => x.expReplayBounds terms 5
    unless (original.zip current).all (fun (x, y) => max x.lo y.lo ≤ min x.hi y.hi) do
      throw (IO.userError "the two exponential enclosures failed to intersect")
