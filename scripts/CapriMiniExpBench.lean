import Transformer.Rotate90.CapriMini.SoftmaxBounds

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

private def evalRow {bits : Nat} (label : String)
    (run : Unit → Option (Vector (DyadicBounds bits) 97)) : IO (Vector (DyadicBounds bits) 97) := do
  let start ← IO.monoMsNow
  let some row := run () | throw (IO.userError s!"{label} evaluation failed")
  let elapsed := (← IO.monoMsNow) - start
  let width := row.toArray.foldl (fun largest b => max largest (b.hi - b.lo).toNat) 0
  IO.println s!"{bits} bits, {label}, {elapsed} ms, maximum width {width} ticks"
  (← IO.getStdout).flush
  return row

private def benchmarkReference (bits : Nat) : IO Unit := do
  let terms := bits + 1
  let reference := Vector.ofFn fun i : Fin 97 => DyadicBounds.rational (-7 * (i.val : Int)) 2 bits
  let logits := reference.map fun x => x.widen (DyadicBounds.point (2 ^ 32) bits)
  let E₀ ← evalRow "reference exponentials" fun _ => exponentialRowBounds reference terms 5
  let direct ← evalRow "direct exponentials" fun _ => exponentialRowBounds logits terms 5
  let shared ← evalRow "shared reference" fun _ => exponentialRowAround logits reference E₀ terms 5
  unless (direct.toArray.zip shared.toArray).all (fun (x, y) => max x.lo y.lo ≤ min x.hi y.hi) do
    throw (IO.userError "the direct and shared exponential enclosures failed to intersect")

def main (args : List String) : IO Unit := do
  if args == ["--shared-reference"] then
    for bits in [1024, 32768] do
      benchmarkReference bits
    return
  unless args.isEmpty do
    throw (IO.userError "expected no arguments or --shared-reference")
  for (bits, terms) in [(4096, 537), (16384, 1755), (32768, 3211)] do
    let original ← evaluate bits "adaptive Taylor" fun x => x.expAdaptiveBounds terms 5
    let current ← evaluate bits "replay Taylor" fun x => x.expReplayBounds terms 5
    unless (original.zip current).all (fun (x, y) => max x.lo y.lo ≤ min x.hi y.hi) do
      throw (IO.userError "the two exponential enclosures failed to intersect")
