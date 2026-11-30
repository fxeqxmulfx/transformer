import Transformer.Rotate90.CapriMini.DyadicProductEndpoints

open Transformer.Rotate90.CapriMini

private def evaluate (bits : Nat) (share : Bool) : IO (Int × Int) := do
  let a := (2 : Int) ^ bits / 3
  let c := (2 : Int) ^ bits / 11
  let width := (2 : Int) ^ 128
  let start ← IO.monoMsNow
  let mut sum := (0, 0)
  for i in [0:4096] do
    let x := a + i
    let y := c - i
    let (lo, hi) := signedProductEndpointsUsing share x (x + width) y (y + width)
    sum := (sum.1 + lo, sum.2 + hi)
  let mode := if share then "shared corner" else "separate corners"
  IO.println s!"{bits} bits, {mode}, {(← IO.monoMsNow) - start} ms"
  return sum

def main : IO Unit := do
  for bits in [1024, 4096, 8192, 16384, 32768] do
    let direct ← evaluate bits false
    let shared ← evaluate bits true
    unless direct == shared do throw (IO.userError "different accumulated endpoint products")
