import Transformer.Rotate90.CapriMini.IntegerSqrtBounds

open Transformer.Rotate90.CapriMini

private def evaluate (bits : Nat) (reuse : Bool) : IO (Array (Nat × Nat)) := do
  let scale := 2 ^ bits
  let base := scale * scale / 3
  let width := (2 ^ 128) * scale
  let start ← IO.monoMsNow
  let mut result := Array.mkEmpty 1024
  for i in [0:1024] do
    let lo := base + i * scale
    let hi := lo + width
    result := result.push (if reuse then integerSqrtPair lo hi else (lo.sqrt, hi.sqrt))
  let label := if reuse then "checked guesses" else "ordinary integer roots"
  IO.println s!"{bits} bits, {label}, {(← IO.monoMsNow) - start} ms"
  return result

def main : IO Unit := do
  for bits in [1024, 4096, 8192, 32768] do
    let original ← evaluate bits false
    let accelerated ← evaluate bits true
    unless original == accelerated do throw (IO.userError "different integer square roots")
