import Transformer.Rotate90.CapriMini.InitialStateBounds

/-!
# Digits of the initial weights

`lake env lean --run scripts/CapriMiniGridInitial.lean P` writes the weights of
the run with seed 421 at `P` fractional bits to `init.bin`, for the generator in
`experiments/capri_short_run`, and the rotations by `π / 2 ^ n` and the radii of
the pairs to `start.bin`, for the checks of the initial state.
-/

open Transformer.Rotate90.CapriMini

/-- Four bytes of length, then the bytes. -/
def natBytes (n : Nat) : ByteArray := Id.run do
  let len := (n.log2 + 8) / 8
  let mut out := ByteArray.empty
  for i in [0:4] do out := out.push ((len >>> (8 * i)) % 256).toUInt8
  let mut x := n
  let mut k := 0
  while k < len do
    let mut w := x % 18446744073709551616
    x := x >>> 64
    for _ in [0:min 8 (len - k)] do
      out := out.push (w % 256).toUInt8
      w := w >>> 8
    k := k + 8
  return out

/-- The weights of the pairs `lo` to `hi`. -/
def weights (p : Nat) (c : SeededNormalConstants (p + initialWeightGuardBits)) (lo hi : Nat) : Option ByteArray := do
  let mut out := ByteArray.empty
  for k in [lo:hi] do
    let (b, d) ← initialWeightPairBoundsWithConstants c (p + 16) 421 (2 * k)
    for x in [b, d] do out := out ++ natBytes (x.lo + 2 ^ (p + 10)).toNat
  return out

/-- The radii of the pairs `lo` to `hi`. -/
def radii (p lo hi : Nat) : Option ByteArray := do
  let mut out := ByteArray.empty
  for k in [lo:hi] do
    let b ← seededRadiusBounds (p + 32) (p + 48) 421 (2 * k)
    out := out ++ natBytes (b.lo.toNat >>> 32)
  return out

/-- The results on 36 parts of the 3,600 pairs. -/
def parts (f : Nat → Nat → Option ByteArray) : IO ByteArray := do
  let tasks := (List.range 36).map fun i => Task.spawn fun _ => f (100 * i) (100 * (i + 1))
  let mut out := ByteArray.empty
  for t in tasks do
    let some b := t.get | throw (IO.userError "no bounds")
    out := out ++ b
  return out

def main (args : List String) : IO Unit := do
  let some p := args.head? >>= String.toNat? | throw (IO.userError "usage: CapriMiniGridInitial.lean P")
  let dir : System.FilePath := "experiments/capri_short_run/runs/cert"
  IO.FS.createDirAll dir
  IO.FS.writeBinFile (dir / "init.bin") (← parts (weights p (initialWeightConstants 16 p)))
  let mut units := ByteArray.empty
  for u in (dyadicUnitRotations (p + 32) 23).2.reverse.drop 1 do
    for x in [u.1, u.2] do units := units ++ natBytes ((x.lo.toNat >>> 32) + 2 ^ (p + 10))
  IO.FS.writeBinFile (dir / "start.bin") (units ++ (← parts (radii p)))
