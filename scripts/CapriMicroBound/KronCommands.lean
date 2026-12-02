import CapriMicroBound.KronRow
import CapriMicroBound.Commands

/-!
# Loading and timing the second version

`capri_kron "file" first count` reads the words that `jacobian::export_certified` wrote. It
defines the format and the shared left factors. Then, for each of `count` rows from `first`, it
adds the theorem that `Kron.rowK` gives `true` on the row and prints the kernel's time.
-/

namespace CapriMicroBound.Kron

open Lean Elab Command

/-- `∑_{i < count} Y^(step i)` for `Y = 2^b`. -/
def rep (b step count : Nat) : Nat := (2 ^ (b * step * count) - 1) / (2 ^ (b * step) - 1)

/-- The compact form of a matrix of digits with 16 columns. -/
def compact (b : Nat) (m : List (List Nat)) : Nat := m.foldr (fun row acc => pack b row + (acc <<< (16 * b))) 0

/-- The columns of a matrix of digits as a left factor: entry `i` in slot `16 i`, the bias
`2^e` in the bias row. -/
def colsOf (b e : Nat) (m : List (List Nat)) : List Nat :=
  let n := m.length
  (List.range ((m.headD []).length)).map fun k =>
    (m.zipIdx.foldl (fun acc (row, i) => acc + row.getD k 0 * 2 ^ (b * 16 * i)) 0) + 2 ^ e * 2 ^ (b * 16 * n)

def transpose (m : List (List Nat)) : List (List Nat) :=
  (List.range ((m.headD []).length)).map fun j => m.map fun row => row.getD j 0

def matE (b : Nat) (m : List (List Nat)) : Expr :=
  mkAppN (mkConst ``Mat.mk) #[natE (compact b m), l1 (m.map (pack b))]

def shapeE (b f e n m : Nat) : Expr :=
  mkAppN (mkConst ``Shape.mk) #[natE (16 * n * b), natE (rep b 16 (n + 1)), natE ((2 ^ b - 1) * rep b 16 n),
    natE ((2 ^ (e + 1) - 1) * rep b 1 (16 * n)), natE ((2 ^ (b - f) - 2 ^ (e + 1)) * rep b 1 (16 * n)),
    natE ((2 ^ (e + f) + m * 2 ^ (2 * e)) * rep b 1 (16 * n)), natE (2 ^ (b * 16 * (n + 1)))]

/-- The format, with the identity and the rotation. -/
def fmtE (e f b : Nat) : Expr :=
  let Y (s : Nat) : Nat := 2 ^ (b * s)
  let bias : Nat := 2 ^ e
  let d (x : Int) : Nat := (x * 2 ^ f + (bias : Int)).toNat
  let eye := (List.range 16).map fun i => (List.range 16).map fun j => d (if i == j then 1 else 0)
  let rot := (List.range 16).map fun i => (List.range 16).map fun j =>
    d (if i % 2 == 0 && j == i + 1 then -1 else if i % 2 == 1 && j + 1 == i then 1 else 0)
  let one16 := rep b 1 16
  let one256 := rep b 1 256
  mkAppN (mkConst ``Fmt.mk) #[natE b, natE f, natE e, natE bias, natE (2 ^ f - 1), natE (2 ^ b - 1),
    natE (Y 16 - 1), natE (16 * b), l1 ((List.range 16).reverse.map (16 * b * ·)), l1 ((List.range 16).map (b * ·)),
    shapeE b f e 16 16, shapeE b f e 16 97, shapeE b f e 97 16, shapeE b f e 1 97,
    natE one16, natE (bias * one16), natE (2 ^ (e + f) * one16), natE ((2 ^ (e + 1) - 1) * one16),
    natE (bias * one256), natE ((2 ^ b - 2 ^ (e + 1)) * one256), natE ((2 ^ b - 1) * Y 256),
    natE (bias * Y 16), natE (bias * Y 256), natE (rep b 16 97), natE (bias * rep b 16 97),
    natE (rep b 16 16), natE ((2 ^ b - 1) * rep b 16 16), natE (rep b 15 16), natE one256, natE (rep b 17 16),
    natE (32 * bias * bias * one256), natE ((List.range 16).foldl (fun a m => a + Y (255 - 17 * m)) 0), natE one16,
    natE ((2 ^ b - 2 ^ (e + 1)) * one16), matE b eye, matE b rot,
    shapeE b f e 16 1, shapeE b f e 16 2, shapeE b f e 1 1, shapeE b f e 1 2, natE (255 * b), natE (15 * bias),
    natE (2 * bias), natE (2 ^ (e + f)), natE (2 ^ (e + f + 4)), natE (bias * rep b 17 16), natE (2 * bias * one256)]

/-- The shared part: the format's exponents, the row count, and `SharedD`. -/
def headerK : Reader (Nat × Nat × Nat × Nat × Expr) := do
  let (e, f, b, count) := (← next, ← next, ← next, ← next)
  let mut weights := #[]
  for _ in [0:4] do
    let (up, down) := (← rows 16 16, ← rows 16 16)
    let (rUp, rDown) := (← next, ← next)
    weights := weights.push (app ``WeightsD.mk [l1 (colsOf b e up), l1 (colsOf b e (transpose up)),
      l1 (colsOf b e down), l1 (colsOf b e (transpose down)), natE rUp, natE rDown])
  let r ← rows 97 16
  let rho ← many 97
  let gain ← next
  let sources := [0, 16] ++ (List.range 4).flatMap (fun l => [32 + l, 48 + l, 64 + l, 80 + l]) ++ [96]
  let shared := app ``SharedD.mk [listE (mkConst ``WeightsD) weights.toList, l1 (colsOf b e r), l1 (r.map (pack b)),
    l1 (colsOf b e (transpose r)), l1 rho, l1 sources, natE gain]
  return (e, f, b, count, shared)

/-- Reads a stream of bits, lowest first, from the words: the unread bits of the words read so
far, and their count. -/
abbrev BitReader := StateT (Nat × Nat) Reader

/-- The next `n` bits, reading words as needed. -/
partial def takeBits (n : Nat) : BitReader Nat := do
  let (buf, avail) ← get
  if n ≤ avail then
    set (buf >>> n, avail - n)
    return buf % 2 ^ n
  let w ← next
  set (buf + (w <<< avail), avail + 64)
  takeBits n

/-- A number in the exponential-Golomb code of order `k` (`Bits::golomb` in `certify.rs`), after
`m` of its leading zeros. -/
partial def golombB (k m : Nat) : BitReader Nat := do
  if (← takeBits 1) == 0 then golombB k (m + 1) else
  let q := 2 ^ m + (← takeBits m)
  return (q - 1) * 2 ^ k + (← takeBits k)

/-- A norm certificate as `Cert::words` in `certify.rs` writes it: `s` and `k'` from one word,
then a stream of bits with `g`, the diagonal of `W 2^-g` as one group of exponential-Golomb
codes, and the entries right of the diagonal, row by row, as one group each. Gives `s`, `k'`
and the digits of `W`, row by row. -/
def certRaw (e : Nat) : Reader (Nat × Nat × List (List Nat)) := do
  let w0 ← next
  let (s, k) := (w0 % 2 ^ 57, w0 / 2 ^ 57)
  let (w, _) ← (show BitReader (List (List Nat)) from do
    let g ← takeBits 7
    let kd ← takeBits 5
    let mut diag := #[]
    for _ in [0:16] do
      diag := diag.push (← golombB kd 0)
    let mut rows := #[]
    for i in [0:16] do
      let kr ← if i < 15 then takeBits 5 else pure 0
      let mut row := (List.replicate i (2 ^ e)).toArray.push (diag[i]! * 2 ^ g + 2 ^ e)
      for _ in [i + 1:16] do
        let u ← golombB kr 0
        let x : Int := if u % 2 == 0 then ((u / 2 : Nat) : Int) else -(((u + 1) / 2 : Nat) : Int)
        row := row.push (x * 2 ^ g + 2 ^ e).toNat
      rows := rows.push row.toList
    return rows.toList).run (0, 0)
  return (s, k, w)


/-- One row. -/
def rowD (b e : Nat) : Reader Expr := do
  let (a, b', nx) := (← next, ← next, ← next)
  let (p, res) := (← many 97, ← many 97)
  let mut layers := #[]
  for _ in [0:4] do
    let keep ← many 16
    let vectors ← rows 4 16
    let scales ← many 2
    let norms ← many 4
    layers := layers.push (app ``LayerD.mk ([l1 keep] ++ vectors.map (natE ∘ pack b) ++ (scales ++ norms).map natE))
  let rbar ← many 97
  let mut srcs := #[]
  for _ in [0:19] do
    let n ← next
    let mut certs := #[]
    for _ in [0:n] do
      let (s, k, w) ← certRaw e
      certs := certs.push (app ``Cert.mk [natE s, natE k, l1 (w.map (pack b))])
    let nb ← next
    let bounds ← many nb
    srcs := srcs.push (app ``Src.mk [listE (mkConst ``Cert) certs.toList, l1 bounds])
  let claims ← many 105
  return app ``RowD.mk [natE a, natE b', natE nx, l1 p, l1 res, listE (mkConst ``LayerD) layers.toList, l1 rbar,
    listE (mkConst ``Src) srcs.toList, l1 claims]

def runKron (path : String) (first count : Nat) : CoreM Unit := do
  let ws := words (← IO.FS.readBinFile path)
  let ((e, f, b, total, shared), cur) := headerK.run ⟨ws, 0⟩
  define "kfmt" (mkConst ``Fmt) (fmtE e f b)
  define "kshared" (mkConst ``SharedD) shared
  let mut cur := cur
  let mut sum := 0
  let last := min total (first + count)
  for i in [0:last] do
    let (r, c) := (rowD b e).run cur
    cur := c
    if i < first then continue
    let ns ← check s!"krow{i}" (app ``rowK [mkConst (name "kfmt"), mkConst (name "kshared"), r])
    sum := sum + ns
    IO.println s!"row {i}: {ns / 1000000} ms"
  IO.println s!"{last - first} rows: {sum / 1000000} ms, {sum / 1000000 / max 1 (last - first)} ms per row"

elab "capri_kron " path:str first:num count:num : command =>
  liftCoreM (runKron path.getString first.getNat count.getNat)

end CapriMicroBound.Kron
