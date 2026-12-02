import CapriMicroBound.Program
import Lean

/-!
# Loading the benchmark data and timing the kernel

`capri_bound "file" first count` reads the words that `jacobian::export` wrote. It defines the
number format and the shared matrices. Then, for each of `count` rows from `first`, it adds the
theorem that `rowK` gives `true` on the row, and prints the time of the `addDecl`, which is the
kernel's evaluation. `capri_bound_selftest` checks the primitives on small cases first.
-/

namespace CapriMicroBound

open Lean Elab Command

/-! ## Reading -/

/-- Little-endian 64-bit words. -/
def words (bytes : ByteArray) : Array Nat := Id.run do
  let mut out := Array.mkEmpty (bytes.size / 8)
  for i in [0:bytes.size / 8] do
    let mut w := 0
    for j in [0:8] do
      w := w + (bytes.get! (8 * i + j)).toNat <<< (8 * j)
    out := out.push w
  return out

/-- A position in the words. -/
structure Cursor where
  ws : Array Nat
  pos : Nat

abbrev Reader := StateM Cursor

def next : Reader Nat := modifyGet fun c => (c.ws[c.pos]!, { c with pos := c.pos + 1 })

def many (n : Nat) : Reader (List Nat) := do
  let mut l := #[]
  for _ in [0:n] do
    l := l.push (← next)
  return l.toList

def rows (r c : Nat) : Reader (List (List Nat)) := do
  let mut l := #[]
  for _ in [0:r] do
    l := l.push (← many c)
  return l.toList

/-! ## Expressions -/

def natE (x : Nat) : Expr := mkRawNatLit x
def natTy : Expr := mkConst ``Nat
def listTy (t : Expr) : Expr := mkApp (mkConst ``List [0]) t
def listE (ty : Expr) (xs : List Expr) : Expr :=
  xs.foldr (fun x acc => mkApp3 (mkConst ``List.cons [0]) ty x acc) (mkApp (mkConst ``List.nil [0]) ty)
def l1 (xs : List Nat) : Expr := listE natTy (xs.map natE)
def l2 (xs : List (List Nat)) : Expr := listE (listTy natTy) (xs.map l1)

/-- The entries of a row in slots of `b` bits. -/
def pack (b : Nat) (ds : List Nat) : Nat := ds.foldr (fun d acc => d + (acc <<< b)) 0

/-- The number format, with the identity given by its digits. -/
def ctxE (e f b : Nat) (eye : List (List Nat)) : Expr :=
  let n := 16
  let ones := (List.range n).foldl (fun a j => a + 2 ^ (b * j)) 0
  let bias := 2 ^ e
  let table := (List.range 128).map fun r => (Float.exp2 (r.toFloat / 128 + 32)).floor.toUInt64.toNat + 2
  mkAppN (mkConst ``Ctx.mk) #[natE e, natE f, natE b, natE n, natE bias, natE ones, natE (bias * ones),
    natE (2 ^ b - 1), natE ((2 ^ (e + 1) - 1) * ones), natE ((2 ^ (b - f) - 2 ^ (e + 1)) * ones),
    natE ((2 ^ b - 2 ^ (e + 1)) * ones), natE (2 ^ (2 * e)), natE (2 ^ (e + f)), natE (2 ^ f - 1), natE (f + 4),
    l1 (eye.map (pack b)), l1 table, l1 [128, 64, 32, 16, 8, 4, 2, 1]]

def name (s : String) : Name := .str `CapriMicroBound s

def define (s : String) (ty value : Expr) : CoreM Unit :=
  addDecl (.defnDecl { name := name s, levelParams := [], type := ty, value, hints := .abbrev, safety := .safe })

/-- Add the theorem `e = true`, proved by evaluation; the kernel's time in nanoseconds. -/
def check (s : String) (e : Expr) : CoreM Nat := do
  let ty := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) e (mkConst ``Bool.true)
  let value := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true)
  let t0 ← IO.monoNanosNow
  addDecl (.thmDecl { name := name s, levelParams := [], type := ty, value })
  return (← IO.monoNanosNow) - t0

/-! ## The benchmark -/

def app (f : Name) (xs : List Expr) : Expr := mkAppN (mkConst f) xs.toArray

/-- The shared part: the format, `Shared`, and the reader at the first row. -/
def header : Reader (Nat × Nat × Nat × Nat × Expr × Expr) := do
  let (e, f, b, count) := (← next, ← next, ← next, ← next)
  let mut weights := #[]
  for _ in [0:4] do
    let (up, upT, down, downT) := (← rows 16 16, ← rows 16 16, ← rows 16 16, ← rows 16 16)
    let (rUp, rDown) := (← next, ← next)
    weights := weights.push (app ``Weights.mk [l2 up, l2 upT, l2 down, l2 downT, natE rUp, natE rDown])
  let (r, rT, eye, rot) := (← rows 97 16, ← rows 16 97, ← rows 16 16, ← rows 16 16)
  let rho ← many 97
  let sources := [0, 16] ++ (List.range 4).flatMap (fun l => [32 + l, 48 + l, 64 + l, 80 + l]) ++ [96]
  let shared := app ``Shared.mk [listE (mkConst ``Weights) weights.toList, l1 (r.map (pack b)), l2 rT,
    l1 (rot.map (pack b)), l1 rho, l1 sources]
  return (e, f, b, count, ctxE e f b eye, shared)

/-- One row. -/
def row : Reader Expr := do
  let (a, b, nx) := (← next, ← next, ← next)
  let (p, res) := (← many 97, ← many 97)
  let mut layers := #[]
  for _ in [0:4] do
    let keep ← many 16
    let (jt, gjtau, qt, qtau) := (← rows 16 16, ← rows 16 16, ← rows 16 16, ← rows 16 16)
    let norms ← many 4
    layers := layers.push (app ``Layer.mk ([l1 keep, l2 jt, l2 gjtau, l2 qt, l2 qtau] ++ norms.map natE))
  let claims ← many 105
  return app ``Row.mk [natE a, natE b, natE nx, l1 p, l1 res, listE (mkConst ``Layer) layers.toList, l1 claims]

def runBound (path : String) (first count : Nat) : CoreM Unit := do
  let ws := words (← IO.FS.readBinFile path)
  let ((_, _, _, total, ctx, shared), cur) := header.run ⟨ws, 0⟩
  define "ctx" (mkConst ``Ctx) ctx
  define "shared" (mkConst ``Shared) shared
  let mut cur := cur
  let mut sum := 0
  for i in [0:min total (first + count)] do
    let (r, c) := row.run cur
    cur := c
    if i < first then continue
    let ns ← check s!"row{i}" (app ``rowK [mkConst (name "ctx"), mkConst (name "shared"), r])
    sum := sum + ns
    IO.println s!"row {i}: {ns / 1000000} ms"
  IO.println s!"{min total (first + count) - first} rows: {sum / 1000000} ms, {sum / 1000000 / max 1 (min total (first + count) - first)} ms per row"

elab "capri_bound " path:str first:num count:num : command =>
  liftCoreM (runBound path.getString first.getNat count.getNat)

/-! ## Self-test of the primitives -/

/-- `A M` exactly as `lmulK` rounds it: `⌊∑ A x / 2^f⌋` in digits. -/
def productDigits (e f : Nat) (A M : List (List Nat)) : List (List Nat) :=
  let s (v : Nat) : Int := (v : Int) - 2 ^ e
  A.map fun a => (List.range 16).map fun j =>
    let x : Int := ((a.zip M).map fun (ak, mk) => s ak * s (mk.getD j 0)).sum
    (x / 2 ^ f + 2 ^ e).toNat

/-- Lists of numbers equal. -/
noncomputable def eqK : List Nat → List Nat → Bool :=
  List.rec (motive := fun _ => List Nat → Bool) (fun ys => List.rec (motive := fun _ => Bool) true (fun _ _ _ => false) ys)
    (fun x _ ih ys => headK ys fun y ys => guard (Nat.beq x y) (ih ys))

def selfTest : CoreM Unit := do
  let (e, f, b) := (56, 32, 128)
  let d (x : Float) : Nat := ((x * 2 ^ f.toFloat).round.toInt64.toInt + (2 ^ e : Int)).toNat
  let eye := (List.range 16).map fun i => (List.range 16).map fun j => d (if i == j then 1 else 0)
  define "tctx" (mkConst ``Ctx) (ctxE e f b eye)
  let c := mkConst (name "tctx")
  let mat (seed : Nat) := (List.range 16).map fun i => (List.range 16).map fun j =>
    d ((((i * 16 + j + 1) * (seed + 7) * 2654435761) % 1000).toFloat / 250 - 2)
  let (A, M) := (mat 1, mat 2)
  let k (body : Expr) : Expr := .lam `R (listTy natTy) body .default
  let packed (m : List (List Nat)) := l1 (m.map (pack b))
  let expected := (productDigits e f A M).map (pack b)
  let report (s : String) (e : Expr) : CoreM Unit := do
    try
      let ns ← check s e
      IO.println s!"{s}: ok, {ns / 1000} us"
    catch err => IO.println s!"{s}: FAILED {← err.toMessageData.toString}"
  report "product" (app ``lmulK [c, l2 A, packed M, k (app ``eqK [.bvar 0, l1 expected])])
  let sums := (A.zip M).map fun (a, m) => pack b ((a.zip m).map fun (x, y) => x + y - 2 ^ e)
  report "sum" (app ``addK [c, packed A, packed M, k (app ``eqK [.bvar 0, l1 sums])])
  -- diag(3, 1, …, 1) has norm 3: the bound must lie in [3, 3 · 1.03].
  let diag := (List.range 16).map fun i => (List.range 16).map fun j => d (if i == j then (if i == 0 then 3 else 1) else 0)
  let within (lo hi : Nat) : Expr := .lam `s natTy (app ``andB [app ``Nat.ble [natE lo, .bvar 0], app ``Nat.ble [.bvar 0, natE hi]]) .default
  report "norm" (app ``normK [c, packed diag, within (3 * 2 ^ f) (309 * 2 ^ f / 100)])
  -- The row (3, 4, 0, …) has norm 5.
  let r := pack b ((List.range 16).map fun i => d (if i == 0 then 3 else if i == 1 then 4 else 0))
  report "row norm" (app ``rowNormK [c, natE r, within (5 * 2 ^ f) (5 * 2 ^ f + 1)])
  report "sqrt" (app ``sqrtUpK [c, natE (2 ^ 100 + 1), within (2 ^ 50 + 1) (2 ^ 50 + 1)])

elab "capri_bound_selftest" : command => liftCoreM selfTest

end CapriMicroBound

namespace CapriMicroBound

open Lean Elab Command

/-- Check the parts of row 0 (`partK`) against the debug words of `jacobian.rs`. -/
def runParts (path debug : String) (parts : List Nat) : CoreM Unit := do
  let ws := words (← IO.FS.readBinFile path)
  let ((_, _, _, _, ctx, shared), cur) := header.run ⟨ws, 0⟩
  define "pctx" (mkConst ``Ctx) ctx
  define "pshared" (mkConst ``Shared) shared
  let (r, _) := row.run cur
  let d := (words (← IO.FS.readBinFile debug)).toList
  for part in parts do
    let claims := match part with
      | 0 => d.take 98
      | 1 => (d.drop 98).take 97
      | 2 => (d.drop 195).take 19
      | j => (d.drop (214 + 97 * (j - 3))).take 97
    try
      let ns ← check s!"part{part}" (app ``partK [mkConst (name "pctx"), mkConst (name "pshared"), r, l1 claims, natE part])
      IO.println s!"part {part}: ok, {ns / 1000000} ms"
    catch _ => IO.println s!"part {part}: FAILED"

elab "capri_bound_parts " path:str debug:str parts:num* : command =>
  liftCoreM (runParts path.getString debug.getString (parts.toList.map (·.getNat)))

end CapriMicroBound
