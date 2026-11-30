import Transformer.Rotate90.CapriMini.Grid.Assemble
import Lean

/-!
# Certificate modules of the capri-mini run

Commands that read the binary certificate written by
`experiments/capri_short_run` and add its literals and their checks to the
environment. Each check is a closed equation `program = true`, which the
kernel evaluates. `scripts/CapriMiniGridModules.lean` writes the modules.
-/

namespace CapriMiniGrid

open Lean Meta Elab Transformer.Rotate90.CapriMini.Grid

/-- The certificate, relative to the package. -/
def dir : System.FilePath := "experiments/capri_short_run/runs/cert"

/-! ## Reading -/

/-- The little-endian natural in bytes `lo` to `hi`. -/
partial def natAt (b : ByteArray) (lo hi : Nat) : Nat :=
  if hi - lo < 8 then
    (List.range (hi - lo)).foldl (fun w k => w ||| ((b.get! (lo + k)).toNat <<< (8 * k))) 0
  else if hi - lo == 8 then (b.extract lo hi).toUInt64LE!.toNat
  else
    let mid := lo + ((hi - lo + 15) / 16) * 8
    natAt b lo mid ||| (natAt b mid hi <<< (8 * (mid - lo)))

/-- A position in a file. -/
structure Cursor where
  bytes : ByteArray
  pos : Nat

abbrev Reader := StateT Cursor Id

/-- The next natural: four bytes of length, then the bytes. -/
def nat : Reader Nat := fun c =>
  let n := natAt c.bytes c.pos (c.pos + 4)
  (natAt c.bytes (c.pos + 4) (c.pos + 4 + n), { c with pos := c.pos + 4 + n })

/-- `n` items. -/
def rep {α} (n : Nat) (r : Reader α) : Reader (List α) := do
  let mut out := #[]
  for _ in [0:n] do out := out.push (← r)
  return out.toList

/-- A matrix. -/
def mat (m n : Nat) : Reader (List (List Nat)) := rep m (rep n nat)

/-- The digits of a row of the table or of a layer. -/
structure Group where
  rw : Nat
  rm : Nat
  rs : Nat
  op : Nat
  w : List (List Nat)
  m : List (List Nat)
  x : List (List Nat)
deriving Inhabited

/-- The digits of a state. -/
structure StateDigits where
  p : Nat
  gain : Nat
  gainUp : Nat
  degree : Nat
  scale : Nat
  radius : Nat
  size : Nat
  groups : List Group

/-- The rows of the table. -/
def StateDigits.tokens (s : StateDigits) : List Group := s.groups.take 97
/-- The layers. -/
def StateDigits.layers (s : StateDigits) : List Group := s.groups.drop 97

/-- A state file. -/
def state : Reader StateDigits := do
  let head ← rep 7 nat
  let group (k : Nat) : Reader Group := do
    let r ← rep 3 nat
    let op ← if k < 97 then pure 0 else nat
    let m := if k < 97 then 1 else 32
    return ⟨r[0]!, r[1]!, r[2]!, op, ← mat m 32, ← mat m 32, ← mat m 32⟩
  let mut groups := #[]
  for k in [0:101] do groups := groups.push (← group k)
  return ⟨head[0]!, head[1]!, head[2]!, head[3]!, head[4]!, head[5]!, head[6]!, groups.toList⟩

/-- The gradient of a chunk. -/
structure Chunk where
  slots : List Nat
  answers : List Nat
  table : List (List Nat)
  tableRadii : List Nat
  layers : List (List (List Nat))
  layerRadii : List Nat

/-- A chunk of a step file. -/
def chunk : Reader Chunk := do
  let k ← nat
  let slots ← rep k nat
  let answers ← rep k nat
  let rows ← rep 97 (do let r ← nat; return (r, ← rep 32 nat))
  let layers ← rep 4 (do let r ← nat; return (r, ← mat 32 32))
  return ⟨slots, answers, rows.map (·.2), rows.map (·.1), layers.map (·.2), layers.map (·.1)⟩

/-- The constants, the hints and the chunks of an update. -/
structure Step where
  q : Nat
  s : Nat
  a : Nat
  batch : Nat
  chunks : Nat
  k1 : Nat
  k2 : Nat
  eps : Nat
  hints : List (List Nat)
  grads : List Chunk

/-- A step file. -/
def step : Reader Step := do
  let h ← rep 8 nat
  let hints ← rep 101 (rep 5 nat)
  return ⟨h[0]!, h[1]!, h[2]!, h[3]!, h[4]!, h[5]!, h[6]!, h[7]!, hints, ← rep h[4]! chunk⟩

/-- Read a file of the certificate. -/
def load {α} (r : Reader α) (file : String) : IO α := do
  return (r.run ⟨← IO.FS.readBinFile (dir / file), 0⟩).1

/-! ## Expressions -/

def natTy : Expr := mkConst ``Nat
def listTy (t : Expr) : Expr := mkApp (mkConst ``List [0]) t
def n (x : Nat) : Expr := mkRawNatLit x
def listE (ty : Expr) (xs : List Expr) : Expr :=
  xs.foldr (fun x acc => mkApp3 (mkConst ``List.cons [0]) ty x acc) (mkApp (mkConst ``List.nil [0]) ty)
def l1 (xs : List Nat) : Expr := listE natTy (xs.map n)
def l2 (xs : List (List Nat)) : Expr := listE (listTy natTy) (xs.map l1)
def l3 (xs : List (List (List Nat))) : Expr := listE (listTy (listTy natTy)) (xs.map l2)
def boolTrue : Expr := mkConst ``Bool.true
/-- `program = true`. -/
def isTrue (e : Expr) : Expr := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) e boolTrue
/-- The evaluation of a program. -/
def evaluated (e : Expr) : Expr := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) e
/-- Application without implicit arguments. -/
def app (f : Name) (xs : List Expr) : Expr := mkAppN (mkConst f) xs.toArray

/-- The name of a generated declaration. -/
def name (s : String) : Name := .str `CapriMiniGrid s
/-- A generated constant. -/
def ref (s : String) : Expr := mkConst (name s)

/-- Add a definition. -/
def define (s : String) (ty value : Expr) : CoreM Unit :=
  addDecl (.defnDecl { name := name s, levelParams := [], type := ty, value, hints := .abbrev, safety := .safe })

/-- Add a theorem. -/
def prove (s : String) (ty value : Expr) : CoreM Unit :=
  addDecl (.thmDecl { name := name s, levelParams := [], type := ty, value })

/-- Add the theorem that a program gives `true`. -/
def check (s : String) (e : Expr) : CoreM Unit := prove s (isTrue e) (evaluated e)

/-- The weights of a state. -/
def netE (s : StateDigits) : Expr :=
  app ``NetData.mk [n s.gain, n s.gainUp, n s.degree, n s.scale, l2 (s.tokens.map fun g => g.w.headD []),
    l1 (s.tokens.map (·.rw)), n s.radius, n s.size, listE (mkConst ``LayerData)
      (s.layers.map fun g => app ``LayerData.mk [l2 g.w, n g.rw, n g.op])]

/-- A state. -/
def stateE (s : StateDigits) : Expr :=
  app ``Transformer.Rotate90.CapriMini.Grid.State.mk [netE s, l2 (s.tokens.map fun g => g.m.headD []), l2 (s.tokens.map fun g => g.x.headD []),
    l1 (s.tokens.map (·.rm)), l1 (s.tokens.map (·.rs)), l3 (s.layers.map (·.m)), l3 (s.layers.map (·.x)),
    l1 (s.layers.map (·.rm)), l1 (s.layers.map (·.rs))]

/-- Packed digits. -/
def pack (b : Nat) (xs : List Nat) : Nat := xs.foldr (fun x acc => x + (acc <<< b)) 0

/-- The packed net, with the digits of the table from the constant `d`. -/
def packedE (s : StateDigits) (d : Expr) : Expr :=
  let b := 2 * s.p + 32
  let sum (xs : List Nat) := xs.foldl (· + ·) 0
  let four (A : List (List Nat)) : List Expr :=
    let C := (List.range 32).map fun j => A.map fun r => r.getD j 0
    [l1 (A.map (pack b)), l1 (C.map sum), l1 (C.map (pack b)), l1 (A.map sum)]
  let layers := listE (mkConst ``Layer) (s.layers.map fun g => app ``Layer.mk (four g.w ++ [n g.rw, n g.op]))
  app ``Net.mk [n s.gain, n s.gainUp, n s.degree, n s.scale,
    app ``Table.mk (four (s.tokens.map fun g => g.w.headD []) ++ [n s.radius, n s.size]),
    app ``NetData.table [d], app ``NetData.radii [d], layers]

def gradE (c : Chunk) : Expr := app ``GradData.mk [l2 c.table, l1 c.tableRadii, l3 c.layers, l1 c.layerRadii]
def hintE (h : List Nat) : Expr := app ``Transformer.Rotate90.CapriMini.Grid.Hint.mk (h.map n)

end CapriMiniGrid
