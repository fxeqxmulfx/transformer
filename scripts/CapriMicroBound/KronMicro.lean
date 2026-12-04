import CapriMicroBound.KronCommands

/-!
# The kernel's time for each operation of the second version

`capri_kron_micro "file"` times, on the data of the file's first row:
* the row's set-up `prepK`;
* a chain of 16×16 products by the rotation, each of the last result;
* the 16 matrices of the row's layers, `matsK`, from their vectors;
* a norm certificate (the first of the first source, for the identity), as separate
  declarations, less an empty declaration's time;
* the row bounds of `R`, from bounds computed here;
* the readout of one source, `roSrcK` on the identity, less the set-up.
-/

namespace CapriMicroBound.Kron

open Lean Elab Command

noncomputable section

/-- `count` products by the rotation, each of the last result. -/
def chainK (c : Fmt) (count : Nat) (M : Mat) : Bool :=
  colsK c c.rot.c c.colShifts fun cols => leftK c c.s16 cols fun A =>
  Nat.rec (motive := fun _ => Mat → Bool) (fun _ => true) (fun _ ih M => mulC c A M fun t => matK c t ih) count M

/-- The four matrices of every layer, as columns of left factors. -/
def allMatsK (c : Fmt) (g : Nat) : List LayerD → Bool :=
  List.rec (motive := fun _ => Bool) true
    (fun L _ ih => matsK c g L.n L.dn L.invT L.y L.dy L.invTau fun _ _ _ _ => ih)

/-- Each row against its bound. -/
def rowBoundsB (c : Fmt) : List Nat → List Nat → Bool :=
  List.rec (motive := fun _ => List Nat → Bool) (fun _ => true)
    (fun r _ ih bs => headK bs fun v bs => guard (rowCertB c r v) (ih bs))

end

def runMicro (path : String) : CoreM Unit := do
  let ws := words (← IO.FS.readBinFile path)
  let ((e, f, b, _, shared), cur) := headerK.run ⟨ws, 0⟩
  define "mfmt" (mkConst ``Fmt) (fmtE e f b)
  define "mshared" (mkConst ``SharedD) shared
  let (row, _) := (rowD b e).run cur
  let t0 ← IO.monoNanosNow
  define "mrow" (mkConst ``RowD) row
  IO.println s!"the row's data, as a definition: {((← IO.monoNanosNow) - t0) / 1000000} ms"
  let (c, s, r) := (mkConst (name "mfmt"), mkConst (name "mshared"), mkConst (name "mrow"))
  let time (label : String) (e : Expr) : CoreM Nat := check label e
  let us (ns count : Nat) : String := s!"{ns / 1000 / count} us"
  let tt := Expr.lam `P (mkConst ``Prep) (mkConst ``Bool.true) .default
  let prep ← time "mprep" (app ``prepK [c, s, r, tt])
  IO.println s!"set-up of a row: {prep / 1000000} ms"
  let eye := mkApp (mkConst ``Fmt.eye) c
  let chain ← time "mchain" (app ``chainK [c, natE 100, eye])
  IO.println s!"16x16 product with its rows: {us chain 100} each"
  let mats ← time "mmats" (app ``allMatsK [c, mkApp (mkConst ``SharedD.gain) s, mkApp (mkConst ``RowD.layers) r])
  IO.println s!"the layers' 16 matrices from their vectors: {mats / 1000} us, {us mats 16} each"
  -- The first source's first certificate is that of its first `fx`, the identity.
  let src0 := cur.pos + 3 + 97 + 97 + 4 * (16 + 64 + 2 + 4) + 97
  let ((cert, certCount, certWords, boundCount, rowWords), _) := (do
      let mut (first, nc, words, nb) := (none, 0, 0, 97)
      for _ in [0:19] do
        let n ← next
        for _ in [0:n] do
          let start := (← get).pos
          let c ← certRaw e
          if first.isNone then first := some c
          words := words + (← get).pos - start
        let m ← next
        let _ ← many m
        (nc, nb) := (nc + n, nb + m)
      let _ ← many 105
      return (first.getD (0, 0, []), nc, words, nb, (← get).pos - cur.pos)).run ⟨ws, src0⟩
  let (sv, kv, w) := cert
  IO.println s!"row 0: {certCount} certificates in {certWords} words, {boundCount} row bounds, {rowWords} words in all"
  let certE := app ``certK [c, mkApp (mkConst ``Mat.rows) eye, l1 (w.map (pack b)), natE sv, natE kv]
  let mut total := 0
  let mut empty := 0
  for i in [0:20] do
    total := total + (← time s!"mcert{i}" certE)
    empty := empty + (← time s!"mempty{i}" (mkConst ``Bool.true))
  IO.println s!"norm certificate: {us (total - empty) 20} each"
  -- Rows of `R` with bounds from their digits.
  let (rRows, _) := (do
      for _ in [0:4] do let _ ← many 514
      CapriMicroBound.rows 97 16).run ⟨ws, 4⟩
  let bound (row : List Nat) : Nat :=
    let sq := (row.map fun d => (Int.ofNat d - 2 ^ e).natAbs ^ 2).sum
    sq.sqrt + 1
  let rowsT ← time "mrows" (app ``rowBoundsB [c, l1 (rRows.map (pack b)), l1 (rRows.map bound)])
  IO.println s!"row bound: {us rowsT 97} each"
  let certs := listE (mkConst ``Cert) [app ``Cert.mk [natE sv, natE kv, l1 (w.map (pack b))]]
  let ro := Expr.lam `P (mkConst ``Prep) (app ``roSrcK [c, .bvar 0, natE 0, natE (2 ^ f), eye, certs,
    mkApp (mkConst ``RowD.rbar) r, app ``zerosL [natE 97],
    Expr.lam `n natTy (.lam `bx (mkConst ``Mat) (.lam `cs (listTy (mkConst ``Cert)) (.lam `acc (listTy natTy)
      (mkConst ``Bool.true) .default) .default) .default) .default]) .default
  let readout ← time "mreadout" (app ``prepK [c, s, r, ro])
  IO.println s!"readout of a source (its certificate, R̄ fx and its 97 row bounds, K fx): {us (readout - prep) 1}"

elab "capri_kron_micro " path:str : command => liftCoreM (runMicro path.getString)

end CapriMicroBound.Kron
