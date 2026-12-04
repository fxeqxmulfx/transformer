import CapriMicroBound.Commands

/-!
# The kernel's time for each operation of the bound

`capri_bound_micro` times chains of the three operations that make up a row of the bound:
16×16 products, norm bounds and row norms. Each chain uses different matrices at each step,
so that the kernel's caches do not reuse a result.
-/

namespace CapriMicroBound

open Lean Elab Command

noncomputable section

/-- `count` products `A M`, each of the last result. -/
def productsK (c : Ctx) (A : List (List Nat)) (count : Nat) : List Nat → Bool :=
  Nat.rec (motive := fun _ => List Nat → Bool) (fun _ => true) (fun _ ih M => lmulK c A M ih) count

/-- The norm bound of each matrix. -/
def normsK (c : Ctx) : List (List Nat) → Bool :=
  List.rec (motive := fun _ => Bool) true (fun M _ ih => normK c M fun _ => ih)

/-- The norm of each row. -/
def rowNormsAllK (c : Ctx) : List Nat → Bool :=
  List.rec (motive := fun _ => Bool) true (fun r _ ih => rowNormK c r fun _ => ih)

end

def runMicro : CoreM Unit := do
  let (e, f, b) := (56, 32, 128)
  let d (x : Float) : Nat := ((x * 2 ^ f.toFloat).round.toInt64.toInt + (2 ^ e : Int)).toNat
  let eye := (List.range 16).map fun i => (List.range 16).map fun j => d (if i == j then 1 else 0)
  define "mctx" (mkConst ``Ctx) (ctxE e f b eye)
  let c := mkConst (name "mctx")
  let mat (seed : Nat) := (List.range 16).map fun i => (List.range 16).map fun j =>
    d ((((i * 16 + j + 1) * (seed + 7) * 2654435761) % 1000).toFloat / 1000 - 0.5)
  -- A rotation by a quarter turn in each channel pair keeps the products' scale.
  let rot := (List.range 16).map fun i => (List.range 16).map fun j =>
    d (if i % 2 == 0 && j == i + 1 then -1 else if i % 2 == 1 && j + 1 == i then 1 else 0)
  let packed (m : List (List Nat)) := m.map (pack b)
  let time (s : String) (count : Nat) (e : Expr) : CoreM Unit := do
    let ns ← check s e
    IO.println s!"{s}: {count} in {ns / 1000000} ms, {ns / 1000 / count} us each"
  time "products" 100 (app ``productsK [c, l2 rot, natE 100, l1 (packed (mat 1))])
  time "norm bounds" 20 (app ``normsK [c, l2 ((List.range 20).map fun s => packed (mat (s + 3)))])
  time "row norms" 200 (app ``rowNormsAllK [c, l1 ((List.range 200).map fun s => pack b ((mat (s + 40)).headD []))])

elab "capri_bound_micro" : command => liftCoreM runMicro

end CapriMicroBound
