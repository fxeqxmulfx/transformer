/-!
# Writer of the certificate modules

`lake env lean --run scripts/CapriNanoGridModules.lean T` writes the modules of
the run whose first perfect state follows `T` updates into
`scripts/CapriNanoGrid/Run`. Each holds the commands of one state, update or
part of the held-out half; `Final` has the theorem.

Pass `--full-table` after `T` to write the training-half checks and the
full-table theorem. These modules import the original certificate.
-/

def run : System.FilePath := "scripts" / "CapriNanoGrid" / "Run"

/-- The certificate's data. -/
def data : System.FilePath := "experiments" / "capri_nano" / "runs" / "cert"

/-- A module with imports from the run. -/
def write (name : String) (imports : List String) (commands : List String) (extra : List String := []) : IO Unit := do
  let heads := ["import CapriNanoGrid"] ++ extra.map (fun m => s!"import {m}") ++ imports.map (fun m => s!"import CapriNanoGrid.Run.{m}")
  let text := "\n".intercalate heads ++ "\n\n" ++ "\n".intercalate commands ++ "\n"
  let file := run / s!"{name}.lean"
  if ← file.pathExists then if (← IO.FS.readFile file) == text then return
  IO.FS.writeFile file text

/-- Rows of a held-out chunk, and modules of them. -/
def size : Nat := 24
def parts : Nat := 24

def final (t : Nat) : List String :=
  [s!"capri_final {t} {size}", "", "namespace Transformer.Grokking.FiniteRecovery.CapriNano", "",
    "open Transformer.Grokking.FiniteRecovery.CapriMini Transformer.Rotate90.CapriMini Transformer.Rotate90.CapriNano", "",
    "/-- The exact-real AdamW run of CAPRI Nano on the", "division table modulo 97 answers all held-out rows after " ++
      s!"{t} updates, and", "no earlier state does. -/",
    s!"theorem firstPerfect_fast_four : FirstPerfect config {t} :=",
    "  firstPerfect_of (by norm_num) CapriNanoGrid.none CapriNanoGrid.solved", "",
    "end Transformer.Grokking.FiniteRecovery.CapriNano", "",
    "#print axioms Transformer.Grokking.FiniteRecovery.CapriNano.firstPerfect_fast_four"]

def fullTable (t : Nat) : IO Unit := do
  let training := (List.range parts).map fun j => s!"Train{j}"
  for (m, j) in training.zipIdx do
    write m ["Net"] [s!"capri_train {t} {size} {parts} {j}"] ["CapriNanoGrid.Training"]
  write "FullTable" ("Final" :: training)
    [s!"capri_full_table {t} {size}", "", "namespace Transformer.Grokking.FiniteRecovery.CapriNano", "",
      "open Transformer.Grokking.FiniteRecovery.CapriMini Transformer.Rotate90.CapriMini", "",
      "/-- This is the first state of the exact-real AdamW run to solve the entire division table. -/",
      "theorem firstFullTable_fast_four :",
      s!"    (∃ s, run config {t} = some s ∧ SolvesDivision s.weights) ∧",
      s!"    ∀ earlier < {t}, ¬ ∃ s, run config earlier = some s ∧ SolvesDivision s.weights := by",
      "  refine ⟨CapriNanoGrid.fullTableSolved, ?_⟩",
      "  rintro earlier he ⟨s, hs, hsolves⟩",
      "  exact CapriNanoGrid.none earlier he ⟨s, hs, fun i => hsolves (heldoutSlot s.table i)⟩", "",
      "end Transformer.Grokking.FiniteRecovery.CapriNano", "",
      "#print axioms Transformer.Grokking.FiniteRecovery.CapriNano.firstFullTable_fast_four"]
    ["CapriNanoGrid.FullTable", "CapriNanoGrid.Config"]

def main (args : List String) : IO Unit := do
  let some t := args.head? >>= String.toNat? | throw (IO.userError "usage: CapriNanoGridModules.lean T [--full-table]")
  IO.FS.createDirAll run
  if args.drop 1 == ["--full-table"] then return ← fullTable t
  write "Orders" [] [s!"capri_orders {(t - 1) / 10 + 1}"]
  write "Start" ["Orders", "S0"] ["capri_start"]
  -- A state whose digits the certificate does not store is computed from the one before it.
  for k in [0:t] do write s!"G{k}" [] [s!"capri_grads {k}"]
  for k in [0:t + 1] do
    let stored ← (data / s!"state_{k}.bin").pathExists
    write s!"S{k}" (if stored then [] else [s!"G{k - 1}", s!"S{k - 1}"]) [s!"capri_state {k}"]
  for k in [0:t] do
    write s!"Step{k}" ["Orders", s!"G{k}", s!"S{k}", s!"S{k + 1}"] [s!"capri_step {k}", s!"capri_wrong {k}"]
  write "Net" ["Orders", s!"S{t}"] [s!"capri_net {t}"]
  for j in [0:parts] do write s!"Held{j}" ["Net"] [s!"capri_held {t} {size} {parts} {j}"]
  write "Final" ("Start" :: (List.range t).map (fun k => s!"Step{k}") ++ (List.range parts).map fun j => s!"Held{j}")
    (final t) ["CapriNanoGrid.Config"]
