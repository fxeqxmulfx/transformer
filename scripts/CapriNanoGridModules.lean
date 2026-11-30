/-!
# Writer of the certificate modules

`lake env lean --run scripts/CapriNanoGridModules.lean T` writes the modules of
the run whose first perfect state follows `T` updates into
`scripts/CapriNanoGrid/Run`. Each holds the commands of one state, update or
part of the held-out half; `Final` has the theorem.
-/

def run : System.FilePath := "scripts" / "CapriNanoGrid" / "Run"

/-- A module with imports from the run. -/
def write (name : String) (imports : List String) (commands : List String) : IO Unit := do
  let heads := "import CapriNanoGrid" :: imports.map fun m => s!"import CapriNanoGrid.Run.{m}"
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
    "/-- The exact-real AdamW run of capri-nano with four blocks and seed 421 on the", "division table modulo 97 answers all held-out rows after " ++
      s!"{t} updates, and", "no earlier state does. -/",
    s!"theorem firstPerfect_fast_four : FirstPerfect (fast 4 421) {t} :=",
    "  firstPerfect_of (by norm_num) CapriNanoGrid.none CapriNanoGrid.solved", "",
    "end Transformer.Grokking.FiniteRecovery.CapriNano", "",
    "#print axioms Transformer.Grokking.FiniteRecovery.CapriNano.firstPerfect_fast_four"]

def main (args : List String) : IO Unit := do
  let some t := args.head? >>= String.toNat? | throw (IO.userError "usage: CapriNanoGridModules.lean T")
  IO.FS.createDirAll run
  write "Orders" [] [s!"capri_orders {(t - 1) / 10 + 1}"]
  write "Start" ["Orders", "S0"] ["capri_start"]
  for k in [0:t + 1] do write s!"S{k}" [] [s!"capri_state {k}"]
  for k in [0:t] do
    write s!"Step{k}" ["Orders", s!"S{k}", s!"S{k + 1}"] [s!"capri_step {k}", s!"capri_wrong {k}"]
  write "Net" ["Orders", s!"S{t}"] [s!"capri_net {t}"]
  for j in [0:parts] do write s!"Held{j}" ["Net"] [s!"capri_held {t} {size} {parts} {j}"]
  write "Final" ("Start" :: (List.range t).map (fun k => s!"Step{k}") ++ (List.range parts).map fun j => s!"Held{j}") (final t)
