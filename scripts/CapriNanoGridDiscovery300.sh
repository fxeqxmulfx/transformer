#!/usr/bin/env bash
# Generate proof modules for the forward-only check of archived step 300.
# The input module comes from capri-nano discovery growth=grid export=true.
set -euo pipefail

root=${1:?Provide the Lean source root containing CapriNanoGrid/DiscoveryInput300.lean}
modules="$root/CapriNanoGrid"
input="$modules/DiscoveryInput300.lean"
archive=${2:-current}
case "$archive" in
  current) run=CapriNanoGrid; grid=Transformer.Rotate90.CapriNano ;;
  original) run=CapriMiniGrid; grid=Transformer.Rotate90.CapriMini.Grid ;;
  *) printf 'Unknown archive format: %s\n' "$archive" >&2; exit 1 ;;
esac
test -f "$input"

cat > "$modules/DiscoverySample300.lean" <<EOF
import $run.Run.Step300
import CapriNanoGrid.CheckpointAggregate
import CapriNanoGrid.DiscoveryInput300

open Transformer.Grokking.FiniteRecovery.CapriNano
open $grid
open CapriNanoGrid.CheckpointInput

namespace CapriNanoGrid.Checkpoint300
set_option maxRecDepth 100000
set_option maxHeartbeats 0

def net := packCheckpoint 64 data
def lo (i j : Fin 96) := (lower.getD i.val #[]).getD j.val 0
def hi (i j : Fin 96) := (upper.getD i.val #[]).getD j.val 0
theorem rounded : roundedWeightsK 64 3494 $run.S300.net data = true := by decide +kernel
theorem dataChecked : dataK 64 data = true := by decide +kernel
end CapriNanoGrid.Checkpoint300
EOF

cat > "$root/PackDiscovery300.lean" <<EOF
import CapriNanoGrid.DiscoverySample300

open Transformer.Grokking.FiniteRecovery.CapriNano
open CapriNanoGrid.CheckpointInput CapriNanoGrid.Checkpoint300
open $grid

def printLayer (l : Layer) : String :=
  s!"⟨{l.rows}, {l.rowSums}, {l.cols}, {l.colSums}, {l.radius}, {l.op}⟩"

def main : IO Unit := do
  let n := net
  let t := n.table
  IO.println "import CapriNanoGrid.DiscoverySample300"
  IO.println "set_option maxRecDepth 100000"
  IO.println "set_option maxHeartbeats 0"
  IO.println "namespace CapriNanoGrid.Checkpoint300"
  IO.println s!"private def tableAt64 : $grid.Table := ⟨{t.rows}, {t.rowSums}, {t.cols}, {t.colSums}, {t.radius}, {t.size}⟩"
  for (layer, i) in n.layers.zipIdx do
    IO.println s!"private def layerAt64_{i} : $grid.Layer := {printLayer layer}"
  IO.println s!"def fastNet : $grid.Net := ⟨{n.gainGrid}, {n.gainUp}, {n.degree}, {n.scale}, tableAt64, CapriNanoGrid.CheckpointInput.data.table, CapriNanoGrid.CheckpointInput.data.radii, [layerAt64_0, layerAt64_1, layerAt64_2, layerAt64_3]⟩"
  IO.println "theorem packedFast : $grid.packedK 64 CapriNanoGrid.CheckpointInput.data fastNet = true := by decide +kernel"
  IO.println s!"theorem lowerTotal : Transformer.Grokking.FiniteRecovery.CapriNano.rowSum lo = {rowSum lo} := by decide +kernel"
  IO.println s!"theorem upperTotal : Transformer.Grokking.FiniteRecovery.CapriNano.rowSum hi = {rowSum hi} := by decide +kernel"
  IO.println s!"theorem witnessTotal : Transformer.Grokking.FiniteRecovery.CapriNano.witnessNormK CapriNanoGrid.CheckpointInput.witness = {witnessNormK witness} := by decide +kernel"
  IO.println "end CapriNanoGrid.Checkpoint300"
EOF

for i in $(seq 0 95)
do
  {
    cat <<'EOF'
import CapriNanoGrid.DiscoveryNet300
open Transformer.Grokking.FiniteRecovery.CapriNano
open CapriNanoGrid.CheckpointInput

namespace CapriNanoGrid.Checkpoint300
set_option maxRecDepth 100000
set_option maxHeartbeats 0
EOF
    awk -v i="$i" '$1 == "private" && $2 == "def" && ($3 == "lower_" i || $3 == "upper_" i) {print}' "$input"
    cat <<EOF
private theorem lowerView : lower.getD (($i : Fin 96).val) #[] = lower_$i := by decide +kernel
private theorem upperView : upper.getD (($i : Fin 96).val) #[] = upper_$i := by decide +kernel
private theorem slab : quotientSlabK 16 48 fastNet witness
    (fun _ j => lower_$i.getD j.val 0) (fun _ j => upper_$i.getD j.val 0) $i = true := by decide +kernel
theorem rows$i (j : Fin 96) : orderedRowK 16 48 fastNet witness ($i, j) (lo $i j) (hi $i j) = true := by
  simpa only [lo, hi, lowerView, upperView] using quotientSlabK_spec slab j
end CapriNanoGrid.Checkpoint300
EOF
  } > "$modules/DiscoveryQuotient300_$i.lean"
done

{
  printf 'import %s.Run.Start\n' "$run"
  for i in $(seq 0 299)
  do
    printf 'import %s.Run.Step%s\n' "$run" "$i"
  done
  printf 'import Lean\n'
  printf '\nprivate def archivedRunNamespace : Lean.Name := Lean.Name.mkSimple "%s"\n' "$run"
  cat <<'EOF'
open Lean Elab Command

set_option maxRecDepth 100000
set_option maxHeartbeats 0

elab "assemble_discovery_reach" : command => do
  let stepName (i : Nat) := Name.str archivedRunNamespace s!"step{i}"
  let start := mkConst (Name.str archivedRunNamespace "reached0")
  let proof := (List.range 300).foldl (fun h i => mkApp (mkConst (stepName i)) h) start
  let .forallE _ _ target _ := (← getConstInfo (stepName 299)).type
    | throwError "expected the cached step-299 theorem"
  liftCoreM <| addDecl (.thmDecl {
    name := `CapriNanoGrid.Checkpoint300.reachedFromCache
    levelParams := []
    type := target
    value := proof
  })

assemble_discovery_reach
EOF
} > "$modules/DiscoveryReach300.lean"

{
  printf 'import CapriNanoGrid.DiscoveryReach300\nimport Mathlib.Tactic.FinCases\n'
  for i in $(seq 0 95)
  do
    printf 'import CapriNanoGrid.DiscoveryQuotient300_%s\n' "$i"
  done
  cat <<EOF

namespace Transformer.Grokking.FiniteRecovery.CapriNano
open Transformer.Rotate90.CapriMini
open CapriNanoGrid.CheckpointInput CapriNanoGrid.Checkpoint300

set_option maxRecDepth 100000
set_option maxHeartbeats 0

private theorem allRows (i j : Fin 96) : orderedRowK 16 48 fastNet witness (i, j) (lo i j) (hi i j) = true := by
  fin_cases i
EOF
  for i in $(seq 0 95)
  do
    printf '  · exact rows%s j\n' "$i"
  done
  cat <<EOF

/-- The exact seed-421 run has discovered quotient structure at step 300. -/
theorem discovered_fast_four_300 :
    ∃ s, run config 300 = some s ∧ Discovered (alignedLogits s) := by
  apply reached_discovery_from_checks (q := 16) (shift := 48) (drop := 3494)
    reachedFromCache rounded dataChecked packedFast witness lo hi allRows
  · rw [lowerTotal]
    decide +kernel
  · rw [witnessTotal]
    decide +kernel
  · rw [lowerTotal, upperTotal, witnessTotal]
    decide +kernel

#print axioms discovered_fast_four_300
end Transformer.Grokking.FiniteRecovery.CapriNano
EOF
} > "$modules/DiscoveryFinal300.lean"
