import Transformer.Rotate90.CapriMini.InitialBatchTrace

/-!
# Emit a kernel-checkable Fisher–Yates trace for a CAPRI-mini shuffle

Each window records its incoming and outgoing generator state and exact
swaps. The emitted proofs check the draws one window at a time.
-/

open Transformer.Rotate90.Reference Transformer.Rotate90.CapriMini

private structure Window (n : Nat) where
  size : Nat
  count : Nat
  state : Nat
  result : ShuffleTrace n

private def swapText {n : Nat} (swaps : List (Fin n × Fin n)) : String :=
  "[" ++ String.intercalate ", " (swaps.map fun (a, b) => s!"({a.val}, {b.val})") ++ "]"

private def traceWindows (n seed width : Nat) : IO (Array (Window n) × Nat × Nat) := do
  let mut state := seed
  let mut size := n
  let mut windows := #[]
  while 1 < size do
    let count := min width (size - 1)
    if hs : size ≤ n then
      let some result := shuffleTraceWindow count size hs state
        | throw (IO.userError s!"shuffle draw did not return at size {size}")
      windows := windows.push ⟨size, count, state, result⟩
      size := size - count
      state := result.state
    else
      throw (IO.userError "shuffle window exceeds initial size")
  return (windows, size, state)

private def traceNamespace (size seed : Nat) : String :=
  s!"CapriMiniShuffle.N{size}.Seed{seed}"

private def emitPreamble : IO Unit := do
  IO.println "import Transformer.Rotate90.CapriMini.InitialBatchTrace"
  IO.println "open Transformer.Rotate90.Reference Transformer.Rotate90.CapriMini"
  IO.println "set_option Elab.async false"
  IO.println "set_option maxRecDepth 4096"

private def emitTrace (size seed width : Nat) : IO Unit := do
  let (windows, finalSize, finalState) ← traceWindows size seed width
  let scope := traceNamespace size seed
  IO.println s!"namespace {scope}"
  for i in [:windows.size] do
    let some w := windows[i]? | throw (IO.userError "missing shuffle window")
    IO.println s!"private def window{i} : ShuffleTrace {size} :="
    IO.println s!"  ⟨{w.result.state}, {swapText w.result.swaps}⟩"
    IO.println s!"private theorem check{i} : shuffleTraceWindow {w.count} {w.size} (by decide) {w.state} = some window{i} := by"
    IO.println "  decide +kernel"
  IO.println s!"private def suffix{windows.size} : ShuffleTrace {size} := ⟨{finalState}, []⟩"
  IO.println s!"private theorem checked{windows.size} : shuffleTraceWindow 0 {finalSize} (by decide) {finalState} = some suffix{windows.size} := rfl"
  for j in [:windows.size] do
    let i := windows.size - 1 - j
    let some w := windows[i]? | throw (IO.userError "missing shuffle window")
    let rest := w.size - 1 - w.count
    IO.println s!"private def suffix{i} : ShuffleTrace {size} :="
    IO.println s!"  window{i}.append suffix{i + 1}"
    IO.println s!"private theorem checked{i} : shuffleTraceWindow {w.size - 1} {w.size} (by decide) {w.state} = some suffix{i} :="
    IO.println s!"  shuffleTraceWindow_of_checks (size := {w.size}) (count := {w.count}) (rest := {rest})"
    IO.println s!"    (head := window{i}) (tail := suffix{i + 1}) (by decide) check{i} checked{i + 1}"
  IO.println s!"def trace : ShuffleTrace {size} := suffix0"
  IO.println s!"theorem checked : shuffleTrace {size} (by decide) {seed} = some trace := checked0"
  IO.println s!"theorem read (i : Fin {size}) :"
  IO.println s!"    (firstShuffle {size} {seed}).map (fun out => out.order.get i) ="
  IO.println "      some (trace.swaps.foldr swapPosition i) := by"
  IO.println "  rw [firstShuffle_read_trace, checked, Option.map_some]"
  IO.println s!"end {scope}"

private def emitSeed11Batch (width : Nat) : IO Unit := do
  let splitSeed := (11 : Nat) ^^^ 0x73706C6974730002
  let trainingSeed := (11 : Nat) ^^^ 0x6261746368657303
  let split := traceNamespace 9312 splitSeed
  let train := traceNamespace fullTraining.rows trainingSeed
  emitTrace 9312 splitSeed width
  emitTrace fullTraining.rows trainingSeed width
  IO.println "namespace CapriSeed11"
  IO.println "theorem first_batch_checked :"
  IO.println s!"    firstBatch fullTraining 11 11 = some (firstBatchFromTraces fullTraining {split}.trace {train}.trace) :="
  IO.println s!"  firstBatch_eq_of_traces {split}.checked {train}.checked"
  IO.println "#print axioms first_batch_checked"
  IO.println "end CapriSeed11"

private def parseWindowSize (width : String) : IO Nat := do
  let some width := width.toNat? | throw (IO.userError "WINDOW_SIZE must be a natural number")
  unless width > 0 do throw (IO.userError "WINDOW_SIZE must be positive")
  return width

def main (args : List String) : IO Unit := do
  match args with
  | ["--seed11", width] =>
    let width ← parseWindowSize width
    emitPreamble
    emitSeed11Batch width
  | [n, seed, width] =>
    let some n := n.toNat? | throw (IO.userError "SIZE must be a natural number")
    let some seed := seed.toNat? | throw (IO.userError "SEED must be a natural number")
    let width ← parseWindowSize width
    emitPreamble
    emitTrace n seed width
  | _ => throw (IO.userError "expected SIZE SEED WINDOW_SIZE or --seed11 WINDOW_SIZE")
