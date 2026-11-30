import CapriMiniReplayCheckpoint

/-!
# Emit the checked softmax stages of a scheduled CAPRI-mini row

The output imports that row's compiled forward trace. It checks each
actual and reference exponential independently, then supplies the terminal
cotangent expression for the reverse certificate.
-/

open Transformer.Rotate90 Transformer.Rotate90.CapriMini
open Transformer.Rotate90.CapriMini.Paired
open Transformer.Grokking.FiniteRecovery.CapriMini

private def interval {bits : Nat} (X : DyadicBounds bits) : String := s!"⟨{X.lo}, {X.hi}⟩"

private def renderVector {α : Type} {n : Nat} (f : α → String) (xs : Vector α n) : String :=
  "#v[" ++ String.intercalate ", " (xs.toArray.toList.map f) ++ "]"

private def vector {bits : Nat} (V : BoundVector 6 bits) : String := renderVector (renderVector interval) V

private def emitExp {bits : Nat} (name expression unfoldName evaluator : String)
    (E : Vector (DyadicBounds bits) 97) : IO Unit := do
  IO.println s!"def {name} : Vector (DyadicBounds fineBits) 97 := {renderVector interval E}"
  IO.println s!"private theorem {name}_entries (q : Token) : {evaluator} = some ({name}.get q) := by"
  IO.println "  fin_cases q <;> decide +kernel"
  IO.println s!"theorem {name}_checked : {expression} = some {name} := by"
  IO.println s!"  unfold {unfoldName}"
  IO.println "  apply collectExponentialRow_eq_some_iff.2"
  IO.println "  intro q"
  IO.println s!"  simp only [shiftedLogitsBy, Vector.get_ofFn, {name}_entries]"

private def emitOrdinaryExp {bits : Nat} (name box frame : String) (terms : Nat)
    (E : Vector (DyadicBounds bits) 97) : IO Unit := do
  let z := s!"(readoutBounds {box} {frame}.value)"
  let shifted := s!"(({z} q).add (DyadicBounds.point shift fineBits).neg)"
  emitExp name s!"exponentialRowBounds (shiftedLogitsBy {z} shift) {terms} 5"
    "exponentialRowBounds" s!"{shifted}.expReplayBounds {terms} 5" E

private def emitSharedExp {bits : Nat} (terms : Nat) (E : Vector (DyadicBounds bits) 97) : IO Unit := do
  let shifted := "(shiftedLogitsBy (readoutBounds weights finalFrame.value) shift)"
  let refShifted := "(shiftedLogitsBy (readoutBounds (midpointWeightBox weights) reference.value) shift)"
  let z := "((readoutBounds weights finalFrame.value q).add (DyadicBounds.point shift fineBits).neg)"
  let z₀ := "((readoutBounds (midpointWeightBox weights) reference.value q).add (DyadicBounds.point shift fineBits).neg)"
  emitExp "expActual" s!"exponentialRowAround {shifted} {refShifted} expReference {terms} 5"
    "exponentialRowAround" s!"{z}.expAroundBounds {z₀} (expReference.get q) {terms} 5" E

private def emitAbsent (name expression : String) : IO Unit := do
  IO.println s!"private theorem {name} : {expression} = none :="
  IO.println "  Option.isNone_iff_eq_none.1 (by decide +kernel)"

private def emitRefinement {bits : Nat} (terms : Nat) (shared : Bool)
    (baseline : Option (NormFrame 6 bits × Vector (DyadicBounds bits) 97))
    (E : Vector (DyadicBounds bits) 97) : IO Unit := do
  let refineCall := if shared then
    "refineTerminalFromExponentials weights state8 finalFrame reference expActual expReference target"
  else
    s!"refineTerminalAdjoint weights state8 finalFrame expActual shift {terms} 5 target"
  let some (_, E₀) := baseline | do
    emitAbsent "refine_checked" refineCall
    IO.println "def refined : Option (BoundVector 6 fineBits × BoundAdjointReference 6 fineBits) := none"
  let some K := softmaxSecantSlopes E E₀ | do
    emitAbsent "refine_checked" refineCall
    IO.println "def refined : Option (BoundVector 6 fineBits × BoundAdjointReference 6 fineBits) := none"
  IO.println s!"def slopes : Vector (DyadicBounds fineBits) 97 := {renderVector interval K}"
  IO.println "private theorem slopes_checked : softmaxSecantSlopes expActual expReference = some slopes := by decide +kernel"
  IO.println "def refined : Option (BoundVector 6 fineBits × BoundAdjointReference 6 fineBits) :="
  IO.println "  terminalAdjointSecantBounds weights state8 finalFrame reference (probabilitiesFromExp expReference) slopes target"
  IO.println s!"private theorem refine_checked : {refineCall} = refined :="
  if shared then
    IO.println "  by simp only [refineTerminalFromExponentials, slopes_checked, Option.bind_some, refined]"
  else
    IO.println "  refineTerminalAdjoint_of_stages reference_checked expReference_checked slopes_checked"

private def emitCotangent (terms : Nat) (wide shared : Bool) : IO Unit := do
  let mode := if shared then "rowGradientFinishAroundReference" else "rowGradientFinish"
  IO.println "def terminal : BoundRowCotangent 6 fineBits := rowGradientFinishResult weights target finalFrame expActual refined"
  IO.println s!"private theorem terminal_mode_checked : {mode} weights {terms} 5 target state8 finalFrame = some terminal := by"
  if shared then
    IO.println "  exact rowGradientFinishAroundReference_of_stages reference_checked rfl shift_checked expReference_checked"
    IO.println "    (by"
    IO.println "      have hZ : (Vector.ofFn (readoutBounds weights finalFrame.value)).get = readoutBounds weights finalFrame.value := by"
    IO.println "        funext q"
    IO.println "        rw [Vector.get_ofFn]"
    IO.println "      rw [hZ]"
    IO.println "      exact expActual_checked) refine_checked"
  else
    IO.println "  exact rowGradientFinish_of_stages shift_checked expActual_checked refine_checked"
  if wide && !shared then
    emitAbsent "shared_failed" s!"rowGradientFinishAroundReference weights {terms} 5 target state8 finalFrame"
  IO.println s!"theorem terminal_checked : rowGradientFinishForReplay weights {terms} 5 target state8 finalFrame = some terminal := by"
  if wide then
    IO.println "  have h : 1024 ≤ fineBits := by decide"
    if shared then
      IO.println "  rw [rowGradientFinishForReplay, ite_eq_left h, terminal_mode_checked]"
    else
      IO.println "  rw [rowGradientFinishForReplay, ite_eq_left h, shared_failed, terminal_mode_checked]"
  else
    IO.println "  have h : ¬ 1024 ≤ fineBits := by decide"
    IO.println "  rw [rowGradientFinishForReplay, ite_eq_right h, terminal_mode_checked]"
  IO.println "#print axioms terminal_checked"

private def emitTrace {bits : Nat} (W : WeightBox 6 8 bits) (D : BoundForwardDifference 6 bits)
    (F : NormFrame 6 bits) (terms : Nat) : IO Unit := do
  let Z := Vector.ofFn (readoutBounds W F.value)
  let k := logitShift Z
  let X := shiftedLogitsBy Z.get k
  let baseline := do
    let F₀ ← refinedNormFrame D.center
    let E₀ ← exponentialRowBounds (shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k) terms 5
    some (F₀, E₀)
  let wide := decide (1024 ≤ bits)
  let shared := if wide then baseline.bind fun (F₀, E₀) =>
    exponentialRowAround X (shiftedLogitsBy (readoutBounds (midpointWeightBox W) F₀.value) k) E₀ terms 5
    else none
  let some E := shared.orElse (fun _ => exponentialRowBounds X terms 5)
    | throw (IO.userError "terminal exponentials rejected the row")
  IO.println s!"def shift : Int := {k}"
  IO.println "private theorem shift_checked : logitShift (Vector.ofFn (readoutBounds weights finalFrame.value)) = shift := by decide +kernel"
  if let some (F₀, E₀) := baseline then
    IO.println s!"def reference : NormFrame 6 fineBits := ⟨{vector F₀.value}, {interval F₀.inverse}⟩"
    IO.println "private theorem reference_checked : refinedNormFrame state8.center = some reference := by decide +kernel"
    emitOrdinaryExp "expReference" "(midpointWeightBox weights)" "reference" terms E₀
  if shared.isSome then emitSharedExp terms E else emitOrdinaryExp "expActual" "weights" "finalFrame" terms E
  emitRefinement terms shared.isSome baseline E
  emitCotangent terms wide shared.isSome

def main (args : List String) : IO Unit := do
  let [precision, path, position, expTerms, forwardModule] := args
    | throw (IO.userError "expected BITS CHECKPOINT POSITION TERMS FORWARD_MODULE")
  let some bits := precision.toNat? | throw (IO.userError "BITS must be a natural number")
  let some position := position.toNat? | throw (IO.userError "POSITION must be a natural number")
  let some terms := expTerms.toNat? | throw (IO.userError "TERMS must be a natural number")
  let (completed, R) ← CapriMiniReplayCheckpoint.load bits ⟨path⟩
  let some (_, batch) := scheduledBatch fullTraining completed R.base.table R.base.sampler
    | throw (IO.userError "scheduled batch failed")
  let some slot := batch[position]? | throw (IO.userError "POSITION is outside the scheduled batch")
  let W := (guardGradientWeights R.base.weights).atCoordinate
  let gain := (DyadicBounds.rational 1 4 bits).padPrecision gradientGuardBits
  let row := SiLU.operands slot
  let mut D := BoundForwardDifference.start (inputBounds W row.1 row.2)
  for t in List.finRange 8 do
    let A : BoundMatrix 6 (bits + gradientGuardBits) := fun i j => W (.inr (t, i, j))
    let some F := blockFrame A D.input | throw (IO.userError s!"block {t.val} frame failed")
    D := D.advanceOrReset gain A F
  let some F := refinedNormFrame D.input | throw (IO.userError "final normalization frame failed")
  IO.println s!"import {forwardModule}"
  IO.println "open Transformer.Rotate90 Transformer.Rotate90.CapriMini Transformer.Rotate90.CapriMini.Paired"
  IO.println s!"open CapriForwardTrace.Precision{bits}.Update{completed}.Slot{slot.val}"
  IO.println "set_option Elab.async false"
  IO.println "set_option maxRecDepth 20000"
  IO.println "set_option maxHeartbeats 5000000"
  let scope := s!"CapriTerminalTrace.Precision{bits}.Update{completed}.Slot{slot.val}"
  IO.println s!"namespace {scope}"
  IO.println "private instance {p : Nat} : DecidableEq (DyadicBounds p) := fun A B =>"
  IO.println "  if h : A.lo = B.lo ∧ A.hi = B.hi then isTrue (by cases A; cases B; obtain ⟨rfl, rfl⟩ := h; rfl)"
  IO.println "  else isFalse (fun e => h ⟨congrArg DyadicBounds.lo e, congrArg DyadicBounds.hi e⟩)"
  IO.println "deriving instance DecidableEq for NormFrame"
  IO.println "def target : Token := SiLU.quotient (SiLU.operands slot)"
  emitTrace W D F terms
  IO.println s!"end {scope}"
