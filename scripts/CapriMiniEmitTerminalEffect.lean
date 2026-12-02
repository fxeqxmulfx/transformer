import CapriMiniReplayCheckpoint

/-!
# Emit the checked signed effect at the end of a CAPRI-mini row

Import the compiled terminal trace for the same checkpoint and row. Check
the weighted mean, signed readout columns and RMS correction separately.
The result supplies the checked effect and baseline for the reverse pass.
-/

open Transformer.Rotate90 Transformer.Rotate90.CapriMini Transformer.Rotate90.CapriMini.Paired
open CapriMiniTerminalTrace

private def matrix {bits : Nat} (M : BlockCoefficientColumns 6 bits) : String :=
  renderVector (renderVector renderBoundVector) M

private def emitReadout {bits : Nat} (W : WeightBox 6 8 bits) (P K : Vector (DyadicBounds bits) 97)
    (target : Token) : IO Unit := do
  let U := centeredReadoutAdjointBounds (midpointWeightBox W) P target
  let mean := BoundVector.ofFn fun i => DyadicBounds.dotBounds P.get (fun q => embeddingBounds W q i)
  let B := readoutSecantColumns W P K
  let C := readoutSecantChannelMatrix W B
  IO.println s!"def prob : Vector (DyadicBounds fineBits) 97 := {renderVector renderInterval P}"
  IO.println "private theorem prob_checked : probabilitiesFromExp expReference = prob := by decide +kernel"
  IO.println s!"def upstream : BoundVector 6 fineBits := {renderBoundVector U}"
  IO.println "private theorem upstream_checked : centeredReadoutAdjointBounds (midpointWeightBox weights) prob target = upstream := by decide +kernel"
  IO.println s!"def mean : BoundVector 6 fineBits := {renderBoundVector mean}"
  IO.println "private theorem mean_checked : (BoundVector.ofFn fun i => DyadicBounds.dotBounds prob.get (fun q => embeddingBounds weights q i)) = mean := by decide +kernel"
  IO.println s!"def columns : Vector (BoundVector 6 fineBits) 97 := {renderVector renderBoundVector B}"
  IO.println "private theorem columns_checked : readoutSecantColumns weights prob slopes = columns := by"
  IO.println "  apply readoutSecantColumns_of_stages mean_checked"
  IO.println "  intro q"
  IO.println "  fin_cases q <;> decide +kernel"
  IO.println s!"def channelMap : BlockCoefficientColumns 6 fineBits := {matrix C}"
  IO.println "private theorem channelMap_checked : readoutSecantChannelMatrix weights columns = channelMap := by decide +kernel"

private def emitEffect {bits : Nat} (W : WeightBox 6 8 bits) (D : BoundForwardDifference 6 bits)
    (F : NormFrame 6 bits) (data : Exponentials bits) (target : Token) : IO Unit := do
  let some (F₀, E₀) := data.baseline | do
    IO.println "theorem refined_checked : refined = none := rfl"
  let some K := softmaxSecantSlopes data.actual E₀ | do
    IO.println "theorem refined_checked : refined = none := rfl"
  let P₀ := probabilitiesFromExp E₀
  let some G := rmsRootSlopeBounds D.input D.center F F₀ | do
    IO.println "private theorem root_failed : rmsRootSlopeBounds state8.input state8.center finalFrame reference = none :="
    IO.println "  Option.isNone_iff_eq_none.1 (by decide +kernel)"
    IO.println "theorem refined_checked : refined = none := by"
    IO.println "  simp only [refined, terminalAdjointSecantBounds, terminalAdjointEffectBounds, root_failed, Option.map_none]"
  let some (E, V) := terminalAdjointEffectBounds W D F F₀ P₀ K target
    | throw (IO.userError "terminal effect rejected the checked root slope")
  let .readout remaining := E.remainder | throw (IO.userError "expected the tied readout effect")
  emitReadout W P₀ K target
  IO.println s!"def root : BoundVector 6 fineBits := {renderBoundVector G}"
  IO.println "private theorem root_checked : rmsRootSlopeBounds state8.input state8.center finalFrame reference = some root := by decide +kernel"
  IO.println s!"def baseline : BoundVector 6 fineBits := {renderBoundVector V}"
  IO.println "private theorem baseline_checked : normFrameAdjoint reference upstream = baseline := by decide +kernel"
  IO.println s!"def linear : BlockCoefficientColumns 6 fineBits := {matrix E.linear}"
  IO.println "private theorem linear_checked : let S := rmsSecantMatrixBounds root finalFrame reference"
  IO.println "    (((rmsAdjointProjectionBounds finalFrame).mul channelMap).mul S).add"
  IO.println "      (subtractOuterBounds ((rmsAdjointActivationBounds finalFrame reference upstream).mul S) baseline root) = linear := by decide +kernel"
  IO.println s!"def offsetTable : Vector (BoundVector 6 fineBits) 97 := {renderVector renderBoundVector remaining.offsets}"
  IO.println "private theorem offset_checked : (Vector.ofFn fun q => BoundVector.ofFn fun i => (embeddingBounds weights q i).add (embeddingBounds (midpointWeightBox weights) q i).neg) = offsetTable := by decide +kernel"
  IO.println s!"def remaining : BoundReadoutWeightOffset 6 fineBits := ⟨{matrix remaining.projection}, {renderVector renderBoundVector remaining.logits}, {renderBoundVector remaining.hidden}, offsetTable, {renderVector renderInterval remaining.residual}⟩"
  IO.println "private theorem remaining_checked : BoundReadoutWeightOffset.ofFullGrid (rmsAdjointProjectionBounds finalFrame) columns reference.value offsetTable (lossCotangentBounds prob target) = remaining := by decide +kernel"
  IO.println "def effect : BoundActivationEffect 6 fineBits := ⟨linear, .readout remaining, finalFrame.inverse, []⟩"
  IO.println "theorem effect_checked : terminalAdjointEffectBounds weights state8 finalFrame reference (probabilitiesFromExp expReference) slopes target = some (effect, baseline) := by"
  IO.println "  rw [prob_checked]"
  IO.println "  exact terminalAdjointEffectBounds_of_stages root_checked upstream_checked baseline_checked columns_checked"
  IO.println "    channelMap_checked linear_checked offset_checked remaining_checked"
  IO.println "theorem refined_checked : refined = some (effect.withReference state8 baseline, ⟨baseline, some effect⟩) := by"
  IO.println "  simp only [refined, terminalAdjointSecantBounds, effect_checked, Option.map_some]"

def main (args : List String) : IO Unit := do
  let [precision, path, position, expTerms, terminalModule] := args
    | throw (IO.userError "expected BITS CHECKPOINT POSITION TERMS TERMINAL_MODULE")
  let some bits := precision.toNat? | throw (IO.userError "BITS must be a natural number")
  let some position := position.toNat? | throw (IO.userError "POSITION must be a natural number")
  let some terms := expTerms.toNat? | throw (IO.userError "TERMS must be a natural number")
  let row ← loadRow bits ⟨path⟩ position
  let some data := exponentials row.weights row.state row.frame terms
    | throw (IO.userError "terminal exponentials rejected the row")
  let scope := row.traceNamespace "CapriTerminalEffect"
  IO.println s!"import {terminalModule}"
  IO.println "open Transformer.Rotate90 Transformer.Rotate90.CapriMini Transformer.Rotate90.CapriMini.Paired"
  IO.println s!"open {row.traceNamespace "CapriForwardTrace"} {row.traceNamespace "CapriTerminalTrace"}"
  IO.println "set_option Elab.async false"
  IO.println "set_option maxRecDepth 20000"
  IO.println "set_option maxHeartbeats 5000000"
  IO.println s!"namespace {scope}"
  IO.println "private instance {p : Nat} : DecidableEq (DyadicBounds p) := fun A B =>"
  IO.println "  if h : A.lo = B.lo ∧ A.hi = B.hi then isTrue (by cases A; cases B; obtain ⟨rfl, rfl⟩ := h; rfl)"
  IO.println "  else isFalse (fun e => h ⟨congrArg DyadicBounds.lo e, congrArg DyadicBounds.hi e⟩)"
  IO.println "deriving instance DecidableEq for BoundReadoutWeightOffset"
  emitEffect row.weights row.state row.frame data (Reference.quotient (Reference.operands row.slot))
  IO.println "#print axioms refined_checked"
  IO.println s!"end {scope}"
