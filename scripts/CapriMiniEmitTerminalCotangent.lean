import CapriMiniReplayCheckpoint

/-!
# Emit the checked terminal cotangent of a scheduled CAPRI-mini row

Import that row's signed terminal effect proof. Check the signed forward
contributions and projected readout offsets independently, then freeze
the terminal cotangent as data for the checked reverse blocks.
-/

open Transformer.Rotate90 Transformer.Rotate90.CapriMini Transformer.Rotate90.CapriMini.Paired
open CapriMiniTerminalTrace

private def emitContributions {bits : Nat} (E : BoundActivationEffect 6 bits)
    (D : BoundForwardDifference 6 bits) : IO Unit := do
  let values := D.terms.map fun t => (E.linear.mulForDifference t.1).applyForDifference t.2
  let count := values.length
  IO.println ("private def values : List (BoundVector 6 fineBits) := [" ++
    String.intercalate ",\n  " (values.map renderBoundVector) ++ "]")
  IO.println s!"private theorem termCount : state8.terms.length = {count} := rfl"
  IO.println r#"private def contribution (t : BoundDifferenceTerm 6 fineBits) : BoundVector 6 fineBits :=
  (effect.linear.mulForDifference t.1).applyForDifference t.2

private theorem map_cons_of_stages {α β : Type} (f : α → β)
    {t : α} {ts : List α} {v : β} {vs : List β}
    (hValue : f t = v) (hTail : ts.map f = vs) : (t :: ts).map f = v :: vs :=
  congrArg₂ List.cons hValue hTail
"#
  for k in [:count] do
    IO.println s!"private def term{k} : BoundDifferenceTerm 6 fineBits := state8.terms[{k}]'(by rw [termCount]; decide)"
    IO.println s!"private def value{k} : BoundVector 6 fineBits := values[{k}]'(by decide)"
    IO.println s!"private theorem value{k}_checked : contribution term{k} = value{k} := by decide +kernel"
  IO.println s!"private theorem tail{count}_checked : (state8.terms.drop {count}).map contribution = values.drop {count} := rfl"
  for k in (List.range count).reverse do
    let next := k + 1
    IO.println s!"private theorem tail{k}_checked : (state8.terms.drop {k}).map contribution = values.drop {k} := by"
    IO.println s!"  have hTerms : state8.terms.drop {k} = term{k} :: state8.terms.drop {next} := rfl"
    IO.println s!"  have hValues : values.drop {k} = value{k} :: values.drop {next} := rfl"
    IO.println "  rw [hTerms, hValues]"
    IO.println s!"  exact map_cons_of_stages contribution value{k}_checked tail{next}_checked"
  IO.println r#"private theorem values_checked : state8.terms.map (fun t =>
    (effect.linear.mulForDifference t.1).applyForDifference t.2) = values := tail0_checked
"#

private def emitRemainder {bits : Nat} (R : BoundReadoutWeightOffset 6 bits) : IO Unit := do
  let projected := R.logits.map R.projection.applyBounds
  IO.println s!"private def projected : Vector (BoundVector 6 (weightOffsetCoefficientBits fineBits)) 97 := {renderVector renderBoundVector projected}"
  IO.println s!"private def weightedRemainder : BoundVector 6 fineBits := {renderBoundVector R.evaluate}"
  IO.println r#"private theorem projected_checked : remaining.logits.map remaining.projection.applyBounds = projected := by
  apply Vector.ext
  intro q hq
  change (remaining.logits.map remaining.projection.applyBounds).get ⟨q, hq⟩ = projected.get ⟨q, hq⟩
  generalize (⟨q, hq⟩ : Token) = t
  rw [Vector.get_map]
  fin_cases t <;> decide +kernel

private theorem remainder_rows_checked (i : Fin 6) :
    Vector.get (BoundVector.ofFn (fun j => DyadicBounds.mixedDotBoundsSum (fun q k =>
      ((remaining.residual.get q).mulUnrounded (remaining.projection.get j k)).add
        (((projected.get q).get j).mulUnrounded (remaining.hidden.get k)))
        (fun q k => (remaining.offsets.get q).get k))) i = Vector.get weightedRemainder i := by
  fin_cases i <;> decide +kernel

private theorem remainder_checked : effect.remainder.evaluate = weightedRemainder := by
  change remaining.evaluate = _
  rw [BoundReadoutWeightOffset.evaluate, projected_checked]
  exact Vector.ext (fun i hi => remainder_rows_checked ⟨i, hi⟩)
"#

private def emitSigned {bits : Nat} (E : BoundActivationEffect 6 bits)
    (D : BoundForwardDifference 6 bits) (baseline : BoundVector 6 bits) :
    IO (BoundVector 6 bits × BoundAdjointReference 6 bits) := do
  let .readout R := E.remainder | throw (IO.userError "expected the tied terminal readout")
  emitContributions E D
  emitRemainder R
  let signed := E.withReference D baseline
  IO.println s!"private def signed : BoundVector 6 fineBits := {renderBoundVector signed}"
  IO.println r#"private theorem signed_checked : effect.withReference state8 baseline = signed := by
  rw [effect.withReference_of_stages (D := state8) values_checked remainder_checked]
  decide +kernel

private def refinement : Option (BoundVector 6 fineBits × BoundAdjointReference 6 fineBits) :=
  some (signed, ⟨baseline, some effect⟩)

private theorem refinement_checked : refined = refinement := by
  rw [refined_checked, signed_checked]
  rfl
"#
  return (signed, ⟨baseline, some E⟩)

private def emitFinish {bits : Nat} (data : Exponentials bits) (W : WeightBox 6 8 bits)
    (D : BoundForwardDifference 6 bits) (F : NormFrame 6 bits) (target : Token) (terms : Nat) :
    IO Unit := do
  let effect := do
    let (F₀, E₀) ← data.baseline
    let K ← softmaxSecantSlopes data.actual E₀
    terminalAdjointEffectBounds W D F F₀ (probabilitiesFromExp E₀) K target
  let refinement ← match effect with
    | some (E, U₀) => some <$> emitSigned E D U₀
    | none => do
      IO.println r#"private def refinement : Option (BoundVector 6 fineBits × BoundAdjointReference 6 fineBits) := none
private theorem refinement_checked : refined = refinement := refined_checked
"#
      pure none
  let (input, _, output) := rowGradientFinishResult W target F data.actual refinement
  IO.println s!"def input : BoundVector 6 fineBits := {renderBoundVector input}"
  IO.println s!"def output : Vector (DyadicBounds fineBits) 97 := {renderVector renderInterval output}"
  IO.println r#"def cotangent : BoundRowCotangent 6 fineBits := (input, refinement.map Prod.snd, output)

private def evaluated : BoundRowCotangent 6 fineBits :=
  rowGradientFinishResult weights target finalFrame expActual refinement

private theorem input_checked : evaluated.1 = input := by decide +kernel
private theorem output_checked : evaluated.2.2 = output := by decide +kernel

private theorem evaluated_checked : evaluated = cotangent :=
  Prod.ext input_checked (Prod.ext rfl output_checked)
"#
  IO.println s!"theorem cotangent_checked : rowGradientFinishForReplay weights {terms} 5 target state8 finalFrame = some cotangent := by"
  IO.println r#"  rw [terminal_checked]
  change some (rowGradientFinishResult weights target finalFrame expActual refined) = _
  rw [refinement_checked]
  exact congrArg some evaluated_checked
"#

def main (args : List String) : IO Unit := do
  let [precision, path, position, expTerms, effectModule] := args
    | throw (IO.userError "expected BITS CHECKPOINT POSITION TERMS EFFECT_MODULE")
  let some bits := precision.toNat? | throw (IO.userError "BITS must be a natural number")
  let some position := position.toNat? | throw (IO.userError "POSITION must be a natural number")
  let some terms := expTerms.toNat? | throw (IO.userError "TERMS must be a natural number")
  let row ← loadRow bits ⟨path⟩ position
  let some data := exponentials row.weights row.state row.frame terms
    | throw (IO.userError "terminal exponentials rejected the row")
  let scope := row.traceNamespace "CapriTerminalCotangent"
  IO.println s!"import {effectModule}"
  IO.println "open Transformer.Rotate90 Transformer.Rotate90.CapriMini Transformer.Rotate90.CapriMini.Paired"
  IO.println s!"open {row.traceNamespace "CapriForwardTrace"} {row.traceNamespace "CapriTerminalTrace"} {row.traceNamespace "CapriTerminalEffect"}"
  IO.println s!"namespace {scope}"
  IO.println r#"set_option Elab.async false
set_option maxRecDepth 20000
set_option maxHeartbeats 5000000

private instance {p : Nat} : DecidableEq (DyadicBounds p) := fun A B =>
  if h : A.lo = B.lo ∧ A.hi = B.hi then isTrue (by cases A; cases B; obtain ⟨rfl, rfl⟩ := h; rfl)
  else isFalse (fun e => h ⟨congrArg DyadicBounds.lo e, congrArg DyadicBounds.hi e⟩)
"#
  emitFinish data row.weights row.state row.frame (Reference.quotient (Reference.operands row.slot)) terms
  IO.println "#print axioms cotangent_checked"
  IO.println s!"end {scope}"
