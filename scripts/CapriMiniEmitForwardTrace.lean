import CapriMiniReplayCheckpoint

/-!
# Emit the signed forward checks for a scheduled CAPRI-mini row

The generated file records the guarded weight box, both normalization
frames and the signed transport of each block. Lean checks a block at a
time. Its enclosure theorem takes the input weight enclosure as a hypothesis.
-/

open Transformer.Rotate90 Transformer.Rotate90.CapriMini
open Transformer.Rotate90.CapriMini.Paired
open Transformer.Grokking.FiniteRecovery.CapriMini

private def interval {bits : Nat} (X : DyadicBounds bits) : String := s!"⟨{X.lo}, {X.hi}⟩"

private def renderVector {α : Type} {n : Nat} (f : α → String) (xs : Vector α n) : String :=
  "#v[" ++ String.intercalate ", " (xs.toArray.toList.map f) ++ "]"

private def vector {bits : Nat} (V : BoundVector 6 bits) : String :=
  renderVector (renderVector interval) V

private def matrix {bits : Nat} (M : BlockCoefficientColumns 6 bits) : String :=
  renderVector (renderVector vector) M

private def norm {bits : Nat} (F : NormFrame 6 bits) : String := s!"⟨{vector F.value}, {interval F.inverse}⟩"

private def frame {bits : Nat} (F : BlockFrame 6 bits) : String := s!"⟨{norm F.inputNorm}, {norm F.preNorm}⟩"

private def transport {bits : Nat} (T : BlockTransportBounds 6 bits) : String :=
  s!"⟨{matrix T.transport}, {matrix T.forcingMap}, {vector T.forcing}⟩"

private def difference {bits : Nat} (D : BoundForwardDifference 6 bits) : String :=
  let terms := D.terms.map fun (M, v) => s!"({matrix M}, {vector v})"
  s!"⟨{vector D.input}, {vector D.center}, [" ++ String.intercalate ",\n    " terms ++ "]⟩"

private def optionalTransport {bits : Nat} (shift : Option (BoundForwardDifference 6 bits × BlockTransportBounds 6 bits))
    (stateName : String) : String :=
  match shift with
  | none => "none"
  | some (_, E) => s!"some ({stateName}, {transport E})"

private def emitPreamble (bits completed : Nat) (slot : Fin 9312) (initialBlock : Bool) : IO Unit := do
  IO.println "import Transformer.Rotate90.CapriMini.RowGradientBounds"
  if initialBlock then IO.println "import Transformer.Grokking.FiniteRecovery.CapriMiniReplaySegment"
  IO.println "open Transformer.Rotate90 Transformer.Rotate90.CapriMini Transformer.Rotate90.CapriMini.Paired"
  IO.println "open Transformer.Landscape.Neural"
  IO.println "set_option Elab.async false"
  IO.println "set_option maxRecDepth 20000"
  IO.println "set_option maxHeartbeats 5000000"
  IO.println s!"namespace CapriForwardTrace.Precision{bits}.Update{completed}.Slot{slot.val}"
  IO.println "private instance {p : Nat} : DecidableEq (DyadicBounds p) := fun A B =>"
  IO.println "  if h : A.lo = B.lo ∧ A.hi = B.hi then isTrue (by cases A; cases B; obtain ⟨rfl, rfl⟩ := h; rfl)"
  IO.println "  else isFalse (fun e => h ⟨congrArg DyadicBounds.lo e, congrArg DyadicBounds.hi e⟩)"
  IO.println "deriving instance DecidableEq for NormFrame, BlockFrame, BlockTransportBounds, BoundForwardDifference"
  IO.println s!"def slot : Fin 9312 := {slot.val}"
  IO.println s!"def fineBits : Nat := {bits + gradientGuardBits}"

private def emitWeights {bits : Nat} (W : WeightBox 6 8 bits)
    (blocks : Vector (BlockCoefficientColumns 6 bits) 8) : IO Unit := do
  IO.println "private def table : Vector (BoundVector 6 fineBits) 97 := #v["
  let rows := (List.finRange 97).map fun q => vector (.ofFn fun i => W (.inl (q, i)))
  IO.println ("  " ++ String.intercalate ",\n  " rows ++ "]")
  for t in List.finRange 8 do
    IO.println s!"private def block{t.val} : BlockCoefficientColumns 6 fineBits := {matrix (blocks.get t)}"
  IO.println "def blocks : Vector (BlockCoefficientColumns 6 fineBits) 8 := #v[block0, block1, block2, block3, block4, block5, block6, block7]"
  IO.println "def weights : WeightBox 6 8 fineBits"
  IO.println "  | .inl (q, i) => (table.get q).get i"
  IO.println "  | .inr (t, i, j) => (blocks.get t).get i j"

private def emitStages {bits : Nat} (W : WeightBox 6 8 bits) (gain : DyadicBounds bits)
    (blocks : Vector (BlockCoefficientColumns 6 bits) 8) (slot : Fin 9312) (count : Nat) : IO Unit := do
  let row := Reference.operands slot
  let mut D := BoundForwardDifference.start (inputBounds W row.1 row.2)
  IO.println s!"def gain : DyadicBounds fineBits := {interval gain}"
  IO.println s!"def state0 : BoundForwardDifference 6 fineBits := {difference D}"
  IO.println "theorem start_checked : BoundForwardDifference.start (inputBounds weights (Reference.operands slot).1 (Reference.operands slot).2) = state0 := by decide +kernel"
  for t in (List.finRange 8).take count do
    let k := t.val
    let A := (blocks.get t).get
    let some F := blockFrame A D.input | throw (IO.userError s!"block {k} frame failed")
    let shift := D.advanceWithTransport gain A F
    let next := (shift.map Prod.fst).getD (BoundForwardDifference.start (blockFrameOutput gain F))
    IO.println s!"def frame{k} : BlockFrame 6 fineBits := {frame F}"
    IO.println s!"theorem frame{k}_checked : blockFrame (blocks.get {k}).get state{k}.input = some frame{k} := by decide +kernel"
    IO.println s!"def state{k+1} : BoundForwardDifference 6 fineBits := {difference next}"
    IO.println s!"def shift{k} : Option (BoundForwardDifference 6 fineBits × BlockTransportBounds 6 fineBits) :="
    IO.println s!"  {optionalTransport shift s!"state{k+1}"}"
    IO.println s!"theorem transport{k}_checked : state{k}.advanceWithTransport gain (blocks.get {k}).get frame{k} = shift{k} := by decide +kernel"
    IO.println s!"private theorem next{k}_checked : state{k}.advanceOrReset gain (blocks.get {k}).get frame{k} = state{k+1} := by"
    if shift.isSome then
      IO.println s!"  simp only [BoundForwardDifference.advanceOrReset, BoundForwardDifference.advance, transport{k}_checked, shift{k}, Option.map_some, Option.getD_some]"
    else
      IO.println s!"  rw [BoundForwardDifference.advanceOrReset, BoundForwardDifference.advance, transport{k}_checked]"
      IO.println "  all_goals decide +kernel"
    D := next
  if count == 8 then
    let some final := refinedNormFrame D.input | throw (IO.userError "final normalization frame failed")
    IO.println s!"def finalFrame : NormFrame 6 fineBits := {norm final}"
    IO.println "theorem finalFrame_checked : refinedNormFrame state8.input = some finalFrame := by decide +kernel"

private def emitSoundness : IO Unit := do
  IO.println "theorem forward_encloses {w : Weights 6 8} (hW : weights.Encloses w)"
  IO.println "    (hGain : gain.Holds (residualGain 8)) :"
  IO.println "    state8.Encloses (Scale.stack epsilon (residualGain 8) (List.ofFn (blockMatrix w))"
  IO.println "      (tiedInput (embedding w) (Reference.operands slot).1 (Reference.operands slot).2)) := by"
  IO.println "  have h0 := BoundForwardDifference.start_sound (inputBounds_sound (Reference.operands slot).1 (Reference.operands slot).2 hW)"
  IO.println "  rw [start_checked] at h0"
  for k in [:8] do
    IO.println s!"  have hA{k} : BoundMatrix.Encloses (blocks.get {k}).get (blockMatrix w {k}) :="
    IO.println s!"    fun i j => hW (.inr ({k}, i, j))"
    IO.println s!"  have hF{k} := blockFrame_sound hA{k} h{k}.1 frame{k}_checked"
    IO.println s!"  have h{k+1} := BoundForwardDifference.advanceOrReset_sound h{k} hGain hA{k} hF{k}"
    IO.println s!"  rw [next{k}_checked] at h{k+1}"
  IO.println "  exact h8"
  IO.println "#print axioms forward_encloses"
  IO.println "#print axioms finalFrame_checked"

private def emitInitialBlockSoundness (bits : Nat) : IO Unit := do
  IO.println "open Transformer.Grokking.FiniteRecovery.CapriMini"
  IO.println "private def initializerBox : WeightBox 6 8 fineBits :="
  IO.println s!"  fun i => (initialWeightBox {bits} {bits + 16} 11 i).padPrecision gradientGuardBits"
  IO.println "private theorem initializerBox_sound : initializerBox.Encloses (stateAt seed11Wsd 0).weights := fun i =>"
  IO.println s!"  DyadicBounds.padPrecision_sound (initial_run_bounds (terms := {bits + 16}) (by decide) (run_eq_stateAt seed11Wsd 0) i) gradientGuardBits"
  IO.println "private theorem initializerStart_checked :"
  IO.println "    BoundForwardDifference.start (inputBounds initializerBox (Reference.operands slot).1 (Reference.operands slot).2) = state0 := by decide +kernel"
  IO.println "private theorem initializerMatrix_checked (i j : Channel 6) :"
  IO.println "    block0.get i j = initializerBox (.inr (0, i, j)) := by"
  IO.println "  obtain ⟨i₀, i₁⟩ := i"
  IO.println "  obtain ⟨j₀, j₁⟩ := j"
  IO.println "  fin_cases i₀ <;> fin_cases i₁ <;> fin_cases j₀ <;> fin_cases j₁ <;> decide +kernel"
  IO.println "private noncomputable def initialWeights : Weights 6 8 := (stateAt seed11Wsd 0).weights"
  IO.println "theorem initial_first_block_encloses :"
  IO.println "    state1.Encloses (Scale.block epsilon (residualGain 8) (blockMatrix initialWeights 0)"
  IO.println "      (tiedInput (embedding initialWeights) (Reference.operands slot).1 (Reference.operands slot).2)) := by"
  IO.println "  have hGain : gain.Holds (residualGain 8) := by"
  IO.println "    have h : gain = DyadicBounds.rational 1 4 fineBits := by decide +kernel"
  IO.println "    rw [h]"
  IO.println "    exact replayGain_sound fineBits"
  IO.println "  have hD := BoundForwardDifference.start_sound (inputBounds_sound (Reference.operands slot).1 (Reference.operands slot).2 initializerBox_sound)"
  IO.println "  rw [initializerStart_checked] at hD"
  IO.println "  have hA : BoundMatrix.Encloses (blocks.get 0).get (blockMatrix initialWeights 0) := by"
  IO.println "    intro i j"
  IO.println "    change (block0.get i j).Holds _"
  IO.println "    rw [initializerMatrix_checked]"
  IO.println "    exact initializerBox_sound (.inr (0, i, j))"
  IO.println "  rw [← next0_checked]"
  IO.println "  exact BoundForwardDifference.advanceOrReset_sound hD hGain hA (blockFrame_sound hA hD.1 frame0_checked)"
  IO.println "#print axioms initial_first_block_encloses"

def main (args : List String) : IO Unit := do
  let (initialBlock, args) := match args with
    | "--initial-block" :: rest => (true, rest)
    | _ => (false, args)
  let [precision, path, position] := args | throw (IO.userError "expected [--initial-block] BITS CHECKPOINT POSITION")
  let some bits := precision.toNat? | throw (IO.userError "BITS must be a natural number")
  let some position := position.toNat? | throw (IO.userError "POSITION must be a natural number")
  let (completed, R) ← CapriMiniReplayCheckpoint.load bits ⟨path⟩
  if initialBlock && (completed != 0 || bits < 24) then
    throw (IO.userError "the initial block proof requires an update-0 checkpoint with at least 24 fractional bits")
  let some (_, batch) := scheduledBatch fullTraining completed R.base.table R.base.sampler
    | throw (IO.userError "scheduled batch failed")
  let some slot := batch[position]? | throw (IO.userError "POSITION is outside the scheduled batch")
  let W := (guardGradientWeights R.base.weights).atCoordinate
  let gain := (DyadicBounds.rational 1 4 bits).padPrecision gradientGuardBits
  let blocks : Vector (BlockCoefficientColumns 6 (bits + gradientGuardBits)) 8 :=
    Vector.ofFn fun t => BlockCoefficientColumns.ofFn fun i j => W (.inr (t, i, j))
  emitPreamble bits completed slot initialBlock
  emitWeights W blocks
  if initialBlock then
    emitStages W gain blocks slot 1
    emitInitialBlockSoundness bits
  else
    emitStages W gain blocks slot 8
    emitSoundness
  IO.println s!"end CapriForwardTrace.Precision{bits}.Update{completed}.Slot{slot.val}"
