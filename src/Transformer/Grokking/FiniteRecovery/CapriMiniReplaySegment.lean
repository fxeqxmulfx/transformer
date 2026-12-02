module

public import Transformer.Grokking.FiniteRecovery.CapriMiniHistoryReplay

/-!
# Continue the exact capri-mini replay after a checked prefix

Each segment keeps the sampler and both optimizer buffers. It starts from
the clock of its input state and uses the same WSD update as the full prefix.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90 Transformer.Rotate90.CapriMini
open Transformer.Rotate90.CapriMini.Paired
open Transformer.Grokking.AdamW

variable {bits : ℕ}

private theorem replayStart_isSome (W : WeightBox 6 8 bits) : (replayStart W).isSome = true := by
  have h := run_eq_stateAt seed11Wsd 0
  change ((Reference.splitOrder 11).bind fun table =>
    (Reference.firstShuffle fullTraining.rows ((11 : ℕ) ^^^ 0x6261746368657303)).bind fun sampler =>
      some (⟨table, sampler, fun i => seededScalarState (initialWeights 6 8 11 i)⟩ : RunState seed11Wsd)) =
    some (stateAt seed11Wsd 0) at h
  unfold replayStart
  cases hTable : Reference.splitOrder 11 with
  | none => rw [hTable, Option.bind_none] at h; cases h
  | some table =>
    cases hSampler : Reference.firstShuffle fullTraining.rows ((11 : ℕ) ^^^ 0x6261746368657303) with
    | none => rw [hTable, Option.bind_some, hSampler, Option.bind_none] at h; cases h
    | some sampler => simp only [Option.bind_some, Option.map_some, Option.isSome_some]

theorem seed11InitialHistory_isSome (bits logTerms : ℕ) :
    ((replayStart (initialWeightBox (pairs := 6) (depth := 8) bits logTerms 11)).map replayHistoryStart).isSome = true := by
  rw [Option.isSome_map]
  exact replayStart_isSome _

/-- The seed-11 enclosure at update zero, with the exact initial sampler. -/
def seed11InitialHistory (bits logTerms : ℕ) : HistoryReplayState bits :=
  ((replayStart (initialWeightBox bits logTerms 11)).map replayHistoryStart).get
    (seed11InitialHistory_isSome bits logTerms)

/-- The canonical replay initial state encloses the exact initial trajectory
at every supported grid width. -/
theorem seed11InitialHistory_encloses {bits logTerms : ℕ} (hBits : 24 ≤ bits) :
    (seed11InitialHistory bits logTerms).Encloses (stateAt seed11Wsd 0) :=
  replayHistoryPrefix_sound (terms := 0) (halvings := 0)
    (initial_run_bounds hBits (run_eq_stateAt seed11Wsd 0))
    (Option.some_get (seed11InitialHistory_isSome bits logTerms)).symm

example : (seed11InitialHistory 192 208).Encloses (stateAt seed11Wsd 0) :=
  seed11InitialHistory_encloses (by decide)

/-- Check an initial checkpoint's sampler and coordinates separately. -/
theorem replayHistoryStart_of_checks {W : WeightBox 6 8 bits} {R : HistoryReplayState bits}
    (hTable : Reference.splitOrder 11 = some R.base.table)
    (hSampler : Reference.firstShuffle fullTraining.rows ((11 : ℕ) ^^^ 0x6261746368657303) = some R.base.sampler)
    (hCoordinates : ∀ i,
      (⟨(W (coordinateAt i)).padPrecision optimizerGuardBits, .exact 0 _, .exact 0 _⟩ :
        ScalarStateBounds (bits + optimizerGuardBits)) = R.base.optimizer.get i)
    (hHistory : ∀ i, adamwHistoryStart (R.base.optimizer.get i) = R.histories.get i) :
    (replayStart W).map replayHistoryStart = some R := by
  have hPacked : (Vector.ofFn fun i =>
      (⟨(W (coordinateAt i)).padPrecision optimizerGuardBits, .exact 0 _, .exact 0 _⟩ :
        ScalarStateBounds (bits + optimizerGuardBits))) = R.base.optimizer := by
    apply Vector.ext
    intro j hj
    change (Vector.ofFn _).get ⟨j, hj⟩ = _
    rw [Vector.get_ofFn]
    exact hCoordinates _
  have hHist : R.base.optimizer.map adamwHistoryStart = R.histories := by
    apply Vector.ext
    intro j hj
    change (R.base.optimizer.map adamwHistoryStart).get ⟨j, hj⟩ = _
    rw [Vector.get_map]
    exact hHistory _
  simp only [replayStart, hTable, hSampler, Option.bind_some, Option.map_some, hPacked,
    replayHistoryStart, hHist]

example {W : WeightBox 6 8 bits} {table : Vector (Fin 9312) 9312}
    {sampler : Reference.Shuffle fullTraining.rows} (hTable : Reference.splitOrder 11 = some table)
    (hSampler : Reference.firstShuffle fullTraining.rows ((11 : ℕ) ^^^ 0x6261746368657303) = some sampler) :
    let zero := DyadicBounds.exact 0 (bits + optimizerGuardBits)
    let parameters := Vector.ofFn fun i => ⟨(W (coordinateAt i)).padPrecision optimizerGuardBits, zero, zero⟩
    (replayStart W).map replayHistoryStart = some (replayHistoryStart ⟨table, sampler, parameters⟩) := by
  intro zero parameters
  apply replayHistoryStart_of_checks hTable hSampler <;> intro i
  · simp only [replayHistoryStart, parameters, zero, Vector.get_ofFn]
  · simp only [replayHistoryStart, Vector.get_map]

/-- Once the direct optimizer update is checked, each signed history
update can also be checked at one coordinate at a time. -/
theorem replayHistoryGradientStep_of_coordinates {completed : ℕ} {R S : HistoryReplayState bits}
    {sampler : Reference.Shuffle fullTraining.rows} {G : WeightBox 6 8 (bits + gradientGuardBits)}
    {U : ReplayState bits} (hDirect : replayGradientStep completed R.base sampler G = some U)
    (hTable : U.table = S.base.table) (hSampler : U.sampler = S.base.sampler)
    (hCoordinates : ∀ i, adamwHistoryStep (wsdCoefficients (bits + optimizerGuardBits) completed)
      (R.histories.get i) (U.optimizer.get i) (padOptimizerGradient (G (coordinateAt i))) =
        (S.base.optimizer.get i, S.histories.get i)) :
    replayHistoryGradientStep completed R sampler G = some S := by
  let C := wsdCoefficients (bits + optimizerGuardBits) completed
  let next := Vector.ofFn fun i =>
    adamwHistoryStep C (R.histories.get i) (U.optimizer.get i) (padOptimizerGradient (G (coordinateAt i)))
  have hOpt : next.map Prod.fst = S.base.optimizer := by
    apply Vector.ext
    intro j hj
    change (next.map Prod.fst).get ⟨j, hj⟩ = _
    simp only [Vector.get_map, next, Vector.get_ofFn]
    exact congrArg Prod.fst (hCoordinates ⟨j, hj⟩)
  have hHist : next.map Prod.snd = S.histories := by
    apply Vector.ext
    intro j hj
    change (next.map Prod.snd).get ⟨j, hj⟩ = _
    simp only [Vector.get_map, next, Vector.get_ofFn]
    exact congrArg Prod.snd (hCoordinates ⟨j, hj⟩)
  simp only [replayHistoryGradientStep, hDirect, Option.map_some, Option.some.injEq,
    refineReplayWithHistory, assembleHistoryReplay]
  change (⟨⟨U.table, U.sampler, next.map Prod.fst⟩, next.map Prod.snd⟩ : HistoryReplayState bits) = S
  rw [hTable, hSampler, hOpt, hHist]

example {completed : ℕ} {R : HistoryReplayState bits} {U : ReplayState bits}
    {sampler : Reference.Shuffle fullTraining.rows} {G : WeightBox 6 8 (bits + gradientGuardBits)}
    {next : Vector (ScalarStateBounds (bits + optimizerGuardBits) ×
      AdamWHistory (bits + optimizerGuardBits)) 2316}
    (hDirect : replayGradientStep completed R.base sampler G = some U)
    (hNext : ∀ i, adamwHistoryStep (wsdCoefficients (bits + optimizerGuardBits) completed)
      (R.histories.get i) (U.optimizer.get i) (padOptimizerGradient (G (coordinateAt i))) = next.get i) :
    replayHistoryGradientStep completed R sampler G = some (assembleHistoryReplay U next) := by
  apply replayHistoryGradientStep_of_coordinates (U := U) hDirect rfl rfl
  intro i
  rw [hNext i]
  simp only [assembleHistoryReplay, Vector.get_map]

/-- Run `count` more updates from the state after `completed` updates. -/
def replayHistorySegment (terms halvings completed : ℕ) (R : HistoryReplayState bits) :
    (count : ℕ) → Option (HistoryReplayState bits)
  | 0 => some R
  | count + 1 =>
    (replayHistorySegment terms halvings completed R count).bind
      (replayHistoryAdvance terms halvings (completed + count))

theorem replayHistorySegment_sound {terms halvings completed count : ℕ}
    {R S : HistoryReplayState bits} (hR : R.Encloses (stateAt seed11Wsd completed))
    (h : replayHistorySegment terms halvings completed R count = some S) :
    S.Encloses (stateAt seed11Wsd (completed + count)) := by
  induction count generalizing S with
  | zero =>
    cases h
    exact hR
  | succ count ih =>
    change (replayHistorySegment terms halvings completed R count).bind _ = some S at h
    cases hPrefix : replayHistorySegment terms halvings completed R count with
    | none => simp only [hPrefix, Option.bind_none] at h; cases h
    | some earlier =>
      rw [hPrefix, Option.bind_some] at h
      exact replayHistoryAdvance_sound (ih hPrefix) h

theorem replayHistoryPrefix_continue {W : WeightBox 6 8 bits} {terms halvings completed count : ℕ}
    {R : HistoryReplayState bits} (h : replayHistoryPrefix W terms halvings completed = some R) :
    replayHistoryPrefix W terms halvings (completed + count) =
      replayHistorySegment terms halvings completed R count := by
  induction count with
  | zero => exact h
  | succ count ih =>
    rw [Nat.add_succ]
    simp only [replayHistoryPrefix, replayHistorySegment, ih]

/-- A chain of checked segments reaching update 5,999 supplies the exact
terminal box. The remaining table check uses outward rounding. -/
theorem seed11_converges_of_history_endpoint {R : HistoryReplayState bits} {gap : ℤ}
    (hR : R.Encloses (stateAt seed11Wsd 5999)) (hGap : 0 < gap)
    (h : checkAll (terminalCheckBox R.base.weights) (.rational 1 4 (terminalCheckBits bits)) gap = true) :
    ConvergesToDivision seed11Wsd := by
  apply seed11_converges_of_terminal_check_box hGap h (run_eq_stateAt seed11Wsd 6000)
  rw [seed11_endpoint_weights_eq_previous]
  exact ReplayState.weights_sound hR.1

end Transformer.Grokking.FiniteRecovery.CapriMini
