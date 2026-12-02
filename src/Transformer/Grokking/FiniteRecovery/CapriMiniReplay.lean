module

public import Transformer.Grokking.FiniteRecovery.CapriMiniCertificate
public import Transformer.Grokking.FiniteRecovery.CapriMiniCooldown
public import Transformer.Rotate90.CapriMini.AdamWCenteredBounds
public import Transformer.Rotate90.CapriMini.PackedGradientBounds

/-!
# Interval replay of seed-11 W12 × 8 capri-mini

The replay preserves the sampler, the table permutation, both AdamW
moments and the parameters. The rate enclosure covers the warmup,
the constant segment, and the cosine cooldown of the WSD schedule.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90
open Transformer.Rotate90.CapriMini
open Transformer.Rotate90.CapriMini.Paired
open Transformer.Grokking.AdamW

/-- Retain enough fractional bits to resolve the squared gradients in
the second buffer before taking their square root. -/
def optimizerGuardBits : ℕ := gradientGuardBits + 48

/-- Cache every coordinate on the optimizer grid between updates. -/
structure ReplayState (bits : ℕ) where
  table : Vector (Fin 9312) 9312
  sampler : Reference.Shuffle fullTraining.rows
  optimizer : Vector (ScalarStateBounds (bits + optimizerGuardBits)) 2316

variable {bits : ℕ}

def ReplayState.weights (R : ReplayState bits) : WeightBox 6 8 bits :=
  fun i => (R.optimizer.get (coordinateIndex i)).parameter.trimPrecision

def ReplayState.Encloses (R : ReplayState bits) (s : RunState seed11Wsd) : Prop :=
  R.table = s.table ∧ R.sampler = s.sampler ∧
    ∀ i : Coordinate 6 8, (R.optimizer.get (coordinateIndex i)).Encloses (s.optimizer i)

theorem ReplayState.weights_sound {R : ReplayState bits} {s : RunState seed11Wsd}
    (h : R.Encloses s) : R.weights.Encloses s.weights :=
  fun i => DyadicBounds.trimPrecision_sound (h.2.2 i).1

def padOptimizerGradient (G : DyadicBounds (bits + gradientGuardBits)) :
    DyadicBounds (bits + optimizerGuardBits) := G.padPrecision 48

theorem padOptimizerGradient_sound {G : DyadicBounds (bits + gradientGuardBits)} {g : ℝ}
    (h : G.Holds g) : (padOptimizerGradient G).Holds g := DyadicBounds.padPrecision_sound h 48

def replayStart (W : WeightBox 6 8 bits) : Option (ReplayState bits) :=
  (Reference.splitOrder 11).bind fun table =>
    (Reference.firstShuffle fullTraining.rows ((11 : ℕ) ^^^ 0x6261746368657303)).map fun sampler =>
      let zero := DyadicBounds.exact 0 (bits + optimizerGuardBits)
      let optimizer := Vector.ofFn fun i => ⟨(W (coordinateAt i)).padPrecision optimizerGuardBits, zero, zero⟩
      ⟨table, sampler, optimizer⟩

theorem replayStart_sound {W : WeightBox 6 8 bits} {R : ReplayState bits}
    (hW : W.Encloses (stateAt seed11Wsd 0).weights) (h : replayStart W = some R) :
    R.Encloses (stateAt seed11Wsd 0) := by
  have hs := run_eq_stateAt seed11Wsd 0
  change initial seed11Wsd = _ at hs
  unfold replayStart at h
  cases hTable : Reference.splitOrder 11 with
  | none => rw [hTable, Option.bind_none] at h; cases h
  | some table =>
    rw [hTable, Option.bind_some] at h
    cases hSampler : Reference.firstShuffle fullTraining.rows ((11 : ℕ) ^^^ 0x6261746368657303) with
    | none => rw [hSampler, Option.map_none] at h; cases h
    | some sampler =>
      rw [hSampler, Option.map_some, Option.some.injEq] at h
      subst R
      change ((Reference.splitOrder 11).bind fun tb =>
        (Reference.firstShuffle fullTraining.rows ((11 : ℕ) ^^^ 0x6261746368657303)).bind fun samp =>
          some (⟨tb, samp, fun i => seededScalarState (Paired.initialWeights 6 8 11 i)⟩ : RunState seed11Wsd)) =
        some (stateAt seed11Wsd 0) at hs
      rw [hTable, Option.bind_some, hSampler, Option.bind_some] at hs
      refine ⟨?_, ?_, fun i => ?_⟩
      · rw [← Option.some.inj hs]
      · rw [← Option.some.inj hs]
      · have hp := hW i
        rw [← Option.some.inj hs] at hp ⊢
        simp only [Vector.get_ofFn, coordinateAt_index]
        refine ⟨DyadicBounds.padPrecision_sound hp optimizerGuardBits, ?_, ?_⟩ <;>
          simpa only [seededScalarState, Int.cast_zero] using DyadicBounds.exact_sound 0 (bits + optimizerGuardBits)

def replayScalarStepBounds (completed : ℕ) (C : AdamWStepCoefficients bits)
    (B : ScalarStateBounds bits) (G : DyadicBounds bits) : Option (ScalarStateBounds bits) :=
  if completed = 0 then
    (initialScalarStateStepBounds C B.parameter G).orElse fun _ => replayScalarStateBounds C B G
  else replayScalarStateBounds C B G

/-- Apply the optimizer update to the gradient computed for a scheduled batch. -/
def replayGradientStep (completed : ℕ) (R : ReplayState bits) (sampler : Reference.Shuffle fullTraining.rows)
    (G : WeightBox 6 8 (bits + gradientGuardBits)) : Option (ReplayState bits) :=
  let coeffs := wsdCoefficients (bits + optimizerGuardBits) completed
  (packCoordinates fun i => replayScalarStepBounds completed coeffs
    (R.optimizer.get (coordinateIndex i)) (padOptimizerGradient (G i))).map fun next =>
      ⟨R.table, sampler, next⟩

/-- A replay update can use 2,316 separate kernel checks, one for each
parameter and its two AdamW buffers. -/
theorem replayGradientStep_of_coordinates {completed : ℕ} {R : ReplayState bits}
    {sampler : Reference.Shuffle fullTraining.rows} {G : WeightBox 6 8 (bits + gradientGuardBits)}
    {next : Vector (ScalarStateBounds (bits + optimizerGuardBits)) 2316}
    (h : ∀ i, replayScalarStepBounds completed (wsdCoefficients (bits + optimizerGuardBits) completed)
      (R.optimizer.get (coordinateIndex (coordinateAt i))) (padOptimizerGradient (G (coordinateAt i))) =
        some (next.get i)) :
    replayGradientStep completed R sampler G = some ⟨R.table, sampler, next⟩ := by
  have hp := packCoordinates_of_get (f := fun i => replayScalarStepBounds completed
    (wsdCoefficients (bits + optimizerGuardBits) completed) (R.optimizer.get (coordinateIndex i))
      (padOptimizerGradient (G i))) (v := next) h
  simp only [replayGradientStep, hp, Option.map_some]

theorem replayStepFromBatch_eq {completed : ℕ} {R : ReplayState bits}
    {sampler : Reference.Shuffle fullTraining.rows} {batch : List (Fin 9312)}
    (hR : R.Encloses (stateAt seed11Wsd completed))
    (hBatch : scheduledBatch fullTraining completed R.table R.sampler = some (sampler, batch)) :
    stepFromBatch completed (stateAt seed11Wsd completed) (sampler, batch) =
      stateAt seed11Wsd (completed + 1) := by
  let s := stateAt seed11Wsd completed
  have hb : nextBatch completed s = some (sampler, batch) := by
    change scheduledBatch fullTraining completed s.table s.sampler = _
    rw [← hR.1, ← hR.2.1]
    exact hBatch
  have hExact : step completed s = some (stepFromBatch completed s (sampler, batch)) :=
    congrArg (Option.map (stepFromBatch completed s)) hb
  have hNext := step_eq_stateAt seed11Wsd completed
  change step completed s = _ at hNext
  exact Option.some.inj (hExact.symm.trans hNext)

/-- Check the optimizer separately once the gradient of the exact scheduled
batch has an enclosure. The proof of that enclosure can be split into smaller checks. -/
theorem replayGradientStep_sound {completed : ℕ} {R T : ReplayState bits}
    {sampler : Reference.Shuffle fullTraining.rows} {batch : List (Fin 9312)}
    {G : WeightBox 6 8 (bits + gradientGuardBits)}
    (hR : R.Encloses (stateAt seed11Wsd completed))
    (hBatch : scheduledBatch fullTraining completed R.table R.sampler = some (sampler, batch))
    (hG : G.Encloses (batchGradient batch (stateAt seed11Wsd completed).weights))
    (h : replayGradientStep completed R sampler G = some T) : T.Encloses (stateAt seed11Wsd (completed + 1)) := by
  let s := stateAt seed11Wsd completed
  let C := wsdCoefficients (bits + optimizerGuardBits) completed
  let next := fun i => replayScalarStepBounds completed C
    (R.optimizer.get (coordinateIndex i)) (padOptimizerGradient (G i))
  unfold replayGradientStep at h
  change (packCoordinates next).map _ = some T at h
  cases hp : packCoordinates next with
  | none => simp [hp] at h
  | some v =>
    rw [hp, Option.map_some, Option.some.injEq] at h
    subst T
    rw [← replayStepFromBatch_eq hR hBatch]
    refine ⟨hR.1, rfl, fun i => ?_⟩
    have hm := stateAt_moments seed11Wsd i completed
    have hv : 0 ≤ (s.optimizer i).variance := by
      rw [hm.2.1]
      exact second_moment_nonneg (95/100) _ completed (by norm_num) (by norm_num)
    have hC : C.Encloses
        (9 / 10) (95 / 100) (1 / 100000000) (1 / 10000)
        (seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget (completed + 1))
        (s.optimizer i).clock := by
      rw [hm.2.2]
      exact wsdCoefficients_sound (bits + optimizerGuardBits) completed
    have hB := hR.2.2 i
    have hGrad := padOptimizerGradient_sound (hG i)
    have hCoordinate := packCoordinates_get hp i
    dsimp only [next, replayScalarStepBounds] at hCoordinate
    have hRegular := replayScalarStateBounds_sound (R := v.get (coordinateIndex i))
      hC hB hGrad (by norm_num) (by norm_num) hv
    have hStep : (v.get (coordinateIndex i)).Encloses (scalarNativeStep
        (9 / 10) (95 / 100) (1 / 100000000) (1 / 10000)
        (seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget (completed + 1))
        (s.optimizer i) (batchGradient batch s.weights i)) := by
      by_cases hFirst : completed = 0
      · rw [ite_eq_left hFirst] at hCoordinate
        cases hInitial : initialScalarStateStepBounds C
            (R.optimizer.get (coordinateIndex i)).parameter (padOptimizerGradient (G i)) with
        | none =>
          rw [hInitial] at hCoordinate
          exact hRegular hCoordinate
        | some result =>
          rw [hInitial] at hCoordinate
          change some result = _ at hCoordinate
          rw [Option.some.inj hCoordinate] at hInitial
          have hClock : (s.optimizer i).clock = 0 := hm.2.2.trans hFirst
          rw [hClock] at hC
          have hState : s.optimizer i = seededScalarState (s.optimizer i).parameter := by
            have hMoment : (s.optimizer i).moment = 0 := by
              simpa [hFirst, firstMomentAt, momentAt, s] using hm.1
            have hVariance : (s.optimizer i).variance = 0 := by
              simpa [hFirst, secondMomentAt, momentAt, s] using hm.2.1
            generalize s.optimizer i = old at hMoment hVariance hClock ⊢
            cases old
            simpa [seededScalarState] using And.intro hMoment (And.intro hVariance hClock)
          have hStart := initialScalarStateStepBounds_sound
            hC hB.1 hGrad (by norm_num) (by norm_num) (by norm_num) hInitial
          rwa [← hState] at hStart
      · rw [ite_eq_right hFirst] at hCoordinate
        exact hRegular hCoordinate
    cases i <;> exact hStep

/-- One complete prefix update on the exact sampler and optimizer clock.
Each failed interval range test propagates to the whole update. -/
def replayAdvance (terms halvings completed : ℕ) (R : ReplayState bits) : Option (ReplayState bits) :=
  (scheduledBatch fullTraining completed R.table R.sampler).bind fun (sampler, batch) =>
    (fineBatchGradientBounds R.weights (.rational 1 4 bits) terms halvings batch).bind
      (replayGradientStep completed R sampler)

/-- The quarter-scale enclosure for the eight-layer replay's residual gain. -/
theorem replayGain_sound (bits : ℕ) :
    (.rational 1 4 bits : DyadicBounds bits).Holds (residualGain 8) := by
  have he : residualGain 8 = 1 / 4 := by
    unfold residualGain
    norm_num [show Real.sqrt (16 : ℝ) = 4 by
      rw [show (16 : ℝ) = 4^2 by norm_num, Real.sqrt_sq_eq_abs, abs_of_nonneg (by norm_num)]]
  rw [he]
  simpa using DyadicBounds.rational_sound 1 4 (by decide) bits

theorem replayBatchGradient_sound {terms halvings completed : ℕ} {R : ReplayState bits}
    {G : WeightBox 6 8 bits} {batch : List (Fin 9312)}
    (hR : R.Encloses (stateAt seed11Wsd completed))
    (h : batchGradientBounds R.weights (.rational 1 4 bits) terms halvings batch = some G) :
    G.Encloses (batchGradient batch (stateAt seed11Wsd completed).weights) :=
  batchGradientBounds_sound (ReplayState.weights_sound hR) (replayGain_sound bits) h

theorem replayGuardedBatchGradient_sound {terms halvings completed : ℕ} {R : ReplayState bits}
    {G : WeightBox 6 8 (bits + gradientGuardBits)} {batch : List (Fin 9312)}
    (hR : R.Encloses (stateAt seed11Wsd completed))
    (h : fineBatchGradientBounds R.weights (.rational 1 4 bits) terms halvings batch = some G) :
    G.Encloses (batchGradient batch (stateAt seed11Wsd completed).weights) :=
  fineBatchGradientBounds_sound (ReplayState.weights_sound hR) (replayGain_sound bits) h

theorem replayAdvance_sound {terms halvings completed : ℕ} {R T : ReplayState bits}
    (hR : R.Encloses (stateAt seed11Wsd completed))
    (h : replayAdvance terms halvings completed R = some T) :
    T.Encloses (stateAt seed11Wsd (completed + 1)) := by
  unfold replayAdvance at h
  cases hb : scheduledBatch fullTraining completed R.table R.sampler with
  | none => simp only [hb, Option.bind_none] at h; cases h
  | some pair =>
    obtain ⟨nextSampler, batch⟩ := pair
    rw [hb, Option.bind_some] at h
    dsimp only at h
    cases hg : fineBatchGradientBounds R.weights (.rational 1 4 bits) terms halvings batch with
    | none => simp [hg] at h
    | some G =>
      rw [hg, Option.bind_some] at h
      exact replayGradientStep_sound hR hb (replayGuardedBatchGradient_sound hR hg) h

/-- A successful finite prefix has the matching exact-real state at
its final update, including both unreduced AdamW buffers. -/
def replayPrefix (W : WeightBox 6 8 bits) (terms halvings : ℕ) :
    ℕ → Option (ReplayState bits)
  | 0 => replayStart W
  | n + 1 => (replayPrefix W terms halvings n).bind (replayAdvance terms halvings n)

theorem replayPrefix_sound {W : WeightBox 6 8 bits} {terms halvings n : ℕ} {R : ReplayState bits}
    (hW : W.Encloses (stateAt seed11Wsd 0).weights)
    (h : replayPrefix W terms halvings n = some R) : R.Encloses (stateAt seed11Wsd n) := by
  induction n generalizing R with
  | zero => exact replayStart_sound hW h
  | succ n ih =>
    change (replayPrefix W terms halvings n).bind _ = some R at h
    cases ht : replayPrefix W terms halvings n with
    | none => simp [ht] at h
    | some T =>
      simp only [ht, Option.bind_some] at h
      exact replayAdvance_sound (ih ht) h

theorem seed11_prefix_weights {logTerms expTerms halvings n : ℕ} {R : ReplayState bits}
    (hBits : 24 ≤ bits)
    (h : replayPrefix (initialWeightBox bits logTerms 11) expTerms halvings n = some R) :
    R.weights.Encloses (stateAt seed11Wsd n).weights := by
  have h0 : WeightBox.Encloses (initialWeightBox (pairs := 6) (depth := 8) bits logTerms 11) (stateAt seed11Wsd 0).weights :=
    initial_run_bounds (terms := logTerms) hBits (run_eq_stateAt seed11Wsd 0)
  exact ReplayState.weights_sound (replayPrefix_sound h0 h)

/-- A replay that reaches update 6,000 with a passing full-table enclosure
certifies convergence of the exact seeded run. The gap is in grid units. -/
theorem seed11_converges_of_replay {logTerms expTerms halvings : ℕ} {R : ReplayState bits}
    {gap : ℤ} (hBits : 24 ≤ bits) (hgap : 0 < gap)
    (hReplay : replayPrefix (initialWeightBox bits logTerms 11) expTerms halvings 6000 = some R)
    (hCheck : checkAll R.weights (.rational 1 4 bits) gap = true) : ConvergesToDivision seed11Wsd :=
  seed11_converges_of_box hgap hCheck (run_eq_stateAt seed11Wsd 6000)
    (seed11_prefix_weights hBits hReplay)

/-- The final scheduled update has rate zero, so the exact terminal
weights are already attained after 5,999 updates. -/
theorem seed11_endpoint_weights_eq_previous :
    (stateAt seed11Wsd 6000).weights = (stateAt seed11Wsd 5999).weights :=
  step_weights_eq_of_rate_zero (cfg := seed11Wsd) (t := 5999)
    (wsd_rate_zero _ 6000 6000 (by decide) (Nat.le_refl _)) (step_eq_stateAt seed11Wsd 5999)

/-- The weights at the last positive-rate update also certify the
actual update-6,000 endpoint. -/
theorem seed11_converges_of_replay_before_zero {logTerms expTerms halvings : ℕ} {R : ReplayState bits}
    {gap : ℤ} (hBits : 24 ≤ bits) (hgap : 0 < gap)
    (hReplay : replayPrefix (initialWeightBox bits logTerms 11) expTerms halvings 5999 = some R)
    (hCheck : checkAll R.weights (.rational 1 4 bits) gap = true) : ConvergesToDivision seed11Wsd := by
  apply seed11_converges_of_box hgap hCheck (run_eq_stateAt seed11Wsd 6000)
  rw [seed11_endpoint_weights_eq_previous]
  exact seed11_prefix_weights hBits hReplay

end Transformer.Grokking.FiniteRecovery.CapriMini
