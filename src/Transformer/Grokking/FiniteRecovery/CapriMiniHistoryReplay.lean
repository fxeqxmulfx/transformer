module

public import Transformer.Grokking.FiniteRecovery.CapriMiniReplay
public import Transformer.Rotate90.CapriMini.AdamWHistoryStep

/-!
# Seed-11 WSD replay retaining scalar AdamW histories

The same sampler and batch-gradient enclosure drive the direct optimizer
and the signed history. The next batch uses their intersected weight box.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90
open Transformer.Rotate90.CapriMini
open Transformer.Rotate90.CapriMini.Paired
open Transformer.Grokking.AdamW

variable {bits : ℕ}

structure HistoryReplayState (bits : ℕ) where
  base : ReplayState bits
  histories : Vector (AdamWHistory (bits + optimizerGuardBits)) 2316

def HistoryReplayState.Encloses (R : HistoryReplayState bits) (s : RunState seed11Wsd) : Prop :=
  R.base.Encloses s ∧
    ∀ i : Coordinate 6 8, (R.histories.get (coordinateIndex i)).Encloses (s.optimizer i)

def replayHistoryStart (R : ReplayState bits) : HistoryReplayState bits :=
  ⟨R, R.optimizer.map adamwHistoryStart⟩

theorem replayHistoryStart_sound {R : ReplayState bits} {s : RunState seed11Wsd}
    (hR : R.Encloses s) : (replayHistoryStart R).Encloses s := by
  refine ⟨hR, fun i => ?_⟩
  simpa only [replayHistoryStart, Vector.get_map] using adamwHistoryStart_sound (hR.2.2 i)

def assembleHistoryReplay (U : ReplayState bits)
    (v : Vector (ScalarStateBounds (bits + optimizerGuardBits) ×
      AdamWHistory (bits + optimizerGuardBits)) 2316) : HistoryReplayState bits :=
  ⟨{ U with optimizer := v.map Prod.fst }, v.map Prod.snd⟩

private theorem assembleHistoryReplay_sound {U : ReplayState bits} {s : RunState seed11Wsd}
    {v : Vector (ScalarStateBounds (bits + optimizerGuardBits) × AdamWHistory (bits + optimizerGuardBits)) 2316}
    (hU : U.Encloses s)
    (h : ∀ i : Coordinate 6 8, ((v.get (coordinateIndex i)).1.Encloses (s.optimizer i)) ∧
      ((v.get (coordinateIndex i)).2.Encloses (s.optimizer i))) :
    (assembleHistoryReplay U v).Encloses s := by
  refine ⟨⟨hU.1, hU.2.1, fun i => ?_⟩, fun i => ?_⟩
  · change ((v.map Prod.fst).get (coordinateIndex i)).Encloses (s.optimizer i)
    rw [Vector.get_map]
    exact (h i).1
  · change ((v.map Prod.snd).get (coordinateIndex i)).Encloses (s.optimizer i)
    rw [Vector.get_map]
    exact (h i).2

def refineReplayWithHistory (completed : ℕ) (R : HistoryReplayState bits)
    (U : ReplayState bits) (G : WeightBox 6 8 (bits + gradientGuardBits)) : HistoryReplayState bits :=
  let C := wsdCoefficients (bits + optimizerGuardBits) completed
  let next := Vector.ofFn fun i =>
    adamwHistoryStep C (R.histories.get i) (U.optimizer.get i) (padOptimizerGradient (G (coordinateAt i)))
  assembleHistoryReplay U next

def replayHistoryGradientStep (completed : ℕ) (R : HistoryReplayState bits)
    (sampler : Reference.Shuffle fullTraining.rows) (G : WeightBox 6 8 (bits + gradientGuardBits)) :
    Option (HistoryReplayState bits) :=
  (replayGradientStep completed R.base sampler G).map fun U => refineReplayWithHistory completed R U G

theorem refineReplayWithHistory_sound {completed : ℕ} {R : HistoryReplayState bits}
    {U : ReplayState bits} {G : WeightBox 6 8 (bits + gradientGuardBits)} {s : RunState seed11Wsd}
    (hU : U.Encloses s)
    (hStep : ∀ i : Coordinate 6 8,
      let result := adamwHistoryStep (wsdCoefficients (bits + optimizerGuardBits) completed)
        (R.histories.get (coordinateIndex i)) (U.optimizer.get (coordinateIndex i)) (padOptimizerGradient (G i))
      result.1.Encloses (s.optimizer i) ∧ result.2.Encloses (s.optimizer i)) :
    (refineReplayWithHistory completed R U G).Encloses s := by
  unfold refineReplayWithHistory
  apply assembleHistoryReplay_sound hU
  intro i
  simpa only [Vector.get_ofFn, coordinateAt_index] using hStep i

theorem replayHistoryGradientStep_sound {completed : ℕ} {R T : HistoryReplayState bits}
    {sampler : Reference.Shuffle fullTraining.rows} {batch : List (Fin 9312)}
    {G : WeightBox 6 8 (bits + gradientGuardBits)}
    (hR : R.Encloses (stateAt seed11Wsd completed))
    (hBatch : scheduledBatch fullTraining completed R.base.table R.base.sampler = some (sampler, batch))
    (hG : G.Encloses (batchGradient batch (stateAt seed11Wsd completed).weights))
    (h : replayHistoryGradientStep completed R sampler G = some T) :
    T.Encloses (stateAt seed11Wsd (completed + 1)) := by
  unfold replayHistoryGradientStep at h
  cases hU : replayGradientStep completed R.base sampler G with
  | none => simp only [hU, Option.map_none] at h; cases h
  | some U =>
    rw [hU, Option.map_some, Option.some.injEq] at h
    subst T
    have hBase := replayGradientStep_sound hR.1 hBatch hG hU
    let s := stateAt seed11Wsd completed
    let next := stateAt seed11Wsd (completed + 1)
    have hStep (i : Coordinate 6 8) :
        let result := adamwHistoryStep (wsdCoefficients (bits + optimizerGuardBits) completed)
          (R.histories.get (coordinateIndex i)) (U.optimizer.get (coordinateIndex i)) (padOptimizerGradient (G i))
        result.1.Encloses (next.optimizer i) ∧ result.2.Encloses (next.optimizer i) := by
      have hm := stateAt_moments seed11Wsd i completed
      have hv : 0 ≤ (s.optimizer i).variance := by
        rw [hm.2.1]
        exact second_moment_nonneg (95 / 100) _ completed (by norm_num) (by norm_num)
      let rate := seed11Wsd.schedule.rate seed11Wsd.adamw.peakRate seed11Wsd.budget (completed + 1)
      have hC : (wsdCoefficients (bits + optimizerGuardBits) completed).Encloses
          (9 / 10) (95 / 100) (1 / 100000000) (1 / 10000) rate (s.optimizer i).clock := by
        rw [hm.2.2]
        exact wsdCoefficients_sound (bits + optimizerGuardBits) completed
      have hExact : next.optimizer i = scalarNativeStep (9 / 10) (95 / 100) (1 / 100000000)
          (1 / 10000) rate (s.optimizer i) (batchGradient batch s.weights i) := by
        change (stateAt seed11Wsd (completed + 1)).optimizer i = _
        rw [← replayStepFromBatch_eq hR.1 hBatch]
        cases i <;> rfl
      have hDirect := hBase.2.2 i
      change (U.optimizer.get (coordinateIndex i)).Encloses (next.optimizer i) at hDirect
      rw [hExact] at hDirect
      dsimp only
      rw [hExact]
      exact adamwHistoryStep_sound hC (hR.2 i) (padOptimizerGradient_sound (hG i))
        (by norm_num) (by norm_num) hv hDirect
    exact refineReplayWithHistory_sound hBase hStep

def replayHistoryAdvance (terms halvings completed : ℕ) (R : HistoryReplayState bits) :
    Option (HistoryReplayState bits) :=
  (scheduledBatch fullTraining completed R.base.table R.base.sampler).bind fun (sampler, batch) =>
    (fineBatchGradientBounds R.base.weights (.rational 1 4 bits) terms halvings batch).bind
      (replayHistoryGradientStep completed R sampler)

theorem replayHistoryAdvance_sound {terms halvings completed : ℕ} {R T : HistoryReplayState bits}
    (hR : R.Encloses (stateAt seed11Wsd completed))
    (h : replayHistoryAdvance terms halvings completed R = some T) :
    T.Encloses (stateAt seed11Wsd (completed + 1)) := by
  unfold replayHistoryAdvance at h
  cases hb : scheduledBatch fullTraining completed R.base.table R.base.sampler with
  | none => simp only [hb, Option.bind_none] at h; cases h
  | some pair =>
    obtain ⟨sampler, batch⟩ := pair
    rw [hb, Option.bind_some] at h
    dsimp only at h
    cases hg : fineBatchGradientBounds R.base.weights (.rational 1 4 bits) terms halvings batch with
    | none => simp only [hg, Option.bind_none] at h; cases h
    | some G =>
      rw [hg, Option.bind_some] at h
      exact replayHistoryGradientStep_sound hR hb (replayGuardedBatchGradient_sound hR.1 hg) h

def replayHistoryPrefix (W : WeightBox 6 8 bits) (terms halvings : ℕ) :
    ℕ → Option (HistoryReplayState bits)
  | 0 => (replayStart W).map replayHistoryStart
  | n + 1 => (replayHistoryPrefix W terms halvings n).bind (replayHistoryAdvance terms halvings n)

theorem replayHistoryPrefix_sound {W : WeightBox 6 8 bits} {terms halvings n : ℕ}
    {R : HistoryReplayState bits} (hW : W.Encloses (stateAt seed11Wsd 0).weights)
    (h : replayHistoryPrefix W terms halvings n = some R) :
    R.Encloses (stateAt seed11Wsd n) := by
  induction n generalizing R with
  | zero =>
    change (replayStart W).map replayHistoryStart = some R at h
    cases hStart : replayStart W with
    | none => simp only [hStart, Option.map_none] at h; cases h
    | some base =>
      rw [hStart, Option.map_some, Option.some.injEq] at h
      subst R
      exact replayHistoryStart_sound (replayStart_sound hW hStart)
  | succ n ih =>
    change (replayHistoryPrefix W terms halvings n).bind _ = some R at h
    cases hp : replayHistoryPrefix W terms halvings n with
    | none => simp only [hp, Option.bind_none] at h; cases h
    | some base =>
      rw [hp, Option.bind_some] at h
      exact replayHistoryAdvance_sound (ih hp) h

/-- Certify the exact WSD endpoint by checking the recovered full-table
margin on the last positive-rate history enclosure. -/
theorem seed11_converges_of_history_replay {logTerms expTerms halvings : ℕ} {R : HistoryReplayState bits}
    {gap : ℤ} (hBits : 24 ≤ bits) (hgap : 0 < gap)
    (hReplay : replayHistoryPrefix (initialWeightBox bits logTerms 11) expTerms halvings 5999 = some R)
    (hCheck : checkAll R.base.weights (.rational 1 4 bits) gap = true) : ConvergesToDivision seed11Wsd := by
  apply seed11_converges_of_box hgap hCheck (run_eq_stateAt seed11Wsd 6000)
  rw [seed11_endpoint_weights_eq_previous]
  have h0 := initial_run_bounds (terms := logTerms) hBits (run_eq_stateAt seed11Wsd 0)
  exact ReplayState.weights_sound (replayHistoryPrefix_sound h0 hReplay).1

/-- Two warmup steps with positive gradient intervals retain a narrower
parameter enclosure when the first step's shared error is carried forward. -/
example :
    (show Option Bool from do
      let q := DyadicBounds.scaleAt 40
      let g : DyadicBounds 40 := ⟨q - 2 ^ 24, q + 2 ^ 24⟩
      let z := DyadicBounds.exact 0 40
      let init : ScalarStateBounds 40 := ⟨z, z, z⟩
      let c₀ := wsdCoefficients 40 0
      let c₁ := wsdCoefficients 40 1
      let first ← replayScalarStateBounds c₀ init g
      let (first, history) := adamwHistoryStep c₀ (adamwHistoryStart init) first g
      let direct ← replayScalarStateBounds c₁ first g
      let signed := (adamwHistoryStep c₁ history direct g).1.parameter
      return decide (signed.hi - signed.lo < direct.parameter.hi - direct.parameter.lo)) =
      some true := by
  decide +kernel

end Transformer.Grokking.FiniteRecovery.CapriMini
