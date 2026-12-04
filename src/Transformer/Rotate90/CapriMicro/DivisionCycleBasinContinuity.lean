module

public import Transformer.Rotate90.CapriMicro.DivisionCycleBasin

/-!
# Native attraction with continuous batch gradients

Source: `review/flat_spectrum.md`, *Continuity on the native attraction ball*.
The padded weight ball is compact. Continuous batch gradients give uniform
control on it, which suffices for buffer warm-up and convergence of the
original AdamW continuation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

/-- Nonzero gates at the center give a positive radius on which all
gates of the finitely many recurring batches stay nonzero. -/
theorem divisionCycle_exists_nonzero_preactivation_ball (center : Weights 8 16 4)
    (p : ℕ) (batch : ℕ → List (Fin 9312))
    (hcenter : ∀ r < p, divisionBatchNonzeroPreactivations center (batch r)) :
    ∃ radius > 0, ∀ w ∈ Metric.closedBall center radius, ∀ r < p,
      divisionBatchNonzeroPreactivations w (batch r) := by
  have hgate (phase : Fin p) (slot : Fin 9312) (layer : Fin 4) (neuron : Inner 16) :
      ∀ᶠ v in 𝓝 center, slot ∈ batch phase →
        CapriNorm.reluPreactivation (pairs := 8) (ffnWidth := 16) (depth := 4)
          v (Reference.operands slot).1 (Reference.operands slot).2
          layer neuron ≠ 0 := by
    by_cases hslot : slot ∈ batch phase
    · have h := (CapriNorm.continuous_reluPreactivation (pairs := 8) (ffnWidth := 16) (depth := 4)
        (Reference.operands slot).1 (Reference.operands slot).2 layer neuron).continuousAt (x := center)
      exact (h.eventually_ne (hcenter phase phase.isLt slot hslot layer neuron)).mono
        (fun _ hn _ => hn)
    · exact Eventually.of_forall fun _ hh => (hslot hh).elim
  have hsmall : ∀ᶠ w in 𝓝 center, ∀ phase : Fin p, divisionBatchNonzeroPreactivations w (batch phase) := by
    apply eventually_all.mpr
    intro phase
    have h := eventually_all.mpr (fun slot => eventually_all.mpr (fun layer =>
      eventually_all.mpr (hgate phase slot layer)))
    exact h.mono fun _ hv slot hs layer neuron => hv slot layer neuron hs
  obtain ⟨δ, hδ, hδ'⟩ := Metric.eventually_nhds_iff.mp hsmall
  refine ⟨δ / 2, by positivity, fun w hw r hr => ?_⟩
  exact hδ' ((Metric.mem_closedBall.mp hw).trans_lt (by linarith only [hδ])) ⟨r, hr⟩

/-- An interior checkpoint admits a convergent native tail when the
recurring gradients are continuous on the padded ball and the weighted
cycle contracts there at sufficiently small averaging gains. -/
theorem divisionContinuation_exists_weighted_tail_of_continuous_cycle_averaged_step
    {seed : UInt32} {oldRate : ℕ → ℝ} {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center : Weights 8 16 4) {radius padding q maxGain : ℝ}
    (hpadding : 0 < padding) (hq : 0 ≤ q) (hq' : q < 1) (hmaxGain : 0 < maxGain)
    (hstart : dist (baseline anchor).weights center < radius)
    (hgrad : ∀ r < p, ContinuousOn (fun w => divisionBatchGradient CapriMini.epsilon w (batch r))
      (Metric.closedBall center (radius + padding)))
    (hcontract : AveragedStepContracts (divisionCycleWeightedTargetAt anchor p batch effective)
      center (Metric.closedBall center (radius + padding)) q maxGain) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) := by
  obtain ⟨B, modulus, hmod, hB, hLip⟩ := divisionCycleGradient_exists_modulus
    (isCompact_closedBall center (radius + padding)) hp hperiod hgrad
  exact divisionContinuation_exists_weighted_tail_of_near_checkpoint_of_averaged_step hbaseline anchor
    hbefore hp effective herate hepos batch hperiod hbatch center hpadding modulus hmod
    hq hq' hmaxGain hstart hB hLip hcontract

/-- A contractive target also gives a convergent native tail under batch
gradient continuity. -/
theorem divisionContinuation_exists_weighted_tail_of_continuous_cycle
    {seed : UInt32} {oldRate : ℕ → ℝ} {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center : Weights 8 16 4) {radius padding q : ℝ}
    (hpadding : 0 < padding) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (baseline anchor).weights center < radius)
    (hgrad : ∀ r < p, ContinuousOn (fun w => divisionBatchGradient CapriMini.epsilon w (batch r))
      (Metric.closedBall center (radius + padding)))
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + padding),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) :=
  divisionContinuation_exists_weighted_tail_of_continuous_cycle_averaged_step hbaseline anchor
    hbefore hp effective herate hepos batch hperiod hbatch center hpadding hq hq' zero_lt_one
    hstart hgrad (AveragedStepContracts.of_target_bound hcontract)

/-- Stable native ReLU pullbacks on the padded ball suffice for the
gradient hypothesis of the nearby-checkpoint convergence theorem. -/
theorem divisionContinuation_exists_weighted_tail_of_stable_cycle
    {seed : UInt32} {oldRate : ℕ → ℝ} {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (effective : ℕ → ℝ) (herate : Function.Periodic effective p)
    (hepos : ∀ t, 0 < effective t) (batch : ℕ → List (Fin 9312))
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (center : Weights 8 16 4) {radius padding q : ℝ}
    (hpadding : 0 < padding) (hq : 0 ≤ q) (hq' : q < 1)
    (hstart : dist (baseline anchor).weights center < radius)
    (hstable : ∀ r < p, ∀ w ∈ Metric.closedBall center (radius + padding),
      divisionBatchReLUPullbacksStable w (batch r))
    (hcontract : ∀ w ∈ Metric.closedBall center (radius + padding),
      dist (divisionCycleWeightedTargetAt anchor p batch effective w) center ≤ q * dist w center) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 center) :=
  divisionContinuation_exists_weighted_tail_of_continuous_cycle hbaseline anchor hbefore
    hp effective herate hepos batch hperiod hbatch center hpadding hq hq' hstart
    (fun r hr w hw =>
      (continuousAt_divisionBatchGradient_of_stable_relu (batch r) (hstable r hr w hw)).continuousWithinAt) hcontract

end Transformer.Rotate90.CapriMicro
