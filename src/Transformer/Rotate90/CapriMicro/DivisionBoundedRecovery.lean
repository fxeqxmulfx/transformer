module

public import Transformer.Rotate90.CapriMicro.DivisionBoundedDescent
public import Transformer.Rotate90.CapriMicro.DivisionRecoverySlope

/-!
# Bounded descent criteria for both native continuation goals

Source: `review/flat_spectrum.md`, *A bounded region for phase descent*.
One invariant weight ball suffices for the native logit margin goal
and for the stronger signed recovery goal.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set
open scoped Topology

/-- Within the invariant ball, the two spectral and native margin
scores suffice for the first continuation goal. -/
theorem division_adamW_limit_of_bounded_margin_descent {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (χ : MulChar (ZMod 97) ℂ) {B : ℝ} (hB : 170 ≤ B) (hstart : ‖(old anchor).weights‖ ≤ B) :
    let observed := divisionObserved (old anchor).table
    let score := divisionLimitViolation χ observed (B + 1) (divisionMarginViolation observed)
    let worst := divisionWorstViolation score
    (∀ v ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v},
      ‖v‖ ≤ B → 0 ≤ worst v → worst v ≤ worst (old anchor).weights →
      v ∈ R ∧ ∃ plan : List (Fin p × ℝ), (∀ step ∈ plan, 0 < step.2) ∧
        ∀ i, i ≠ Sum.inl 2 → score i v = worst v →
          ∃ d < 0, HasDerivWithinAt (fun t => score i (divisionMixedPhaseWeights v batch plan t))
            d (Ioi 0) 0) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ w ∈ divisionStrictBounds observed χ := by
  dsimp only
  intro hdescent
  let observed := divisionObserved (old anchor).table
  obtain ⟨rate, state, w, hagree, hpos, hzero, hpath, hlim, htable, hpass⟩ :=
    divisionContinuation_limit_mem_of_bounded_violation_descent hold hpositive hp hperiod hbatch
      hR hgrad χ (divisionMarginViolation observed) (continuous_divisionMarginViolation observed) hB hstart hdescent
  exact ⟨rate, state, w, hagree, hpos, hzero, hpath, hlim, htable,
    divisionStrictBounds_of_marginViolations χ observed (B + 1) w hpass⟩

/-- In the signed recovery goal the weight ball removes the radius
test and preserves the choice of any active zero-answer witness. -/
theorem division_adamW_limit_of_bounded_signedOdds_descent {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {B : ℝ} (hB : 170 ≤ B) (hstart : ‖(old anchor).weights‖ ≤ B) :
    let observed := divisionObserved (old anchor).table
    let score := divisionLimitViolation χ observed (B + 1) (divisionSignedOddsViolation χ observed)
    let worst := divisionWorstViolation score
    (∀ v ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v},
      ‖v‖ ≤ B → 0 ≤ worst v → worst v ≤ worst (old anchor).weights →
      v ∈ R ∧ ∃ plan : List (Fin p × ℝ), (∀ step ∈ plan, 0 < step.2) ∧
        (∀ k : Fin 2, score (.inl k.castSucc) v = worst v →
          ∃ d < 0,
            HasDerivWithinAt (fun t => score (.inl k.castSucc) (divisionMixedPhaseWeights v batch plan t))
              d (Ioi 0) 0) ∧
        (∀ j : DivisionSignedOddsTest observed, score (.inr j) v = worst v →
          DivisionSignedOddsInward χ observed j v (divisionMixedPhaseVelocity v batch plan))) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  dsimp only
  intro hdescent
  let observed := divisionObserved (old anchor).table
  let comparison := divisionSignedOddsViolation χ observed
  let score := divisionLimitViolation χ observed (B + 1) comparison
  let worst := divisionWorstViolation score
  have hstep (v : Weights 8 16 4)
      (hv : v ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v})
      (hn : ‖v‖ ≤ B) (hbad : 0 ≤ worst v) (hlevel : worst v ≤ worst (old anchor).weights) :
      v ∈ R ∧ ∃ plan : List (Fin p × ℝ), (∀ step ∈ plan, 0 < step.2) ∧
        ∀ i, i ≠ Sum.inl 2 → score i v = worst v →
          ∃ d < 0, HasDerivWithinAt (fun t => score i (divisionMixedPhaseWeights v batch plan t))
            d (Ioi 0) 0 := by
    obtain ⟨hvr, plan, hplan, hspectral, hsigned⟩ := hdescent v hv hn hbad hlevel
    refine ⟨hvr, plan, hplan, fun i hi ha => ?_⟩
    rcases i with k | j
    · have hk : k ≠ Fin.last 2 := fun he => hi (congrArg Sum.inl he)
      simpa only [Fin.castSucc_castPred] using hspectral (k.castPred hk)
        (by simpa only [Fin.castSucc_castPred] using ha)
    · let path := divisionMixedPhaseWeights v batch plan
      have h0 : path 0 = v := divisionMixedPhaseWeights_zero _ _ _
      have ht (k : _) : HasDerivWithinAt (fun t => path t k)
          (divisionMixedPhaseVelocity v batch plan k) (Ioi 0) 0 :=
        (hasDerivAt_divisionMixedPhaseWeights v batch plan (hgrad v hvr) k).hasDerivWithinAt
      exact hasDerivWithinAt_divisionSignedOddsViolation_of_inward χ observed j
        (weights := path) (u := divisionMixedPhaseVelocity v batch plan) ht (by rw [h0]; exact hsigned j ha)
  obtain ⟨rate, state, w, hagree, hpos, hzero, hpath, hlim, htable, hpass⟩ :=
    divisionContinuation_limit_mem_of_bounded_violation_descent hold hpositive hp hperiod hbatch
      hR hgrad χ comparison (continuous_divisionSignedOddsViolation χ observed) hB hstart hstep
  exact ⟨rate, state, w, hagree, hpos, hzero, hpath, hlim, htable,
    divisionRecovery_of_signedOddsLimitViolations χ hχ hfive observed (B + 1) w hpass⟩

end Transformer.Rotate90.CapriMicro
