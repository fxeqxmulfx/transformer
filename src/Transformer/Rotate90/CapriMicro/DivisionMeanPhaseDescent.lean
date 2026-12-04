module

public import Transformer.Rotate90.CapriMicro.DivisionMeanPhaseDirection
public import Transformer.Rotate90.CapriMicro.DivisionWindowDescent

/-!
# Native descent from two gradient means

Source: `review/flat_spectrum.md`, *The adaptive mean from two input moments*.
The same uniform phase mixture supplies simultaneous descent of the
active scores when the mean and mean square give passing slope bounds.
The continuation uses the original scheduled batches and buffers.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- The uniform phase descent test can use any certified error radius
around the RMS reference, independently at each bad weight vector.
Source: `review/flat_spectrum.md`, *Short-window discrepancy of squared gradients*. -/
theorem divisionContinuation_limit_mem_of_bounded_uniform_rms_descent_with_error {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (χ : MulChar (ZMod 97) ℂ) {I : Type*} [Fintype I] (comparison : I → Weights 8 16 4 → ℝ)
    (hcomparison : ∀ i, Continuous (comparison i))
    (check : I → Weights 8 16 4 → Weights 8 16 4 → Weights 8 16 4 → Prop)
    (hcheck : ∀ i {path : ℝ → Weights 8 16 4} {u v e : Weights 8 16 4},
      (∀ k, HasDerivWithinAt (fun t => path t k) (u k) (Ioi 0) 0) →
      (∀ k, |u k - v k| ≤ e k) → check i (path 0) v e →
      ∃ d < 0, HasDerivWithinAt (fun t => comparison i (path t)) d (Ioi 0) 0)
    {B : ℝ} (hB : 170 ≤ B) (hstart : ‖(old anchor).weights‖ ≤ B) :
    let observed := divisionObserved (old anchor).table
    let score := divisionLimitViolation χ observed (B + 1) comparison
    let worst := divisionWorstViolation score
    (∀ w ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v},
      ‖w‖ ≤ B → 0 ≤ worst w → worst w ≤ worst (old anchor).weights →
      w ∈ R ∧
        let v : Weights 8 16 4 := fun k => (divisionRMSPhaseReference w p batch k).1
        ∃ e : Weights 8 16 4,
        (∀ k, |divisionMixedPhaseVelocity w batch (divisionUniformPhasePlan p) k - v k| ≤ e k) ∧
        (∀ k : Fin 2, score (.inl k.castSucc) w = worst w →
          divisionSpectralSlope χ observed k w v + divisionSpectralSlopeError χ observed k w e < 0) ∧
        (∀ i, score (.inr i) w = worst w → check i w v e)) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ ∀ i, score i w < 0 := by
  dsimp only
  intro hdescent
  apply divisionContinuation_limit_mem_of_bounded_violation_descent hold hpositive hp hperiod hbatch
    hR hgrad χ comparison hcomparison hB hstart
  intro w hw hn hbad hlevel
  obtain ⟨hwR, e, he, hspec, hcmp⟩ := hdescent w hw hn hbad hlevel
  refine ⟨hwR, divisionUniformPhasePlan p, divisionUniformPhasePlan_pos hp, ?_⟩
  exact divisionMixedPhase_right_slopes_of_reference χ (divisionObserved (old anchor).table) (B + 1)
    comparison check hcheck w (hgrad w hwR) (divisionUniformPhasePlan p)
    (fun k => (divisionRMSPhaseReference w p batch k).1) e he hspec hcmp

/-- If the two-moment RMS reference certifies the active violations
throughout the bounded bad sublevel, one exact positive-rate native
continuation converges with all those scores strict at its limit. -/
theorem divisionContinuation_limit_mem_of_bounded_uniform_rms_descent {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (χ : MulChar (ZMod 97) ℂ) {I : Type*} [Fintype I] (comparison : I → Weights 8 16 4 → ℝ)
    (hcomparison : ∀ i, Continuous (comparison i))
    (check : I → Weights 8 16 4 → Weights 8 16 4 → Weights 8 16 4 → Prop)
    (hcheck : ∀ i {path : ℝ → Weights 8 16 4} {u v e : Weights 8 16 4},
      (∀ k, HasDerivWithinAt (fun t => path t k) (u k) (Ioi 0) 0) →
      (∀ k, |u k - v k| ≤ e k) → check i (path 0) v e →
      ∃ d < 0, HasDerivWithinAt (fun t => comparison i (path t)) d (Ioi 0) 0)
    {B : ℝ} (hB : 170 ≤ B) (hstart : ‖(old anchor).weights‖ ≤ B) :
    let observed := divisionObserved (old anchor).table
    let score := divisionLimitViolation χ observed (B + 1) comparison
    let worst := divisionWorstViolation score
    (∀ w ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v},
      ‖w‖ ≤ B → 0 ≤ worst w → worst w ≤ worst (old anchor).weights →
      w ∈ R ∧
        let v : Weights 8 16 4 := fun k => (divisionRMSPhaseReference w p batch k).1
        let e : Weights 8 16 4 := fun k => (divisionRMSPhaseReference w p batch k).2
        (∀ k : Fin 2, score (.inl k.castSucc) w = worst w →
          divisionSpectralSlope χ observed k w v + divisionSpectralSlopeError χ observed k w e < 0) ∧
        (∀ i, score (.inr i) w = worst w → check i w v e)) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ ∀ i, score i w < 0 := by
  dsimp only
  intro hdescent
  apply divisionContinuation_limit_mem_of_bounded_uniform_rms_descent_with_error hold hpositive hp hperiod
    hbatch hR hgrad χ comparison hcomparison check hcheck hB hstart
  intro w hw hn hbad hlevel
  obtain ⟨hwR, hspec, hcmp⟩ := hdescent w hw hn hbad hlevel
  exact ⟨hwR, fun k => (divisionRMSPhaseReference w p batch k).2,
    abs_divisionUniformPhaseVelocity_sub_reference_le w hp batch hperiod, hspec, hcmp⟩

end Transformer.Rotate90.CapriMicro
