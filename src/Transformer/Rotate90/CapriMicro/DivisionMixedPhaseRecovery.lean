module

public import Transformer.Rotate90.CapriMicro.DivisionMixedPhasePath
public import Transformer.Rotate90.CapriMicro.DivisionAffineTangent

/-!
# Mixed-phase entry into the strict division recovery region

Source: `review/flat_spectrum.md`, *Combining sampler phases near a
boundary*. One mixture of sampler phases makes the spectral witnesses
and the affine supports strict together. Realizing that finite path
and appending a positive tail gives the certificate at one native
weight limit.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Matrix Grokking.FlatSpectrum
open scoped Topology

/-- A mixture pointing inward for the matching, the phase residual
and all active affine supports gives a native limit with both spectral
budgets and the signed certificate, from that seed's reached state. -/
theorem division_adamW_limit_of_mixed_phase_affine_inward {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R) (hstart : (old anchor).weights ∈ R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (plan : List (Fin p × ℝ)) (hplan : ∀ step ∈ plan, 0 < step.2)
    (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token) (ρ : ℝ)
    (hrow : ∀ b, r b ≠ 0) (hρ : |ρ - 1| ≤ 1 / 100) :
    let observed := divisionObserved (old anchor).table
    let start := (old anchor).weights
    let u := divisionMixedPhaseVelocity start batch plan
    let X := divisionFeature χ start
    let U := divisionPhaseRightTangent χ start u
    (∀ b, (r b, b) ∈ observed) →
    96 * ρ ≤ divisionMatchingAlignment χ r X →
    frobeniusSq (X - ρ • divisionTargetFeature χ) ≤ 1 / 96 →
    (divisionMatchingAlignment χ r X = 96 * ρ → 0 < divisionMatchingAlignment χ r U) →
    (frobeniusSq (X - ρ • divisionTargetFeature χ) = 1 / 96 →
      divisionResidualSqTangent χ ρ X U < 0) →
    HasDivisionInwardAffineSupports χ observed start u →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  dsimp only
  intro hseen ha hf hda hdf haffine
  let observed := divisionObserved (old anchor).table
  let S := divisionStrictSpectralBounds observed χ ∩ {w | HasDivisionAffineRecovery χ observed w}
  have hS : IsOpen S :=
    (isOpen_divisionStrictSpectralBounds observed χ).inter (isOpen_divisionAffineRecovery χ observed)
  have henter {path : ℝ → Weights 8 16 4} (h0 : path 0 = (old anchor).weights)
      (hd : ∀ i, HasDerivWithinAt (fun t => path t i)
        (divisionMixedPhaseVelocity (old anchor).weights batch plan i) (Ioi 0) 0) :
      ∀ᶠ t in 𝓝[>] (0 : ℝ), path t ∈ S := by
    have hs := eventually_division_strictSpectralBounds_of_inward χ observed r ρ
      hseen hrow (divisionObserved_card_le _) hρ hd
      (by simpa only [h0] using ha) (by simpa only [h0] using hf)
      (by simpa only [h0] using hda) (by simpa only [h0] using hdf)
    have hac := eventually_divisionAffineRecovery_of_inward χ observed hd
      (by simpa only [h0] using haffine)
    exact hs.and hac
  obtain ⟨rate, state, w, heq, hpos, hlimRate, hrun, hlim, htable, hw⟩ :=
    divisionContinuation_limit_mem_of_mixed_phase_tangent hold hpositive hp hperiod hbatch
      hR hS hstart hgrad plan hplan henter
  have hmargin := division_heldoutMargin_of_affine_recovery χ observed w hw.2
  refine ⟨rate, state, w, heq, hpos, hlimRate, hrun, hlim, ?_⟩
  rw [htable 0]
  exact ⟨hw.1, hw.2, hmargin⟩

end Transformer.Rotate90.CapriMicro
