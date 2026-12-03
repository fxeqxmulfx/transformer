module

public import Transformer.Rotate90.CapriMicro.DivisionLargeRate
public import Transformer.Rotate90.CapriMicro.DivisionAffineContinuation

/-!
# A zero-epsilon test for a native AdamW limit

Source: `review/flat_spectrum.md`, *Large positive rates and zero RMS epsilon*
and *Rank-one recovery certificate at an AdamW limit*. The strict spectral
budgets and signed phase-and-principal recovery inequalities are open in
the logit table. A finite update with positive native RMS epsilon can
carry those properties to one limit of the original AdamW state sequence.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- The joint strict certificate as a region of score tables. The
signed test includes every held-out numerator, including zero. -/
noncomputable def divisionStrictRecoveryLogitRegion (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) : Set (Token → Fin 96 → Token → ℝ) :=
  (divisionFeatureOfLogits χ ⁻¹' divisionStrictSpectralFeatureBounds observed χ) ∩
    {z | HasDivisionAffineLogitRecovery χ observed z}

theorem isOpen_divisionStrictRecoveryLogitRegion (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) : IsOpen (divisionStrictRecoveryLogitRegion χ observed) :=
  ((isOpen_divisionStrictSpectralFeatureBounds observed χ).preimage
    (continuous_divisionFeatureOfLogits χ)).inter (isOpen_divisionAffineLogitRecovery χ observed)

/-- A regular zero-epsilon table in the strict certificate region at the
first continuation direction suffices for both budgets, signed recovery
and a uniform positive native logit margin on one limit. Each application
uses the weights, split, sampler, moments and clock of its supplied seed. -/
theorem division_adamW_limit_of_large_rate_checkpoint {seed : UInt32} {s : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) (χ : MulChar (ZMod 97) ℂ)
    (hreg : ∀ a b, ZeroEpsilonRegular
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0)
      a (divisionDenominator b))
    (hcertificate : divisionLogitTable 0
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) ∈
      divisionStrictRecoveryLogitRegion χ (divisionObserved s.table)) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  obtain ⟨rate, state, w, _, _, hpos, hzero, hrun, hlim, hcert⟩ :=
    divisionContinuation_limit_mem_of_large_rate (oldRate := fun _ => 0) (anchor := 0) hs
      (fun _ ht => (Nat.not_lt_zero _ ht).elim) 0
      (isOpen_divisionStrictRecoveryLogitRegion χ (divisionObserved s.table)) hreg hcertificate
  have hstate : state 0 = s := Option.some.inj ((hrun 0).symm.trans hs)
  obtain ⟨hspec, hrec⟩ := hcert
  change w ∈ divisionStrictSpectralBounds (divisionObserved s.table) χ at hspec
  change HasDivisionAffineRecovery χ (divisionObserved s.table) w at hrec
  exact ⟨rate, state, w, hpos, hzero, hrun, hlim, by
    rw [hstate]
    exact ⟨hspec, hrec, division_heldoutMargin_of_affine_recovery χ _ w hrec⟩⟩

example (χ : MulChar (ZMod 97) ℂ) (s : DivisionAdamWState)
    (hs : divisionAdamWRun 2000 11 = some s)
    (hreg : ∀ a b, ZeroEpsilonRegular
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) a
      (divisionDenominator b))
    (h : divisionLogitTable 0
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) ∈
      divisionStrictRecoveryLogitRegion χ (divisionObserved s.table)) :=
  division_adamW_limit_of_large_rate_checkpoint hs χ hreg h

end Transformer.Rotate90.CapriMicro
