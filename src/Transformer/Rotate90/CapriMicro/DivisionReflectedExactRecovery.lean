module

public import Transformer.Rotate90.CapriMicro.DivisionReflectedReachability
public import Transformer.Rotate90.CapriMicro.DivisionNuclearSlope
public import Transformer.Rotate90.CapriMicro.DivisionAffineTangent

/-!
# Exact budgets at a reflected AdamW limit

Source: `review/flat_spectrum.md`, *Exact inward recovery from a reflected phase sum*.
The restored right tangent tests the exact completion excess and each
active held-out comparison before taking a positive convergent tail.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- A reflected right tangent that points into the exact spectral
budgets and an open recovery region gives one native continuation
limit in their intersection on the original split. -/
theorem division_adamW_limit_of_reflected_exact_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phases : List ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (scale : ℝ) (hscale : 0 < scale) (χ : MulChar (ZMod 97) ℂ)
    {S : Set (Weights 8 16 4)} (hS : IsOpen S) :
    let observed := divisionObserved (reference 0).table
    let u := scale • divisionReflectedWindowDirection w p batch phases final
    HasDivisionInwardSpectralBudgets χ observed w u →
    (∀ {curve : ℝ → Weights 8 16 4}, curve 0 = w →
      (∀ i, HasDerivWithinAt (fun t => curve t i) (u i) (Ioi 0) 0) →
      ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ S) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictSpectralBounds (divisionObserved (state 0).table) χ ∧ limit ∈ S := by
  let observed := divisionObserved (reference 0).table
  dsimp only
  intro hspec henter
  let target := divisionStrictSpectralBounds observed χ ∩ S
  have hOpen : IsOpen target := (isOpen_divisionStrictSpectralBounds observed χ).inter hS
  obtain ⟨z, hz, hzline⟩ := divisionReached_line_mem_of_reflected_window (S := target)
    href hp hperiod hbatch hline phases final hreg scale hscale (by
      intro curve h0 hder
      have hcoord := hasDerivWithinAt_pi.mp hder
      exact (eventually_division_strictSpectralBounds_of_exact_inward χ observed hcoord
        (by simpa only [h0] using hspec)).and (henter h0 hcoord))
  have hzreach : z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
    simpa only [one_smul] using hzline 1
  obtain ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hmem⟩ :=
    divisionContinuation_limit_mem_of_closure_reached hOpen ⟨z, hz, hzreach⟩
  have htable := (divisionContinuation_sampler_independent hrun href 0).2.1
  exact ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, htable.symm ▸ hmem.1, hmem.2⟩

/-- The true spectral slopes and the tied native logit gaps give both
unit budgets and a uniform positive margin on the same reflected limit. -/
theorem division_adamW_limit_of_reflected_exact_margin_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phases : List ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (scale : ℝ) (hscale : 0 < scale) (χ : MulChar (ZMod 97) ℂ) :
    let observed := divisionObserved (reference 0).table
    let u := scale • divisionReflectedWindowDirection w p batch phases final
    HasDivisionInwardSpectralBudgets χ observed w u →
    HasDivisionHeldoutMarginOn observed w 0 →
    (∀ cell ∉ observed, ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
      divisionCorrectLogitGap w cell q = 0 → 0 < divisionCorrectLogitGapTangent w u cell q) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  let observed := divisionObserved (reference 0).table
  dsimp only
  intro hspec hweak htied
  obtain ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, _, hpass⟩ :=
    division_adamW_limit_of_reflected_exact_inward href hp hperiod hbatch hline phases final hreg scale hscale χ
      (isOpen_divisionStrictBounds observed χ) hspec (by
        intro curve h0 hcurve
        have hs := eventually_division_strictSpectralBounds_of_exact_inward χ observed hcurve
          (by simpa only [h0] using hspec)
        have hm := eventually_division_margin_of_right_tangents observed hcurve
          (by simpa only [h0] using hweak) (by simpa only [h0] using htied)
        filter_upwards [hs, hm] with t ht hmargin
        exact ⟨ht.1, ht.2, hmargin⟩)
  have htable := (divisionContinuation_sampler_independent hrun href 0).2.1
  exact ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, htable.symm ▸ hpass⟩

/-- The same reflected tangent can use the signed phase and principal
supports, including the zero numerator, with the exact spectral budgets. -/
theorem division_adamW_limit_of_reflected_exact_affine_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phases : List ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (scale : ℝ) (hscale : 0 < scale) (χ : MulChar (ZMod 97) ℂ) :
    let observed := divisionObserved (reference 0).table
    let u := scale • divisionReflectedWindowDirection w p batch phases final
    HasDivisionInwardSpectralBudgets χ observed w u → HasDivisionInwardAffineSupports χ observed w u →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      let observed := divisionObserved (state 0).table
      limit ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed limit ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed limit margin := by
  let observed := divisionObserved (reference 0).table
  dsimp only
  intro hspec haffine
  obtain ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hpass, hrec⟩ :=
    division_adamW_limit_of_reflected_exact_inward href hp hperiod hbatch hline phases final hreg scale hscale χ
      (isOpen_divisionAffineRecovery χ observed) hspec (by
        intro curve h0 hcurve
        exact eventually_divisionAffineRecovery_of_inward χ observed hcurve (by simpa only [h0] using haffine))
  have htable := (divisionContinuation_sampler_independent hrun href 0).2.1
  have hrec' : HasDivisionAffineRecovery χ (divisionObserved (state 0).table) limit := htable.symm ▸ hrec
  exact ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hpass, hrec',
    division_heldoutMargin_of_affine_recovery χ _ limit hrec'⟩

/-- A phase sum inside an open set of inward directions gives the
exact spectral bounds and the specified open recovery region at a
single limit of the original continuation. -/
theorem division_adamW_limit_of_reflected_sum_exact_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phases : List ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (χ : MulChar (ZMod 97) ℂ) {U S : Set (Weights 8 16 4)} (hU : IsOpen U) (hS : IsOpen S)
    (hsum : divisionReflectedMomentSum w p batch phases ∈ U)
    (hspec : ∀ u ∈ U, HasDivisionInwardSpectralBudgets χ (divisionObserved (reference 0).table) w u)
    (henter : ∀ u ∈ U, ∀ {curve : ℝ → Weights 8 16 4}, curve 0 = w →
      (∀ i, HasDerivWithinAt (fun t => curve t i) (u i) (Ioi 0) 0) →
      ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictSpectralBounds (divisionObserved (state 0).table) χ ∧ limit ∈ S := by
  obtain ⟨n, hn⟩ := ((tendsto_divisionReflected_repeatedDirection w p batch phases final).eventually_mem
    (hU.mem_nhds hsum)).exists
  exact division_adamW_limit_of_reflected_exact_inward href hp hperiod hbatch hline
    (List.replicate (n + 1) phases).flatten final hreg _ (by positivity) χ hS
    (hspec _ hn) (henter _ hn)

end Transformer.Rotate90.CapriMicro
