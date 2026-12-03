module

public import Transformer.Rotate90.CapriMicro.DivisionReflectedMixture
public import Transformer.Rotate90.CapriMicro.DivisionInwardDirection

/-!
# Exact recovery from an inward reflected phase sum

Source: `review/flat_spectrum.md`, *Testing the phase sum directly*.
The exact inward tests are open in the tangent. Repeating the selected
phases thus carries their sum into a passing open region of weights.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- When the phase mixture satisfies the inward tests for the two unit
budgets and the native gaps, the exact seeded continuation has a
common limit meeting both budgets and the positive held-out margin. -/
theorem division_adamW_limit_of_reflected_mixture_margin_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    {k : ℕ} (phase : Fin k → ℕ) (a : Fin k → ℝ) (ha : ∀ j, 0 ≤ a j) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (χ : MulChar (ZMod 97) ℂ) :
    let observed := divisionObserved (reference 0).table
    let u := divisionReflectedPhaseMixture w p batch phase a
    HasDivisionInwardSpectralBudgets χ observed w u →
    HasDivisionInwardHeldoutMargin observed w u →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  let observed := divisionObserved (reference 0).table
  let U := {u | HasDivisionInwardSpectralBudgets χ observed w u ∧ HasDivisionInwardHeldoutMargin observed w u}
  dsimp only
  intro hspec hmargin
  have hU : IsOpen U :=
    (isOpen_divisionInwardSpectralBudgets χ observed w).inter (isOpen_divisionInwardHeldoutMargin observed w)
  obtain ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, _, hpass⟩ :=
    division_adamW_limit_of_reflected_mixture_exact_inward (U := U)
      href hp hperiod hbatch hline phase a ha final hreg χ hU (isOpen_divisionStrictBounds observed χ)
      ⟨hspec, hmargin⟩ (fun _ hu => hu.1) (by
        intro u hu curve h0 hcurve
        have hs := eventually_division_strictSpectralBounds_of_exact_inward χ observed hcurve
          (by simpa only [h0] using hu.1)
        have hm := eventually_division_margin_of_right_tangents observed hcurve
          (by simpa only [h0] using hu.2.1) (by simpa only [h0] using hu.2.2)
        filter_upwards [hs, hm] with t ht hmargin
        exact ⟨ht.1, ht.2, hmargin⟩)
  have htable := (divisionContinuation_sampler_independent hrun href 0).2.1
  exact ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, htable.symm ▸ hpass⟩

/-- The phase mixture can instead be tested on the signed phase and
principal-character supports for all held-out comparisons, including
zero, with the same two unit budgets. -/
theorem division_adamW_limit_of_reflected_mixture_affine_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    {k : ℕ} (phase : Fin k → ℕ) (a : Fin k → ℝ) (ha : ∀ j, 0 ≤ a j) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (χ : MulChar (ZMod 97) ℂ) :
    let observed := divisionObserved (reference 0).table
    let u := divisionReflectedPhaseMixture w p batch phase a
    HasDivisionInwardSpectralBudgets χ observed w u →
    HasDivisionInwardAffineSupports χ observed w u →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      let observed := divisionObserved (state 0).table
      limit ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed limit ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed limit margin := by
  let observed := divisionObserved (reference 0).table
  let U := {u | HasDivisionInwardSpectralBudgets χ observed w u ∧ HasDivisionInwardAffineSupports χ observed w u}
  dsimp only
  intro hspec haffine
  have hU : IsOpen U :=
    (isOpen_divisionInwardSpectralBudgets χ observed w).inter (isOpen_divisionInwardAffineSupports χ observed w)
  obtain ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hpass, hrec⟩ :=
    division_adamW_limit_of_reflected_mixture_exact_inward (U := U)
      href hp hperiod hbatch hline phase a ha final hreg χ hU (isOpen_divisionAffineRecovery χ observed)
      ⟨hspec, haffine⟩ (fun _ hu => hu.1) (by
        intro u hu curve h0 hcurve
        exact eventually_divisionAffineRecovery_of_inward χ observed hcurve (by simpa only [h0] using hu.2))
  have htable := (divisionContinuation_sampler_independent hrun href 0).2.1
  have hrec' : HasDivisionAffineRecovery χ (divisionObserved (state 0).table) limit := htable.symm ▸ hrec
  exact ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hpass, hrec',
    division_heldoutMargin_of_affine_recovery χ _ limit hrec'⟩

/-- When the phase sum satisfies the inward tests for the two unit
budgets and the native gaps, the exact seeded continuation has a
common limit meeting both budgets and the positive held-out margin. -/
theorem division_adamW_limit_of_reflected_sum_margin_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phases : List ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (χ : MulChar (ZMod 97) ℂ) :
    let observed := divisionObserved (reference 0).table
    let u := divisionReflectedMomentSum w p batch phases
    HasDivisionInwardSpectralBudgets χ observed w u →
    HasDivisionInwardHeldoutMargin observed w u →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  dsimp only
  intro hspec hmargin
  apply division_adamW_limit_of_reflected_mixture_margin_inward href hp hperiod hbatch hline
    phases.get (fun _ => 1) (fun _ => zero_le_one) final hreg χ
  · simpa only [divisionReflectedPhaseMixture_list] using hspec
  · simpa only [divisionReflectedPhaseMixture_list] using hmargin

/-- The phase sum can instead be tested on the signed phase and
principal-character supports for all held-out comparisons, including
zero, with the same two unit budgets. -/
theorem division_adamW_limit_of_reflected_sum_affine_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (phases : List ℕ) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (χ : MulChar (ZMod 97) ℂ) :
    let observed := divisionObserved (reference 0).table
    let u := divisionReflectedMomentSum w p batch phases
    HasDivisionInwardSpectralBudgets χ observed w u →
    HasDivisionInwardAffineSupports χ observed w u →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      let observed := divisionObserved (state 0).table
      limit ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed limit ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed limit margin := by
  dsimp only
  intro hspec haffine
  apply division_adamW_limit_of_reflected_mixture_affine_inward href hp hperiod hbatch hline
    phases.get (fun _ => 1) (fun _ => zero_le_one) final hreg χ
  · simpa only [divisionReflectedPhaseMixture_list] using hspec
  · simpa only [divisionReflectedPhaseMixture_list] using haffine

end Transformer.Rotate90.CapriMicro
