module

public import Transformer.Rotate90.CapriMicro.DivisionControlledRecovery
public import Transformer.Rotate90.CapriMicro.DivisionNuclearSlope

/-!
# Controlled division continuation with exact spectral budgets

Source: `review/flat_spectrum.md`, *Exact spectral tests at a controlled exit*.
The finite window can use the right slopes of the observed error and of the
true completion excess. This keeps the exact spectral tests and the affine
supports on a single continued trajectory.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- The controlled exit can require the two exact spectral budgets and
any open additional recovery region. The right tangent supplies strict
spectral slack for the positive continuation. -/
theorem division_adamW_limit_of_controlled_exact_inward {seed : UInt32}
    {oldRate amp : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState}
    {path : ℝ → ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t))
    (hamp : ∀ j, 0 < amp j) (hinc : ∀ j, amp j < amp (j + 1)) (k : ℕ) (κ τ : ℝ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (χ : MulChar (ZMod 97) ℂ) {S : Set (Weights 8 16 4)} (hS : IsOpen S) :
    let base := path 0 (anchor + 1)
    let center := divisionControlledOffsetCenter s base anchor k κ
    let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
    let u := divisionControlledOffsetVelocity s base anchor k amp batch κ τ
    HasDivisionInwardSpectralBudgets χ (divisionObserved s.table) center u →
    (∀ {curve : ℝ → Weights 8 16 4}, curve 0 = center →
      (∀ i, HasDerivWithinAt (fun δ => curve δ i) (u i) (Ioi 0) 0) →
      ∀ᶠ δ in 𝓝[>] (0 : ℝ), curve δ ∈ S) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      (∀ t, (state t).table = s.table) ∧ Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      w ∈ divisionStrictSpectralBounds (divisionObserved s.table) χ ∧ w ∈ S := by
  dsimp only
  intro hspec henter
  let observed := divisionObserved s.table
  have hOpen := (isOpen_divisionStrictSpectralBounds observed χ).inter hS
  apply division_adamW_limit_of_controlled_inward hs hpositive hpath hamp hinc k κ τ hreg hOpen
  intro curve h0 hcurve
  exact (eventually_division_strictSpectralBounds_of_exact_inward χ observed hcurve
    (by simpa only [h0] using hspec)).and (henter h0 hcurve)

/-- With exact inward spectral tests and signed affine supports, the
controlled exit yields a common positive-rate limit with the two
budgets, the signed comparisons, and the native held-out margin. -/
theorem division_adamW_limit_of_controlled_exact_affine_inward {seed : UInt32}
    {oldRate amp : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState}
    {path : ℝ → ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t))
    (hamp : ∀ j, 0 < amp j) (hinc : ∀ j, amp j < amp (j + 1)) (k : ℕ) (κ τ : ℝ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (χ : MulChar (ZMod 97) ℂ) :
    let base := path 0 (anchor + 1)
    let observed := divisionObserved s.table
    let center := divisionControlledOffsetCenter s base anchor k κ
    let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
    let u := divisionControlledOffsetVelocity s base anchor k amp batch κ τ
    HasDivisionInwardSpectralBudgets χ observed center u →
    HasDivisionInwardAffineSupports χ observed center u →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  let observed := divisionObserved s.table
  dsimp only
  intro hspec haffine
  obtain ⟨rate, state, w, hkeep, hp, hz, hrun, htab, hw, hspecw, hrec⟩ :=
    division_adamW_limit_of_controlled_exact_inward hs hpositive hpath hamp hinc k κ τ hreg χ
      (isOpen_divisionAffineRecovery χ observed) hspec (by
        intro curve h0 hcurve
        exact eventually_divisionAffineRecovery_of_inward χ observed hcurve (by simpa only [h0] using haffine))
  refine ⟨rate, state, w, hkeep, hp, hz, hrun, hw, ?_⟩
  rw [htab 0]
  exact ⟨hspecw, hrec, division_heldoutMargin_of_affine_recovery χ observed w hrec⟩

/-- With exact spectral tests and inward native logit gaps, the
controlled exit gives both unit budgets and the strict native margin
without requiring affine support witnesses. -/
theorem division_adamW_limit_of_controlled_exact_margin_inward {seed : UInt32}
    {oldRate amp : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState}
    {path : ℝ → ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t))
    (hamp : ∀ j, 0 < amp j) (hinc : ∀ j, amp j < amp (j + 1)) (k : ℕ) (κ τ : ℝ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (χ : MulChar (ZMod 97) ℂ) :
    let base := path 0 (anchor + 1)
    let observed := divisionObserved s.table
    let center := divisionControlledOffsetCenter s base anchor k κ
    let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
    let u := divisionControlledOffsetVelocity s base anchor k amp batch κ τ
    HasDivisionInwardSpectralBudgets χ observed center u →
    HasDivisionHeldoutMarginOn observed center 0 →
    (∀ cell ∉ observed, ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
      divisionCorrectLogitGap center cell q = 0 → 0 < divisionCorrectLogitGapTangent center u cell q) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  let observed := divisionObserved s.table
  dsimp only
  intro hspec hweak htied
  obtain ⟨rate, state, w, hkeep, hp, hz, hrun, htab, hw, hmem⟩ :=
    division_adamW_limit_of_controlled_inward hs hpositive hpath hamp hinc k κ τ hreg
      (isOpen_divisionStrictBounds observed χ) (by
        intro curve h0 hcurve
        have hspectral := eventually_division_strictSpectralBounds_of_exact_inward χ observed hcurve
          (by simpa only [h0] using hspec)
        have hmargin := eventually_division_margin_of_right_tangents observed hcurve
          (by simpa only [h0] using hweak) (by simpa only [h0] using htied)
        filter_upwards [hspectral, hmargin] with δ hδspec hδmargin
        exact ⟨hδspec.1, hδspec.2, hδmargin⟩)
  exact ⟨rate, state, w, hkeep, hp, hz, hrun, hw, (htab 0).symm ▸ hmem⟩

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some initial)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights initial.weights (divisionNativeDirection initial 0) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (χ : MulChar (ZMod 97) ℂ) :=
  let amp (j : ℕ) : ℝ := j + 1
  division_adamW_limit_of_controlled_exact_affine_inward (oldRate := fun _ => 1) (anchor := 0)
    hs (fun _ _ => zero_lt_one)
    (fun δ t => (divisionAdamWContinuation_total (divisionControlledWindowRates (fun _ => 1) 0 amp δ) t 17).choose_spec)
    (fun _ => by dsimp [amp]; positivity) (fun j => by dsimp [amp]; push_cast; linarith)
    1 2 (-1) (fun _ _ slot _ => hreg slot) χ

end Transformer.Rotate90.CapriMicro
