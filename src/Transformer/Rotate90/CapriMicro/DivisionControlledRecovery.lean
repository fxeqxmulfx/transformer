module

public import Transformer.Rotate90.CapriMicro.DivisionControlledOffset
public import Transformer.Rotate90.CapriMicro.DivisionAffineTangent

/-!
# Recovery from a controlled finite AdamW window

Source: `review/flat_spectrum.md`, *Controlled directions at a nonzero exit scale*.
One inward tangent at a chosen exit scale can make the spectral bounds and
signed affine supports strict at the same native checkpoint.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Matrix Grokking.FlatSpectrum
open scoped Topology

/-- If the controlled exit tangent enters an open weight region, the
native finite window and a positive geometric tail yield a limit there. -/
theorem division_adamW_limit_of_controlled_inward {seed : UInt32}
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
    {S : Set (Weights 8 16 4)} (hS : IsOpen S) :
    let base := path 0 (anchor + 1)
    let center := divisionControlledOffsetCenter s base anchor k κ
    let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
    let u := divisionControlledOffsetVelocity s base anchor k amp batch κ τ
    (∀ {curve : ℝ → Weights 8 16 4}, curve 0 = center →
      (∀ i, HasDerivWithinAt (fun δ => curve δ i) (u i) (Ioi 0) 0) →
      ∀ᶠ δ in 𝓝[>] (0 : ℝ), curve δ ∈ S) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      (∀ t, (state t).table = s.table) ∧ Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  let n := anchor + 1 + k + 1
  let base := path 0 (anchor + 1)
  let center := divisionControlledOffsetCenter s base anchor k κ
  let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
  let u := divisionControlledOffsetVelocity s base anchor k amp batch κ τ
  let rates := divisionControlledOffsetRates oldRate anchor k amp κ τ
  choose offset hoffset using fun (δ : ℝ) t => divisionAdamWContinuation_total (rates δ) t seed
  dsimp only
  intro henter
  let curve (δ : ℝ) := if δ = 0 then center else (offset δ n).weights
  have h0 : curve 0 = center := ite_eq_left rfl
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hcurve (i : Coordinate 8 16 4) :
      HasDerivWithinAt (fun δ => curve δ i) (u i) (Ioi 0) 0 := by
    rw [hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _)]
    apply (divisionControlledOffset_weight_response hs hpath hamp k κ τ hoffset hreg i).congr'
    filter_upwards [hpos] with δ hδ
    have he : curve δ = (offset δ n).weights := ite_eq_right hδ.ne'
    simp only [slope_def_field, h0, he, sub_zero]
    rfl
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨δ, hmem, ⟨hpref, hrate⟩, hδ⟩ :=
    ((henter h0 hcurve).and ((divisionControlledOffsetRates_eventually hpositive hamp hinc k κ τ).and hpos)).exists
  have hhit : (offset δ n).weights ∈ S := (show curve δ = (offset δ n).weights from ite_eq_right hδ.ne') ▸ hmem
  obtain ⟨full, hfull, hlink⟩ := divisionContinuation_as_scheduled (hpath 0)
  have hsplit : (offset δ n).table = s.table := by
    rw [(divisionContinuation_sampler_independent (hoffset δ) (hpath 0) n).2.1]
    have he : (path 0 n).table = (path 0 anchor).table := by
      rw [hlink n, hlink anchor]
      exact (scheduledRun_table hfull _).trans (scheduledRun_table hfull _).symm
    exact he.trans (congrArg DivisionAdamWState.table (divisionControlledWindow_anchor hs hpath 0))
  obtain ⟨rate, state, w, hkeep, hrun, _, htable, hp, hzero, hw, htarget⟩ :=
    division_adamW_limit_mem_of_reached_open hS (hoffset δ n) (fun t _ => hrate t) hhit
  exact ⟨rate, state, w, fun t ht => (hkeep t (by dsimp [n]; omega)).trans (hpref t ht),
    hp, hzero, hrun, fun t => (htable t).trans hsplit, hw, htarget⟩

/-- If the controlled nonzero-scale exit points inward for both spectral
tests and all active signed supports, there is a native positive
continuation to a common limit with both budgets and the held-out
affine recovery and logit margin. -/
theorem division_adamW_limit_of_controlled_affine_inward {seed : UInt32}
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
    (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token) (ρ : ℝ)
    (hrow : ∀ b, r b ≠ 0) (hρ : |ρ - 1| ≤ 1 / 100) :
    let base := path 0 (anchor + 1)
    let observed := divisionObserved s.table
    let center := divisionControlledOffsetCenter s base anchor k κ
    let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
    let u := divisionControlledOffsetVelocity s base anchor k amp batch κ τ
    let X := divisionFeature χ center
    let U := divisionPhaseRightTangent χ center u
    (∀ b, (r b, b) ∈ observed) →
    96 * ρ ≤ divisionMatchingAlignment χ r X →
    frobeniusSq (X - ρ • divisionTargetFeature χ) ≤ 1 / 96 →
    (divisionMatchingAlignment χ r X = 96 * ρ → 0 < divisionMatchingAlignment χ r U) →
    (frobeniusSq (X - ρ • divisionTargetFeature χ) = 1 / 96 →
      divisionResidualSqTangent χ ρ X U < 0) →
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
  intro hseen ha hf hda hdf haffine
  let S := divisionStrictSpectralBounds observed χ ∩ {w | HasDivisionAffineRecovery χ observed w}
  have hS : IsOpen S :=
    (isOpen_divisionStrictSpectralBounds observed χ).inter (isOpen_divisionAffineRecovery χ observed)
  obtain ⟨rate, state, w, hkeep, hp, hz, hrun, htable, hw, hmem⟩ :=
    division_adamW_limit_of_controlled_inward hs hpositive hpath hamp hinc k κ τ hreg hS (by
      intro curve h0 hcurve
      have hspec := eventually_division_strictSpectralBounds_of_inward χ observed r ρ
        hseen hrow (divisionObserved_card_le _) hρ hcurve
        (by simpa only [h0] using ha) (by simpa only [h0] using hf)
        (by simpa only [h0] using hda) (by simpa only [h0] using hdf)
      have hac := eventually_divisionAffineRecovery_of_inward χ observed hcurve (by simpa only [h0] using haffine)
      exact hspec.and hac)
  refine ⟨rate, state, w, hkeep, hp, hz, hrun, hw, ?_⟩
  rw [htable 0]
  exact ⟨hmem.1, hmem.2, division_heldoutMargin_of_affine_recovery χ observed w hmem.2⟩

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 11 = some initial)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights initial.weights (divisionNativeDirection initial 0) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token) (hrow : ∀ b, r b ≠ 0) :=
  let amp (j : ℕ) : ℝ := j + 1
  division_adamW_limit_of_controlled_affine_inward (oldRate := fun _ => 1) (anchor := 0)
    hs (fun _ _ => zero_lt_one)
    (fun δ t => (divisionAdamWContinuation_total (divisionControlledWindowRates (fun _ => 1) 0 amp δ) t 11).choose_spec)
    (fun _ => by dsimp [amp]; positivity) (fun j => by dsimp [amp]; push_cast; linarith)
    1 2 (-1) (fun _ _ slot _ => hreg slot) χ r 1 hrow (by norm_num)

end Transformer.Rotate90.CapriMicro
