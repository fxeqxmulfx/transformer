module

public import Transformer.Rotate90.CapriMicro.DivisionWindowSpectralRows

/-!
# Native logit-gap rows at a controlled AdamW exit

Source: `review/flat_spectrum.md`, *Explicit rows for the controlled-exit test*.
The native-margin goal uses one row for each tied held-out gap.
Its spectral rows use the same supported witness as the signed goal.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Matrix Grokking.FlatSpectrum
open Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope
open scoped Topology

/-- Read each native comparison slope from a single linear logit map. -/
def divisionWindowMarginOfLogitMap {k : ℕ} (observed : Finset (Token × Fin 96))
    (D : (DivisionWindowControl k → ℝ) →ₗ[ℝ] (Token → Fin 96 → Token → ℝ)) :
    (DivisionWindowControl k → ℝ) →ₗ[ℝ] (DivisionHeldoutComparison observed → ℝ) where
  toFun a p :=
    let cell := p.val.1
    let y := division97Label cell.1 (divisionDenominator cell.2)
    D a cell.1 cell.2 y - D a cell.1 cell.2 p.val.2
  map_add' a b := by ext p; simp only [map_add, Pi.add_apply]; ring
  map_smul' t a := by ext p; simp only [map_smul, Pi.smul_apply, RingHom.id_apply, smul_eq_mul]; ring

theorem divisionWindowMarginOfLogitMap_apply {k : ℕ} (observed : Finset (Token × Fin 96))
    (w u : Weights 8 16 4)
    (D : (DivisionWindowControl k → ℝ) →ₗ[ℝ] (Token → Fin 96 → Token → ℝ))
    (a : DivisionWindowControl k → ℝ)
    (hD : ∀ i j q, D a i j q = CapriNorm.logitRightTangent w u i (divisionDenominator j) q)
    (p : DivisionHeldoutComparison observed) :
    divisionWindowMarginOfLogitMap observed D a p = divisionCorrectLogitGapTangent w u p.val.1 p.val.2 := by
  change D a p.val.1.1 p.val.1.2 (division97Label p.val.1.1 (divisionDenominator p.val.1.2)) -
    D a p.val.1.1 p.val.1.2 p.val.2 = _
  rw [hD, hD]
  rfl

/-- A held-out gap with zero slack contributes its linear slope row. -/
noncomputable def divisionWindowMarginRows {k : ℕ} (observed : Finset (Token × Fin 96))
    (w : Weights 8 16 4)
    (G : (DivisionWindowControl k → ℝ) →ₗ[ℝ] (DivisionHeldoutComparison observed → ℝ)) :
    Set (DivisionWindowControl k → ℝ) :=
  range fun (p : {p : DivisionHeldoutComparison observed //
    divisionCorrectLogitGap w p.val.1 p.val.2 = 0}) j => G (Pi.single j 1) p.val

theorem isCompact_divisionWindowMarginRows {k : ℕ} (observed : Finset (Token × Fin 96))
    (w : Weights 8 16 4)
    (G : (DivisionWindowControl k → ℝ) →ₗ[ℝ] (DivisionHeldoutComparison observed → ℝ)) :
    IsCompact (divisionWindowMarginRows observed w G) :=
  (finite_range _).isCompact

/-- Positive margin rows give strictly positive right slopes on all
the tied held-out logit comparisons. -/
theorem divisionWindowMarginRows_inward {k : ℕ} (observed : Finset (Token × Fin 96))
    (w u : Weights 8 16 4)
    (G : (DivisionWindowControl k → ℝ) →ₗ[ℝ] (DivisionHeldoutComparison observed → ℝ))
    (a : DivisionWindowControl k → ℝ)
    (hG : ∀ p, G a p = divisionCorrectLogitGapTangent w u p.val.1 p.val.2)
    (hrows : ∀ x ∈ divisionWindowMarginRows observed w G, 0 < ∑ j, a j * x j) :
    ∀ cell ∉ observed, ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
      divisionCorrectLogitGap w cell q = 0 → 0 < divisionCorrectLogitGapTangent w u cell q := by
  intro cell hcell q hq htied
  let p : DivisionHeldoutComparison observed := ⟨(cell, q), hcell, hq⟩
  let score := (LinearMap.proj p).comp G
  have hmem : (fun j => score (Pi.single j 1)) ∈ divisionWindowMarginRows observed w G :=
    ⟨⟨p, htied⟩, rfl⟩
  have h := hrows _ hmem
  rw [← divisionWindowControl_row_apply] at h
  change 0 < G a p at h
  rw [hG p] at h
  exact h

/-- Separation of the spectral, native-margin and gate rows gives a
single positive continuation limit with both budgets and a positive margin. -/
theorem division_adamW_limit_of_explicit_window_margin_rows {seed : UInt32}
    {oldRate : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState} {reference : ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (href : ∀ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor (fun _ => 1) 0) t seed =
      some (reference t)) (k : ℕ) (κ : ℝ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (χ : MulChar (ZMod 97) ℂ) (Z : Matrix Token (Fin 96) ℂ)
    (L : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Matrix Token (Fin 96) ℂ)
    (G : (DivisionWindowControl k → ℝ) →ₗ[ℝ] (DivisionHeldoutComparison (divisionObserved s.table) → ℝ))
    (gates : Set (DivisionWindowControl k → ℝ)) (hgates : IsCompact gates) :
    let observed := divisionObserved s.table
    let base := reference (anchor + 1)
    let center := divisionControlledOffsetCenter s base anchor k κ
    let X := divisionFeature χ center
    let batch j := (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2
    let tangent := divisionWindowControlTangentMap s base anchor k batch κ
    let rows := (divisionWindowSpectralRows χ observed center Z L ∪
      divisionWindowMarginRows observed center G) ∪ gates
    Z ∈ nuclearCompletionDualSet (↑observed : Set (Token × Fin 96)) →
    observedSquaredError observed (divisionTargetFeature χ) X ≤ 1 →
    nuclearNorm X - pairing Z X ≤ 1 →
    HasDivisionHeldoutMarginOn observed center 0 →
    (∀ a : DivisionWindowControl k → ℝ, (∀ x ∈ gates, 0 < ∑ j, a j * x j) →
      L a = Matrix.of (divisionPhaseRightTangent χ center (tangent a)) ∧
      ∀ p, G a p = divisionCorrectLogitGapTangent center (tangent a) p.val.1 p.val.2) →
    Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0} →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  dsimp only
  intro hZ hfit hcap hmargin hlinear hsep
  let observed := divisionObserved s.table
  let center := divisionControlledOffsetCenter s (reference (anchor + 1)) anchor k κ
  have hc := ((isCompact_divisionWindowSpectralRows χ observed center Z L).union
    (isCompact_divisionWindowMarginRows observed center G)).union hgates
  obtain ⟨rate, state, w, hkeep, hp, hz, hrun, htable, hw, hmem⟩ :=
    division_adamW_limit_of_window_control_test hs hpositive href k κ hreg
      (isOpen_divisionStrictBounds observed χ) hc hsep (by
        intro a ha curve h0 hcurve
        obtain ⟨hL, hG⟩ := hlinear a (fun x hx => ha x (Or.inr hx))
        have hspectral := divisionWindowSpectralRows_inward χ observed center _ Z hZ L a hL hfit hcap
          (fun x hx => ha x (Or.inl (Or.inl hx)))
        have hgap := divisionWindowMarginRows_inward observed center _ G a hG
          (fun x hx => ha x (Or.inl (Or.inr hx)))
        have hevent := eventually_division_strictSpectralBounds_of_exact_inward χ observed hcurve
          (by simpa only [h0] using hspectral)
        have hmarginEvent := eventually_division_margin_of_right_tangents observed hcurve
          (by simpa only [h0] using hmargin) (by simpa only [h0] using hgap)
        filter_upwards [hevent, hmarginEvent] with δ hδ hδmargin
        exact ⟨hδ.1, hδ.2, hδmargin⟩)
  exact ⟨rate, state, w, hkeep, hp, hz, hrun, hw, (htable 0).symm ▸ hmem⟩

example (w : Weights 8 16 4) :=
  isCompact_divisionWindowMarginRows (k := 1) Finset.univ w 0

end Transformer.Rotate90.CapriMicro
