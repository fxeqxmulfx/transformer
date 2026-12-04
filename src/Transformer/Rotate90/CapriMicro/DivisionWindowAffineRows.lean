module

public import Transformer.Rotate90.CapriMicro.DivisionWindowSpectralRows

/-!
# Signed support rows at a controlled AdamW exit

Source: `review/flat_spectrum.md`, *Explicit rows for the controlled-exit test*.
Fix one affine support for every held-out comparison. Only the supports with
zero slack require a strict tangent row. Their derivatives measure both the
phase and the principal-character probe.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Matrix Grokking.FlatSpectrum
open Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope
open scoped Topology

/-- The score of the selected affine support on the current phase
and principal-character probes. -/
noncomputable def divisionWindowAffineScore (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) (coeff : ℂ × ℝ) (offset : ℝ) : ℝ :=
  divisionProbeLinear coeff.1 coeff.2 (divisionProbePair χ w cell) + offset

/-- One slope row per selected support with zero slack. The index of a
support includes the correct and wrong classes through its held-out cell. -/
noncomputable def divisionWindowAffineRows {k : ℕ} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (coeff : DivisionHeldoutComparison observed → ℂ × ℝ) (offset : DivisionHeldoutComparison observed → ℝ)
    (L L₁ : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Matrix Token (Fin 96) ℂ) :
    Set (DivisionWindowControl k → ℝ) :=
  range fun (p : {p : DivisionHeldoutComparison observed //
    divisionWindowAffineScore χ w p.val.1 (coeff p) (offset p) = 0}) j =>
      let cell := p.val.val.1
      let c := coeff p.val
      divisionProbeLinear c.1 c.2
        (L (Pi.single j 1) cell.1 cell.2, (L₁ (Pi.single j 1) cell.1 cell.2).re)

theorem isCompact_divisionWindowAffineRows {k : ℕ} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (coeff : DivisionHeldoutComparison observed → ℂ × ℝ) (offset : DivisionHeldoutComparison observed → ℝ)
    (L L₁ : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Matrix Token (Fin 96) ℂ) :
    IsCompact (divisionWindowAffineRows χ observed w coeff offset L L₁) :=
  (finite_range _).isCompact

/-- Weak signed supports with positive active rows point inward for
every competing answer, including comparisons involving zero. -/
theorem divisionWindowAffineRows_inward {k : ℕ} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w u : Weights 8 16 4)
    (coeff : DivisionHeldoutComparison observed → ℂ × ℝ) (offset : DivisionHeldoutComparison observed → ℝ)
    (hcode : ∀ (p : DivisionHeldoutComparison observed) (q : Token),
      let cell := p.val.1
      let correct := division97Label cell.1 (divisionDenominator cell.2)
      divisionProbeLinear (coeff p).1 (coeff p).2 (divisionProbeCode χ q) + offset p ≤
        if q = correct then 1 else if q = p.val.2 then -1 else 0)
    (hweak : ∀ p, 0 ≤ divisionWindowAffineScore χ w p.val.1 (coeff p) (offset p))
    (L L₁ : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Matrix Token (Fin 96) ℂ)
    (a : DivisionWindowControl k → ℝ)
    (hL : L a = Matrix.of (divisionPhaseRightTangent χ w u))
    (hL₁ : L₁ a = Matrix.of (divisionPhaseRightTangent 1 w u))
    (hrows : ∀ x ∈ divisionWindowAffineRows χ observed w coeff offset L L₁, 0 < ∑ j, a j * x j) :
    HasDivisionInwardAffineSupports χ observed w u := by
  intro cell hcell
  dsimp only
  intro wrong hwrong
  let p : DivisionHeldoutComparison observed := ⟨(cell, wrong), hcell, hwrong⟩
  let support := divisionProbeLinear (coeff p).1 (coeff p).2
  refine ⟨(coeff p).1, (coeff p).2, offset p, hcode p, hweak p, ?_⟩
  intro hzero
  let C : (DivisionWindowControl k → ℝ) →ₗ[ℝ] (ℂ × ℝ) :=
    { toFun := fun v => (L v cell.1 cell.2, (L₁ v cell.1 cell.2).re)
      map_add' := fun v v' => by simp [map_add, Complex.add_re, Prod.mk_add_mk]
      map_smul' := fun t v => by
        simp [map_smul, Matrix.smul_apply, Complex.real_smul] }
  let score := support.toLinearMap.comp C
  have hmem : (fun j => score (Pi.single j 1)) ∈ divisionWindowAffineRows χ observed w coeff offset L L₁ :=
    ⟨⟨p, hzero⟩, rfl⟩
  have hs := hrows _ hmem
  rw [← divisionWindowControl_row_apply] at hs
  change 0 < support (L a cell.1 cell.2, (L₁ a cell.1 cell.2).re) at hs
  rw [hL, hL₁] at hs
  exact hs

/-- Separation of the explicit spectral, signed-support and gate rows
gives one positive native continuation with both exact budgets, signed
recovery and the derived uniform margin. -/
theorem division_adamW_limit_of_explicit_window_rows {seed : UInt32}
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
    (coeff : DivisionHeldoutComparison (divisionObserved s.table) → ℂ × ℝ)
    (offset : DivisionHeldoutComparison (divisionObserved s.table) → ℝ)
    (L L₁ : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Matrix Token (Fin 96) ℂ)
    (gates : Set (DivisionWindowControl k → ℝ)) (hgates : IsCompact gates) :
    let observed := divisionObserved s.table
    let base := reference (anchor + 1)
    let center := divisionControlledOffsetCenter s base anchor k κ
    let X := divisionFeature χ center
    let batch j := (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2
    let tangent := divisionWindowControlTangentMap s base anchor k batch κ
    let rows := (divisionWindowSpectralRows χ observed center Z L ∪
      divisionWindowAffineRows χ observed center coeff offset L L₁) ∪ gates
    Z ∈ nuclearCompletionDualSet (↑observed : Set (Token × Fin 96)) →
    observedSquaredError observed (divisionTargetFeature χ) X ≤ 1 →
    nuclearNorm X - pairing Z X ≤ 1 →
    (∀ (p : DivisionHeldoutComparison observed) (q : Token),
      let correct := division97Label p.val.1.1 (divisionDenominator p.val.1.2)
      divisionProbeLinear (coeff p).1 (coeff p).2 (divisionProbeCode χ q) + offset p ≤
        if q = correct then 1 else if q = p.val.2 then -1 else 0) →
    (∀ p, 0 ≤ divisionWindowAffineScore χ center p.val.1 (coeff p) (offset p)) →
    (∀ a : DivisionWindowControl k → ℝ, (∀ x ∈ gates, 0 < ∑ j, a j * x j) →
      L a = Matrix.of (divisionPhaseRightTangent χ center (tangent a)) ∧
      L₁ a = Matrix.of (divisionPhaseRightTangent 1 center (tangent a))) →
    Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0} →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  dsimp only
  intro hZ hfit hcap hcode hweak hlinear hsep
  let observed := divisionObserved s.table
  let center := divisionControlledOffsetCenter s (reference (anchor + 1)) anchor k κ
  have hc := ((isCompact_divisionWindowSpectralRows χ observed center Z L).union
    (isCompact_divisionWindowAffineRows χ observed center coeff offset L L₁)).union hgates
  refine division_adamW_limit_of_window_exact_recovery_test hs hpositive href k κ hreg χ hc hsep ?_
  intro a ha
  obtain ⟨hL, hL₁⟩ := hlinear a (fun x hx => ha x (Or.inr hx))
  exact ⟨divisionWindowSpectralRows_inward χ observed center _ Z hZ L a hL hfit hcap
    (fun x hx => ha x (Or.inl (Or.inl hx))),
    divisionWindowAffineRows_inward χ observed center _ coeff offset hcode hweak L L₁ a hL hL₁
      (fun x hx => ha x (Or.inl (Or.inr hx)))⟩

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  isCompact_divisionWindowAffineRows (k := 1) χ Finset.univ w (fun _ => 0) (fun _ => 0) 0 0

end Transformer.Rotate90.CapriMicro
