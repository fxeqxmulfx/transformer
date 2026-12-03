module

public import Transformer.Rotate90.CapriMicro.GateDifferentiability
public import Transformer.Rotate90.CapriMicro.DivisionWindowAffineRows
public import Transformer.Rotate90.CapriMicro.DivisionWindowMarginRows

/-!
# Native derivative maps on a stable gate branch

Source: `review/flat_spectrum.md`, *Native derivative maps on a stable gate branch*.
The native Fréchet derivative composed with the controlled AdamW tangent
supplies the phase, principal probe, and logit-gap slope rows.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Grokking.FlatSpectrum
open Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope
open scoped Topology

/-- The Fréchet derivative of the native logit table, evaluated
entrywise at one weight vector. -/
noncomputable def divisionLogitDerivative (w : Weights 8 16 4) :
    Weights 8 16 4 →ₗ[ℝ] (Token → Fin 96 → Token → ℝ) :=
  LinearMap.pi fun i => LinearMap.pi fun j => LinearMap.pi fun q =>
    (fderiv ℝ (fun v => CapriNorm.logits v i (divisionDenominator j) q) w).toLinearMap

/-- The native logit map agrees with the one-sided derivative at every
row with stable gates. -/
theorem divisionLogitDerivative_apply (w u : Weights 8 16 4) (i : Token) (j : Fin 96) (q : Token)
    (h : CapriNorm.StableRowGateBranches w i (divisionDenominator j)) :
    divisionLogitDerivative w u i j q = CapriNorm.logitRightTangent w u i (divisionDenominator j) q :=
  CapriNorm.fderiv_logits_apply_of_stableRowGateBranches w u i (divisionDenominator j) q h

/-- Every control gives the same native phase, principal and logit-gap
slopes as the linear maps when the exit rows have stable gates. -/
theorem divisionWindow_stableGateMaps {k : ℕ} (observed : Finset (Token × Fin 96))
    (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4)
    (T : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Weights 8 16 4)
    (h : ∀ (i : Token) (j : Fin 96), CapriNorm.StableRowGateBranches w i (divisionDenominator j))
    (a : DivisionWindowControl k → ℝ) :
    let D := (divisionLogitDerivative w).comp T
    divisionPhaseTangentOfLogitMap χ w D a = Matrix.of (divisionPhaseRightTangent χ w (T a)) ∧
    divisionPhaseTangentOfLogitMap 1 w D a = Matrix.of (divisionPhaseRightTangent 1 w (T a)) ∧
    ∀ p, divisionWindowMarginOfLogitMap observed D a p =
      divisionCorrectLogitGapTangent w (T a) p.val.1 p.val.2 := by
  let D := (divisionLogitDerivative w).comp T
  have hD (i : Token) (j : Fin 96) (q : Token) :
      D a i j q = CapriNorm.logitRightTangent w (T a) i (divisionDenominator j) q :=
    divisionLogitDerivative_apply w (T a) i j q (h i j)
  exact ⟨divisionPhaseTangentOfLogitMap_apply χ w (T a) D a hD,
    divisionPhaseTangentOfLogitMap_apply 1 w (T a) D a hD,
    divisionWindowMarginOfLogitMap_apply observed w (T a) D a hD⟩

/-- In particular, strict realized ReLU signs supply the native maps
throughout the entire space of window controls. -/
theorem divisionWindow_strictGateMaps {k : ℕ} (observed : Finset (Token × Fin 96))
    (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4)
    (T : (DivisionWindowControl k → ℝ) →ₗ[ℝ] Weights 8 16 4)
    (h : ∀ (i : Token) (j : Fin 96) layer neuron,
      CapriNorm.reluPreactivation w i (divisionDenominator j) layer neuron ≠ 0)
    (a : DivisionWindowControl k → ℝ) :
    let D := (divisionLogitDerivative w).comp T
    divisionPhaseTangentOfLogitMap χ w D a = Matrix.of (divisionPhaseRightTangent χ w (T a)) ∧
    divisionPhaseTangentOfLogitMap 1 w D a = Matrix.of (divisionPhaseRightTangent 1 w (T a)) ∧
    ∀ p, divisionWindowMarginOfLogitMap observed D a p =
      divisionCorrectLogitGapTangent w (T a) p.val.1 p.val.2 :=
  divisionWindow_stableGateMaps observed χ w T
    (fun i j => CapriNorm.stableRowGateBranches_of_nonzero w i (divisionDenominator j) (h i j)) a

/-- At a stable exit, the spectral and signed-support rows are
determined by the native differential. Their separation suffices
for the exact positive continuation without selecting gate rows. -/
theorem division_adamW_limit_of_stable_window_rows {seed : UInt32}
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
    (offset : DivisionHeldoutComparison (divisionObserved s.table) → ℝ) :
    let observed := divisionObserved s.table
    let base := reference (anchor + 1)
    let center := divisionControlledOffsetCenter s base anchor k κ
    let X := divisionFeature χ center
    let batch j := (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2
    let T := divisionWindowControlTangentMap s base anchor k batch κ
    let D := (divisionLogitDerivative center).comp T
    let L := divisionPhaseTangentOfLogitMap χ center D
    let L₁ := divisionPhaseTangentOfLogitMap 1 center D
    let rows := divisionWindowSpectralRows χ observed center Z L ∪
      divisionWindowAffineRows χ observed center coeff offset L L₁
    (∀ (i : Token) (j : Fin 96), CapriNorm.StableRowGateBranches center i (divisionDenominator j)) →
    Z ∈ nuclearCompletionDualSet (↑observed : Set (Token × Fin 96)) →
    observedSquaredError observed (divisionTargetFeature χ) X ≤ 1 →
    nuclearNorm X - pairing Z X ≤ 1 →
    (∀ (p : DivisionHeldoutComparison observed) (q : Token),
      let correct := division97Label p.val.1.1 (divisionDenominator p.val.1.2)
      divisionProbeLinear (coeff p).1 (coeff p).2 (divisionProbeCode χ q) + offset p ≤
        if q = correct then 1 else if q = p.val.2 then -1 else 0) →
    (∀ p, 0 ≤ divisionWindowAffineScore χ center p.val.1 (coeff p) (offset p)) →
    Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0} →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  dsimp only
  intro hgate hZ hfit hcap hcode hweak hsep
  let observed := divisionObserved s.table
  let base := reference (anchor + 1)
  let center := divisionControlledOffsetCenter s base anchor k κ
  let batch j := (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2
  let T := divisionWindowControlTangentMap s base anchor k batch κ
  let D := (divisionLogitDerivative center).comp T
  apply division_adamW_limit_of_explicit_window_rows hs hpositive href k κ hreg χ Z coeff offset
    (divisionPhaseTangentOfLogitMap χ center D) (divisionPhaseTangentOfLogitMap 1 center D)
    ∅ isCompact_empty hZ hfit hcap hcode hweak
  · intro a _
    have h := divisionWindow_stableGateMaps observed χ center T hgate a
    exact ⟨h.1, h.2.1⟩
  · simpa only [union_empty] using hsep

/-- For the native-margin goal, stable gates determine both the
spectral and gap rows without an extra gate feasibility test. -/
theorem division_adamW_limit_of_stable_window_margin_rows {seed : UInt32}
    {oldRate : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState} {reference : ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (href : ∀ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor (fun _ => 1) 0) t seed =
      some (reference t)) (k : ℕ) (κ : ℝ)
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (χ : MulChar (ZMod 97) ℂ) (Z : Matrix Token (Fin 96) ℂ) :
    let observed := divisionObserved s.table
    let base := reference (anchor + 1)
    let center := divisionControlledOffsetCenter s base anchor k κ
    let X := divisionFeature χ center
    let batch j := (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2
    let T := divisionWindowControlTangentMap s base anchor k batch κ
    let D := (divisionLogitDerivative center).comp T
    let L := divisionPhaseTangentOfLogitMap χ center D
    let G := divisionWindowMarginOfLogitMap observed D
    let rows := divisionWindowSpectralRows χ observed center Z L ∪ divisionWindowMarginRows observed center G
    (∀ (i : Token) (j : Fin 96), CapriNorm.StableRowGateBranches center i (divisionDenominator j)) →
    Z ∈ nuclearCompletionDualSet (↑observed : Set (Token × Fin 96)) →
    observedSquaredError observed (divisionTargetFeature χ) X ≤ 1 →
    nuclearNorm X - pairing Z X ≤ 1 →
    HasDivisionHeldoutMarginOn observed center 0 →
    Disjoint (convexHull ℝ rows) {x | ∀ j, x j ≤ 0} →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  dsimp only
  intro hgate hZ hfit hcap hmargin hsep
  let observed := divisionObserved s.table
  let base := reference (anchor + 1)
  let center := divisionControlledOffsetCenter s base anchor k κ
  let batch j := (divisionContinuationSample (reference (anchor + 1 + j)) (anchor + 1 + j)).2
  let T := divisionWindowControlTangentMap s base anchor k batch κ
  let D := (divisionLogitDerivative center).comp T
  apply division_adamW_limit_of_explicit_window_margin_rows hs hpositive href k κ hreg χ Z
    (divisionPhaseTangentOfLogitMap χ center D) (divisionWindowMarginOfLogitMap observed D)
    ∅ isCompact_empty hZ hfit hcap hmargin
  · intro a _
    have h := divisionWindow_stableGateMaps observed χ center T hgate a
    exact ⟨h.1, h.2.2⟩
  · simpa only [union_empty] using hsep

end Transformer.Rotate90.CapriMicro
