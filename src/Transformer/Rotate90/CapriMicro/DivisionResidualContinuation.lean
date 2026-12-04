module

public import Transformer.Rotate90.CapriMicro.DivisionResidualRecovery
public import Transformer.Rotate90.CapriMicro.DivisionPhaseExponentialBounds
public import Transformer.Rotate90.CapriMicro.DivisionExpandedReachability
public import Transformer.Rotate90.CapriMicro.DivisionColumnSpectrum
public import Transformer.Rotate90.CapriMicro.DivisionResidualAlignment

/-!
# A continuation criterion from a forward prefix

Source: `review/flat_spectrum.md`, *Testing signed recovery from the tied
rows*. Bounds on the remaining blocks give both strict spectral
budgets and the signed margin. The scale-selected continuation carries
these conditions to one limit of the original native recurrence.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Grokking.FlatSpectrum
open scoped Topology

/-- The residual-ball upper bound on the phase error of a division row. -/
noncomputable def divisionResidualPhaseUpper (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) (eps : ℝ) (w : Weights 8 16 4) (cell : Token × Fin 96) : ℝ :=
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  divisionResidualOddsUpper first eps w cell.1 b y (fun q =>
    ‖(divisionProbeCode χ q).1 - (divisionProbeCode χ y).1‖)

/-- A sufficient bound for both spectral budgets. Use the column lengths
of the phase-error bounds and the signed deficits of one observed matching. -/
noncomputable def divisionResidualSpectralUpper (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) (eps : ℝ) (w : Weights 8 16 4) (r : Fin 96 ↪ Token) : ℝ :=
  columnLengthSum (fun a b => divisionResidualPhaseUpper χ first eps w (a, b)) +
    ∑ b, divisionResidualAlignmentUpper χ first eps w (r b, b)

/-- The columnwise signed estimate is at most the original Frobenius
estimate with absolute phase errors on the matching. -/
theorem divisionResidualSpectralUpper_le_frobenius (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) (eps : ℝ) (w : Weights 8 16 4) (r : Fin 96 ↪ Token) :
    divisionResidualSpectralUpper χ first eps w r ≤
      √(96 * ∑ cell : Token × Fin 96, divisionResidualPhaseUpper χ first eps w cell ^ 2) +
        ∑ b, divisionResidualPhaseUpper χ first eps w (r b, b) := by
  unfold divisionResidualSpectralUpper
  apply add_le_add
  · rw [Fintype.sum_prod_type]
    simpa only [Fintype.card_fin, Nat.cast_ofNat] using
      (columnLengthSum_le_sqrt_card (fun a : Token => fun b : Fin 96 =>
        divisionResidualPhaseUpper χ first eps w (a, b)))
  · exact sum_le_sum fun b _ => division_residualAlignmentUpper_le_distance χ first eps w (r b, b)

private theorem divisionStrictSpectralFeatureBounds_of_residualUpper (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (first : ℕ) {eps : ℝ} (heps : 0 < eps)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) (hseen : ∀ b, (r b, b) ∈ observed)
    (hphase : divisionResidualSpectralUpper χ first eps w r < 1) :
    divisionFeatureOfLogits χ (divisionLogitTable eps w) ∈ divisionStrictSpectralFeatureBounds observed χ := by
  let v : Weights 8 16 4 := fun i => Real.sqrt (CapriMini.epsilon / eps) * w i
  have hz : capriLogits eps w = CapriNorm.logits v := capriLogits_eq_native_scale heps w
  have ht : divisionLogitTable eps w = fun a b => CapriNorm.logits v a (divisionDenominator b) :=
    divisionLogitTable_eq_scaled_native heps w
  have hE (cell : Token × Fin 96) :
      divisionPhaseExponentialError χ v cell ≤ divisionResidualPhaseUpper χ first eps w cell := by
    let b := divisionDenominator cell.2
    let y := division97Label cell.1 b
    have h := (divisionResidualOdds_bounds first heps w cell.1 b y (fun q =>
      ‖(divisionProbeCode χ q).1 - (divisionProbeCode χ y).1‖)
      (fun _ _ => norm_nonneg _)).2
    rw [hz] at h
    exact h
  apply divisionStrictSpectralFeatureBounds_of_columns χ observed r hrow hseen _
    (fun a b => divisionResidualPhaseUpper χ first eps w (a, b))
    (fun b => divisionResidualAlignmentUpper χ first eps w (r b, b))
  · rw [ht, divisionFeatureOfLogits_native]
    intro a b
    exact (divisionFeature_error_le_phaseExponential χ v (a, b)).trans (hE (a, b))
  · exact fun b => division_residualAlignment_le_upper χ first heps w (r b, b) (hrow b)
  · exact hphase

/-- The spectral bound and the signed upper tests after a forward prefix
suffice for the strict recovery region at this epsilon. -/
theorem divisionStrictRecoveryLogitRegion_of_residualUpper (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (first : ℕ) {eps : ℝ} (heps : 0 < eps)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) (hseen : ∀ b, (r b, b) ∈ observed)
    (hphase : divisionResidualSpectralUpper χ first eps w r < 1)
    (hsigned : ∀ cell ∉ observed, let b := divisionDenominator cell.2
      let y := division97Label cell.1 b
      if y = 0 then divisionResidualOddsUpper first eps w cell.1 b y (fun _ => 1) < 1
      else ∀ j, divisionResidualOddsUpper first eps w cell.1 b y (divisionCoordinateOddsWeight χ y j) < 1) :
    divisionLogitTable eps w ∈ divisionStrictRecoveryLogitRegion χ observed :=
  ⟨divisionStrictSpectralFeatureBounds_of_residualUpper χ w first heps observed r hrow hseen hphase,
    division_affineLogitRecovery_of_residualOddsUpper χ hfive w first heps observed hsigned⟩

/-- At a regular large-rate direction, a certificate from a forward
prefix gives the two budgets, signed comparisons and a positive margin
at one limit of that seed's exact positive-rate continuation. -/
theorem division_adamW_limit_of_residualUpper_checkpoint {seed : UInt32} {s : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (first : ℕ) {eps : ℝ} (heps : 0 < eps)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) a b)
    (r : Fin 96 ↪ Token) (hrow : ∀ b, r b ≠ 0)
    (hseen : ∀ b, (r b, b) ∈ divisionObserved s.table)
    (hphase : divisionResidualSpectralUpper χ first eps
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) r < 1)
    (hsigned : let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
      ∀ cell ∉ divisionObserved s.table, let b := divisionDenominator cell.2
        let y := division97Label cell.1 b
        if y = 0 then divisionResidualOddsUpper first eps v cell.1 b y (fun _ => 1) < 1
        else ∀ j, divisionResidualOddsUpper first eps v cell.1 b y (divisionCoordinateOddsWeight χ y j) < 1) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin :=
  division_adamW_limit_of_scaled_large_rate_checkpoint hs χ heps hreg
    (divisionStrictRecoveryLogitRegion_of_residualUpper χ hfive _ first heps _ r hrow hseen hphase hsigned)

/-- At a regular direction of the exact checkpoint, the column bound
and weighted edge comparisons give one native continuation limit
with both spectral budgets and a positive signed margin. -/
theorem division_adamW_limit_of_residualEdgeOddsUpper_checkpoint {seed : UInt32} {s : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (first : ℕ) {eps : ℝ} (heps : 0 < eps)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) a b)
    (r : Fin 96 ↪ Token) (hrow : ∀ b, r b ≠ 0)
    (hseen : ∀ b, (r b, b) ∈ divisionObserved s.table)
    (hphase : divisionResidualSpectralUpper χ first eps
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) r < 1)
    (hsigned : HasDivisionResidualEdgeOddsUpper χ first eps
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) (divisionObserved s.table)) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin :=
  division_adamW_limit_of_scaled_large_rate_checkpoint hs χ heps hreg
    ⟨divisionStrictSpectralFeatureBounds_of_residualUpper χ _ first heps _ r hrow hseen hphase,
      division_affineLogitRecovery_of_residualEdgeOddsUpper χ hχ hfive _ first heps _ hsigned⟩

end Transformer.Rotate90.CapriMicro
