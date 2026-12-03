module

public import Transformer.Rotate90.CapriMicro.DivisionResidualRecovery
public import Transformer.Rotate90.CapriMicro.DivisionPhaseExponentialBounds
public import Transformer.Rotate90.CapriMicro.DivisionExpandedReachability

/-!
# A continuation criterion from a forward prefix

Source: `review/flat_spectrum.md`, *Testing signed recovery from the tied
rows*. Bounds on the remaining blocks give both strict spectral
budgets and the signed margin. The scale-selected continuation carries
these conditions to one limit of the original native recurrence.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter
open scoped Topology

/-- The residual-ball upper bound on the phase error of a division row. -/
noncomputable def divisionResidualPhaseUpper (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) (eps : ℝ) (w : Weights 8 16 4) (cell : Token × Fin 96) : ℝ :=
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  divisionResidualOddsUpper first eps w cell.1 b y (fun q =>
    ‖(divisionProbeCode χ q).1 - (divisionProbeCode χ y).1‖)

/-- One scalar sufficient bound for both spectral budgets. It uses
the full phase table and one observed matching with nonzero rows. -/
noncomputable def divisionResidualSpectralUpper (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) (eps : ℝ) (w : Weights 8 16 4) (r : Fin 96 ↪ Token) : ℝ :=
  √(96 * ∑ cell : Token × Fin 96, divisionResidualPhaseUpper χ first eps w cell ^ 2) +
    ∑ b, divisionResidualPhaseUpper χ first eps w (r b, b)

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
    divisionLogitTable eps w ∈ divisionStrictRecoveryLogitRegion χ observed := by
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
  have hsq (cell : Token × Fin 96) :
      divisionPhaseExponentialError χ v cell ^ 2 ≤ divisionResidualPhaseUpper χ first eps w cell ^ 2 := by
    apply pow_le_pow_left₀ _ (hE cell)
    exact (norm_nonneg _).trans (divisionFeature_error_le_phaseExponential χ v cell)
  have hspec : divisionExponentialSpectralBound χ r v < 1 := by
    refine lt_of_le_of_lt ?_ hphase
    unfold divisionExponentialSpectralBound divisionResidualSpectralUpper
    exact add_le_add (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left
      (sum_le_sum fun cell _ => hsq cell) (by norm_num))) (sum_le_sum fun b _ => hE (r b, b))
  refine ⟨?_, division_affineLogitRecovery_of_residualOddsUpper χ hfive w first heps observed hsigned⟩
  change divisionFeatureOfLogits χ (divisionLogitTable eps w) ∈ divisionStrictSpectralFeatureBounds observed χ
  rw [ht, divisionFeatureOfLogits_native]
  exact divisionStrictSpectralBounds_of_phaseExponential χ observed r hrow hseen v hspec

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

end Transformer.Rotate90.CapriMicro
