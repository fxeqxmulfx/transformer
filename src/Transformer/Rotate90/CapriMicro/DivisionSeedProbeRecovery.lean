module

public import Transformer.Rotate90.CapriMicro.DivisionTangentRecovery
public import Transformer.Rotate90.CapriMicro.DivisionZeroObservedPhase
public import Transformer.Rotate90.CapriMicro.DivisionRecoveryRadius
public import Transformer.Rotate90.CapriMicro.DivisionWeightedCompletion

/-!
# A split-based test for signed recovery on the native continuation

Source: `review/flat_spectrum.md`, *From the observed block to every nonzero answer*.
The regular certificate controls all nonzero phase errors from two
matrix bounds. The observed zero phase anchors the zero-numerator test,
whose remaining input includes the nonzero-answer mass.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Matrix
open scoped Topology
open Grokking.FlatSpectrum

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

private theorem nonzero_succ_residue (a : Fin 96) : (a.succ.val : ZMod 97) ≠ 0 := by
  intro h
  have hv := congrArg ZMod.val h
  rw [ZMod.val_natCast_of_lt a.succ.isLt, ZMod.val_zero] at hv
  exact Fin.succ_ne_zero a (Fin.ext hv)

/-- A reached checkpoint passing the split-based nonzero phase test and
the anchored zero test admits an exact positive-rate continuation with
both strict budgets, signed recovery, and a positive native margin. -/
theorem division_adamW_limit_of_reached_split_probe_bounds {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {rates : ℕ → ℝ} {n : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWContinuation rates n seed = some s) (hr : ∀ t < n, 0 < rates t)
    (χ : MulChar (ZMod 97) ℂ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {ρ η ν : ℝ} (hρ : 0 ≤ ρ) (hρ' : ρ < 1) (hη : η < 1) :
    let observed := divisionObserved s.table
    let X := divisionFeature χ s.weights
    let M := divisionFeature 1 s.weights
    let P := 1 - meanProj (Fin 96)
    (∑ cell ∈ observed, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) ≤ ρ ^ 2 →
    (∀ Y : Matrix Token (Fin 96) ℂ, (∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) →
      nuclearNorm X ≤ nuclearNorm Y + η) →
    nuclearNorm (P * divisionPhaseNormalizedNonzeroBlock χ X * P) ≤ ν →
    divisionNonzeroPhaseErrorBound ρ ν < divisionRecoveryRadius →
    (∀ b, ((0 : Token), b) ∉ observed →
      3 * (M 0 b).re + ‖X 0 b - divisionZeroObservedPhaseMean s.table X‖ + ρ / √(32 : ℝ) < 2) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < n, rate t = rates t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let seen := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds seen χ ∧ HasDivisionAffineRecovery χ seen w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn seen w margin := by
  dsimp only
  intro hfit hmin hnormal hin hzero
  let observed := divisionObserved s.table
  let X := divisionFeature χ s.weights
  let M := divisionFeature 1 s.weights
  have hsplit := divisionAdamWContinuation_split hs
  have hspec : s.weights ∈ divisionStrictSpectralBounds observed χ := by
    refine ⟨hfit.trans_lt ?_, ⟨η, hη, hmin⟩⟩
    exact (pow_lt_pow_left₀ hρ' hρ two_ne_zero).trans_eq (one_pow _)
  apply division_adamW_limit_of_reached_affine hs hr χ hspec
  apply division_affineRecovery_of_probe_error χ hfive
  rintro ⟨a, b⟩
  refine Fin.cases ?_ (fun i => ?_) a
  · intro hb
    have hl : division97Label 0 (divisionDenominator b) = 0 := by
      change (0 : ZMod 97) / ((divisionDenominator b).val : ZMod 97) = 0
      exact zero_div _
    dsimp only
    rw [ite_eq_left hl]
    change 3 * (M 0 b).re + ‖X 0 b‖ < 2
    let μ := divisionZeroObservedPhaseMean s.table X
    have hμ : ‖μ‖ ≤ ρ / √(32 : ℝ) :=
      divisionSeed_zeroObservedPhaseMean_norm_le hseed hsplit χ X hρ hfit
    have hphase : ‖X 0 b‖ ≤ ‖X 0 b - μ‖ + ρ / √(32 : ℝ) := by
      calc
        _ = ‖(X 0 b - μ) + μ‖ := by rw [sub_add_cancel]
        _ ≤ ‖X 0 b - μ‖ + ‖μ‖ := norm_add_le _ _
        _ ≤ _ := add_le_add_right hμ _
    linarith only [hphase, hzero b hb]
  · intro _
    have hl : division97Label i.succ (divisionDenominator b) ≠ 0 := by
      change ((i.succ.val : ZMod 97) / (b.succ.val : ZMod 97)) ≠ 0
      exact div_ne_zero (nonzero_succ_residue i) (nonzero_succ_residue b)
    dsimp only
    rw [ite_eq_right hl]
    exact (divisionSeed_nonzeroPhase_error_le hseed hsplit χ X hρ hfit hnormal i b).trans_lt hin

end Transformer.Rotate90.CapriMicro
