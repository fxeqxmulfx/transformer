module

public import Transformer.Rotate90.CapriMicro.DivisionDirectionalPrefix
public import Transformer.Rotate90.CapriMicro.DivisionPrefixInward

/-!
# Inward directional prefix at opening gates

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The gradient limits selected by the preceding slopes give the native
weight tangent. At active boundaries its signs suffice for all three
strict budgets at a common positive-rate limit.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Matrix Grokking.FlatSpectrum
open scoped Topology

/-- The actual schedule can use the tangent determined by opening as
well as closing ReLUs, followed by a positive convergent tail. -/
theorem division_adamW_limit_of_directional_prefix_inward (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (coeff : ℕ → ℝ) (n : ℕ) (hc : ∀ k < n, 0 ≤ coeff k)
    (hres : ∀ k < n, 0 < k → divisionBatchReLUDirectionsResolved
      (divisionAdamWFrozenState 0).weights (divisionDirectionalPrefix coeff k).velocity
      (divisionAdamWFrozenSample k).2)
    (r : Fin 96 ↪ Token) (hrow : ∀ b, r b ≠ 0) (ρ : ℝ) (hρ : |ρ - 1| ≤ 1 / 100) :
    let w₀ := (divisionAdamWFrozenState 0).weights
    let observed := divisionObserved (divisionAdamWFrozenState 0).table
    let X := divisionFeature χ w₀
    let u := (divisionDirectionalPrefix coeff n).velocity
    let U := divisionPhaseRightTangent χ w₀ u
    (∀ b, (r b, b) ∈ observed) →
    HasDivisionHeldoutMarginOn observed w₀ 0 →
    96 * ρ ≤ divisionMatchingAlignment χ r X →
    frobeniusSq (X - ρ • divisionTargetFeature χ) ≤ 1 / 96 →
    (divisionMatchingAlignment χ r X = 96 * ρ → 0 < divisionMatchingAlignment χ r U) →
    (frobeniusSq (X - ρ • divisionTargetFeature χ) = 1 / 96 →
      divisionResidualSqTangent χ ρ X U < 0) →
    (∀ cell ∉ observed, ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
      divisionCorrectLogitGap w₀ cell q = 0 → 0 < divisionCorrectLogitGapTangent w₀ u cell q) →
    ∃ scale > 0, ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ k < n, rate k = divisionAdamWPrefixRate coeff scale k) ∧
      (∀ k, 0 < rate k) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ k, divisionAdamWContinuation rate k = some (state k)) ∧
      Tendsto (fun k => (state k).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  dsimp only
  intro hseen hweak ha hf hda hdf hgap
  let observed := divisionObserved (divisionAdamWFrozenState 0).table
  obtain ⟨path, hpath, hzero, hpos, hd⟩ := divisionAdamW_exists_directional_prefix coeff n hc hres
  have hes := eventually_division_strictBounds_of_inward χ observed r ρ hseen hrow
    (divisionObserved_card_le _) hρ (weights := fun t => (path t n).weights) hd
    (by simpa only [hzero] using hweak) (by simpa only [hzero] using hgap)
    (by simpa only [hzero] using ha) (by simpa only [hzero] using hf)
    (by simpa only [hzero] using hda) (by simpa only [hzero] using hdf)
  exact division_adamW_limit_of_eventually_prefix_bounds χ hχ hfive coeff n hpath hpos hes

end Transformer.Rotate90.CapriMicro
