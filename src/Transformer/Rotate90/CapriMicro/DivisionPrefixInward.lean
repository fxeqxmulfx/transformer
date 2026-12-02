module

public import Transformer.Rotate90.CapriMicro.DivisionSpectralTangent
public import Transformer.Rotate90.CapriMicro.DivisionFrozenSquareDispersion
public import Transformer.Rotate90.CapriMicro.DivisionAdamWRightPrefix

/-!
# A robust inward direction for the native division continuation

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
For a weight-direction estimate, use coordinate radii to bound the
errors in the two spectral slopes and the held-out gap slopes.
Strict inward inequalities at the active boundaries give a positive
native prefix followed by a convergent positive-rate tail.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Matrix Grokking.FlatSpectrum
open scoped Topology

/-- Choose one positive prefix scale from the right neighborhood, then
keep its three strict budgets with a small convergent native tail. -/
theorem division_adamW_limit_of_eventually_prefix_bounds (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (coeff : ℕ → ℝ) (n : ℕ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    (hpos : ∀ x > 0, ∀ k < n, 0 < divisionAdamWPrefixRate coeff x k)
    (hes : ∀ᶠ x in 𝓝[>] (0 : ℝ), (path x n).weights ∈
      divisionStrictBounds (divisionObserved (divisionAdamWFrozenState 0).table) χ) :
    ∃ scale > 0, ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ k < n, rate k = divisionAdamWPrefixRate coeff scale k) ∧
      (∀ k, 0 < rate k) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ k, divisionAdamWContinuation rate k = some (state k)) ∧
      Tendsto (fun k => (state k).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  let observed := divisionObserved (divisionAdamWFrozenState 0).table
  have hp : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < t := self_mem_nhdsWithin
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨scale, hscale, hmem⟩ := (hp.and hes).exists
  obtain ⟨rate, state, w, hrate, hrun, _, _, hpRate, hlim, hweights, hstrict⟩ :=
    division_adamW_limit_mem_of_reached_open (isOpen_divisionStrictBounds observed χ)
      (hpath scale n) (hpos scale hscale) hmem
  have hstate₀ : state 0 = divisionAdamWFrozenState 0 :=
    Option.some.inj ((hrun 0).symm.trans (divisionAdamWFrozenState_spec 0))
  have hstartTable : (state 0).table = (divisionAdamWFrozenState 0).table :=
    congrArg DivisionAdamWState.table hstate₀
  exact ⟨scale, hscale, rate, state, w, hrate, hpRate, hlim, hrun, hweights,
    hχ, hfive, hstartTable ▸ hstrict⟩

/-- Row-gradient estimates can supply radii for the tangent of the
native prefix with equal coefficients over full epochs. -/
theorem abs_divisionAdamWPrefixVelocity_epochs_sub_le (epochs : ℕ) (hE : 0 < epochs)
    (i : Coordinate 8 16 4) {S cap : ℝ} (hS : 0 < S)
    (hcap : ∀ a, divisionFrozenShortFrequency epochs a ≤ cap / 4656) :
    let count := 10 * epochs
    let R := √S + 1 / 100000000
    let G := divisionFrozenTrainingGradient i
    let V := ((291 + 29 * cap) / 320) * divisionFrozenGradientDeviation i ^ 2
    let v := -((divisionAdamWFrozenState 0).weights i / 100 + G / R)
    |divisionAdamWPrefixVelocity (fun _ => 1 / (10 * (epochs : ℝ))) count i - v| ≤
      ((29 / 320) * (divisionFrozenShortDiscrepancy epochs * divisionFrozenGradientDeviation i) +
        9 * |divisionFrozenMoment 0 i - divisionFrozenMoment count i| / (10 * epochs)) / R +
      (17 / 10) *
        (((49 * |divisionFrozenVarianceResidual S 0 i| +
          (count : ℝ) * (|G ^ 2 - S| + 2 * |G| * √V + V)) /
          ((1 - (49 / 50 : ℝ) ^ 2001) * S) + 10 * (9 / 10 : ℝ) ^ 2001) / count) := by
  dsimp only
  rw [divisionAdamWPrefixVelocity_epochs, sub_neg_eq_add, ← add_assoc]
  exact (divisionFrozenEpochs_velocity_error_le_rms epochs hE i hS).trans
    (add_le_add le_rfl (divisionFrozenNormalizationBudget_le_of_row_variance epochs hE i hS hcap))

/-- Analytic conditions on the starting point and an approximate tangent
suffice for all three strict budgets on the actual AdamW limit. The
matching alignment bounds every completion. A tied gate may stay
closed along the preceding right tangent. -/
theorem division_adamW_limit_of_prefix_inward (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (coeff : ℕ → ℝ) (n : ℕ) (hc : ∀ k < n, 0 ≤ coeff k)
    (hgate : ∀ k < n, 0 < k → divisionBatchReLUPullbacksStableAlongTangent
      (divisionAdamWFrozenState 0).weights (divisionAdamWPrefixVelocity coeff k)
      (divisionAdamWFrozenSample k).2)
    (r : Fin 96 ↪ Token) (hrow : ∀ b, r b ≠ 0) (ρ : ℝ) (hρ : |ρ - 1| ≤ 1 / 100)
    (v e : Weights 8 16 4) (he : ∀ i, |divisionAdamWPrefixVelocity coeff n i - v i| ≤ e i) :
    let w₀ := (divisionAdamWFrozenState 0).weights
    let observed := divisionObserved (divisionAdamWFrozenState 0).table
    let X := divisionFeature χ w₀
    let V := divisionPhaseRightTangent χ w₀ v
    let E := divisionPhaseTangentError χ w₀ e
    (∀ b, (r b, b) ∈ observed) →
    HasDivisionHeldoutMarginOn observed w₀ 0 →
    96 * ρ ≤ divisionMatchingAlignment χ r X →
    frobeniusSq (X - ρ • divisionTargetFeature χ) ≤ 1 / 96 →
    (divisionMatchingAlignment χ r X = 96 * ρ →
      (∑ b, ‖divisionTargetFeature χ (r b) b‖ * E (r b) b) < divisionMatchingAlignment χ r V) →
    (frobeniusSq (X - ρ • divisionTargetFeature χ) = 1 / 96 →
      divisionResidualSqTangent χ ρ X V + (∑ a, ∑ b, 2 * ‖(X - ρ • divisionTargetFeature χ) a b‖ * E a b) < 0) →
    (∀ cell ∉ observed, ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
      divisionCorrectLogitGap w₀ cell q = 0 →
      divisionGapTangentError w₀ e cell q < divisionCorrectLogitGapTangent w₀ v cell q) →
    ∃ scale > 0, ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ k < n, rate k = divisionAdamWPrefixRate coeff scale k) ∧
      (∀ k, 0 < rate k) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ k, divisionAdamWContinuation rate k = some (state k)) ∧
      Tendsto (fun k => (state k).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  dsimp only
  intro hseen hweak ha hf hda hdf hgap
  let w₀ := (divisionAdamWFrozenState 0).weights
  let observed := divisionObserved (divisionAdamWFrozenState 0).table
  let X := divisionFeature χ w₀
  let u := divisionAdamWPrefixVelocity coeff n
  let U := divisionPhaseRightTangent χ w₀ u
  let V := divisionPhaseRightTangent χ w₀ v
  let E := divisionPhaseTangentError χ w₀ e
  have hp : ∀ a b, ‖U a b - V a b‖ ≤ E a b :=
    norm_divisionPhaseRightTangent_sub_le χ w₀ u v e he
  have ha' (h : divisionMatchingAlignment χ r X = 96 * ρ) :
      0 < divisionMatchingAlignment χ r U := by
    have hErr := (abs_le.mp (abs_divisionMatchingAlignment_sub_le χ r U V E hp)).1
    linarith only [hErr, hda h]
  have hf' (h : frobeniusSq (X - ρ • divisionTargetFeature χ) = 1 / 96) :
      divisionResidualSqTangent χ ρ X U < 0 := by
    have hErr := (abs_le.mp (abs_divisionResidualSqTangent_sub_le χ ρ X U V E hp)).2
    linarith only [hErr, hdf h]
  have hg' (cell : Token × Fin 96) (hcell : cell ∉ observed) (q : Token)
      (hq : q ≠ division97Label cell.1 (divisionDenominator cell.2))
      (h : divisionCorrectLogitGap w₀ cell q = 0) :
      0 < divisionCorrectLogitGapTangent w₀ u cell q := by
    have hErr := (abs_le.mp (abs_divisionCorrectLogitGapTangent_sub_le w₀ u v e he cell q)).1
    linarith only [hErr, hgap cell hcell q hq h]
  obtain ⟨path, hpath, hzero, hpos, hd⟩ := divisionAdamW_exists_positive_prefix_right_tangent coeff n hc hgate
  have hes := eventually_division_strictBounds_of_inward χ observed r ρ hseen hrow
    (divisionObserved_card_le _) hρ (weights := fun t => (path t n).weights)
    hd
    (by simpa only [hzero] using hweak) (by simpa only [hzero] using hg')
    (by simpa only [hzero] using ha) (by simpa only [hzero] using hf)
    (by simpa only [hzero] using ha') (by simpa only [hzero] using hf')
  exact division_adamW_limit_of_eventually_prefix_bounds χ hχ hfive coeff n hpath hpos hes

example (i : Coordinate 8 16 4) :=
  abs_divisionAdamWPrefixVelocity_epochs_sub_le 1 (by decide) i (S := 1) zero_lt_one
    (divisionFrozenShortFrequency_le_permutation 1 (by decide))

end Transformer.Rotate90.CapriMicro
