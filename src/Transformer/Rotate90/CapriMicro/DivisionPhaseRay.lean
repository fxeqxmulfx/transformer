module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseRate
public import Transformer.Rotate90.CapriMicro.DivisionCenteredContinuation

/-!
# A finite phase-based AdamW continuation criterion

Sources: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*
and *Theorem G for moduli one*. Predict the full phase table along the
first rate using the covariance term. Subtract its error on the
observed matching to obtain a lower bound on the reference scale.
The full-table residual and the held-out score contrasts then suffice
for the actual positive-rate continuation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Matrix Grokking.FlatSpectrum
open CapriNorm.RateExpansion
open scoped Topology

/-- Predict the phase table from the state at update 2,000 and the
right slope of the actual first continuation update. -/
noncomputable def divisionPredictedPhase (χ : MulChar (ZMod 97) ℂ) (rate : ℝ) :
    Matrix Token (Fin 96) ℂ :=
  fun a b => divisionFeature χ (divisionAdamWFrozenState 0).weights a b +
    rate • divisionFrozenPhaseSlope χ 0 a b

/-- A lower estimate of the mean magnitude on the matching. -/
noncomputable def divisionPhaseReferenceScale (χ : MulChar (ZMod 97) ℂ)
    (r : Fin 96 ↪ Token) (rate : ℝ) : ℝ :=
  (∑ b, (‖divisionPredictedPhase χ rate (r b) b‖ -
    rate ^ 2 * divisionFrozenPhaseError χ 0 rate (r b) b)) / 96

/-- The squared residual bound combines the affine prediction and its
absolute entrywise error around the same certified reference scale. -/
noncomputable def divisionPhaseResidualSqUpper (χ : MulChar (ZMod 97) ℂ)
    (r : Fin 96 ↪ Token) (rate : ℝ) : ℝ :=
  let P := divisionPredictedPhase χ rate - divisionPhaseReferenceScale χ r rate • divisionTargetFeature χ
  ∑ a, ∑ b, (‖P a b‖ + rate ^ 2 * divisionFrozenPhaseError χ 0 rate a b) ^ 2

/-- The matching lower bound applies to every completion of the
actual learned observations at the chosen positive rate. -/
theorem divisionPhaseReferenceScale_le_completion (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hseen : ∀ b, (r b, b) ∈ observed)
    {rate : ℝ} (hrate : 0 < rate) (Y : Matrix Token (Fin 96) ℂ)
    (hY : ∀ cell ∈ observed,
      Y cell.1 cell.2 = divisionFeature χ (divisionAdamWFrozenJump 0 rate) cell.1 cell.2) :
    96 * divisionPhaseReferenceScale χ r rate ≤ nuclearNorm Y := by
  let P := divisionPredictedPhase χ rate
  let X := divisionFeature χ (divisionAdamWFrozenJump 0 rate)
  have hentry (b : Fin 96) :
      ‖P (r b) b‖ - rate ^ 2 * divisionFrozenPhaseError χ 0 rate (r b) b ≤ ‖Y (r b) b‖ := by
    have hd : ‖X (r b) b - P (r b) b‖ ≤ rate ^ 2 * divisionFrozenPhaseError χ 0 rate (r b) b :=
      norm_divisionFrozenPhase_error_le χ 0 hrate hrate.le le_rfl (r b) b
    have hn := norm_sub_norm_le (P (r b) b) (X (r b) b)
    rw [norm_sub_rev] at hn
    have hy : ‖Y (r b) b‖ = ‖X (r b) b‖ := congrArg norm (hY (r b, b) (hseen b))
    linarith only [hd, hn, hy]
  have hsum : 96 * divisionPhaseReferenceScale χ r rate =
      ∑ b, (‖P (r b) b‖ - rate ^ 2 * divisionFrozenPhaseError χ 0 rate (r b) b) := by
    unfold divisionPhaseReferenceScale
    ring
  rw [hsum]
  exact (sum_le_sum fun b _ => hentry b).trans
    (matched_norm_sum_le_nuclearNorm r Y)

/-- The actual residual is bounded by the finite predicted residual. -/
theorem divisionFrozenPhase_residualSq_le (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token)
    {rate : ℝ} (hrate : 0 < rate) :
    frobeniusSq (divisionFeature χ (divisionAdamWFrozenJump 0 rate) -
      divisionPhaseReferenceScale χ r rate • divisionTargetFeature χ) ≤ divisionPhaseResidualSqUpper χ r rate := by
  let X := divisionFeature χ (divisionAdamWFrozenJump 0 rate)
  let P := divisionPredictedPhase χ rate
  let K := divisionPhaseReferenceScale χ r rate • divisionTargetFeature χ
  unfold frobeniusSq divisionPhaseResidualSqUpper
  refine sum_le_sum fun a _ => sum_le_sum fun b _ => pow_le_pow_left₀ (norm_nonneg _) ?_ 2
  have h : ‖X a b - P a b‖ ≤ rate ^ 2 * divisionFrozenPhaseError χ 0 rate a b :=
    norm_divisionFrozenPhase_error_le χ 0 hrate hrate.le le_rfl a b
  change ‖X a b - K a b‖ ≤ ‖P a b - K a b‖ + _
  rw [show X a b - K a b = (P a b - K a b) + (X a b - P a b) by ring]
  exact (norm_add_le ..).trans (add_le_add_right h _)

/-- Upper bound on the wrong-minus-correct gap at the first trial rate. -/
noncomputable def divisionFrozenGapUpper (rate : ℝ) (a : Token) (b : Fin 96) (q : Token) : ℝ :=
  let g := divisionFrozenGapExpansion 0 rate a b q
  g.value + rate * g.slope + rate ^ 2 * g.error

theorem divisionFrozenGap_le_upper {rate : ℝ} (hrate : 0 ≤ rate) (a : Token) (b : Fin 96) (q : Token) :
    let z := CapriNorm.logits (divisionAdamWFrozenJump 0 rate) a (divisionDenominator b)
    z q - z (division97Label a (divisionDenominator b)) ≤ divisionFrozenGapUpper rate a b q := by
  have hc := divisionFrozenGapExpansion_contains 0 hrate le_rfl a b q
  have he := (le_abs_self _).trans hc.2
  unfold divisionFrozenGapUpper
  linarith only [he]

/-- Only boundary-state and rate data appear in the sufficient
inequalities. Once they hold the actual trajectory admits a positive,
vanishing-rate continuation satisfying all three strict budgets. -/
theorem division_adamW_limit_of_phasePrediction (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (r : Fin 96 ↪ Token)
    (hseen : ∀ b, (r b, b) ∈ divisionObserved (divisionAdamWFrozenState 0).table)
    {rate margin : ℝ} (hrate : 0 < rate) (hm : 0 < margin)
    (hscale : |divisionPhaseReferenceScale χ r rate - 1| ≤ 1 / 100)
    (hshape : divisionPhaseResidualSqUpper χ r rate < 1 / 96)
    (hg : ∀ cell ∉ divisionObserved (divisionAdamWFrozenState 0).table,
      ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
        divisionFrozenGapUpper rate cell.1 cell.2 q ≤ -margin) :
    ∃ (rates : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      rates 0 = rate ∧ (∀ t, 0 < rates t) ∧ Tendsto rates atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rates t = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  let observed := divisionObserved (divisionAdamWFrozenState 0).table
  let W := divisionAdamWFrozenJump 0 rate
  let X := divisionFeature χ W
  let ρ := divisionPhaseReferenceScale χ r rate
  have hρ : 0 ≤ ρ := by linarith only [hscale, neg_abs_le (ρ - 1)]
  have hF : frobeniusSq (X - ρ • divisionTargetFeature χ) < 1 / 96 :=
    (divisionFrozenPhase_residualSq_le χ r hrate).trans_lt hshape
  have hbudget : √(96 * frobeniusSq (X - ρ • divisionTargetFeature χ)) < 1 :=
    (Real.sqrt_lt' zero_lt_one).mpr (by linarith only [hF])
  have hmargin : HasDivisionHeldoutMarginOn observed W margin := by
    intro cell hcell
    dsimp only
    intro q hq
    have h := (divisionFrozenGap_le_upper hrate.le cell.1 cell.2 q).trans (hg cell hcell q hq)
    change margin ≤ _ - _
    linarith only [h]
  have hstrict : W ∈ divisionStrictBounds observed χ := ⟨
    division_codeError_lt_one_of_scale χ observed X (divisionObserved_card_le _) hscale hF,
    ⟨_, hbudget, fun Y hY => division_nuclearGap_le_of_scale χ X Y hρ
      (divisionPhaseReferenceScale_le_completion χ observed r hseen hrate Y hY)⟩,
    ⟨margin, hm, hmargin⟩⟩
  obtain ⟨rates, state, w, hr₀, hrun, htable, hp, hlim, hw, hb⟩ :=
    division_adamW_limit_mem_of_immediate_jump (isOpen_divisionStrictBounds observed χ) hrate hstrict
  exact ⟨rates, state, w, hr₀, hp, hlim, hrun, hw, hχ, hfive, htable 0 ▸ hb⟩

example (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token) :=
  divisionFrozenPhase_residualSq_le χ r (rate := 1 / 20) (by norm_num)

example := divisionFrozenGap_le_upper (rate := 1 / 20) (by norm_num) 0 1 2

end Transformer.Rotate90.CapriMicro
