module

public import Transformer.Rotate90.CapriMicro.DivisionResidualOdds
public import Transformer.Rotate90.CapriMicro.SoftmaxRelativeThreshold

/-!
# Training code-error tests from a forward prefix

Source: `review/flat_spectrum.md`, *Testing the training budget from
relative odds*. A unit-disk direction bounds the complex code error by
its real projection. The split of the threshold-shifted odds weights
lets a forward prefix certify lower bounds on this projection.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)

/-- The real projection of the difference between the correct phase
and a candidate phase. -/
noncomputable def divisionPhaseErrorWeight (χ : MulChar (ZMod 97) ℂ)
    (direction : ℂ) (correct q : Token) : ℝ :=
  (star direction * ((divisionProbeCode χ correct).1 - (divisionProbeCode χ q).1)).re

private theorem divisionPhaseErrorWeight_self (χ : MulChar (ZMod 97) ℂ)
    (direction : ℂ) (correct : Token) : divisionPhaseErrorWeight χ direction correct correct = 0 := by
  simp [divisionPhaseErrorWeight]

/-- A prefix certifies a lower bound on a real projection of the phase
error. The threshold contributes to the two nonnegative odds weights
with opposite signs on either side of that threshold. -/
def DivisionResidualTrainingThreshold (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) (eps : ℝ) (w : Weights 8 16 4) (cell : Token × Fin 96)
    (direction : ℂ) (threshold : ℝ) : Prop :=
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  let d := divisionPhaseErrorWeight χ direction y
  threshold + divisionResidualOddsUpper first eps w cell.1 b y (fun q => max 0 (threshold - d q)) ≤
    divisionResidualOddsLower first eps w cell.1 b y (fun q => max 0 (d q - threshold))

private theorem divisionPhaseError_projection (χ : MulChar (ZMod 97) ℂ)
    (z : Token → Fin 96 → Token → ℝ) (cell : Token × Fin 96) (direction : ℂ) :
    let y := division97Label cell.1 (divisionDenominator cell.2)
    (star direction * (divisionTargetFeature χ cell.1 cell.2 -
      divisionFeatureOfLogits χ z cell.1 cell.2)).re =
      ∑ q, softmaxValue (z cell.1 cell.2) q * divisionPhaseErrorWeight χ direction y q := by
  let zrow := z cell.1 cell.2
  let y := division97Label cell.1 (divisionDenominator cell.2)
  let p := softmaxValue zrow
  let code (q : Token) := (divisionProbeCode χ q).1
  let error := code y - ∑ q, p q • code q
  have hsum : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← sum_div, div_self (sum_exp_pos zrow y).ne']
  have hdiff : error = ∑ q, p q • (code y - code q) := by
    dsimp only [error]
    simp only [smul_sub, sum_sub_distrib, ← sum_smul, hsum, one_smul]
  change (star direction * error).re = ∑ q, p q * (star direction * (code y - code q)).re
  rw [hdiff, mul_sum, ← Complex.coe_reAddGroupHom, map_sum]
  apply sum_congr rfl
  intro q _
  rw [Complex.coe_reAddGroupHom, Complex.real_smul, mul_left_comm, Complex.re_ofReal_mul]

private theorem phaseError_projection_le_norm {direction error : ℂ} (hd : ‖direction‖ ≤ 1) :
    (star direction * error).re ≤ ‖error‖ := by
  refine (le_abs_self _).trans ((Complex.abs_re_le_norm _).trans ?_)
  rw [norm_mul, Complex.star_def, Complex.norm_conj]
  exact mul_le_of_le_one_left (norm_nonneg _) hd

private theorem phaseError_projection_attains_norm (error : ℂ) :
    ∃ direction : ℂ, ‖direction‖ ≤ 1 ∧ (star direction * error).re = ‖error‖ := by
  by_cases hzero : error = 0
  · exact ⟨0, by simp, by simp [hzero]⟩
  have hp : 0 < ‖error‖ := norm_pos_iff.mpr hzero
  refine ⟨error / (‖error‖ : ℂ), ?_, ?_⟩
  · rw [norm_div, Complex.norm_real, Real.norm_of_nonneg hp.le, div_self hp.ne']
  · rw [star_div₀, Complex.star_def, Complex.conj_ofReal, div_mul_eq_mul_div,
      Complex.conj_mul', Complex.div_ofReal_re, ← Complex.ofReal_pow, Complex.ofReal_re, pow_two,
      mul_div_cancel_right₀ _ hp.ne']

/-- A passing prefix threshold bounds the magnitude of the exact code
error from below, for any label including the zero numerator. -/
theorem division_training_error_ge_residualThreshold (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) {eps : ℝ} (heps : 0 < eps) (w : Weights 8 16 4)
    (cell : Token × Fin 96) {direction : ℂ} (hd : ‖direction‖ ≤ 1) {threshold : ℝ}
    (htest : DivisionResidualTrainingThreshold χ first eps w cell direction threshold) :
    threshold ≤ ‖divisionFeatureOfLogits χ (divisionLogitTable eps w) cell.1 cell.2 -
      divisionTargetFeature χ cell.1 cell.2‖ := by
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  let d := divisionPhaseErrorWeight χ direction y
  let z := capriLogits eps w cell.1 b
  have hl := (divisionResidualOdds_bounds first heps w cell.1 b y (fun q => max 0 (d q - threshold))
    (fun _ _ => le_max_left _ _)).1
  have hu := (divisionResidualOdds_bounds first heps w cell.1 b y (fun q => max 0 (threshold - d q))
    (fun _ _ => le_max_left _ _)).2
  have h := (softmax_contrast_threshold_iff_relative_odds z d y
    (divisionPhaseErrorWeight_self χ direction y) threshold).mpr
    ((add_le_add le_rfl hu).trans (htest.trans hl))
  have hproj : (star direction * (divisionTargetFeature χ cell.1 cell.2 -
      divisionFeatureOfLogits χ (divisionLogitTable eps w) cell.1 cell.2)).re =
      ∑ q, softmaxValue z q * d q :=
    divisionPhaseError_projection χ (divisionLogitTable eps w) cell direction
  rw [norm_sub_rev]
  exact (h.trans_eq hproj.symm).trans (phaseError_projection_le_norm hd)

/-- With all four blocks available, existential choice of projection
recovers the exact threshold on the magnitude of the phase error. -/
theorem division_full_residualThreshold_iff (χ : MulChar (ZMod 97) ℂ)
    {eps : ℝ} (heps : 0 < eps) (w : Weights 8 16 4)
    (cell : Token × Fin 96) (threshold : ℝ) :
    (∃ direction, ‖direction‖ ≤ 1 ∧ DivisionResidualTrainingThreshold χ 4 eps w cell direction threshold) ↔
      threshold ≤ ‖divisionFeatureOfLogits χ (divisionLogitTable eps w) cell.1 cell.2 -
        divisionTargetFeature χ cell.1 cell.2‖ := by
  refine ⟨fun ⟨_, hd, ht⟩ => division_training_error_ge_residualThreshold χ 4 heps w cell hd ht, ?_⟩
  intro h
  let error := divisionTargetFeature χ cell.1 cell.2 -
    divisionFeatureOfLogits χ (divisionLogitTable eps w) cell.1 cell.2
  obtain ⟨direction, hd, heq⟩ := phaseError_projection_attains_norm error
  have hp : threshold ≤ (star direction * error).re := by rwa [heq, norm_sub_rev]
  rw [divisionPhaseError_projection χ (divisionLogitTable eps w) cell direction] at hp
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  let d := divisionPhaseErrorWeight χ direction y
  let z := capriLogits eps w cell.1 b
  have h := (softmax_contrast_threshold_iff_relative_odds z d y
    (divisionPhaseErrorWeight_self χ direction y) threshold).mp hp
  refine ⟨direction, hd, ?_⟩
  change threshold + divisionResidualOddsUpper 4 eps w cell.1 b y (fun q => max 0 (threshold - d q)) ≤
    divisionResidualOddsLower 4 eps w cell.1 b y (fun q => max 0 (d q - threshold))
  have he : divisionResidualOddsLower 4 eps w cell.1 b y (fun q => max 0 (d q - threshold)) =
      divisionResidualOddsUpper 4 eps w cell.1 b y (fun q => max 0 (d q - threshold)) := by
    simp [divisionResidualOddsLower, divisionResidualOddsUpper, residualExponentialLower,
      residualExponentialUpper, divisionResidualRadius]
  rw [he, divisionResidualOddsUpper_full heps w _ _ _ _ (fun _ _ => le_max_left _ _),
    divisionResidualOddsUpper_full heps w _ _ _ _ (fun _ _ => le_max_left _ _)]
  exact h

/-- Lower thresholds on any observed subset add up to a necessary lower
bound on the squared code error used by both division tasks. -/
theorem division_training_sqError_ge_residualThresholds (χ : MulChar (ZMod 97) ℂ)
    (first : ℕ) {eps : ℝ} (heps : 0 < eps) (w : Weights 8 16 4)
    (observed subset : Finset (Token × Fin 96)) (hsub : subset ⊆ observed)
    (threshold : Token × Fin 96 → ℝ) (hnonneg : ∀ cell ∈ subset, 0 ≤ threshold cell)
    (hcert : ∀ cell ∈ subset, ∃ direction, ‖direction‖ ≤ 1 ∧
      DivisionResidualTrainingThreshold χ first eps w cell direction (threshold cell)) :
    let X := divisionFeatureOfLogits χ (divisionLogitTable eps w)
    (∑ cell ∈ subset, threshold cell ^ 2) ≤
      ∑ cell ∈ observed, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2 := by
  refine le_trans ?_ (sum_le_sum_of_subset_of_nonneg hsub (fun _ _ _ => sq_nonneg _))
  apply sum_le_sum
  intro cell hcell
  obtain ⟨direction, hd, ht⟩ := hcert cell hcell
  exact pow_le_pow_left₀ (hnonneg cell hcell)
    (division_training_error_ge_residualThreshold χ first heps w cell hd ht) 2

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :
    ∃ direction, ‖direction‖ ≤ 1 ∧ DivisionResidualTrainingThreshold χ 4 2 w (0, 0) direction 0 :=
  (division_full_residualThreshold_iff χ two_pos w (0, 0) 0).mpr (norm_nonneg _)

end Transformer.Rotate90.CapriMicro
