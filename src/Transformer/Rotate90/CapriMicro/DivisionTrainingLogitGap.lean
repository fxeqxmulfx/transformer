module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseCompetition

/-!
# Native logit contrast required by the training code budget

Source: `review/flat_spectrum.md`, *Necessary logit contrasts for phase concentration*.
The unit squared-code-error budget forces an average logit contrast
on every nonempty subset of training rows with nonzero answers.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset CapriMini
open Landscape.Neural (sum_exp_pos)

/-- The log partition minus the phase-weighted mean logit at a division row. -/
noncomputable def divisionTrainingLogitGap (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4)
    (cell : Token × Fin 96) : ℝ :=
  let correct := division97Label cell.1 (divisionDenominator cell.2)
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  Real.log (∑ q, Real.exp (z q)) - (∑ q, divisionPhaseLossWeight χ correct q * z q) / 97

/-- A nonzero row's code error bounds the phase-weighted exponential
of its native logit gap. -/
theorem divisionTrainingLogitGap_le_code_error (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (w : Weights 8 16 4) (cell : Token × Fin 96)
    (hc : division97Label cell.1 (divisionDenominator cell.2) ≠ 0) :
    97 * Real.exp (-divisionTrainingLogitGap χ w cell) ≤
      ‖divisionFeature χ w cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ := by
  let correct := division97Label cell.1 (divisionDenominator cell.2)
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let Z := ∑ q, Real.exp (z q)
  let d := divisionPhaseLossWeight χ correct
  let x := (divisionProbePair χ w cell).1
  let u := (divisionProbeCode χ correct).1
  have hu : ‖u‖ = 1 := divisionProbeCode_nonzero_norm χ hc
  have hZ : 0 < Z := sum_exp_pos z correct
  have hj := exp_normalized_weighted_mean_le univ d z
    (by norm_num : (0 : ℝ) < 97) (fun q _ => divisionPhaseLossWeight_nonneg χ correct q)
    (divisionPhaseLossWeight_sum χ hχ correct)
  have halign : star u * u = 1 := by
    rw [Complex.star_def, Complex.conj_mul', hu]
    norm_num
  have herr : 1 - (star u * x).re ≤ ‖x - u‖ := by
    have heq : (star u * (u - x)).re = 1 - (star u * x).re := by
      rw [mul_sub, Complex.sub_re, halign, Complex.one_re]
    rw [← heq]
    calc
      _ ≤ |(star u * (u - x)).re| := le_abs_self _
      _ ≤ ‖star u * (u - x)‖ := Complex.abs_re_le_norm _
      _ = ‖x - u‖ := by rw [norm_mul, Complex.star_def, Complex.norm_conj, hu, one_mul, norm_sub_rev]
  change 97 * Real.exp (-divisionTrainingLogitGap χ w cell) ≤ ‖x - u‖
  calc
    _ = 97 * Real.exp ((∑ q, d q * z q) / 97) / Z := by
      change 97 * Real.exp (-(Real.log Z - (∑ q, d q * z q) / 97)) = _
      rw [neg_sub, Real.exp_sub, Real.exp_log hZ, mul_div_assoc]
    _ ≤ (∑ q, d q * Real.exp (z q)) / Z := by
      apply div_le_div_of_nonneg_right _ hZ.le
      linarith only [hj]
    _ = ∑ q, softmaxValue z q * d q := by
      rw [sum_div]
      apply sum_congr rfl
      intro q _
      simp only [softmaxValue, Z, div_mul_eq_mul_div, mul_comm (d q)]
    _ = 1 - (star u * x).re := (divisionPhaseLoss_expectation χ correct w cell).symm
    _ ≤ _ := herr

/-- A unit squared code-error budget across observed rows lower-bounds the
average native logit gap on every nonempty subset of nonzero observed rows. -/
theorem division_training_mean_logit_gap (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (w : Weights 8 16 4) (observed rows : Finset (Token × Fin 96)) (hs : rows ⊆ observed)
    (hne : rows.Nonempty)
    (hlabel : ∀ cell ∈ rows, division97Label cell.1 (divisionDenominator cell.2) ≠ 0)
    (hbudget : (∑ cell ∈ observed,
      ‖divisionFeature χ w cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) ≤ 1) :
    Real.log (97 ^ 2 * (rows.card : ℝ)) / 2 ≤
      (∑ cell ∈ rows, divisionTrainingLogitGap χ w cell) / rows.card := by
  let gap := divisionTrainingLogitGap χ w
  let N := (rows.card : ℝ)
  let mean := (∑ cell ∈ rows, gap cell) / N
  have hN : 0 < N := by
    dsimp only [N]
    exact_mod_cast hne.card_pos
  have hsum : (∑ cell ∈ rows, (97 : ℝ) ^ 2 * Real.exp (-2 * gap cell)) ≤ 1 := by
    apply le_trans _ hbudget
    refine le_trans ?_ (sum_le_sum_of_subset_of_nonneg hs (fun _ _ _ => sq_nonneg _))
    apply sum_le_sum
    intro cell hm
    have h := divisionTrainingLogitGap_le_code_error χ hχ w cell (hlabel cell hm)
    calc
      _ = (97 * Real.exp (-gap cell)) ^ 2 := by
        rw [show -2 * gap cell = -gap cell + -gap cell by ring, Real.exp_add]
        ring
      _ ≤ _ := pow_le_pow_left₀ (by positivity) h 2
  have hj := exp_normalized_weighted_mean_le rows (fun _ => 1) (fun cell => -2 * gap cell)
    hN (fun _ _ => zero_le_one) (by simp [N])
  simp only [one_mul, ← mul_sum] at hj
  have hmean : Real.exp (-2 * mean) ≤ 1 / (97 ^ 2 * N) := calc
    _ ≤ (∑ cell ∈ rows, Real.exp (-2 * gap cell)) / N := by
      simpa only [mean, mul_div_assoc] using hj
    _ ≤ (1 / (97 ^ 2 : ℝ)) / N := by
      apply div_le_div_of_nonneg_right _ hN.le
      apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 97 ^ 2)).mpr
      rw [mul_comm, mul_sum]
      exact hsum
    _ = _ := div_div _ _ _
  change Real.log (97 ^ 2 * N) / 2 ≤ mean
  apply (div_le_iff₀ (by norm_num : (0 : ℝ) < 2)).mpr
  rw [mul_comm mean, Real.log_le_iff_le_exp (by positivity : 0 < 97 ^ 2 * N)]
  rw [show -2 * mean = -(2 * mean) by ring, Real.exp_neg, ← one_div,
    div_le_div_iff₀ (Real.exp_pos _) (by positivity : 0 < 97 ^ 2 * N)] at hmean
  simpa only [one_mul] using hmean

example (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) (w : Weights 8 16 4) :=
  divisionTrainingLogitGap_le_code_error χ hχ w (1, 0) (by
      let : Fact (Nat.Prime 97) := ⟨by decide⟩
      change (1 : ZMod 97) / 1 ≠ 0
      rw [div_one]
      decide)

example (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) (w : Weights 8 16 4)
    (hbudget : (∑ cell ∈ ({(1, 0)} : Finset (Token × Fin 96)),
      ‖divisionFeature χ w cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) ≤ 1) :=
  division_training_mean_logit_gap χ hχ w {(1, 0)} {(1, 0)} (Subset.refl _)
    (singleton_nonempty _) (fun cell hcell => by
      rw [mem_singleton.mp hcell]
      let : Fact (Nat.Prime 97) := ⟨by decide⟩
      change (1 : ZMod 97) / 1 ≠ 0
      rw [div_one]
      decide) hbudget

end Transformer.Rotate90.CapriMicro
