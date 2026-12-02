module

public import Transformer.Rotate90.CapriMicro.DivisionFrozenVariance
public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpochAverage

/-!
# Bounding the frozen AdamW normalization error

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split* and WD13.
Use a positive reference mean square and compare with its RMS denominator.
The initialized moment coupling bounds the ratio of the first moment to the
actual denominator. This controls the change of reciprocal denominators
without taking a reciprocal of the small numerical epsilon.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Grokking.AdamW

private theorem sqrt_relative_error_le {x S eps : ℝ} (hx : 0 ≤ x) (hS : 0 < S)
    (heps : 0 ≤ eps) : |√x - √S| / (√S + eps) ≤ |x - S| / S := by
  have hr : 0 < √S := Real.sqrt_pos.2 hS
  have hmul : |√x - √S| * √S ≤ |x - S| := by
    calc
      _ ≤ |√x - √S| * (√x + √S) :=
        mul_le_mul_of_nonneg_left (le_add_of_nonneg_left (Real.sqrt_nonneg x)) (abs_nonneg _)
      _ = _ := by
        rw [← abs_of_nonneg (add_nonneg (Real.sqrt_nonneg x) hr.le), ← abs_mul]
        exact congrArg abs (by nlinarith only [Real.sq_sqrt hx, Real.sq_sqrt hS.le] :
          (√x - √S) * (√x + √S) = x - S)
  calc
    _ ≤ |√x - √S| / √S := div_le_div_of_nonneg_left (abs_nonneg _) hr (by linarith)
    _ = (|√x - √S| * √S) / (√S) ^ 2 := by field_simp [hr.ne']
    _ = (|√x - √S| * √S) / S := by rw [Real.sq_sqrt hS.le]
    _ ≤ _ := div_le_div_of_nonneg_right hmul hS.le

/-- Relative denominator error uses the corrected variance residual and
the unaltered first-moment clock at the native update. -/
theorem divisionFrozenDenominator_relative_error_le (t : ℕ) (i : Coordinate 8 16 4)
    {S : ℝ} (hS : 0 < S) :
    let R := √S + 1 / 100000000
    |divisionFrozenDenominator t i - R| / R ≤
      |divisionFrozenVarianceResidual S (t + 1) i| / ((1 - (49 / 50 : ℝ) ^ 2001) * S) +
        (9 / 10 : ℝ) ^ (2001 + t) := by
  dsimp only
  let R := √S + 1 / 100000000
  let v := divisionFrozenVariance (t + 1) i
  let a := (9 / 10 : ℝ) ^ (2001 + t)
  let b := 1 - (49 / 50 : ℝ) ^ (2001 + t)
  let b₀ := 1 - (49 / 50 : ℝ) ^ 2001
  have hR : 0 < R := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (by norm_num)
  have ha : 0 ≤ a := by dsimp only [a]; positivity
  have ha' : a ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have hb₀ : 0 < b₀ := bias_correction_positive _ _ (by norm_num) (by norm_num) (by decide)
  have hb : b₀ ≤ b := by
    apply sub_le_sub_left
    rw [pow_add]
    exact mul_le_of_le_one_right (by positivity) (pow_le_one₀ (by norm_num) (by norm_num))
  have hbp := hb₀.trans_le hb
  have hv : 0 ≤ v := (divisionFrozenOptimizer_invariants (t + 1) i).2.1
  have hD : divisionFrozenDenominator t i - R = (1 - a) * (√(v / b) - √S) - a * R := by
    dsimp only [divisionFrozenDenominator]
    rw [(divisionFrozenOptimizer_invariants (t + 1) i).1,
      show 2000 + (t + 1) = 2001 + t by omega,
      show (98 / 100 : ℝ) = 49 / 50 by norm_num]
    change (1 - a) * (√(v / b) + 1 / 100000000) - R = _
    dsimp only [R]
    generalize a = p
    ring
  have hV : v / b - S = divisionFrozenVarianceResidual S (t + 1) i / b := by
    unfold divisionFrozenVarianceResidual
    rw [show 2000 + (t + 1) = 2001 + t by omega]
    change v / b - S = (v - b * S) / b
    field_simp [hbp.ne']
  rw [hD]
  calc
    _ ≤ ((1 - a) * |√(v / b) - √S| + a * R) / R := by
      exact div_le_div_of_nonneg_right (by
        simpa only [← sub_eq_add_neg, abs_neg, abs_mul, abs_of_nonneg (sub_nonneg.2 ha'),
          abs_of_nonneg ha, abs_of_pos hR] using
          (abs_add_le ((1 - a) * (√(v / b) - √S)) (-(a * R)))) hR.le
    _ ≤ |√(v / b) - √S| / R + a := by
      rw [add_div, mul_div_cancel_right₀ _ hR.ne']
      exact add_le_add (div_le_div_of_nonneg_right
        (mul_le_of_le_one_left (abs_nonneg _) (sub_le_self (1 : ℝ) ha)) hR.le) le_rfl
    _ ≤ |v / b - S| / S + a :=
      add_le_add (sqrt_relative_error_le (eps := 1 / 100000000)
        (div_nonneg hv hbp.le) hS (by norm_num)) le_rfl
    _ ≤ _ := by
      rw [hV, abs_div, abs_of_pos hbp, div_div]
      exact add_le_add (div_le_div_of_nonneg_left (abs_nonneg _) (mul_pos hb₀ hS)
        (mul_le_mul_of_nonneg_right hb hS.le)) le_rfl

private theorem divisionFrozenDenominator_pos (t : ℕ) (i : Coordinate 8 16 4) :
    0 < divisionFrozenDenominator t i := by
  dsimp only [divisionFrozenDenominator]
  rw [(divisionFrozenOptimizer_invariants (t + 1) i).1]
  apply mul_pos (bias_correction_positive _ _ (by norm_num) (by norm_num) (by omega))
  exact add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (by norm_num)

/-- The retained first-moment bound converts relative denominator error
to the adaptive correction with no inverse power of epsilon. -/
theorem divisionFrozenNormalization_step_le (t : ℕ) (i : Coordinate 8 16 4) {S : ℝ} (hS : 0 < S) :
    let R := √S + 1 / 100000000
    |divisionFrozenMoment (t + 1) i| * |(divisionFrozenDenominator t i)⁻¹ - R⁻¹| ≤
      (17 / 10) *
        (|divisionFrozenVarianceResidual S (t + 1) i| / ((1 - (49 / 50 : ℝ) ^ 2001) * S) +
          (9 / 10 : ℝ) ^ (2001 + t)) := by
  dsimp only
  let R := √S + 1 / 100000000
  let D := divisionFrozenDenominator t i
  let m := divisionFrozenMoment (t + 1) i
  have hR : 0 < R := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (by norm_num)
  have hD : 0 < D := divisionFrozenDenominator_pos t i
  calc
    |m| * |D⁻¹ - R⁻¹| = |m / D| * (|D - R| / R) := by
      rw [show D⁻¹ - R⁻¹ = (R - D) / (D * R) by field_simp [hD.ne', hR.ne'],
        abs_div, abs_div, abs_of_pos hD, abs_of_pos (mul_pos hD hR), abs_sub_comm R D]
      field_simp [hD.ne', hR.ne']
    _ ≤ (17 / 10) * (|D - R| / R) :=
      mul_le_mul_of_nonneg_right (divisionFrozenOptimizer_invariants t i).2.2.le
        (div_nonneg (abs_nonneg _) hR.le)
    _ ≤ _ := mul_le_mul_of_nonneg_left (divisionFrozenDenominator_relative_error_le t i hS) (by norm_num)

example (i : Coordinate 8 16 4) := divisionFrozenDenominator_relative_error_le 0 i
  (S := 1) zero_lt_one

example (i : Coordinate 8 16 4) := divisionFrozenNormalization_step_le 0 i (S := 1) zero_lt_one

/-- Mean adaptive correction expressed using only squared frozen batch
gradients, the inherited second moment, and the two retained clocks. -/
noncomputable def divisionFrozenNormalizationBudget (S : ℝ) (count : ℕ) (i : Coordinate 8 16 4) : ℝ :=
  (17 / 10) *
    (((49 * |divisionFrozenVarianceResidual S 0 i| +
        ∑ k ∈ range count, |(divisionAdamWFrozenGradient k i) ^ 2 - S|) /
      ((1 - (49 / 50 : ℝ) ^ 2001) * S) + 10 * (9 / 10 : ℝ) ^ 2001) / count)

/-- The mean normalization correction is bounded by the frozen
squared-gradient deviations and an inherited buffer term of order
`1 / count` for a fixed reference. -/
theorem divisionFrozenNormalization_average_le (count : ℕ) (i : Coordinate 8 16 4)
    {S : ℝ} (hS : 0 < S) :
    let R := √S + 1 / 100000000
    (∑ k ∈ range count, |divisionFrozenMoment (k + 1) i| *
      |(divisionFrozenDenominator k i)⁻¹ - R⁻¹|) / count ≤
      divisionFrozenNormalizationBudget S count i := by
  dsimp only
  let R := √S + 1 / 100000000
  let C := (1 - (49 / 50 : ℝ) ^ 2001) * S
  have hC : 0 < C :=
    mul_pos (bias_correction_positive _ _ (by norm_num) (by norm_num) (by decide)) hS
  have hterm :
      (∑ k ∈ range count, |divisionFrozenMoment (k + 1) i| *
        |(divisionFrozenDenominator k i)⁻¹ - R⁻¹|) ≤
        ∑ k ∈ range count, (17 / 10) * (|divisionFrozenVarianceResidual S (k + 1) i| / C +
          (9 / 10 : ℝ) ^ (2001 + k)) :=
    sum_le_sum fun k _ => divisionFrozenNormalization_step_le k i hS
  change (∑ k ∈ range count, |divisionFrozenMoment (k + 1) i| *
    |(divisionFrozenDenominator k i)⁻¹ - R⁻¹|) / count ≤ _
  refine (div_le_div_of_nonneg_right hterm (Nat.cast_nonneg count)).trans ?_
  rw [← mul_sum, sum_add_distrib, ← sum_div, mul_div_assoc]
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg count)
  apply add_le_add _ (divisionFrozenFirstCorrection_sum_le count)
  apply div_le_div_of_nonneg_right _ hC.le
  exact (le_add_of_nonneg_right (mul_nonneg (by norm_num) (abs_nonneg _))).trans
    (divisionFrozenVarianceResidual_sum_le S count i)

/-- The complete-epoch tangent is close to the reference RMS-preconditioned
training gradient when the short-batch discrepancy and squared-gradient
dispersion are small. Native decoupled decay is included. -/
theorem divisionFrozenEpochs_velocity_error_le_rms (epochs : ℕ) (hE : 0 < epochs)
    (i : Coordinate 8 16 4) {S : ℝ} (hS : 0 < S) :
    let count := 10 * epochs
    let R := √S + 1 / 100000000
    |divisionFrozenEpochsVelocity epochs i + (divisionAdamWFrozenState 0).weights i / 100 +
      divisionFrozenTrainingGradient i / R| ≤
      ((29 / 320) * (divisionFrozenShortDiscrepancy epochs * divisionFrozenGradientDeviation i) +
        9 * |divisionFrozenMoment 0 i - divisionFrozenMoment count i| / (10 * epochs)) / R +
        divisionFrozenNormalizationBudget S count i := by
  dsimp only
  let R := √S + 1 / 100000000
  have hR : 0 < R := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (by norm_num)
  have h := divisionFrozenNormalization_average_le (10 * epochs) i hS
  simp only [Nat.cast_mul, Nat.cast_ofNat] at h
  exact (divisionFrozenEpochs_velocity_error_le epochs hE i hR).trans (add_le_add le_rfl h)

example (i : Coordinate 8 16 4) := divisionFrozenNormalization_average_le 10 i (S := 1) zero_lt_one

example (i : Coordinate 8 16 4) := divisionFrozenEpochs_velocity_error_le_rms 1 (by decide) i
  (S := 1) zero_lt_one

end Transformer.Rotate90.CapriMicro
