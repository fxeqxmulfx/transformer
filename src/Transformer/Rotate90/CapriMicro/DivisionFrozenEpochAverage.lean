module

public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpochBalance
public import Transformer.Rotate90.CapriMicro.DivisionShortBatchDiscrepancy

/-!
# Averaging several native epochs at frozen division weights

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The short-batch contribution is controlled by a count discrepancy.
The retained first-moment correction telescopes across all epochs.
The native variance and bias correction still enter through each
actual denominator. Equal positive rates have this average velocity
as their first-order direction after scaling the rates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

private theorem divisionFrozenEpoch_gradient_sum (epoch : ℕ) (i : Coordinate 8 16 4) :
    (∑ j ∈ range 10, divisionAdamWFrozenGradient (10 * epoch + j) i) =
      10 * divisionFrozenTrainingGradient i + (29 / 32) *
        (divisionAdamWFrozenGradient (10 * epoch + 9) i - divisionFrozenTrainingGradient i) := by
  rw [sum_range_succ]
  linarith only [divisionFrozenEpoch_gradient_balance epoch i]

private theorem divisionFrozenEpochs_gradient_sum (epochs : ℕ) (i : Coordinate 8 16 4) :
    (∑ k ∈ range (10 * epochs), divisionAdamWFrozenGradient k i) =
      10 * (epochs : ℝ) * divisionFrozenTrainingGradient i + (29 / 32) *
        ((∑ e ∈ range epochs, divisionAdamWFrozenGradient (10 * e + 9) i) -
          epochs * divisionFrozenTrainingGradient i) := by
  induction epochs with
  | zero => simp
  | succ epochs ih =>
    rw [Nat.mul_succ, sum_range_add, ih, divisionFrozenEpoch_gradient_sum, sum_range_succ]
    push_cast
    ring

/-- A complete window of epochs has only one raw moment boundary term.
The remaining bias is exactly the average short-batch gradient error. -/
theorem divisionFrozenEpochs_moment_mean (epochs : ℕ) (hE : 0 < epochs) (i : Coordinate 8 16 4) :
    (∑ k ∈ range (10 * epochs), divisionFrozenMoment (k + 1) i) / (10 * epochs) =
      divisionFrozenTrainingGradient i + (29 / 320) *
        ((∑ e ∈ range epochs, divisionAdamWFrozenGradient (10 * e + 9) i) / epochs -
          divisionFrozenTrainingGradient i) +
        9 * (divisionFrozenMoment 0 i - divisionFrozenMoment (10 * epochs) i) / (10 * epochs) := by
  have hm := divisionFrozenWindow_moment_balance 0 (10 * epochs) i
  simp only [zero_add] at hm
  rw [hm, divisionFrozenEpochs_gradient_sum]
  have hn : (epochs : ℝ) ≠ 0 := by exact_mod_cast hE.ne'
  field_simp [hn]
  ring

/-- The frequency discrepancy bounds the mean first-moment error without
requiring signs from individual short batches. -/
theorem divisionFrozenEpochs_moment_error_le (epochs : ℕ) (hE : 0 < epochs) (i : Coordinate 8 16 4) :
    |(∑ k ∈ range (10 * epochs), divisionFrozenMoment (k + 1) i) / (10 * epochs) -
      divisionFrozenTrainingGradient i| ≤
      (29 / 320) * (divisionFrozenShortDiscrepancy epochs * divisionFrozenGradientDeviation i) +
        9 * |divisionFrozenMoment 0 i - divisionFrozenMoment (10 * epochs) i| / (10 * epochs) := by
  rw [divisionFrozenEpochs_moment_mean epochs hE]
  let B := (∑ e ∈ range epochs, divisionAdamWFrozenGradient (10 * e + 9) i) / (epochs : ℝ) -
    divisionFrozenTrainingGradient i
  let M := divisionFrozenMoment 0 i - divisionFrozenMoment (10 * epochs) i
  let G := divisionFrozenTrainingGradient i
  change |G + (29 / 320) * B + 9 * M / (10 * epochs) - G| ≤ _
  rw [show G + (29 / 320) * B + 9 * M / (10 * epochs) - G =
    (29 / 320) * B + 9 * M / (10 * epochs) by ring]
  refine (abs_add_le ..).trans (add_le_add ?_ ?_)
  · rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 29 / 320)]
    exact mul_le_mul_of_nonneg_left (divisionFrozenShortGradient_bias_le epochs hE i) (by norm_num)
  · rw [abs_div, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 10 * epochs),
      abs_of_pos (by norm_num : (0 : ℝ) < 9)]

/-- Average of the native weight velocities of the indicated complete epochs. -/
noncomputable def divisionFrozenEpochsVelocity (epochs : ℕ) : Weights 8 16 4 := fun i =>
  (∑ k ∈ range (10 * epochs), divisionAdamWFrozenVelocity k i) / (10 * epochs)

/-- Total error relative to the preconditioned training gradient,
including decoupled decay and the actual adaptive denominator variation. -/
theorem divisionFrozenEpochs_velocity_error_le (epochs : ℕ) (hE : 0 < epochs)
    (i : Coordinate 8 16 4) {reference : ℝ} (hreference : 0 < reference) :
    let count := 10 * epochs
    |divisionFrozenEpochsVelocity epochs i + (divisionAdamWFrozenState 0).weights i / 100 +
      divisionFrozenTrainingGradient i / reference| ≤
      ((29 / 320) * (divisionFrozenShortDiscrepancy epochs * divisionFrozenGradientDeviation i) +
        9 * |divisionFrozenMoment 0 i - divisionFrozenMoment count i| / (10 * epochs)) / reference +
        (∑ k ∈ range count, |divisionFrozenMoment (k + 1) i| *
          |(divisionFrozenDenominator k i)⁻¹ - reference⁻¹|) / (10 * epochs) := by
  dsimp only
  let T : ℝ := 10 * epochs
  let A := (∑ k ∈ range (10 * epochs), divisionFrozenMoment (k + 1) i) / T
  let V := (∑ k ∈ range (10 * epochs), divisionFrozenMoment (k + 1) i *
    ((divisionFrozenDenominator k i)⁻¹ - reference⁻¹)) / T
  let G := divisionFrozenTrainingGradient i
  let w := (divisionAdamWFrozenState 0).weights i
  have hT : 0 < T := by dsimp only [T]; positivity
  have hv : divisionFrozenEpochsVelocity epochs i = -(w / 100 + A / reference + V) := by
    simpa only [divisionFrozenEpochsVelocity, w, A, V, T, zero_add, Nat.cast_mul, Nat.cast_ofNat] using
      divisionFrozenWindow_velocity_eq_moment 0 (10 * epochs) i (by omega) reference
  rw [hv]
  change |-(w / 100 + A / reference + V) + w / 100 + G / reference| ≤ _
  rw [show -(w / 100 + A / reference + V) + w / 100 + G / reference =
    -((A - G) / reference + V) by ring, abs_neg]
  refine (abs_add_le ..).trans (add_le_add ?_ ?_)
  · rw [abs_div, abs_of_pos hreference]
    exact div_le_div_of_nonneg_right (divisionFrozenEpochs_moment_error_le epochs hE i) hreference.le
  · unfold V
    rw [abs_div, abs_of_pos hT]
    apply div_le_div_of_nonneg_right _ hT.le
    simp_rw [← abs_mul]
    exact abs_sum_le_sum_abs _ _

/-- Use the mean over complete epochs as a native finite-prefix tangent
by choosing equal coefficients for every step of the window. -/
theorem divisionAdamWPrefixVelocity_epochs (epochs : ℕ) :
    divisionAdamWPrefixVelocity (fun _ => 1 / (10 * (epochs : ℝ))) (10 * epochs) =
      divisionFrozenEpochsVelocity epochs := by
  funext i
  unfold divisionAdamWPrefixVelocity divisionFrozenEpochsVelocity
  rw [← mul_sum]
  ring

example (i : Coordinate 8 16 4) := divisionFrozenEpochs_moment_mean 1 (by decide) i

example (i : Coordinate 8 16 4) := divisionFrozenEpochs_moment_error_le 1 (by decide) i

example (i : Coordinate 8 16 4) := divisionFrozenEpochs_velocity_error_le 970 (by decide) i
  (reference := 1) zero_lt_one

end Transformer.Rotate90.CapriMicro
