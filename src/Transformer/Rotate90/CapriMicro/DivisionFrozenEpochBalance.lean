module

public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpochGradient
public import Transformer.Rotate90.CapriMicro.DivisionAdamWPrefixTangent

/-!
# Decomposing the native average direction across a frozen epoch

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*,
with the retained scalar AdamW moments. The raw first moment sums to
the unweighted batch gradients plus an endpoint difference. The
short last batch induces an exact difference from the sample-weighted
mean. The second moment and bias correction contribute through the
native denominators, which can be compared with a reference divisor.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Grokking.AdamW

/-- Raw first moment after the indicated number of frozen updates. -/
noncomputable def divisionFrozenMoment (t : ℕ) (i : Coordinate 8 16 4) : ℝ :=
  ((divisionAdamWFrozenState t).optimizer i).moment

/-- The combined bias correction and RMS denominator for update `t+1`. -/
noncomputable def divisionFrozenDenominator (t : ℕ) (i : Coordinate 8 16 4) : ℝ :=
  let out := (divisionAdamWFrozenState (t + 1)).optimizer i
  (1 - (9 / 10 : ℝ) ^ out.clock) *
    (Real.sqrt (out.variance / (1 - (98 / 100 : ℝ) ^ out.clock)) + 1 / 100000000)

private theorem divisionFrozenMoment_succ (t : ℕ) (i : Coordinate 8 16 4) :
    divisionFrozenMoment (t + 1) i =
      (9 / 10) * divisionFrozenMoment t i + (1 - 9 / 10) * divisionAdamWFrozenGradient t i := by
  unfold divisionFrozenMoment
  rw [divisionAdamWFrozenState_succ]
  rfl

theorem divisionAdamWFrozenVelocity_eq_moment_div (t : ℕ) (i : Coordinate 8 16 4) :
    divisionAdamWFrozenVelocity t i =
      -((divisionAdamWFrozenState 0).weights i / 100 + divisionFrozenMoment (t + 1) i /
        divisionFrozenDenominator t i) := by
  unfold divisionFrozenMoment divisionFrozenDenominator
  rw [divisionAdamWFrozenState_succ]
  simp only [divisionAdamWFrozenVelocity, divisionAdamWDirection, divisionAdamWFrozenWeights t,
    divisionAdamWFrozenGradient, scalarNativeStep, nextBufferDirection, div_div]

/-- Summing the raw first moments over a window cancels all interior
boundary terms, with the coefficient `β₁/(1-β₁) = 9`. -/
theorem divisionFrozenWindow_moment_balance (start count : ℕ) (i : Coordinate 8 16 4) :
    (∑ j ∈ range count, divisionFrozenMoment (start + j + 1) i) =
      (∑ j ∈ range count, divisionAdamWFrozenGradient (start + j) i) +
        9 * (divisionFrozenMoment start i - divisionFrozenMoment (start + count) i) := by
  induction count with
  | zero => simp
  | succ count ih =>
    rw [sum_range_succ, sum_range_succ, ih, ← Nat.add_assoc start count 1]
    linarith only [divisionFrozenMoment_succ (start + count) i]

/-- Mean gradient of the nine equally sized batches before the final batch. -/
noncomputable def divisionFrozenLongBatchMean (epoch : ℕ) (i : Coordinate 8 16 4) : ℝ :=
  (∑ j ∈ range 9, divisionAdamWFrozenGradient (10 * epoch + j) i) / 9

/-- The unweighted average first moment differs from the true training
mean by short-batch weighting and the retained moment boundary. -/
theorem divisionFrozenEpoch_moment_balance (epoch : ℕ) (i : Coordinate 8 16 4) :
    let start := 10 * epoch
    (∑ j ∈ range 10, divisionFrozenMoment (start + j + 1) i) / 10 =
      divisionFrozenTrainingGradient i +
        (87 / 970) * (divisionAdamWFrozenGradient (start + 9) i - divisionFrozenLongBatchMean epoch i) +
        (9 / 10) * (divisionFrozenMoment start i - divisionFrozenMoment (start + 10) i) := by
  dsimp only
  have hsum := divisionFrozenWindow_moment_balance (10 * epoch) 10 i
  have hsplit : (∑ j ∈ range 10, divisionAdamWFrozenGradient (10 * epoch + j) i) =
      (∑ j ∈ range 9, divisionAdamWFrozenGradient (10 * epoch + j) i) +
        divisionAdamWFrozenGradient (10 * epoch + 9) i := sum_range_succ _ _
  rw [hsplit] at hsum
  unfold divisionFrozenLongBatchMean
  linarith only [hsum, divisionFrozenEpoch_gradient_balance epoch i]

/-- Mean of the ten native weight velocities of one frozen epoch. -/
noncomputable def divisionFrozenEpochVelocity (epoch : ℕ) : Weights 8 16 4 := fun i =>
  (∑ j ∈ range 10, divisionAdamWFrozenVelocity (10 * epoch + j) i) / 10

/-- The native average velocity is the decay term, the mean first
moment divided by a reference divisor, and the adaptive correction. -/
theorem divisionFrozenWindow_velocity_eq_moment (start count : ℕ) (i : Coordinate 8 16 4)
    (hcount : 0 < count) (reference : ℝ) :
    (∑ j ∈ range count, divisionAdamWFrozenVelocity (start + j) i) / (count : ℝ) =
      -((divisionAdamWFrozenState 0).weights i / 100 +
        (∑ j ∈ range count, divisionFrozenMoment (start + j + 1) i) / (count : ℝ) / reference +
        (∑ j ∈ range count, divisionFrozenMoment (start + j + 1) i *
          ((divisionFrozenDenominator (start + j) i)⁻¹ - reference⁻¹)) / (count : ℝ)) := by
  let w := (divisionAdamWFrozenState 0).weights i
  let M (j : ℕ) := divisionFrozenMoment (start + j + 1) i
  let D (j : ℕ) := divisionFrozenDenominator (start + j) i
  have hs : (∑ j ∈ range count, divisionAdamWFrozenVelocity (start + j) i) =
      ∑ j ∈ range count, (-w / 100 - M j / reference - M j * ((D j)⁻¹ - reference⁻¹)) := by
    apply sum_congr rfl
    intro j _
    rw [divisionAdamWFrozenVelocity_eq_moment_div]
    change -(w / 100 + M j / D j) = _
    ring
  rw [hs]
  simp only [sum_sub_distrib, sum_const, card_range, nsmul_eq_mul, ← sum_div]
  have hn : (count : ℝ) ≠ 0 := by exact_mod_cast hcount.ne'
  field_simp [hn]
  ring

example (i : Coordinate 8 16 4) :=
  divisionFrozenWindow_velocity_eq_moment 0 10 i (by decide) 1

/-- The mean native direction is a reference-preconditioned full
gradient plus the exact short-batch, retained-buffer and normalization
corrections, and the native decoupled decay. -/
theorem divisionFrozenEpoch_velocity_balance (epoch : ℕ) (i : Coordinate 8 16 4) (reference : ℝ) :
    let start := 10 * epoch
    divisionFrozenEpochVelocity epoch i + (divisionAdamWFrozenState 0).weights i / 100 +
      divisionFrozenTrainingGradient i / reference =
      -(((87 / 970) * (divisionAdamWFrozenGradient (start + 9) i - divisionFrozenLongBatchMean epoch i) +
        (9 / 10) * (divisionFrozenMoment start i - divisionFrozenMoment (start + 10) i)) / reference +
        (∑ j ∈ range 10, divisionFrozenMoment (start + j + 1) i *
          ((divisionFrozenDenominator (start + j) i)⁻¹ - reference⁻¹)) / 10) := by
  dsimp only
  let w := (divisionAdamWFrozenState 0).weights i
  let G := divisionFrozenTrainingGradient i
  let M (j : ℕ) := divisionFrozenMoment (10 * epoch + j + 1) i
  let D (j : ℕ) := divisionFrozenDenominator (10 * epoch + j) i
  let E := (∑ j ∈ range 10, M j * ((D j)⁻¹ - reference⁻¹)) / 10
  have hv : divisionFrozenEpochVelocity epoch i = -(w / 100 + (∑ j ∈ range 10, M j) / 10 / reference + E) := by
    simpa only [divisionFrozenEpochVelocity, w, M, D, E, Nat.cast_ofNat] using
      divisionFrozenWindow_velocity_eq_moment (10 * epoch) 10 i (by decide) reference
  rw [hv]
  have hm : (∑ j ∈ range 10, M j) / 10 = _ := divisionFrozenEpoch_moment_balance epoch i
  rw [hm]
  change -(w / 100 + _ + E) + w / 100 + G / reference = -(_ + E)
  ring

/-- An absolute bound separates short-batch imbalance, the retained
first-moment boundary and the actual denominator variation. -/
theorem divisionFrozenEpoch_velocity_error_le (epoch : ℕ) (i : Coordinate 8 16 4)
    {reference : ℝ} (hreference : 0 < reference) :
    let start := 10 * epoch
    |divisionFrozenEpochVelocity epoch i + (divisionAdamWFrozenState 0).weights i / 100 +
      divisionFrozenTrainingGradient i / reference| ≤
      ((87 / 970) * |divisionAdamWFrozenGradient (start + 9) i - divisionFrozenLongBatchMean epoch i| +
        (9 / 10) * |divisionFrozenMoment start i - divisionFrozenMoment (start + 10) i|) / reference +
        (∑ j ∈ range 10, |divisionFrozenMoment (start + j + 1) i| *
          |(divisionFrozenDenominator (start + j) i)⁻¹ - reference⁻¹|) / 10 := by
  dsimp only
  rw [divisionFrozenEpoch_velocity_balance, abs_neg]
  refine (abs_add_le ..).trans (add_le_add ?_ ?_)
  · rw [abs_div, abs_of_pos hreference]
    apply div_le_div_of_nonneg_right _ hreference.le
    simpa only [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 87 / 970),
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 9 / 10)] using
      abs_add_le ((87 / 970 : ℝ) *
        (divisionAdamWFrozenGradient (10 * epoch + 9) i - divisionFrozenLongBatchMean epoch i))
        ((9 / 10 : ℝ) * (divisionFrozenMoment (10 * epoch) i - divisionFrozenMoment (10 * epoch + 10) i))
  · rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 10)]
    apply div_le_div_of_nonneg_right _ (by norm_num)
    simp_rw [← abs_mul]
    exact abs_sum_le_sum_abs _ _

/-- Selecting one epoch's ten equal coefficients realizes its mean
velocity in the finite-prefix tangent. Earlier waiting steps still
have positive quadratic rates and enter the native buffers. -/
theorem divisionAdamWPrefixVelocity_epoch (epoch : ℕ) :
    divisionAdamWPrefixVelocity (fun k => if k < 10 * epoch then 0 else 1 / 10) (10 * epoch + 10) =
      divisionFrozenEpochVelocity epoch := by
  funext i
  unfold divisionAdamWPrefixVelocity divisionFrozenEpochVelocity
  rw [sum_range_add]
  have hfirst : (∑ k ∈ range (10 * epoch),
      (if k < 10 * epoch then (0 : ℝ) else 1 / 10) * divisionAdamWFrozenVelocity k i) = 0 := by
    apply sum_eq_zero
    intro k hk
    rw [ite_eq_left (mem_range.mp hk), zero_mul]
  rw [hfirst, zero_add]
  simp only [show ∀ j : ℕ, ¬ 10 * epoch + j < 10 * epoch from fun j => by omega,
    ite_false, ← mul_sum, div_eq_mul_inv, one_mul]
  ring

example (i : Coordinate 8 16 4) := divisionFrozenEpoch_velocity_balance 0 i 1
example (i : Coordinate 8 16 4) := divisionFrozenEpoch_velocity_error_le 0 i (reference := 1) zero_lt_one

end Transformer.Rotate90.CapriMicro
