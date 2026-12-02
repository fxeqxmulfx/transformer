module

public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpochBalance

/-!
# The retained second moment at frozen division weights

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split* and WD13.
Use the original initialized native history through update 2000. For a
reference mean square, center the raw buffer by the clock-corrected
reference. The centered buffer obeys the same geometric recursion,
with the centered squared batch gradients as its inputs.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Grokking.AdamW

/-- Raw second moment after the indicated number of frozen updates. -/
noncomputable def divisionFrozenVariance (t : ℕ) (i : Coordinate 8 16 4) : ℝ :=
  ((divisionAdamWFrozenState t).optimizer i).variance

theorem divisionFrozenVariance_succ (t : ℕ) (i : Coordinate 8 16 4) :
    divisionFrozenVariance (t + 1) i =
      (49 / 50) * divisionFrozenVariance t i + (1 - 49 / 50) * (divisionAdamWFrozenGradient t i) ^ 2 := by
  unfold divisionFrozenVariance
  rw [divisionAdamWFrozenState_succ]
  change (98 / 100 : ℝ) * _ + (1 - 98 / 100) * _ = _
  rw [show (98 / 100 : ℝ) = 49 / 50 by norm_num]

/-- The original initialized scalar history fixes the continuation clock,
preserves nonnegative second moments and bounds the actual adaptive direction. -/
theorem divisionFrozenOptimizer_invariants (t : ℕ) (i : Coordinate 8 16 4) :
    ((divisionAdamWFrozenState t).optimizer i).clock = 2000 + t ∧
      0 ≤ divisionFrozenVariance t i ∧
      |divisionFrozenMoment (t + 1) i / divisionFrozenDenominator t i| < 17 / 10 := by
  let tail : ℕ → ℝ := fun _ => 0
  let rate := divisionAdamWExtendedRate tail
  choose path hpath using scheduledRun_total rate
  obtain ⟨hseed, g, hstep⟩ := scheduledRun_scalarHistory hpath i
  let u (n : ℕ) := (path n).optimizer i
  have hu (k : ℕ) : (divisionAdamWFrozenState k).optimizer i = u (2000 + k) := by
    have h : divisionAdamWFrozenState k = path (2000 + k) := Option.some.inj
      ((divisionAdamWFrozenState_spec k).symm.trans ((scheduledRun_tail tail k).symm.trans (hpath _)))
    exact congrArg (fun s : DivisionAdamWState => s.optimizer i) h
  have hzero : (u 0).moment = 0 ∧ (u 0).variance = 0 ∧ (u 0).clock = 0 := by
    simp only [u, hseed, seededScalarState, and_self]
  have hV (n : ℕ) : 0 ≤ (u n).variance := by
    induction n with
    | zero => rw [hzero.2.1]
    | succ n ih =>
      rw [show u (n + 1) = _ from hstep n]
      exact add_nonneg (mul_nonneg (by norm_num) ih) (mul_nonneg (by norm_num) (sq_nonneg _))
  have hc := (scalar_scheduled_path_fields _ _ _ _ rate u g (2000 + t) hstep).2.2
  have hd := scalar_scheduled_original_direction_ceiling _ _ rate u g hstep
    hzero.1 hzero.2.1 hzero.2.2 (by norm_num) (2000 + t)
  refine ⟨?_, ?_, ?_⟩
  · rw [hu, hc, hzero.2.2, zero_add]
  · simpa only [divisionFrozenVariance, hu] using hV (2000 + t)
  · rw [next_buffer_direction_denominator] at hd
    unfold divisionFrozenMoment divisionFrozenDenominator
    rw [hu, ← Nat.add_assoc, show u (2000 + t + 1) = _ from hstep (2000 + t)]
    have hbeta : (98 / 100 : ℝ) = 49 / 50 := by norm_num
    simpa only [hbeta, scalarNativeStep, nextBufferDenominator] using hd

/-- Raw second moment centered at the same bias-corrected reference at
each clock. The initial value retains the variance from step 2000. -/
noncomputable def divisionFrozenVarianceResidual (S : ℝ) (t : ℕ) (i : Coordinate 8 16 4) : ℝ :=
  divisionFrozenVariance t i - (1 - (49 / 50 : ℝ) ^ (2000 + t)) * S

theorem divisionFrozenVarianceResidual_succ (S : ℝ) (t : ℕ) (i : Coordinate 8 16 4) :
    divisionFrozenVarianceResidual S (t + 1) i =
      (49 / 50) * divisionFrozenVarianceResidual S t i +
        (1 - 49 / 50) * ((divisionAdamWFrozenGradient t i) ^ 2 - S) := by
  unfold divisionFrozenVarianceResidual
  rw [divisionFrozenVariance_succ, show (49 / 50 : ℝ) ^ (2000 + (t + 1)) =
    (49 / 50 : ℝ) ^ (2000 + t) * (49 / 50) by
      rw [← Nat.add_assoc]
      exact pow_succ _ _]
  generalize (49 / 50 : ℝ) ^ (2000 + t) = p
  ring

/-- The total second-moment deviation over a finite window is bounded
by the squared-gradient deviations and a single initial buffer term.
The multiplier 49 is the ratio of retained to inserted mass. -/
theorem divisionFrozenVarianceResidual_sum_le (S : ℝ) (count : ℕ) (i : Coordinate 8 16 4) :
    (∑ k ∈ range count, |divisionFrozenVarianceResidual S (k + 1) i|) +
      49 * |divisionFrozenVarianceResidual S count i| ≤
        49 * |divisionFrozenVarianceResidual S 0 i| +
          ∑ k ∈ range count, |(divisionAdamWFrozenGradient k i) ^ 2 - S| := by
  induction count with
  | zero => simp
  | succ n ih =>
    have h : |divisionFrozenVarianceResidual S (n + 1) i| ≤
        (49 / 50) * |divisionFrozenVarianceResidual S n i| +
          (1 - 49 / 50) * |(divisionAdamWFrozenGradient n i) ^ 2 - S| := by
      rw [divisionFrozenVarianceResidual_succ]
      refine (abs_add_le ..).trans_eq ?_
      rw [abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 49 / 50),
        abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 - 49 / 50)]
    rw [sum_range_succ, sum_range_succ]
    linarith only [ih, h]

/-- Upper bound for the sum of first-moment bias factors after update 2000. -/
theorem divisionFrozenFirstCorrection_sum_le (count : ℕ) :
    (∑ k ∈ range count, (9 / 10 : ℝ) ^ (2001 + k)) ≤ 10 * (9 / 10 : ℝ) ^ 2001 := by
  have h (n : ℕ) :
      (∑ k ∈ range n, (9 / 10 : ℝ) ^ k) + 10 * (9 / 10 : ℝ) ^ n = 10 := by
    induction n with
    | zero => simp only [range_zero, sum_empty, zero_add, pow_zero, mul_one]
    | succ n ih =>
      rw [sum_range_succ, pow_succ (9 / 10 : ℝ) n]
      calc
        _ = (∑ k ∈ range n, (9 / 10 : ℝ) ^ k) + 10 * (9 / 10 : ℝ) ^ n := by ring
        _ = _ := ih
  have htail : 0 ≤ 10 * (9 / 10 : ℝ) ^ count := by positivity
  have hsum : (∑ k ∈ range count, (9 / 10 : ℝ) ^ k) ≤ 10 := by linarith only [h count, htail]
  simp only [pow_add, ← mul_sum]
  rw [mul_comm (10 : ℝ)]
  exact mul_le_mul_of_nonneg_left hsum (by positivity)

end Transformer.Rotate90.CapriMicro
