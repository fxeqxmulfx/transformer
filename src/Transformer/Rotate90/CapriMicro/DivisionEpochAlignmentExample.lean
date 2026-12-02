module

public import Transformer.Grokking.AdamW.ScalarRecurrence
public import Transformer.Grokking.AdamW.MomentRecurrence

/-!
# The short batch can reverse every scalar direction in an epoch

Source: the AdamW recurrence and the nine batches of 512 followed by
one of 48 in `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
For a scalar prescribed-gradient stream, the long batches have gradient
one and the short batch gradient minus twenty. Its sample-weighted mean
is positive. An actual retained first moment then stays negative at
every step, so every positive combination of the frozen velocities is
nonnegative. This example uses the same batch sizes and betas.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Grokking.AdamW

/-- Batch means in the scalar short-batch example. -/
def shortBatchExampleGradient (k : ℕ) : ℝ :=
  if k % 10 = 9 then -20 else 1

/-- The actual retained buffers of the scalar stream. The initial
buffers result from inserting a gradient of minus twenty once. -/
noncomputable def shortBatchExampleState (k : ℕ) : ScalarState :=
  ⟨0, momentAt (9 / 10) shortBatchExampleGradient (-2) k,
    momentAt (98 / 100) (fun t => shortBatchExampleGradient t ^ 2) 8 k, 1 + k⟩

theorem shortBatchExample_initial :
    shortBatchExampleState 0 = scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000)
      (1 / 100) 0 (seededScalarState 0) (-20) := by
  norm_num [shortBatchExampleState, momentAt, scalarNativeStep, seededScalarState]

theorem shortBatchExample_step (k : ℕ) :
    shortBatchExampleState (k + 1) = scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000)
      (1 / 100) 0 (shortBatchExampleState k) (shortBatchExampleGradient k) := by
  simp only [shortBatchExampleState, momentAt, scalarNativeStep, mul_zero, zero_mul, sub_zero, Nat.add_assoc]

private theorem shortBatchExampleGradient_long (epoch j : ℕ) (hj : j < 9) :
    shortBatchExampleGradient (10 * epoch + j) = 1 := by
  have hmod : (10 * epoch + j) % 10 = j := by omega
  simp only [shortBatchExampleGradient, hmod, ite_eq_right (ne_of_lt hj)]

private theorem shortBatchExampleGradient_short (epoch : ℕ) :
    shortBatchExampleGradient (10 * epoch + 9) = -20 := by
  have hmod : (10 * epoch + 9) % 10 = 9 := by omega
  simp [shortBatchExampleGradient, hmod]

private theorem exampleMoment_long (epoch j : ℕ) (hj : j ≤ 9) :
    (shortBatchExampleState (10 * epoch + j)).moment =
      (9 / 10 : ℝ) ^ j * (shortBatchExampleState (10 * epoch)).moment + (1 - (9 / 10 : ℝ) ^ j) := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [← Nat.add_assoc, shortBatchExample_step, pow_succ]
    change (9 / 10) * (shortBatchExampleState (10 * epoch + j)).moment +
      (1 - 9 / 10) * shortBatchExampleGradient (10 * epoch + j) = _
    rw [ih (by omega), shortBatchExampleGradient_long epoch j (by omega)]
    ring

private theorem exampleMoment_lt_zero_of_epoch_le (epoch j : ℕ) (hj : j ≤ 9)
    (hm : (shortBatchExampleState (10 * epoch)).moment ≤ -2) :
    (shortBatchExampleState (10 * epoch + j)).moment < 0 := by
  rw [exampleMoment_long epoch j hj]
  have hp := pow_le_pow_of_le_one (by norm_num : (0 : ℝ) ≤ 9 / 10) (by norm_num : (9 / 10 : ℝ) ≤ 1) hj
  have hb := mul_le_mul_of_nonneg_left hm
    (pow_nonneg (by norm_num : (0 : ℝ) ≤ 9 / 10) j)
  norm_num at hp
  linarith only [hp, hb]

private theorem exampleMoment_epoch_le (epoch : ℕ) : (shortBatchExampleState (10 * epoch)).moment ≤ -2 := by
  induction epoch with
  | zero => norm_num [shortBatchExampleState, momentAt]
  | succ epoch ih =>
    rw [show 10 * (epoch + 1) = (10 * epoch + 9) + 1 by omega, shortBatchExample_step]
    change (9 / 10) * (shortBatchExampleState (10 * epoch + 9)).moment +
      (1 - 9 / 10) * shortBatchExampleGradient (10 * epoch + 9) ≤ -2
    rw [shortBatchExampleGradient_short]
    linarith only [exampleMoment_lt_zero_of_epoch_le epoch 9 le_rfl ih]

/-- The sample-weighted gradient is positive in each epoch. -/
theorem shortBatchExample_training_mean_pos (epoch : ℕ) :
    0 < (512 * (∑ j ∈ range 9, shortBatchExampleGradient (10 * epoch + j)) +
      48 * shortBatchExampleGradient (10 * epoch + 9)) / 4656 := by
  have hsum : (∑ j ∈ range 9, shortBatchExampleGradient (10 * epoch + j)) = 9 := by
    have h : (∑ j ∈ range 9, shortBatchExampleGradient (10 * epoch + j)) =
        ∑ _ ∈ range 9, (1 : ℝ) :=
      sum_congr rfl fun j hj => shortBatchExampleGradient_long epoch j (mem_range.mp hj)
    simpa using h
  rw [hsum, shortBatchExampleGradient_short]
  norm_num

/-- Every actual adaptive direction consumes a negative first moment,
including the steps whose current gradient is positive. -/
theorem shortBatchExample_direction_neg (k : ℕ) :
    nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000)
      (shortBatchExampleState k).moment (shortBatchExampleState k).variance
      (shortBatchExampleGradient k) (shortBatchExampleState k).clock < 0 := by
  have hn : ∀ t, (shortBatchExampleState t).moment < 0 := by
    intro t
    have ht : t = 10 * (t / 10) + t % 10 := (Nat.div_add_mod t 10).symm
    rw [ht]
    exact exampleMoment_lt_zero_of_epoch_le (t / 10) (t % 10) (by omega) (exampleMoment_epoch_le _)
  have hb := bias_correction_positive (9 / 10) ((shortBatchExampleState k).clock + 1)
    (by norm_num) (by norm_num) (by omega)
  have hm := hn (k + 1)
  rw [shortBatchExample_step] at hm
  unfold nextBufferDirection
  exact div_neg_of_neg_of_pos (div_neg_of_neg_of_pos hm hb)
    (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (by norm_num))

/-- With frozen parameter zero, decay vanishes. Any positive combination
of the native weight velocities has the opposite sign to descent
on the positive sample-weighted gradient. -/
theorem shortBatchExample_weighted_velocity_nonneg (coeff : ℕ → ℝ) (n : ℕ)
    (hc : ∀ k < n, 0 ≤ coeff k) :
    0 ≤ ∑ k ∈ range n, coeff k *
      (-nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000)
        (shortBatchExampleState k).moment (shortBatchExampleState k).variance
        (shortBatchExampleGradient k) (shortBatchExampleState k).clock) :=
  sum_nonneg fun k hk => mul_nonneg (hc k (mem_range.mp hk))
    (neg_nonneg.mpr (shortBatchExample_direction_neg k).le)

example := shortBatchExample_training_mean_pos 0
example := shortBatchExample_weighted_velocity_nonneg (fun _ => 1) 10 (fun _ _ => zero_le_one)

end Transformer.Rotate90.CapriMicro
