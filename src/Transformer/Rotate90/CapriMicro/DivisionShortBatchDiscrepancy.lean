module

public import Transformer.Rotate90.CapriMicro.DivisionShortBatchFrequency
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# Deterministic short-batch discrepancy at fixed division weights

Source: the seed-17 schedule of `review/flat_spectrum.md`, *Minibatch
AdamW on the same split*. The mean short-batch gradient minus the full
training gradient pairs the frequency error with the centered row
gradients. This separates the sampler statistic from the gradients.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

/-- Euclidean frequency error normalized by the size of the observed half. -/
noncomputable def divisionFrozenShortDiscrepancy (epochs : ℕ) : ℝ :=
  √(4656 * ∑ a, (divisionFrozenShortFrequency epochs a - 1 / 4656) ^ 2)

/-- Standard deviation of the frozen coordinate gradient across the
whole observed half. -/
noncomputable def divisionFrozenGradientDeviation (i : Coordinate 8 16 4) : ℝ :=
  √((∑ a, (divisionFrozenPositionGradient a i - divisionFrozenTrainingGradient i) ^ 2) / 4656)

private theorem sum_uniformWeights : (∑ _ : Fin 4656, (1 / 4656 : ℝ)) = 1 := by
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat]
  norm_num

/-- The empirical short-batch bias is the pairing of two centered vectors. -/
theorem divisionFrozenShortGradient_bias_eq (epochs : ℕ) (hE : 0 < epochs)
    (i : Coordinate 8 16 4) :
    (∑ e ∈ range epochs, divisionAdamWFrozenGradient (10 * e + 9) i) / epochs -
      divisionFrozenTrainingGradient i =
        ∑ a, (divisionFrozenShortFrequency epochs a - 1 / 4656) *
          (divisionFrozenPositionGradient a i - divisionFrozenTrainingGradient i) := by
  let p := divisionFrozenShortFrequency epochs
  let f a := divisionFrozenPositionGradient a i
  let G := divisionFrozenTrainingGradient i
  let d (a : Fin 4656) := p a - 1 / 4656
  have hd : (∑ a, d a) = 0 := by
    simp only [d, sum_sub_distrib, p, divisionFrozenShortFrequency_sum epochs hE, sum_uniformWeights,
      sub_self]
  have hsum : (∑ a, d a * f a) = (∑ a, p a * f a) - G := by
    simp only [d, sub_mul, sum_sub_distrib, ← mul_sum]
    rw [show G = (∑ a, f a) / 4656 from divisionFrozenTrainingGradient_eq_position_sum i]
    ring
  rw [divisionFrozenShortGradient_mean_eq_frequency]
  change (∑ a, p a * f a) - G = ∑ a, d a * (f a - G)
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, hd, zero_mul, sub_zero, hsum]

/-- Cauchy-Schwarz gives a uniform bound on conditioning the gradient
on appearances in the short batch. -/
theorem divisionFrozenShortGradient_bias_le (epochs : ℕ) (hE : 0 < epochs)
    (i : Coordinate 8 16 4) :
    |(∑ e ∈ range epochs, divisionAdamWFrozenGradient (10 * e + 9) i) / epochs -
        divisionFrozenTrainingGradient i| ≤
      divisionFrozenShortDiscrepancy epochs * divisionFrozenGradientDeviation i := by
  rw [divisionFrozenShortGradient_bias_eq epochs hE]
  let d (a : Fin 4656) := divisionFrozenShortFrequency epochs a - 1 / 4656
  let f (a : Fin 4656) := divisionFrozenPositionGradient a i - divisionFrozenTrainingGradient i
  let A := ∑ a, d a ^ 2
  let B := ∑ a, f a ^ 2
  have hA : 0 ≤ A := sum_nonneg fun _ _ => sq_nonneg _
  calc
    |∑ a, d a * f a| ≤ √(A * B) := by
      apply Real.le_sqrt_of_sq_le
      rw [sq_abs]
      exact sum_mul_sq_le_sq_mul_sq univ d f
    _ = divisionFrozenShortDiscrepancy epochs * divisionFrozenGradientDeviation i := by
      change √(A * B) = √(4656 * A) * √(B / 4656)
      rw [← Real.sqrt_mul (mul_nonneg (by norm_num) hA)]
      exact congrArg Real.sqrt (by ring : A * B = (4656 * A) * (B / 4656))

/-- The squared discrepancy can be computed from the integer histogram. -/
theorem divisionFrozenShortDiscrepancy_sq_eq_counts (epochs : ℕ) (hE : 0 < epochs) :
    divisionFrozenShortDiscrepancy epochs ^ 2 =
      4656 * (∑ a, (divisionFrozenShortCount epochs a : ℝ) ^ 2) / (48 * epochs) ^ 2 - 1 := by
  unfold divisionFrozenShortDiscrepancy
  rw [Real.sq_sqrt (mul_nonneg (by norm_num) (sum_nonneg fun _ _ => sq_nonneg _))]
  let p := divisionFrozenShortFrequency epochs
  have hp : ∑ a, p a = 1 := divisionFrozenShortFrequency_sum epochs hE
  have hsum : (∑ a, (p a - 1 / 4656) ^ 2) = (∑ a, p a ^ 2) - 1 / 4656 := by
    simp only [sub_sq, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum, hp,
      sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat]
    ring
  have hsq : (∑ a, p a ^ 2) = (∑ a, (divisionFrozenShortCount epochs a : ℝ) ^ 2) /
      (48 * epochs) ^ 2 := by
    simp only [p, divisionFrozenShortFrequency, div_pow, ← sum_div]
  change 4656 * (∑ a, (p a - 1 / 4656) ^ 2) = _
  rw [hsum, hsq]
  ring

/-- Before 97 epochs, the count of short-batch occurrences itself
forces a positive discrepancy, independent of the shuffle order. -/
theorem divisionFrozenShortDiscrepancy_sq_ge_occupancy (epochs : ℕ) (hE : 0 < epochs) :
    97 / (epochs : ℝ) - 1 ≤ divisionFrozenShortDiscrepancy epochs ^ 2 := by
  let N : ℝ := 48 * epochs
  have hE' : (epochs : ℝ) ≠ 0 := by exact_mod_cast hE.ne'
  have hsum : N ≤ ∑ a, (divisionFrozenShortCount epochs a : ℝ) ^ 2 := by
    have h : (∑ a, (divisionFrozenShortCount epochs a : ℝ)) = N := by
      rw [← Nat.cast_sum, divisionFrozenShortCount_sum]
      simp only [N, Nat.cast_mul, Nat.cast_ofNat]
    rw [← h]
    apply sum_le_sum
    intro a _
    rw [pow_two]
    exact_mod_cast Nat.le_mul_self (divisionFrozenShortCount epochs a)
  calc
    _ = 4656 * N / N ^ 2 - 1 := by dsimp only [N]; field_simp [hE']; ring
    _ ≤ 4656 * (∑ a, (divisionFrozenShortCount epochs a : ℝ) ^ 2) / N ^ 2 - 1 :=
      sub_le_sub_right (div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_left hsum (by norm_num)) (sq_nonneg N)) _
    _ = _ := (divisionFrozenShortDiscrepancy_sq_eq_counts epochs hE).symm

example (i : Coordinate 8 16 4) := divisionFrozenShortGradient_bias_eq 1 (by decide) i

example (i : Coordinate 8 16 4) := divisionFrozenShortGradient_bias_le 1 (by decide) i

example := divisionFrozenShortDiscrepancy_sq_eq_counts 1 (by decide)

example : 96 ≤ divisionFrozenShortDiscrepancy 1 ^ 2 := by
  have h := divisionFrozenShortDiscrepancy_sq_ge_occupancy 1 (by decide)
  norm_num at h
  exact h

end Transformer.Rotate90.CapriMicro
