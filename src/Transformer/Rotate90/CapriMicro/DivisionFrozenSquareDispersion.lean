module

public import Transformer.Rotate90.CapriMicro.DivisionFrozenBatchVariance
public import Transformer.Rotate90.CapriMicro.DivisionFrozenNormalization

/-!
# AdamW normalization from frozen row gradients

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The full training mean and an upper bound on the second moment of the
centered batch gradients control the absolute deviations of the squared
batch gradients. The earlier normalization estimate can therefore use
the row variance at the schedule boundary and the sampler visit cap.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

private theorem mean_square_error_le (g : ℕ → ℝ) (G S V : ℝ) (n : ℕ) (hn : 0 < n)
    (hV : (∑ k ∈ range n, (g k - G) ^ 2) / n ≤ V) :
    (∑ k ∈ range n, |g k ^ 2 - S|) / n ≤ |G ^ 2 - S| + 2 * |G| * √V + V := by
  let N : ℝ := n
  let δ (k : ℕ) := g k - G
  let B := ∑ k ∈ range n, δ k ^ 2
  let A := ∑ k ∈ range n, |δ k|
  have hN : 0 < N := by
    dsimp only [N]
    exact_mod_cast hn
  have hB : B / N ≤ V := hV
  have hsq : A ^ 2 ≤ N * B := by
    simpa only [A, B, N, card_range, sq_abs] using
      (sq_sum_le_card_mul_sum_sq (s := range n) (f := fun k => |δ k|))
  have hA : A / N ≤ √V := by
    apply Real.le_sqrt_of_sq_le
    rw [div_pow]
    apply (div_le_iff₀ (sq_pos_of_pos hN)).2
    calc
      _ ≤ N * B := hsq
      _ ≤ N * (V * N) := mul_le_mul_of_nonneg_left ((div_le_iff₀ hN).1 hB) hN.le
      _ = _ := by ring
  have hterm (k : ℕ) : |g k ^ 2 - S| ≤ |G ^ 2 - S| + 2 * |G| * |δ k| + δ k ^ 2 := by
    rw [show g k ^ 2 - S = (G ^ 2 - S + 2 * G * δ k) + δ k ^ 2 by dsimp only [δ]; ring]
    refine ((abs_add_le ..).trans (add_le_add (abs_add_le ..) le_rfl)).trans_eq ?_
    rw [abs_of_nonneg (sq_nonneg (δ k)), abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
  calc
    _ ≤ (∑ k ∈ range n, (|G ^ 2 - S| + 2 * |G| * |δ k| + δ k ^ 2)) / N :=
      div_le_div_of_nonneg_right (sum_le_sum fun k _ => hterm k) hN.le
    _ = |G ^ 2 - S| + 2 * |G| * (A / N) + B / N := by
      simp only [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum]
      change (N * |G ^ 2 - S| + 2 * |G| * A + B) / N = _
      rw [add_div, add_div, mul_div_cancel_left₀ _ hN.ne', mul_div_assoc]
    _ ≤ _ := add_le_add (add_le_add le_rfl
      (mul_le_mul_of_nonneg_left hA (mul_nonneg (by norm_num) (abs_nonneg _)))) hB

/-- A static bound on the mean absolute deviation of squared minibatch
gradients from a specified second-moment reference. -/
theorem divisionFrozenEpochs_square_dispersion_le (epochs : ℕ) (hE : 0 < epochs)
    (i : Coordinate 8 16 4) (S : ℝ) {cap : ℝ}
    (hcap : ∀ a, divisionFrozenShortFrequency epochs a ≤ cap / 4656) :
    let G := divisionFrozenTrainingGradient i
    let V := ((291 + 29 * cap) / 320) * divisionFrozenGradientDeviation i ^ 2
    (∑ k ∈ range (10 * epochs), |(divisionAdamWFrozenGradient k i) ^ 2 - S|) / (10 * epochs) ≤
      |G ^ 2 - S| + 2 * |G| * √V + V := by
  dsimp only
  simpa only [Nat.cast_mul, Nat.cast_ofNat] using
    mean_square_error_le (fun k => divisionAdamWFrozenGradient k i)
      (divisionFrozenTrainingGradient i) S _ (10 * epochs) (by omega)
      (by simpa only [Nat.cast_mul, Nat.cast_ofNat] using
        divisionFrozenEpochs_batch_deviation_sq_le epochs hE i hcap)

/-- Replace the adaptive normalization budget of a complete frozen
window by a bound that uses the training mean, the row variance, the
initial second moment and the sampler's visit cap. -/
theorem divisionFrozenNormalizationBudget_le_of_row_variance (epochs : ℕ) (hE : 0 < epochs)
    (i : Coordinate 8 16 4) {S cap : ℝ} (hS : 0 < S)
    (hcap : ∀ a, divisionFrozenShortFrequency epochs a ≤ cap / 4656) :
    let count := 10 * epochs
    let G := divisionFrozenTrainingGradient i
    let V := ((291 + 29 * cap) / 320) * divisionFrozenGradientDeviation i ^ 2
    divisionFrozenNormalizationBudget S count i ≤
      (17 / 10) *
        (((49 * |divisionFrozenVarianceResidual S 0 i| +
          (count : ℝ) * (|G ^ 2 - S| + 2 * |G| * √V + V)) /
          ((1 - (49 / 50 : ℝ) ^ 2001) * S) + 10 * (9 / 10 : ℝ) ^ 2001) / count) := by
  dsimp only
  let T : ℝ := 10 * epochs
  have hT : 0 < T := by dsimp only [T]; positivity
  have h := (div_le_iff₀ hT).1 (divisionFrozenEpochs_square_dispersion_le epochs hE i S hcap)
  unfold divisionFrozenNormalizationBudget
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply add_le_add _ le_rfl
  apply div_le_div_of_nonneg_right _ (mul_nonneg _ hS.le)
  · apply add_le_add le_rfl
    simpa only [T, Nat.cast_mul, Nat.cast_ofNat, mul_comm] using h
  · exact (Grokking.AdamW.bias_correction_positive _ _ (by norm_num) (by norm_num) (by decide)).le

example (i : Coordinate 8 16 4) :=
  divisionFrozenEpochs_square_dispersion_le 1 (by decide) i 1
    (divisionFrozenShortFrequency_le_permutation 1 (by decide))

example (i : Coordinate 8 16 4) :=
  divisionFrozenNormalizationBudget_le_of_row_variance 1 (by decide) i (S := 1)
    zero_lt_one (divisionFrozenShortFrequency_le_permutation 1 (by decide))

end Transformer.Rotate90.CapriMicro
