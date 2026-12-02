module

public import Transformer.Rotate90.CapriMicro.DivisionShortBatchDiscrepancy
public import Mathlib.Algebra.Order.Chebyshev

/-!
# Frozen batch variance from single-row gradients

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
Cauchy-Schwarz bounds a squared centered batch mean by the mean of the
squared centered row gradients. A complete epoch visits every row once.
The short batch gives its rows an additional weight, controlled across
epochs by the largest short-batch visit frequency.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

private theorem list_sum_center {A : Type*} (l : List A) (f : A → ℝ) (G : ℝ) :
    (l.map fun a => f a - G).sum = (l.map f).sum - (l.length : ℝ) * G := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one, ih]
    ring

private theorem weighted_list_mean_sq_le {A : Type*} (l : List A) (f : A → ℝ)
    (G : ℝ) (hl : 0 < l.length) :
    (l.length : ℝ) * ((l.map f).sum / (l.length : ℝ) - G) ^ 2 ≤
      (l.map fun a => (f a - G) ^ 2).sum := by
  let n : ℝ := l.length
  have hn : 0 < n := by
    dsimp only [n]
    exact_mod_cast hl
  have hsum := Multiset.sq_sum_le_card_mul_sum_sq (↑(l.map fun a => f a - G) : Multiset ℝ)
  simp only [Multiset.sum_coe, Multiset.coe_card, Multiset.map_coe, List.length_map, List.map_map,
    Function.comp_def, list_sum_center] at hsum
  change n * ((l.map f).sum / n - G) ^ 2 ≤ _
  have hdiv : (l.map f).sum / n - G = ((l.map f).sum - n * G) / n := by
    field_simp [hn.ne']
  rw [hdiv, div_pow, show n * (((l.map f).sum - n * G) ^ 2 / n ^ 2) =
    ((l.map f).sum - n * G) ^ 2 / n by field_simp [hn.ne']]
  apply (div_le_iff₀ hn).2
  simpa only [mul_comm] using hsum

private theorem divisionFrozenEpoch_batch_deviation_sq_le (epoch : ℕ) (i : Coordinate 8 16 4) :
    let f (a : Fin 4656) := (divisionFrozenPositionGradient a i - divisionFrozenTrainingGradient i) ^ 2
    (∑ j ∈ range 10, (divisionAdamWFrozenGradient (10 * epoch + j) i -
        divisionFrozenTrainingGradient i) ^ 2) ≤
      (∑ a, f a) / 512 + (1 / 48 - 1 / 512) * ((divisionFrozenShortPositions epoch).map f).sum := by
  dsimp only
  let G := divisionFrozenTrainingGradient i
  let f (a : Fin 4656) := (divisionFrozenPositionGradient a i - G) ^ 2
  let A (j : ℕ) := ((divisionFrozenBatchPositions epoch j).map f).sum
  have hbatch (j : ℕ) (hj : j < 10) :
      (divisionAdamWFrozenGradient (10 * epoch + j) i - G) ^ 2 ≤
        A j / 512 + if j = 9 then (1 / 48 - 1 / 512) * A j else 0 := by
    have hlen := divisionFrozenBatchPositions_length epoch j hj
    have hpos : 0 < (divisionFrozenBatchPositions epoch j).length := by
      rw [hlen]
      split_ifs <;> decide
    have h := weighted_list_mean_sq_le (divisionFrozenBatchPositions epoch j)
      (fun a => divisionFrozenPositionGradient a i) G hpos
    rw [← divisionFrozenBatchGradient_eq_position_mean epoch j hj, hlen] at h
    change _ ≤ A j at h
    by_cases hlong : j < 9
    · rw [ite_eq_left hlong] at h
      rw [ite_eq_right (ne_of_lt hlong), add_zero]
      apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 512)).2
      simpa only [Nat.cast_ofNat, mul_comm] using h
    · have hlast : j = 9 := by omega
      rw [ite_eq_right hlong] at h
      rw [ite_eq_left hlast, show A j / 512 + (1 / 48 - 1 / 512) * A j = A j / 48 by ring]
      apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 48)).2
      simpa only [Nat.cast_ofNat, mul_comm] using h
  refine (sum_le_sum fun j hj => hbatch j (mem_range.mp hj)).trans_eq ?_
  rw [sum_add_distrib, ← sum_div, sum_ite_eq', ite_eq_left (by decide : 9 ∈ range 10)]
  change (∑ j ∈ range 10, ((divisionFrozenBatchPositions epoch j).map f).sum) / 512 +
    (1 / 48 - 1 / 512) * A 9 = _
  rw [divisionFrozenEpoch_sum_positions]
  rfl

private theorem divisionFrozenEpochs_batch_deviation_sq_sum_le (epochs : ℕ) (i : Coordinate 8 16 4) :
    let f (a : Fin 4656) := (divisionFrozenPositionGradient a i - divisionFrozenTrainingGradient i) ^ 2
    (∑ k ∈ range (10 * epochs), (divisionAdamWFrozenGradient k i - divisionFrozenTrainingGradient i) ^ 2) ≤
      (epochs : ℝ) * (∑ a, f a) / 512 +
        (1 / 48 - 1 / 512) * ∑ e ∈ range epochs, ((divisionFrozenShortPositions e).map f).sum := by
  dsimp only
  induction epochs with
  | zero => simp
  | succ e ih =>
    rw [Nat.mul_succ, sum_range_add]
    refine (add_le_add ih (divisionFrozenEpoch_batch_deviation_sq_le e i)).trans_eq ?_
    rw [sum_range_succ]
    push_cast
    ring

/-- Average squared deviation of the batch gradients from the full frozen
gradient. The bound uses one frozen row variance and a short-batch visit
cap, normalized so that uniform visits have cap one. -/
theorem divisionFrozenEpochs_batch_deviation_sq_le (epochs : ℕ) (hE : 0 < epochs)
    (i : Coordinate 8 16 4) {cap : ℝ}
    (hcap : ∀ a, divisionFrozenShortFrequency epochs a ≤ cap / 4656) :
    (∑ k ∈ range (10 * epochs),
        (divisionAdamWFrozenGradient k i - divisionFrozenTrainingGradient i) ^ 2) / (10 * epochs) ≤
      ((291 + 29 * cap) / 320) * divisionFrozenGradientDeviation i ^ 2 := by
  let N : ℝ := epochs
  let G := divisionFrozenTrainingGradient i
  let f (a : Fin 4656) := (divisionFrozenPositionGradient a i - G) ^ 2
  let U := ∑ a, f a
  let A := ∑ e ∈ range epochs, ((divisionFrozenShortPositions e).map f).sum
  let H := ∑ a, divisionFrozenShortFrequency epochs a * f a
  let V := divisionFrozenGradientDeviation i ^ 2
  have hN : 0 < N := by
    dsimp only [N]
    exact_mod_cast hE
  have hU : 0 ≤ U := sum_nonneg fun _ _ => sq_nonneg _
  have hV : V = U / 4656 := Real.sq_sqrt (div_nonneg hU (by norm_num))
  have hA : A / (48 * N) = H := by
    dsimp only [A, H, N]
    rw [← divisionFrozenShortMean_eq_frequency epochs f, ← sum_div, div_div]
  have hH : H ≤ cap * V := by
    rw [hV]
    calc
      _ ≤ ∑ a, (cap / 4656) * f a := sum_le_sum fun a _ =>
        mul_le_mul_of_nonneg_right (hcap a) (sq_nonneg _)
      _ = _ := by rw [← mul_sum]; ring
  calc
    _ ≤ (N * U / 512 + (1 / 48 - 1 / 512) * A) / (10 * N) :=
      div_le_div_of_nonneg_right (divisionFrozenEpochs_batch_deviation_sq_sum_le epochs i) (by positivity)
    _ = (291 / 320) * V + (29 / 320) * H := by
      rw [hV, ← hA]
      field_simp [hN.ne']
      ring
    _ ≤ (291 / 320) * V + (29 / 320) * (cap * V) :=
      add_le_add le_rfl (mul_le_mul_of_nonneg_left hH (by norm_num))
    _ = _ := by ring

example (i : Coordinate 8 16 4) :=
  divisionFrozenEpochs_batch_deviation_sq_le 1 (by decide) i
    (divisionFrozenShortFrequency_le_permutation 1 (by decide))

/-- A shuffle-independent estimate follows from the permutation bound
on how often any row can occupy a short batch. -/
theorem divisionFrozenEpochs_batch_deviation_sq_le_permutation (epochs : ℕ) (hE : 0 < epochs)
    (i : Coordinate 8 16 4) :
    (∑ k ∈ range (10 * epochs),
        (divisionAdamWFrozenGradient k i - divisionFrozenTrainingGradient i) ^ 2) / (10 * epochs) ≤
      (97 / 10) * divisionFrozenGradientDeviation i ^ 2 := by
  convert divisionFrozenEpochs_batch_deviation_sq_le epochs hE i (cap := 97)
    (divisionFrozenShortFrequency_le_permutation epochs hE) using 1
  norm_num

example (i : Coordinate 8 16 4) :=
  divisionFrozenEpochs_batch_deviation_sq_le_permutation 1 (by decide) i

end Transformer.Rotate90.CapriMicro
