module

public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpochGradient
public import Mathlib.Data.List.FinRange

/-!
# Short-batch frequencies in the frozen seed-17 sampler

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The short batch consists of the final 48 training positions in the
epoch permutation. Counting occurrences before the lookup into the
frozen split gives a probability on the original training positions.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

/-- Positions used by the short batch of a frozen continuation epoch. -/
noncomputable def divisionFrozenShortPositions (epoch : ℕ) : List (Fin 4656) :=
  divisionFrozenBatchPositions epoch 9

theorem divisionFrozenShortPositions_length (epoch : ℕ) :
    (divisionFrozenShortPositions epoch).length = 48 :=
  divisionFrozenBatchPositions_length epoch 9 (by decide)

/-- The short batch mean is read from those same positions. -/
theorem divisionFrozenShortGradient_eq_position_sum (epoch : ℕ) (i : Coordinate 8 16 4) :
    divisionAdamWFrozenGradient (10 * epoch + 9) i =
      ((divisionFrozenShortPositions epoch).map fun a => divisionFrozenPositionGradient a i).sum / 48 := by
  have h := divisionFrozenBatchGradient_eq_position_mean epoch 9 (by decide) i
  change divisionAdamWFrozenGradient (10 * epoch + 9) i =
    ((divisionFrozenShortPositions epoch).map fun a => divisionFrozenPositionGradient a i).sum /
      (divisionFrozenShortPositions epoch).length at h
  simpa only [divisionFrozenShortPositions_length, Nat.cast_ofNat] using h

/-- Exact integer number of appearances in the short batch over the
first specified number of complete continuation epochs. -/
noncomputable def divisionFrozenShortCount (epochs : ℕ) (a : Fin 4656) : ℕ :=
  ∑ e ∈ range epochs, (divisionFrozenShortPositions e).count a

/-- Relative frequency among short-batch occurrences. -/
noncomputable def divisionFrozenShortFrequency (epochs : ℕ) (a : Fin 4656) : ℝ :=
  (divisionFrozenShortCount epochs a : ℝ) / (48 * epochs)

private theorem sum_count_mul_eq_sum_map {A : Type*} [Fintype A] [DecidableEq A]
    (l : List A) (f : A → ℝ) :
    (∑ a, (l.count a : ℝ) * f a) = (l.map f).sum := by
  induction l with
  | nil => simp
  | cons b l ih =>
    simp only [List.count_cons, beq_iff_eq, Nat.cast_add, apply_ite (fun n : ℕ => (n : ℝ)),
      Nat.cast_zero, add_mul, sum_add_distrib, List.map_cons, List.sum_cons, ih]
    have hc (a : A) : ((if b = a then (1 : ℕ) else 0) : ℝ) * f a =
        if a = b then f a else 0 := by
      by_cases hab : a = b
      · subst a
        simp
      · simp [hab, Ne.symm hab]
    have hs : (∑ a, ((if b = a then (1 : ℕ) else 0) : ℝ) * f a) = f b := by
      rw [show (∑ a, ((if b = a then (1 : ℕ) else 0) : ℝ) * f a) =
        ∑ a, (if a = b then f a else 0) from sum_congr rfl fun a _ => hc a]
      simp only [sum_ite_eq', mem_univ, ite_true]
    rw [hs, add_comm]

/-- Every short batch contributes exactly 48 occurrences. -/
theorem divisionFrozenShortCount_sum (epochs : ℕ) :
    (∑ a, divisionFrozenShortCount epochs a) = 48 * epochs := by
  unfold divisionFrozenShortCount
  rw [sum_comm]
  have h (e : ℕ) : (∑ a, (divisionFrozenShortPositions e).count a) = 48 := by
    exact_mod_cast (show (∑ a, ((divisionFrozenShortPositions e).count a : ℝ)) = 48 by
      simpa only [mul_one, List.map_const', List.sum_replicate, divisionFrozenShortPositions_length,
        nsmul_eq_mul, Nat.cast_ofNat] using
          sum_count_mul_eq_sum_map (divisionFrozenShortPositions e) (fun _ => (1 : ℝ)))
  simp [h, Nat.mul_comm]

theorem divisionFrozenShortFrequency_sum (epochs : ℕ) (hE : 0 < epochs) :
    (∑ a, divisionFrozenShortFrequency epochs a) = 1 := by
  unfold divisionFrozenShortFrequency
  rw [← sum_div, ← Nat.cast_sum, divisionFrozenShortCount_sum]
  push_cast
  exact div_self (by positivity)

/-- An integer count cap scales to a frequency cap relative to uniform
visits. Each epoch contributes 48 occurrences from 4,656 positions. -/
theorem divisionFrozenShortFrequency_le_of_count (epochs : ℕ) (hE : 0 < epochs) (a : Fin 4656)
    (count : ℕ) (hcount : divisionFrozenShortCount epochs a ≤ count) :
    divisionFrozenShortFrequency epochs a ≤ (97 * count / (epochs : ℝ)) / 4656 := by
  have hE' : (epochs : ℝ) ≠ 0 := by exact_mod_cast hE.ne'
  calc
    _ ≤ (count : ℝ) / (48 * epochs) :=
      div_le_div_of_nonneg_right (by exact_mod_cast hcount) (by positivity)
    _ = _ := by field_simp [hE']; ring

private theorem divisionFrozenShortPositions_nodup (epoch : ℕ) :
    (divisionFrozenShortPositions epoch).Nodup := by
  have hp := (divisionAdamWFrozenSample_order_perm (10 * epoch)).toList
  have hn : ((Vector.ofFn (id : Fin 4656 → Fin 4656)).toList).Nodup := by
    rw [Vector.toList_ofFn]
    exact List.nodup_ofFn_ofInjective Function.injective_id
  rw [divisionFrozenShortPositions, divisionFrozenBatchPositions, Array.toList_extract,
    Vector.toList_toArray, List.extract]
  exact List.Nodup.sublist ((List.take_sublist _ _).trans (List.drop_sublist _ _)) (hp.nodup_iff.mpr hn)

/-- The permutation visits a position at most once per epoch, giving
a frequency bound for every positive window without inspecting the shuffles. -/
theorem divisionFrozenShortFrequency_le_permutation (epochs : ℕ) (hE : 0 < epochs) (a : Fin 4656) :
    divisionFrozenShortFrequency epochs a ≤ (97 : ℝ) / 4656 := by
  have hcount : divisionFrozenShortCount epochs a ≤ epochs := by
    unfold divisionFrozenShortCount
    calc
      _ ≤ ∑ _ ∈ range epochs, 1 := sum_le_sum fun e _ =>
        List.nodup_iff_count_le_one.mp (divisionFrozenShortPositions_nodup e) a
      _ = _ := by simp
  have hE' : (epochs : ℝ) ≠ 0 := by exact_mod_cast hE.ne'
  simpa only [mul_div_cancel_right₀ _ hE'] using
    divisionFrozenShortFrequency_le_of_count epochs hE a epochs hcount

theorem divisionFrozenShortGradient_eq_count_sum (epoch : ℕ) (i : Coordinate 8 16 4) :
    divisionAdamWFrozenGradient (10 * epoch + 9) i =
      (∑ a, ((divisionFrozenShortPositions epoch).count a : ℝ) *
        divisionFrozenPositionGradient a i) / 48 := by
  rw [divisionFrozenShortGradient_eq_position_sum, sum_count_mul_eq_sum_map]

/-- Averaging a position statistic over the short batches integrates it
against the sampler's empirical frequencies. -/
theorem divisionFrozenShortMean_eq_frequency (epochs : ℕ) (f : Fin 4656 → ℝ) :
    (∑ e ∈ range epochs, ((divisionFrozenShortPositions e).map f).sum / 48) / epochs =
      ∑ a, divisionFrozenShortFrequency epochs a * f a := by
  simp only [divisionFrozenShortFrequency, divisionFrozenShortCount, Nat.cast_sum,
    ← sum_count_mul_eq_sum_map, ← sum_div, div_mul_eq_mul_div, sum_mul, div_div]
  rw [sum_comm]

/-- The same empirical frequencies average the actual short-batch gradients. -/
theorem divisionFrozenShortGradient_mean_eq_frequency (epochs : ℕ) (i : Coordinate 8 16 4) :
    (∑ e ∈ range epochs, divisionAdamWFrozenGradient (10 * e + 9) i) / epochs =
      ∑ a, divisionFrozenShortFrequency epochs a * divisionFrozenPositionGradient a i := by
  simp only [divisionFrozenShortGradient_eq_position_sum]
  exact divisionFrozenShortMean_eq_frequency epochs (fun a => divisionFrozenPositionGradient a i)

example : (∑ a, divisionFrozenShortFrequency 1 a) = 1 :=
  divisionFrozenShortFrequency_sum 1 (by decide)

example (a : Fin 4656) := divisionFrozenShortFrequency_le_of_count 1 (by decide) a
  (divisionFrozenShortCount 1 a) le_rfl

example (a : Fin 4656) := divisionFrozenShortFrequency_le_permutation 1 (by decide) a

end Transformer.Rotate90.CapriMicro
