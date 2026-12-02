module

public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpochGradient

/-!
# Short-batch frequencies in the frozen seed-17 sampler

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The short batch consists of the final 48 training positions in the
epoch permutation. Counting occurrences before the lookup into the
frozen split gives a probability on the original training positions.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open CapriMini Finset

/-- Positions used by the short batch of a frozen continuation epoch. -/
noncomputable def divisionFrozenShortPositions (epoch : ℕ) : List (Fin 4656) :=
  ((divisionAdamWFrozenSample (10 * epoch)).1.order.toArray.extract
    (9 * batchSize) (9 * batchSize + batchSize)).toList

set_option maxRecDepth 8192 in
theorem divisionFrozenShortPositions_length (epoch : ℕ) :
    (divisionFrozenShortPositions epoch).length = 48 := by
  have h (v : Vector (Fin 4656) 4656) :
      (v.toArray.extract (9 * batchSize) (9 * batchSize + batchSize)).toList.length = 48 := by
    rw [Array.length_toList, Array.size_extract, Vector.size_toArray]
    decide
  exact h (divisionAdamWFrozenSample (10 * epoch)).1.order

/-- A gradient at one position of the source training half, with weights
fixed to those at update 2,000. -/
noncomputable def divisionFrozenPositionGradient (position : Fin 4656) : Weights 8 16 4 :=
  divisionBatchGradient epsilon (divisionAdamWFrozenState 0).weights
    [(divisionAdamWFrozenState 0).table.get (position.castLE (by decide))]

theorem divisionFrozenTrainingGradient_eq_position_sum (i : Coordinate 8 16 4) :
    divisionFrozenTrainingGradient i = (∑ position, divisionFrozenPositionGradient position i) / 4656 := by
  simp only [divisionFrozenTrainingGradient, divisionFrozenPositionGradient, divisionBatchGradient,
    List.length_cons, List.length_nil, Nat.zero_add, Nat.cast_one,
    List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, div_one,
    Vector.toList_ofFn, List.map_ofFn, List.sum_ofFn, Function.comp_def, id_eq, List.length_ofFn, Nat.cast_ofNat]

set_option maxRecDepth 8192 in
/-- The short batch mean is read from those same positions. -/
theorem divisionFrozenShortGradient_eq_position_sum (epoch : ℕ) (i : Coordinate 8 16 4) :
    divisionAdamWFrozenGradient (10 * epoch + 9) i =
      ((divisionFrozenShortPositions epoch).map fun a => divisionFrozenPositionGradient a i).sum / 48 := by
  have hb : (divisionAdamWFrozenSample (10 * epoch + 9)).2 =
      (divisionFrozenShortPositions epoch).map (fun a =>
        (divisionAdamWFrozenState 0).table.get (a.castLE (by decide))) :=
    divisionFrozenEpoch_batch_eq epoch 9 (by decide)
  have hlen : (divisionAdamWFrozenSample (10 * epoch + 9)).2.length = 48 := by
    simpa using divisionFrozenEpoch_batch_length epoch 9 (by decide)
  unfold divisionAdamWFrozenGradient divisionBatchGradient
  rw [hlen, hb]
  simp only [divisionFrozenPositionGradient,
    divisionBatchGradient, List.map_map, Function.comp_def, List.map_cons, List.map_nil,
    List.length_cons, List.length_nil, Nat.zero_add, List.sum_cons, List.sum_nil, add_zero,
    Nat.cast_one, div_one, Nat.cast_ofNat]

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

theorem divisionFrozenShortGradient_eq_count_sum (epoch : ℕ) (i : Coordinate 8 16 4) :
    divisionAdamWFrozenGradient (10 * epoch + 9) i =
      (∑ a, ((divisionFrozenShortPositions epoch).count a : ℝ) *
        divisionFrozenPositionGradient a i) / 48 := by
  rw [divisionFrozenShortGradient_eq_position_sum, sum_count_mul_eq_sum_map]

/-- Averaging the actual short-batch gradients is exactly integrating
the fixed position gradients against the sampler's frequencies. -/
theorem divisionFrozenShortGradient_mean_eq_frequency (epochs : ℕ) (i : Coordinate 8 16 4) :
    (∑ e ∈ range epochs, divisionAdamWFrozenGradient (10 * e + 9) i) / epochs =
      ∑ a, divisionFrozenShortFrequency epochs a * divisionFrozenPositionGradient a i := by
  simp only [divisionFrozenShortFrequency, divisionFrozenShortCount, Nat.cast_sum,
    divisionFrozenShortGradient_eq_count_sum, ← sum_div, div_mul_eq_mul_div, sum_mul, div_div]
  rw [sum_comm]

example : (∑ a, divisionFrozenShortFrequency 1 a) = 1 :=
  divisionFrozenShortFrequency_sum 1 (by decide)

end Transformer.Rotate90.CapriMicro
