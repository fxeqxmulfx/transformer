module

public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpoch

/-!
# The frozen epoch presents the full observed gradient once

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
At fixed weights, multiplying a batch mean by its actual length
recovers its gradient sum. The source permutation and the ten slices
give exactly the sum over the first 4,656 table positions.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open CapriMini Finset

private theorem sum_batch_slices {A : Type*} (order : Array A) (width : ℕ) (f : A → ℝ)
    (count : ℕ) :
    (∑ j ∈ range count, ((order.extract (j * width) (j * width + width)).toList.map f).sum) =
      ((order.extract 0 (count * width)).toList.map f).sum := by
  induction count with
  | zero => simp
  | succ count ih =>
    rw [sum_range_succ, ih, ← List.sum_append, ← List.map_append, ← Array.toList_append,
      Array.extract_append_extract]
    simp only [Nat.zero_min, max_eq_right (Nat.le_add_right _ _), Nat.succ_mul]

/-- The exact mean gradient over the training half at update 2,000.
The slots are read in the order of the frozen split table. -/
noncomputable def divisionFrozenTrainingGradient : Weights 8 16 4 :=
  divisionBatchGradient epsilon (divisionAdamWFrozenState 0).weights
    ((Vector.ofFn (id : Fin 4656 → Fin 4656)).toList.map fun i =>
      (divisionAdamWFrozenState 0).table.get (i.castLE (by decide)))

/-- Positions in the actual slice of the epoch's permutation. -/
noncomputable def divisionFrozenBatchPositions (epoch batch : ℕ) : List (Fin 4656) :=
  ((divisionAdamWFrozenSample (10 * epoch)).1.order.toArray.extract
    (batch * batchSize) (batch * batchSize + batchSize)).toList

/-- Gradient of one training position at the original schedule boundary. -/
noncomputable def divisionFrozenPositionGradient (position : Fin 4656) : Weights 8 16 4 :=
  divisionBatchGradient epsilon (divisionAdamWFrozenState 0).weights
    [(divisionAdamWFrozenState 0).table.get (position.castLE (by decide))]

theorem divisionFrozenTrainingGradient_eq_position_sum (i : Coordinate 8 16 4) :
    divisionFrozenTrainingGradient i = (∑ position, divisionFrozenPositionGradient position i) / 4656 := by
  simp only [divisionFrozenTrainingGradient, divisionFrozenPositionGradient, divisionBatchGradient,
    List.length_cons, List.length_nil, Nat.zero_add, Nat.cast_one,
    List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, div_one,
    Vector.toList_ofFn, List.map_ofFn, List.sum_ofFn, Function.comp_def, id_eq, List.length_ofFn,
    Nat.cast_ofNat]

set_option maxRecDepth 8192 in
private theorem divisionFrozenBatch_slots (epoch j : ℕ) (hj : j < 10) :
    (divisionAdamWFrozenSample (10 * epoch + j)).2 = (divisionFrozenBatchPositions epoch j).map
      (fun a => (divisionAdamWFrozenState 0).table.get (a.castLE (by decide))) :=
  divisionFrozenEpoch_batch_eq epoch j hj

theorem divisionFrozenBatchPositions_length (epoch j : ℕ) (hj : j < 10) :
    (divisionFrozenBatchPositions epoch j).length = if j < 9 then 512 else 48 := by
  have h := divisionFrozenEpoch_batch_length epoch j hj
  rwa [divisionFrozenBatch_slots epoch j hj, List.length_map] at h

/-- The batch gradient is the mean of the frozen gradients of its positions. -/
theorem divisionFrozenBatchGradient_eq_position_mean (epoch j : ℕ) (hj : j < 10)
    (i : Coordinate 8 16 4) :
    divisionAdamWFrozenGradient (10 * epoch + j) i =
      ((divisionFrozenBatchPositions epoch j).map fun a => divisionFrozenPositionGradient a i).sum /
        (divisionFrozenBatchPositions epoch j).length := by
  unfold divisionAdamWFrozenGradient divisionBatchGradient
  rw [divisionFrozenBatch_slots epoch j hj]
  simp only [divisionFrozenPositionGradient, divisionBatchGradient, List.length_map, List.map_map,
    Function.comp_def, List.map_cons, List.map_nil, List.length_cons, List.length_nil, Nat.zero_add,
    List.sum_cons, List.sum_nil, add_zero, Nat.cast_one, div_one]

/-- Summing a position statistic over all ten slices of a training
permutation counts each training position once. -/
theorem divisionEpoch_sum_positions (sampler : Reference.Shuffle 4656)
    (hperm : sampler.order.Perm (Vector.ofFn id)) (f : Fin 4656 → ℝ) :
    (∑ j ∈ range 10, ((sampler.order.toArray.extract (j * batchSize)
      (j * batchSize + batchSize)).toList.map f).sum) = ∑ a, f a := by
  have hsize : sampler.order.toArray.size ≤ 10 * batchSize := by
    rw [Vector.size_toArray]
    decide
  calc
    _ = ((sampler.order.toArray.extract 0 (10 * batchSize)).toList.map f).sum :=
      sum_batch_slices sampler.order.toArray batchSize f 10
    _ = (sampler.order.toList.map f).sum := by
      exact congrArg (fun a : Array (Fin 4656) => (a.toList.map f).sum)
        (Array.extract_eq_self_of_le hsize)
    _ = (((Vector.ofFn (id : Fin 4656 → Fin 4656)).toList).map f).sum :=
      (hperm.toList.map f).sum_eq
    _ = _ := by simp only [Vector.toList_ofFn, List.map_ofFn, Function.comp_def, id_eq, List.sum_ofFn]

/-- The ten batches of a frozen epoch visit each training position once. -/
theorem divisionFrozenEpoch_sum_positions (epoch : ℕ) (f : Fin 4656 → ℝ) :
    (∑ j ∈ range 10, ((divisionFrozenBatchPositions epoch j).map f).sum) = ∑ a, f a :=
  divisionEpoch_sum_positions _ (divisionAdamWFrozenSample_order_perm (10 * epoch)) f

/-- The sample-weighted sum of frozen batch means is the full training
gradient sum, for each complete epoch of the retained sampler. -/
theorem divisionFrozenEpoch_gradient_balance (epoch : ℕ) (i : Coordinate 8 16 4) :
    512 * (∑ j ∈ range 9, divisionAdamWFrozenGradient (10 * epoch + j) i) +
      48 * divisionAdamWFrozenGradient (10 * epoch + 9) i = 4656 * divisionFrozenTrainingGradient i := by
  let f (a : Fin 4656) := divisionFrozenPositionGradient a i
  let g (j : ℕ) := divisionAdamWFrozenGradient (10 * epoch + j) i
  have hs (j : ℕ) (hj : j < 10) :
      (if j < 9 then (512 : ℝ) else 48) * g j =
        ((divisionFrozenBatchPositions epoch j).map f).sum := by
    have hlenR : ((divisionFrozenBatchPositions epoch j).length : ℝ) =
        if j < 9 then (512 : ℝ) else 48 := by
      rw [divisionFrozenBatchPositions_length epoch j hj]
      split_ifs <;> norm_num
    have hpos : 0 < ((divisionFrozenBatchPositions epoch j).length : ℝ) := by
      rw [hlenR]
      split_ifs <;> norm_num
    dsimp only [g]
    rw [← hlenR, divisionFrozenBatchGradient_eq_position_mean epoch j hj,
      mul_div_cancel₀ _ hpos.ne']
  calc
    _ = ∑ j ∈ range 10, (if j < 9 then (512 : ℝ) else 48) * g j := by
      change 512 * (∑ j ∈ range 9, g j) + 48 * g 9 = _
      rw [sum_range_succ (fun j => (if j < 9 then (512 : ℝ) else 48) * g j) 9,
        ite_eq_right (lt_irrefl 9), mul_sum]
      exact congrArg (· + 48 * g 9) (sum_congr rfl fun j hj => by rw [ite_eq_left (mem_range.mp hj)])
    _ = ∑ j ∈ range 10, ((divisionFrozenBatchPositions epoch j).map f).sum :=
      sum_congr rfl fun j hj => hs j (mem_range.mp hj)
    _ = ∑ a, f a := divisionFrozenEpoch_sum_positions epoch f
    _ = _ := by
      rw [divisionFrozenTrainingGradient_eq_position_sum, mul_div_cancel₀ _ (by norm_num)]

example : (divisionFrozenBatchPositions 0 9).length = 48 :=
  divisionFrozenBatchPositions_length 0 9 (by decide)

example (i : Coordinate 8 16 4) := divisionFrozenBatchGradient_eq_position_mean 0 0 (by decide) i

example (i : Coordinate 8 16 4) := divisionFrozenEpoch_gradient_balance 0 i

end Transformer.Rotate90.CapriMicro
