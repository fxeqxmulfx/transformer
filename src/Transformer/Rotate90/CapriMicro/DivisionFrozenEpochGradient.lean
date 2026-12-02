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

/-- The sample-weighted sum of frozen batch means is the full training
gradient sum, for each complete epoch of the retained sampler. -/
theorem divisionFrozenEpoch_gradient_balance (epoch : ℕ) (i : Coordinate 8 16 4) :
    512 * (∑ j ∈ range 9, divisionAdamWFrozenGradient (10 * epoch + j) i) +
      48 * divisionAdamWFrozenGradient (10 * epoch + 9) i = 4656 * divisionFrozenTrainingGradient i := by
  let W := (divisionAdamWFrozenState 0).weights
  let table := (divisionAdamWFrozenState 0).table
  let sampler := (divisionAdamWFrozenSample (10 * epoch)).1
  let slot (a : Fin 4656) := table.get (a.castLE (by decide))
  let row (q : Fin 9312) : ℝ :=
    let p := Reference.operands q
    CapriNorm.WithEpsilon.rowGradient epsilon W p.1 p.2 (division97Label p.1 p.2) i
  let f (a : Fin 4656) := row (slot a)
  let g (j : ℕ) := divisionAdamWFrozenGradient (10 * epoch + j) i
  have hs (j : ℕ) (hj : j < 10) :
      (if j < 9 then (512 : ℝ) else 48) * g j =
        ((sampler.order.toArray.extract (j * 512) (j * 512 + 512)).toList.map f).sum := by
    have hlen := divisionFrozenEpoch_batch_length epoch j hj
    have hlenR : (((divisionAdamWFrozenSample (10 * epoch + j)).2.length : ℕ) : ℝ) =
        if j < 9 then (512 : ℝ) else 48 := by
      rw [hlen]
      split_ifs <;> norm_num
    have hpos : 0 < (((divisionAdamWFrozenSample (10 * epoch + j)).2.length : ℕ) : ℝ) := by
      rw [hlenR]
      split_ifs <;> norm_num
    rw [← hlenR]
    change _ * (((divisionAdamWFrozenSample (10 * epoch + j)).2.map row).sum / _) = _
    rw [mul_div_cancel₀ _ hpos.ne', divisionFrozenEpoch_batch_eq epoch j hj]
    simp only [batchSlots, batchSize, List.map_map, sampler, table, f, slot, Function.comp_def]
    rfl
  have hfull : 4656 * divisionFrozenTrainingGradient i =
      (((Vector.ofFn (id : Fin 4656 → Fin 4656)).toList).map f).sum := by
    unfold divisionFrozenTrainingGradient divisionBatchGradient
    simp only [List.length_map, Vector.length_toList, Nat.cast_ofNat, List.map_map]
    rw [mul_div_cancel₀ _ (by norm_num : (4656 : ℝ) ≠ 0)]
    rfl
  calc
    _ = ∑ j ∈ range 10, (if j < 9 then (512 : ℝ) else 48) * g j := by
      change 512 * (∑ j ∈ range 9, g j) + 48 * g 9 = _
      rw [sum_range_succ (fun j => (if j < 9 then (512 : ℝ) else 48) * g j) 9,
        ite_eq_right (lt_irrefl 9), mul_sum]
      exact congrArg (· + 48 * g 9) (sum_congr rfl fun j hj => by rw [ite_eq_left (mem_range.mp hj)])
    _ = ∑ j ∈ range 10, ((sampler.order.toArray.extract (j * 512) (j * 512 + 512)).toList.map f).sum :=
      sum_congr rfl fun j hj => hs j (mem_range.mp hj)
    _ = (sampler.order.toList.map f).sum := by
      refine (sum_batch_slices (A := Fin 4656) sampler.order.toArray 512 f 10).trans ?_
      have hsize : sampler.order.toArray.size ≤ 10 * 512 := by
        rw [Vector.size_toArray]
        decide
      exact congrArg (fun a : Array (Fin 4656) => (a.toList.map f).sum)
        (Array.extract_eq_self_of_le hsize)
    _ = (((Vector.ofFn (id : Fin 4656 → Fin 4656)).toList).map f).sum :=
      ((divisionAdamWFrozenSample_order_perm (10 * epoch)).toList.map f).sum_eq
    _ = _ := hfull.symm

example (i : Coordinate 8 16 4) := divisionFrozenEpoch_gradient_balance 0 i

end Transformer.Rotate90.CapriMicro
