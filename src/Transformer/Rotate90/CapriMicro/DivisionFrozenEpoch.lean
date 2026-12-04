module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWFrozen
public import Transformer.Rotate90.Reference.ShufflePermutation

/-!
# The frozen continuation reads a permutation in each native epoch

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
At each complete epoch after update 2000, the reference sampler
reshuffles the training positions once. The nine long batches and
the short final batch partition that same order.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open CapriMini Reference

/-- The scheduled batch consists of its slice in the returned sampler order. -/
theorem scheduledBatch_slots {size : TrainingSize} {t : ℕ}
    {table : Vector (Fin 9312) 9312} {sampler next : Shuffle size.rows} {batch : List (Fin 9312)}
    (h : scheduledBatch size t table sampler = some (next, batch)) :
    batch = batchSlots size table next (t % batchesPerEpoch size) := by
  by_cases ht : 0 < t ∧ t % batchesPerEpoch size = 0
  · cases hs : shuffle sampler with
    | none => simp [scheduledBatch, ht, hs] at h
    | some out =>
      simp [scheduledBatch, ht, hs] at h
      obtain ⟨rfl, rfl⟩ := h
      rw [ht.2]
  · simp [scheduledBatch, ht] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl

private theorem scheduledBatch_order_perm {size : TrainingSize} {t : ℕ}
    {table : Vector (Fin 9312) 9312} {sampler next : Shuffle size.rows} {batch : List (Fin 9312)}
    (h : scheduledBatch size t table sampler = some (next, batch)) :
    next.order.Perm sampler.order := by
  by_cases ht : 0 < t ∧ t % batchesPerEpoch size = 0
  · cases hs : shuffle sampler with
    | none => simp [scheduledBatch, ht, hs] at h
    | some out =>
      simp [scheduledBatch, ht, hs] at h
      rw [← h.1]
      exact shuffle_order_perm hs
  · simp [scheduledBatch, ht] at h
    rw [← h.1]

private theorem initial_sampler_perm {seed : UInt32} {s : DivisionAdamWState}
    (h : divisionAdamWInitial seed = some s) : s.sampler.order.Perm (Vector.ofFn id) := by
  unfold divisionAdamWInitial at h
  cases hs : splitOrder seed <;> cases hb : firstEpoch seed
  all_goals simp [hs, hb] at h
  subst s
  exact firstShuffle_order_perm hb

/-- The original initialized history preserves a permutation of the
training positions for every seed and every rate schedule. -/
theorem scheduledRun_sampler_perm {seed : UInt32} {rates : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hs : ∀ t, scheduledRun rates t seed = some (s t)) (t : ℕ) :
    (s t).sampler.order.Perm (Vector.ofFn id) := by
  induction t with
  | zero => exact initial_sampler_perm (hs 0)
  | succ t ih =>
    obtain ⟨⟨sampler, batch⟩, hb⟩ := scheduledBatch_total fullTraining t (s t).table (s t).sampler
    have hn := Option.some.inj ((scheduledRun_step hs t).symm.trans
      (divisionAdamWStep_eq_some_of_batch _ _ _ _ _ hb))
    rw [hn]
    exact (scheduledBatch_order_perm hb).trans ih

/-- The actual frozen sampler retains a permutation of training positions. -/
theorem divisionAdamWFrozenSample_order_perm (t : ℕ) :
    (divisionAdamWFrozenSample t).1.order.Perm (Vector.ofFn id) := by
  let tail : ℕ → ℝ := fun _ => 0
  choose path hpath using scheduledRun_total (divisionAdamWExtendedRate tail)
  have hstate : divisionAdamWFrozenState t = path (2000 + t) := Option.some.inj
    ((divisionAdamWFrozenState_spec t).symm.trans ((scheduledRun_tail tail t).symm.trans (hpath _)))
  exact (scheduledBatch_order_perm (divisionAdamWFrozenSample_spec t)).trans
    (hstate.symm ▸ scheduledRun_sampler_perm hpath (2000 + t))

/-- The frozen state stores the returned sampler and both actual buffer
insertions, consuming the batch at the retained clock. -/
theorem divisionAdamWFrozenState_succ (t : ℕ) :
    divisionAdamWFrozenState (t + 1) =
      { divisionAdamWFrozenState t with
        sampler := (divisionAdamWFrozenSample t).1
        optimizer := fun i => Grokking.AdamW.scalarNativeStep (9 / 10) (98 / 100)
          (1 / 100000000) (1 / 100) 0 ((divisionAdamWFrozenState t).optimizer i)
          (divisionAdamWFrozenGradient t i) } := by
  have h := Option.some.inj ((divisionAdamWContinuation_step divisionAdamWFrozenState_spec t).symm.trans
    (divisionAdamWStep_eq_some_of_batch 0 (2000 + t) (divisionAdamWFrozenState t)
      (divisionAdamWFrozenSample t).1 (divisionAdamWFrozenSample t).2 (divisionAdamWFrozenSample_spec t)))
  simpa only [divisionAdamWFrozenWeights, divisionAdamWFrozenGradient] using h

theorem divisionAdamWFrozenTable (t : ℕ) :
    (divisionAdamWFrozenState t).table = (divisionAdamWFrozenState 0).table := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [divisionAdamWFrozenState_succ]
    exact ih

private theorem divisionFrozenEpoch_index (epoch j : ℕ) (hj : j < 10) :
    (2000 + (10 * epoch + j)) % batchesPerEpoch fullTraining = j := by
  change (2000 + (10 * epoch + j)) % 10 = j
  omega

private theorem divisionFrozenEpoch_sampler (epoch j : ℕ) (hj : j < 10) :
    (divisionAdamWFrozenSample (10 * epoch + j)).1 = (divisionAdamWFrozenSample (10 * epoch)).1 := by
  induction j with
  | zero => simp only [add_zero]
  | succ j ih =>
    let t := 10 * epoch + (j + 1)
    have hindex : (2000 + t) % batchesPerEpoch fullTraining = j + 1 :=
      divisionFrozenEpoch_index epoch (j + 1) hj
    have hstep : some ((divisionAdamWFrozenState t).sampler,
        batchSlots fullTraining (divisionAdamWFrozenState t).table (divisionAdamWFrozenState t).sampler (j + 1)) =
        some (divisionAdamWFrozenSample t) := by
      simpa [scheduledBatch, hindex] using divisionAdamWFrozenSample_spec t
    have h := congrArg Prod.fst (Option.some.inj hstep)
    change (divisionAdamWFrozenState (10 * epoch + (j + 1))).sampler =
      (divisionAdamWFrozenSample (10 * epoch + (j + 1))).1 at h
    rw [← h, ← Nat.add_assoc, divisionAdamWFrozenState_succ]
    exact ih (by omega)

theorem divisionFrozenEpoch_batch_eq (epoch j : ℕ) (hj : j < 10) :
    (divisionAdamWFrozenSample (10 * epoch + j)).2 =
      batchSlots fullTraining (divisionAdamWFrozenState 0).table
        (divisionAdamWFrozenSample (10 * epoch)).1 j := by
  let t := 10 * epoch + j
  have h := scheduledBatch_slots (next := (divisionAdamWFrozenSample t).1)
    (batch := (divisionAdamWFrozenSample t).2) (divisionAdamWFrozenSample_spec t)
  rw [show t = 10 * epoch + j by rfl, divisionFrozenEpoch_index epoch j hj,
    divisionFrozenEpoch_sampler epoch j hj, divisionAdamWFrozenTable] at h
  exact h

/-- The epoch uses the actual long and short batch lengths. -/
theorem divisionFrozenEpoch_batch_length (epoch j : ℕ) (hj : j < 10) :
    (divisionAdamWFrozenSample (10 * epoch + j)).2.length = if j < 9 then 512 else 48 := by
  rw [divisionFrozenEpoch_batch_eq epoch j hj]
  simp only [batchSlots, List.length_map, Array.length_toList, Array.size_extract, Vector.size_toArray,
    batchSize, show (fullTraining.rows : ℕ) = 4656 from rfl]
  split_ifs <;> omega

example (epoch : ℕ) := divisionFrozenEpoch_batch_length epoch 9 (by decide)

end Transformer.Rotate90.CapriMicro
