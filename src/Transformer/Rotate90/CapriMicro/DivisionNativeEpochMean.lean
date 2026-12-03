module

public import Transformer.Rotate90.CapriMicro.DivisionCycleHistory
public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpochGradient
public import Transformer.Rotate90.CapriMicro.DivisionProjectedPhaseWindow
public import Transformer.Rotate90.CapriMicro.DivisionReflectedPhase

/-!
# Scalar means over a native continuation epoch

Source: `review/flat_spectrum.md`, *A split-based test for reflected phase
descent*. The ten batches visit every training position once. The short
batch has a different weight in the update mean than in the training mean.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open CapriMini Filter Finset Grokking.AdamW
open scoped Topology

/-- The mean of a row statistic over the training positions of the fixed split. -/
noncomputable def divisionTrainingRowMean (table : Vector (Fin 9312) 9312)
    (value : Fin 9312 → ℝ) : ℝ :=
  (∑ a : Fin 4656, value (table.get (a.castLE (by decide)))) / 4656

private theorem divisionContinuation_epoch_batchSum {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (value : Fin 9312 → ℝ) (epoch : ℕ) :
    (∑ j ∈ range 10, ((divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2.map value).sum) =
      ∑ a : Fin 4656, value ((state 0).table.get (a.castLE (by decide))) := by
  let sampler := (state (10 * epoch + 1)).sampler
  obtain ⟨full, hfull, hlink⟩ := divisionContinuation_as_scheduled hpath
  have hp : sampler.order.Perm (Vector.ofFn id) := by
    dsimp only [sampler]
    rw [hlink]
    exact scheduledRun_sampler_perm hfull _
  let row (a : Fin 4656) := value ((state 0).table.get (a.castLE (by decide)))
  refine Eq.trans (sum_congr rfl (fun j hj => ?_)) (divisionEpoch_sum_positions sampler hp row)
  have hbatch := divisionContinuation_batch_eq_epoch hpath epoch (⟨j, mem_range.mp hj⟩ : Fin 10)
  rw [hbatch]
  simp only [batchSlots, List.map_map, row, Function.comp_def, sampler]
  rfl

private theorem divisionContinuation_epoch_batch_length (state : ℕ → DivisionAdamWState)
    (epoch : ℕ) {j : ℕ} (hj : j < 10) :
    (divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2.length =
      if j < 9 then 512 else 48 := by
  let sample := divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)
  have hlen : sample.2.length = divisionEpochSampleCount j :=
    division_scheduledEpochBatch_length epoch j hj (s := state (10 * epoch + j))
      (sampler := sample.1) (batch := sample.2) (divisionContinuationSample_spec _ _)
  change sample.2.length = _
  rw [hlen]
  unfold divisionEpochSampleCount
  split_ifs <;> omega

/-- Each native epoch has the sample mean with weight `291/320` and the
actual short-batch mean with weight `29/320` in its update mean. -/
theorem divisionContinuation_epochMean_eq_training_short {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (value : Fin 9312 → ℝ) (epoch : ℕ) :
    let g (j : ℕ) := divisionBatchMean value
      (divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2
    cycleMean 10 g = (291 / 320 : ℝ) * divisionTrainingRowMean (state 0).table value + (29 / 320 : ℝ) * g 9 := by
  let g (j : ℕ) := divisionBatchMean value
      (divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2
  have hterm (j : ℕ) (hj : j ∈ range 10) :
      (if j < 9 then (512 : ℝ) else 48) * g j =
        ((divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2.map value).sum := by
    let batch := (divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2
    have hlen : (batch.length : ℝ) = if j < 9 then (512 : ℝ) else 48 := by
      change (((divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2.length : ℕ) : ℝ) = _
      rw [divisionContinuation_epoch_batch_length state epoch (mem_range.mp hj)]
      split_ifs <;> norm_num
    have hp : 0 < (batch.length : ℝ) := by
      rw [hlen]
      split_ifs <;> norm_num
    change (if j < 9 then (512 : ℝ) else 48) * divisionBatchMean value batch = _
    rw [← hlen, divisionBatchMean, mul_div_cancel₀ _ hp.ne']
  have hsum := (sum_congr rfl hterm).trans (divisionContinuation_epoch_batchSum hpath value epoch)
  rw [sum_range_succ] at hsum
  have hlong : (∑ j ∈ range 9, (if j < 9 then (512 : ℝ) else 48) * g j) =
      512 * (∑ j ∈ range 9, g j) := by
    rw [mul_sum]
    exact sum_congr rfl fun _ hj => by rw [ite_eq_left (mem_range.mp hj)]
  rw [hlong, ite_eq_right (lt_irrefl 9)] at hsum
  change cycleMean 10 g = _
  unfold cycleMean divisionTrainingRowMean
  rw [sum_range_succ]
  norm_num only [Nat.cast_ofNat]
  linarith only [hsum]

/-- A single cutoff bounds the actual short-batch mean using the positive
surplus of each training row above that cutoff. The bound works for every
permutation visited by the seed's sampler. -/
theorem divisionContinuation_shortMean_le_training_surplus {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (value : Fin 9312 → ℝ) (cutoff : ℝ) (epoch : ℕ) :
    divisionBatchMean value (divisionContinuationSample (state (10 * epoch + 9)) (10 * epoch + 9)).2 ≤
      cutoff + (∑ a : Fin 4656, max 0 (value ((state 0).table.get (a.castLE (by decide))) - cutoff)) / 48 := by
  let surplus (slot : Fin 9312) := max 0 (value slot - cutoff)
  let batch := (divisionContinuationSample (state (10 * epoch + 9)) (10 * epoch + 9)).2
  have hlen : batch.length = 48 := by
    exact (divisionContinuation_epoch_batch_length state epoch (j := 9) (by decide)).trans (by decide)
  have hsplit : (batch.map value).sum ≤ 48 * cutoff + (batch.map surplus).sum := by
    calc
      _ ≤ (batch.map (fun s => cutoff + surplus s)).sum :=
        List.sum_le_sum fun s _ => by
          have h := le_max_right (0 : ℝ) (value s - cutoff)
          change value s ≤ cutoff + max 0 (value s - cutoff)
          linarith only [h]
      _ = _ := by
        rw [List.sum_map_add]
        change (batch.map (Function.const _ cutoff)).sum + _ = _
        rw [List.map_const, List.sum_replicate, hlen, nsmul_eq_mul]
        norm_num
  have hsum : (batch.map surplus).sum ≤ ∑ a : Fin 4656, surplus ((state 0).table.get (a.castLE (by decide))) := by
    rw [← divisionContinuation_epoch_batchSum hpath surplus epoch]
    let sums (j : ℕ) :=
      ((divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2.map surplus).sum
    change sums 9 ≤ ∑ j ∈ range 10, sums j
    exact single_le_sum (f := sums) (fun _ _ => List.sum_nonneg (fun a ha => by
      obtain ⟨slot, _, rfl⟩ := List.mem_map.mp ha
      exact le_max_left _ _)) (by decide : 9 ∈ range 10)
  change (batch.map value).sum / batch.length ≤ cutoff + (∑ a : Fin 4656, surplus _) / 48
  rw [hlen]
  norm_num only [Nat.cast_ofNat]
  linarith only [hsplit, hsum]

example {seed : UInt32} {rate : ℕ → ℝ} {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t)) (epoch : ℕ) :
    divisionBatchMean (fun _ => 0) (divisionContinuationSample (state (10 * epoch + 9)) (10 * epoch + 9)).2 ≤ 0 := by
  simpa using divisionContinuation_shortMean_le_training_surplus hpath (fun _ => 0) 0 epoch

private theorem cycleMean_eq_epochMean {g : ℕ → ℝ} {q : ℕ}
    (hper : Function.Periodic g (10 * q)) (cut : ℕ) :
    cycleMean (10 * q) g = cycleMean q (fun e => cycleMean 10 (fun j => g (10 * (cut + e) + j))) := by
  rw [← cycleMean_shift hper (10 * cut), Nat.mul_comm 10 q, cycleMean_blocks]
  simp only [cycleMean, ← sum_div, div_div]
  rw [sum_comm (s := range 10), mul_comm (q : ℝ)]
  congr 1
  refine sum_congr rfl fun e _ => sum_congr rfl fun j _ => congrArg g ?_
  ring

/-- The row-only upper bound includes the extra weight of the short batch. -/
noncomputable def divisionUpdateMeanUpper (table : Vector (Fin 9312) 9312)
    (f : Fin 9312 → ℝ) (cutoff : ℝ) : ℝ :=
  (291 / 320 : ℝ) * divisionTrainingRowMean table f + (29 / 320 : ℝ) *
    (cutoff + (∑ a : Fin 4656, max 0 (f (table.get (a.castLE (by decide))) - cutoff)) / 48)

/-- This upper bound holds on any epoch-aligned period of the exact sampler. -/
theorem divisionContinuation_cycleMean_le_training_surplus {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    {q : ℕ} (hq : 0 < q) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch (10 * q))
    (cut : ℕ) (htail : ∀ t, 10 * cut ≤ t → (divisionContinuationSample (state t) t).2 = batch t)
    (f : Fin 9312 → ℝ) (cutoff : ℝ) :
    cycleMean (10 * q) (fun t => divisionBatchMean f (batch t)) ≤ divisionUpdateMeanUpper (state 0).table f cutoff := by
  let g := fun t => divisionBatchMean f (batch t)
  have hg : Function.Periodic g (10 * q) := hper.comp (divisionBatchMean f)
  change cycleMean (10 * q) g ≤ _
  rw [cycleMean_eq_epochMean hg cut, ← cycleMean_const hq (divisionUpdateMeanUpper (state 0).table f cutoff)]
  apply cycleMean_mono
  intro e
  have heq (j : ℕ) : g (10 * (cut + e) + j) =
      divisionBatchMean f (divisionContinuationSample (state (10 * (cut + e) + j)) (10 * (cut + e) + j)).2 :=
    congrArg (divisionBatchMean f) (htail _ (by omega)).symm
  simp only [heq]
  rw [divisionContinuation_epochMean_eq_training_short hpath]
  have hshort := divisionContinuation_shortMean_le_training_surplus hpath f cutoff (cut + e)
  have hmul := mul_le_mul_of_nonneg_left hshort (by norm_num : (0 : ℝ) ≤ 29 / 320)
  exact add_le_add_right hmul ((291 / 320 : ℝ) * divisionTrainingRowMean (state 0).table f)

/-- A negative upper bound on the update mean from the fixed training
split gives a reflected descent phase. Only the projected row values and
one short-batch cutoff enter the sign check. -/
theorem divisionReached_line_decreases_score_of_split_mean {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ} (hscore : HasFDerivAt score D w)
    (cutoff : ℝ)
    (hneg : divisionUpdateMeanUpper (reference 0).table (divisionProjectedRowGradient w D) cutoff < 0) :
    ∃ z : Weights 8 16 4, score z < score w ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let f := divisionProjectedRowGradient w D
  obtain ⟨cut, p, σ, batch, hp, _, hper, htail⟩ := divisionContinuation_batch_cycle_factored href
  let q := orderOf σ * p
  let g (t : ℕ) := divisionBatchMean f (batch t)
  have hq : 0 < q := Nat.mul_pos (orderOf_pos σ) hp
  have hperiod : 0 < 10 * q := Nat.mul_pos (by decide) hq
  have hg : Function.Periodic g (10 * q) := hper.comp (divisionBatchMean f)
  have hmean := divisionContinuation_cycleMean_le_training_surplus href hq hper cut htail f cutoff
  have hphase : ∃ phase, D (divisionZeroEpsilonPhaseMoment w (10 * q) batch phase) < 0 := by
    by_contra! h
    have hnonneg := cycleMean_mono (p := 10 * q) (fun t =>
      (divisionProjectedPhaseMoment_eq_periodicMoment w D hperiod hper t) ▸ h t)
    rw [cycleMean_const hperiod 0, cycleMean_periodicMoment (9 / 10) g hperiod (by norm_num) (by norm_num) hg]
      at hnonneg
    exact (not_lt_of_ge (hnonneg.trans hmean)) hneg
  obtain ⟨phase, hdown⟩ := hphase
  exact divisionReached_line_decreases_score_of_reflected_phase href hperiod hper
    (eventually_atTop.mpr ⟨10 * cut, htail⟩) hline phase hreg hscore hdown

end Transformer.Rotate90.CapriMicro
