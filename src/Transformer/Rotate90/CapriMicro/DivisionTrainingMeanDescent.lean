module

public import Transformer.Rotate90.CapriMicro.DivisionNativeEpochMean

/-!
# A descent test from the full native training gradient

Source: `review/flat_spectrum.md`, *Removing the short-batch bias from
the phase descent test*. The native phase comparison permits a
factor of two. Deconvolving the sample counts over an epoch then
controls the projections of all steady first moments from the
ordinary training mean on the seed's own split.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW
open scoped Topology

/-- The exact sample-weighted scalar batch means recover the fixed
training mean in each epoch of the native continuation. -/
private theorem divisionContinuation_weightedBatchMean_eq_training {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (f : Fin 9312 → ℝ) (epoch : ℕ) :
    let g (j : ℕ) := divisionBatchMean f
      (divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2
    (∑ j ∈ range 10, (divisionEpochSampleCount j : ℝ) * g j) / 4656 =
      divisionTrainingRowMean (state 0).table f := by
  let g (j : ℕ) := divisionBatchMean f
    (divisionContinuationSample (state (10 * epoch + j)) (10 * epoch + j)).2
  have hm : cycleMean 10 g = (291 / 320 : ℝ) * divisionTrainingRowMean (state 0).table f +
      (29 / 320 : ℝ) * g 9 := divisionContinuation_epochMean_eq_training_short hpath f epoch
  have hs (j : ℕ) (hj : j ∈ range 9) : divisionEpochSampleCount j = 512 := by
    have := mem_range.mp hj
    unfold divisionEpochSampleCount
    omega
  change (∑ j ∈ range 10, (divisionEpochSampleCount j : ℝ) * g j) / 4656 = _
  rw [sum_range_succ, sum_congr rfl (fun j hj => by rw [hs j hj]), ← mul_sum]
  rw [cycleMean, sum_range_succ] at hm
  norm_num only [show divisionEpochSampleCount 9 = 48 from rfl, Nat.cast_ofNat] at hm ⊢
  linarith only [hm]

/-- Factor-two comparability on the exact periodic sampler bounds every
projected moment by `388/11` times the unweighted training mean. -/
theorem divisionPeriodicMoment_le_trainingMean_of_factorTwo {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    {q : ℕ} (hq : 0 < q) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch (10 * q))
    (cut : ℕ) (htail : ∀ t, 10 * cut ≤ t → (divisionContinuationSample (state t) t).2 = batch t)
    (f : Fin 9312 → ℝ)
    (hfactor : let m := periodicMoment (9 / 10) (10 * q) (fun t => divisionBatchMean f (batch t))
      ∀ r s, m r ≤ 2 * m s) (r : ℕ) :
    let m := periodicMoment (9 / 10) (10 * q) (fun t => divisionBatchMean f (batch t))
    0 ≤ m r ∧ m r ≤ (388 / 11 : ℝ) * divisionTrainingRowMean (state 0).table f := by
  let g (t : ℕ) := divisionBatchMean f (batch t)
  let m := periodicMoment (9 / 10) (10 * q) g
  have hm : Function.Periodic m (10 * q) := periodicMoment_periodic _ _ _
    (Nat.mul_pos (by decide) hq) (by norm_num) (by norm_num) (hper.comp (divisionBatchMean f))
  have hcompare (i j : ℕ) : m i ≤ 2 * m j := hfactor i j
  have hr : 0 ≤ m r := by linarith only [hcompare r r]
  let start (e : ℕ) := 10 * (cut + e)
  have hnext (e : ℕ) : start (e + 1) = start e + 10 := by simp [start, Nat.add_assoc, Nat.mul_add]
  have hreturn : start q = start 0 + 10 * q := by simp [start, Nat.mul_add]
  have hnondecreasing : ∃ e, m (start e) ≤ m (start e + 10) := by
    by_contra! h
    have hstep (e : ℕ) : m (start (e + 1)) < m (start e) := by rw [hnext]; exact h e
    have hd : m (start q) < m (start 0) :=
      strictAnti_nat_of_succ_lt (f := fun e => m (start e)) hstep hq
    have heq : m (start q) = m (start 0) := by rw [hreturn, hm]
    exact hd.ne heq
  obtain ⟨e, hend⟩ := hnondecreasing
  let u := start e
  have hu : 10 * cut ≤ u := Nat.mul_le_mul_left _ (Nat.le_add_right _ _)
  have hmean : (∑ j ∈ range 10, (divisionEpochSampleCount j : ℝ) * g (u + j)) / 4656 =
      divisionTrainingRowMean (state 0).table f := by
    have ha (j : ℕ) : g (u + j) = divisionBatchMean f
        (divisionContinuationSample (state (u + j)) (u + j)).2 :=
      congrArg (divisionBatchMean f) (htail _ (by omega)).symm
    simp only [ha]
    exact divisionContinuation_weightedBatchMean_eq_training hpath f (cut + e)
  have hbalance := divisionEpochRateShare_moment (fun j => m (u + j)) (fun j => g (u + j))
    (fun j _ => by rw [← Nat.add_assoc]; rfl)
  simp only [hmean, Nat.add_zero] at hbalance
  have hlast : divisionEpochRateShare 9 = 10 / 193 := by
    norm_num [divisionEpochRateShare, divisionEpochSampleCount]
  have hfirst : ∑ j ∈ range 9, divisionEpochRateShare j = 183 / 193 := by
    have h := divisionEpochRateShare_sum
    rw [sum_range_succ, hlast] at h
    linarith only [h]
  have hlower : (203 / 386 : ℝ) * m u ≤
      ∑ j ∈ range 10, divisionEpochRateShare j * m (u + (j + 1)) := by
    rw [sum_range_succ]
    calc
      _ = (∑ j ∈ range 9, divisionEpochRateShare j * (m u / 2)) +
          divisionEpochRateShare 9 * m u := by rw [← sum_mul, hfirst, hlast]; ring
      _ ≤ _ := add_le_add
        (sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (by linarith only [hcompare u (u + (j + 1))])
          (divisionEpochRateShare_pos ((mem_range.mp hj).trans (by decide : 9 < 10))).le)
        (mul_le_mul_of_nonneg_left hend (divisionEpochRateShare_pos (by decide : 9 < 10)).le)
  exact ⟨hr, by linarith only [hbalance, hlower, hcompare r u]⟩

/-- At a regular minimum over reached lines, the projections of all
steady first moments are nonnegative and bounded by the full training
gradient projection. A zero training projection then forces every batch
projection to vanish. Neither fact requires enumerating the period. -/
theorem divisionReached_phase_le_trainingMean_of_line_minimum {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ} (hscore : HasFDerivAt score D w)
    (hmin : ∀ z, (∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor)) → score w ≤ score z) :
    ∃ (p : ℕ) (batch : ℕ → List (Fin 9312)), 0 < p ∧ Function.Periodic batch p ∧
      ((fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch) ∧
      (∀ phase, let v := D (divisionZeroEpsilonPhaseMoment w p batch phase)
        0 ≤ v ∧ v ≤ (388 / 11 : ℝ) *
          divisionTrainingRowMean (reference 0).table (divisionProjectedRowGradient w D)) ∧
      (divisionTrainingRowMean (reference 0).table (divisionProjectedRowGradient w D) = 0 →
        ∀ phase, divisionBatchMean (divisionProjectedRowGradient w D) (batch phase) = 0) := by
  obtain ⟨cut, p, σ, batch, hp, _, hper, htail⟩ := divisionContinuation_batch_cycle_factored href
  let q := orderOf σ * p
  have hq : 0 < q := Nat.mul_pos (orderOf_pos σ) hp
  have hperiod : 0 < 10 * q := Nat.mul_pos (by decide) hq
  have hbatch := eventually_atTop.mpr ⟨10 * cut, htail⟩
  let f := divisionProjectedRowGradient w D
  let m := periodicMoment (9 / 10) (10 * q) (fun t => divisionBatchMean f (batch t))
  have hm : Function.Periodic m (10 * q) := periodicMoment_periodic _ _ _
    hperiod (by norm_num) (by norm_num) (hper.comp (divisionBatchMean f))
  have hproject (r : ℕ) : D (divisionZeroEpsilonPhaseMoment w (10 * q) batch r) = m (r + 1) :=
    divisionProjectedPhaseMoment_eq_periodicMoment w D hperiod hper r
  have hfactor (r s : ℕ) : m r ≤ 2 * m s := by
    have hr : r + 10 * q - 1 + 1 = r + 10 * q := by omega
    have hs : s + 10 * q - 1 + 1 = s + 10 * q := by omega
    have hc := (divisionReached_projected_moments_of_line_minimum href hperiod hper hbatch hline
      hreg hscore hmin (r + 10 * q - 1) (s + 10 * q - 1)).2
    rw [hproject, hproject, hr, hs, hm r, hm s] at hc
    exact hc
  have hbound := divisionPeriodicMoment_le_trainingMean_of_factorTwo href hq hper cut htail f hfactor
  refine ⟨10 * q, batch, hperiod, hper, hbatch, ?_, ?_⟩
  · intro phase
    dsimp only
    rw [hproject]
    exact hbound (phase + 1)
  · intro hmean phase
    have hz (t : ℕ) : m t = 0 := by
      obtain ⟨hl, hu⟩ := hbound t
      change m t ≤ _ at hu
      linarith only [hl, hu, hmean]
    have hrec : m (phase + 1) = (9 / 10) * m phase + (1 - 9 / 10) * divisionBatchMean f (batch phase) :=
      rfl
    linarith only [hrec, hz phase, hz (phase + 1)]

/-- A negative projection of the full training gradient is sufficient
for strict native descent to another reached line. -/
theorem divisionReached_line_decreases_score_of_trainingMean {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ} (hscore : HasFDerivAt score D w)
    (hneg : divisionTrainingRowMean (reference 0).table (divisionProjectedRowGradient w D) < 0) :
    ∃ z : Weights 8 16 4, score z < score w ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  by_contra h
  have hmin (z : Weights 8 16 4)
      (hz : ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor)) :
      score w ≤ score z :=
    le_of_not_gt (fun hlt => h ⟨z, hlt, hz⟩)
  obtain ⟨_, _, _, _, _, hbound, _⟩ := divisionReached_phase_le_trainingMean_of_line_minimum
    href hline hreg hscore hmin
  obtain ⟨hl, hu⟩ := hbound 0
  linarith only [hl, hu, hneg]

example {seed : UInt32} {rate : ℕ → ℝ} {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    {q : ℕ} (hq : 0 < q) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch (10 * q))
    (cut : ℕ) (htail : ∀ t, 10 * cut ≤ t → (divisionContinuationSample (state t) t).2 = batch t)
    (r : ℕ) :
    let m := periodicMoment (9 / 10) (10 * q) (fun t => divisionBatchMean (fun _ => 0) (batch t))
    0 ≤ m r ∧ m r ≤ (388 / 11 : ℝ) * divisionTrainingRowMean (state 0).table (fun _ => 0) := by
  apply divisionPeriodicMoment_le_trainingMean_of_factorTwo hpath hq hper cut htail (fun _ => 0) _ r
  dsimp only
  intro i j
  let g (t : ℕ) := divisionBatchMean (fun _ => 0) (batch t)
  have hg : Function.Periodic g (10 * q) := hper.comp (divisionBatchMean (fun _ => 0))
  have hz (k : ℕ) : periodicMoment (9 / 10) (10 * q) g k = 0 := by
    rw [periodicMoment_eq_weighted_sum (Nat.mul_pos (by decide) hq) (by norm_num) (by norm_num) hg]
    simp only [g, divisionBatchMean, List.sum_map_zero, zero_div, mul_zero, sum_const_zero]
  rw [hz i, hz j, mul_zero]

end Transformer.Rotate90.CapriMicro
