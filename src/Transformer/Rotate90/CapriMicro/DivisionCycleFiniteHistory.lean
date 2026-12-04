module

public import Transformer.Rotate90.CapriMicro.DivisionCycleMaps
public import Transformer.Grokking.AdamW.PeriodicWindowDerivative

/-!
# Estimating the weighted native cycle from short histories

Source: `review/flat_spectrum.md`, *A finite history for each selected phase*.
The exact frozen target uses both periodic buffers. A separately
computed window estimate has an explicit uniform error in the native
weight norm, so it can be used to bound the true balance defect.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Grokking.AdamW

/-- A bound on individual row gradients bounds every batch mean,
including any repeated rows or an empty batch. This bound is
independent of the sampler period. -/
theorem divisionBatchGradient_exists_bound (w : Weights 8 16 4) :
    ∃ B ≥ 0, ∀ batch : List (Fin 9312), ∀ i, |divisionBatchGradient CapriMini.epsilon w batch i| ≤ B := by
  let input (slot : Fin 9312) (i : Coordinate 8 16 4) :=
    let (a, b) := Reference.operands slot
    CapriNorm.WithEpsilon.rowGradient CapriMini.epsilon w a b (division97Label a b) i
  let value (i : Fin 9312 × Coordinate 8 16 4) := |input i.1 i.2|
  obtain ⟨upper, hupper⟩ := (Set.finite_range value).bddAbove
  let B := max 0 upper
  have hB : 0 ≤ B := le_max_left _ _
  have hrow (slot : Fin 9312) (i : Coordinate 8 16 4) : |input slot i| ≤ B :=
    (hupper (Set.mem_range_self (f := value) (slot, i))).trans (le_max_right _ _)
  have hsum (i : Coordinate 8 16 4) (l : List (Fin 9312)) :
      |(l.map fun slot => input slot i).sum| ≤ (l.length : ℝ) * B := by
    induction l with
    | nil => simp only [List.map_nil, List.sum_nil, List.length_nil, Nat.cast_zero, zero_mul, abs_zero, le_rfl]
    | cons slot l ih =>
      rw [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_succ, add_mul, one_mul]
      exact (abs_add_le _ _).trans ((add_le_add (hrow slot i) ih).trans_eq (add_comm _ _))
  refine ⟨B, hB, fun batch i => ?_⟩
  change |(batch.map fun slot => input slot i).sum / (batch.length : ℝ)| ≤ B
  have hlen : 0 ≤ (batch.length : ℝ) := by positivity
  rw [abs_div, abs_of_nonneg hlen]
  by_cases hz : (batch.length : ℝ) = 0
  · rw [hz, div_zero]
    exact hB
  · exact (div_le_iff₀ (lt_of_le_of_ne hlen (Ne.symm hz))).mpr
      (by rw [mul_comm]; exact hsum i batch)

/-- The finite-history estimate of one exact frozen direction. -/
noncomputable def divisionFrozenCycleWindowDirection (w : Weights 8 16 4)
    (p : ℕ) (batch : ℕ → List (Fin 9312)) (i : Coordinate 8 16 4) (phase length : ℕ) : ℝ :=
  periodicWindowDirection (9 / 10) (98 / 100) (1 / 100000000) p
    (fun t => divisionBatchGradient CapriMini.epsilon w (batch t) i) phase length

/-- The geometric direction error in the native optimizer units. -/
noncomputable def divisionCycleWindowDirectionError (B : ℝ) (length : ℕ) : ℝ :=
  B * ((9 / 10 : ℝ) ^ length + (17 / 10) * Real.sqrt ((98 / 100 : ℝ) ^ length)) / (1 / 100000000)

/-- A recent history estimates the true periodic direction uniformly
at the chosen weights, including coordinates with zero variance. -/
theorem divisionFrozenCycleDirection_window_error (w : Weights 8 16 4)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (i : Coordinate 8 16 4) {B : ℝ}
    (hB : ∀ t, |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B) (phase length : ℕ) :
    |divisionFrozenCycleDirection w p batch i phase - divisionFrozenCycleWindowDirection w p batch i phase length| ≤
      divisionCycleWindowDirectionError B length :=
  abs_periodicDirection_sub_window_le hp
    (hperiod.comp fun s => divisionBatchGradient CapriMini.epsilon w s i) (by norm_num) hB phase length

/-- The same phase weighting as the true native target, evaluated on
finite histories. Zero weights contribute no direction to this sum. -/
noncomputable def divisionCycleWeightedWindowTargetAt (anchor p length : ℕ)
    (batch : ℕ → List (Fin 9312)) (effective : ℕ → ℝ) (w : Weights 8 16 4) : Weights 8 16 4 :=
  fun i => -100 * ((∑ r ∈ range p, effective r * divisionFrozenCycleWindowDirection w p batch i
    (anchor + r) length) / (∑ r ∈ range p, effective r))

/-- In the sup norm the error bound picks up only the decay factor.
The number of phases and the number of parameters add no factor. -/
theorem divisionCycleWeightedTargetAt_window_error (anchor length : ℕ) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (effective : ℕ → ℝ) (heff : ∀ r < p, 0 ≤ effective r)
    (htotal : 0 < ∑ r ∈ range p, effective r) (w : Weights 8 16 4) {B : ℝ}
    (hB : ∀ i t, |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B) :
    ‖divisionCycleWeightedTargetAt anchor p batch effective w -
      divisionCycleWeightedWindowTargetAt anchor p length batch effective w‖ ≤
        100 * divisionCycleWindowDirectionError B length := by
  let total := ∑ r ∈ range p, effective r
  let error := divisionCycleWindowDirectionError B length
  have hB₀ : 0 ≤ B := (abs_nonneg _).trans (hB (.inl (0, (0, 0))) 0)
  have herr : 0 ≤ error := by unfold error divisionCycleWindowDirectionError; positivity
  apply (pi_norm_le_iff_of_nonneg (mul_nonneg (by norm_num) herr)).mpr
  intro i
  let diff (r : ℕ) := divisionFrozenCycleDirection w p batch i (anchor + r) -
    divisionFrozenCycleWindowDirection w p batch i (anchor + r) length
  have herror (r : ℕ) : |diff r| ≤ error :=
    divisionFrozenCycleDirection_window_error w hp hperiod i (hB i) (anchor + r) length
  rw [Real.norm_eq_abs]
  change |(-100 : ℝ) * ((∑ r ∈ range p, effective r * _) / total) -
    (-100 : ℝ) * ((∑ r ∈ range p, effective r * _) / total)| ≤ 100 * error
  rw [← mul_sub, ← sub_div, ← sum_sub_distrib]
  have hd : (∑ r ∈ range p, (effective r * divisionFrozenCycleDirection w p batch i (anchor + r) -
      effective r * divisionFrozenCycleWindowDirection w p batch i (anchor + r) length)) =
        ∑ r ∈ range p, effective r * diff r :=
    sum_congr rfl fun r _ => (mul_sub _ _ _).symm
  rw [hd, abs_mul, show |(-100 : ℝ)| = 100 by norm_num, abs_div, abs_of_pos htotal]
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  apply (div_le_iff₀ htotal).mpr
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [show error * total = ∑ r ∈ range p, effective r * error by rw [← sum_mul, mul_comm]]
  apply sum_le_sum
  intro r hr
  have he := heff r (mem_range.mp hr)
  rw [abs_mul, abs_of_nonneg he]
  exact mul_le_mul_of_nonneg_left (herror r) he

end Transformer.Rotate90.CapriMicro
