module

public import Transformer.Rotate90.CapriMicro.DivisionCycleAverageTracking

/-!
# Weighted decay targets and gains for one native cycle

Source: `review/flat_spectrum.md`, *Changing rates at a reached native checkpoint*.
The batch phase follows the absolute sampler index. The coefficient in
the exact block update follows the elapsed time in the rate schedule.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset

/-- The fixed-point map determined by the decay and the batch-cycle directions. -/
noncomputable def divisionCycleTarget (p : ℕ) (batch : ℕ → List (Fin 9312)) (w : Weights 8 16 4) :
    Weights 8 16 4 :=
  fun i => -100 * ((∑ r ∈ range p, divisionFrozenCycleDirection w p batch i r) / p)

/-- The decay target averaged with the prescribed effective rates. -/
noncomputable def divisionCycleWeightedTarget (p : ℕ) (batch : ℕ → List (Fin 9312))
    (effective : ℕ → ℝ) (w : Weights 8 16 4) : Weights 8 16 4 :=
  fun i => -100 * ((∑ r ∈ range p, effective r * divisionFrozenCycleDirection w p batch i r) /
    (∑ r ∈ range p, effective r))

/-- The weighted decay target after choosing a new rate origin.
The frozen directions use the original sampler indices. -/
noncomputable def divisionCycleWeightedTargetAt (anchor p : ℕ) (batch : ℕ → List (Fin 9312))
    (effective : ℕ → ℝ) (w : Weights 8 16 4) : Weights 8 16 4 :=
  fun i => -100 * ((∑ r ∈ range p, effective r * divisionFrozenCycleDirection w p batch i (anchor + r)) /
    (∑ r ∈ range p, effective r))

/-- Moving the rate origin by whole periods preserves its weighted target. -/
theorem divisionCycleWeightedTargetAt_add_mul (anchor n p : ℕ) (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (effective : ℕ → ℝ) (w : Weights 8 16 4) :
    divisionCycleWeightedTargetAt (anchor + n * p) p batch effective w =
      divisionCycleWeightedTargetAt anchor p batch effective w := by
  funext i
  have he (r : ℕ) : divisionFrozenCycleDirection w p batch i (anchor + n * p + r) =
      divisionFrozenCycleDirection w p batch i (anchor + r) := by
    rw [add_right_comm anchor (n * p) r]
    exact (divisionFrozenCycleDirection_periodic w p hp hperiod i).nat_mul n (anchor + r)
  simp only [divisionCycleWeightedTargetAt, he]

/-- A period-aligned switch has the same weighted target as the original rate origin. -/
theorem divisionCycleWeightedTargetAt_mul (n p : ℕ) (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (effective : ℕ → ℝ) (w : Weights 8 16 4) :
    divisionCycleWeightedTargetAt (n * p) p batch effective w = divisionCycleWeightedTarget p batch effective w := by
  have h := divisionCycleWeightedTargetAt_add_mul 0 n p hp hperiod effective w
  rw [Nat.zero_add] at h
  rw [h]
  funext i
  simp only [divisionCycleWeightedTargetAt, divisionCycleWeightedTarget, Nat.zero_add]

/-- The coefficient of the cycle's weighted direction in the update from
one period boundary to the next. -/
noncomputable def divisionCycleBlockGain (initial total : ℝ) (n : ℕ) : ℝ :=
  total / (100 * initial⁻¹ + ((n : ℝ) + 1) * total)

/-- Making the initial decay scale small bounds every native block gain. -/
theorem divisionCycleBlockGain_le_initial {initial total : ℝ} (hi : 0 < initial) (ht : 0 ≤ total)
    (n : ℕ) : divisionCycleBlockGain initial total n ≤ initial * total / 100 := by
  have hb : 0 < 100 * initial⁻¹ := by positivity
  unfold divisionCycleBlockGain
  calc
    _ ≤ total / (100 * initial⁻¹) :=
      div_le_div_of_nonneg_left ht hb (le_add_of_nonneg_right (by positivity))
    _ = _ := by field_simp [hi.ne']

theorem divisionCycleBlockGain_bounds {initial total : ℝ} (hi : 0 < initial) (ht : 0 < total) :
    (∀ n, divisionCycleBlockGain initial total n ∈ Set.Icc 0 1) ∧
    ¬ Summable (divisionCycleBlockGain initial total) := by
  let C := 100 * initial⁻¹
  have hC : 0 < C := by dsimp only [C]; positivity
  refine ⟨fun n => ⟨by unfold divisionCycleBlockGain; positivity, ?_⟩, ?_⟩
  · apply (div_le_one (by positivity)).mpr
    change total ≤ C + ((n : ℝ) + 1) * total
    nlinarith only [hC, mul_nonneg (Nat.cast_nonneg (α := ℝ) n) ht.le]
  · intro hsum
    have hcoef : 0 < total / (C + total) := by positivity
    have hinv : Summable (fun n : ℕ => ((n : ℝ) + 1)⁻¹) := by
      apply (summable_mul_left_iff hcoef.ne').mp
      apply hsum.of_nonneg_of_le (fun _ => by positivity)
      intro n
      change total / (C + total) * ((n : ℝ) + 1)⁻¹ ≤ total / (C + ((n : ℝ) + 1) * total)
      rw [← div_eq_mul_inv, div_div]
      apply div_le_div_of_nonneg_left ht.le (by positivity)
      nlinarith only [mul_nonneg hC.le (Nat.cast_nonneg (α := ℝ) n)]
    exact Real.not_summable_natCast_inv ((summable_nat_add_iff 1).mp
      (by simpa only [Nat.cast_add, Nat.cast_one] using hinv))

example := divisionCycleBlockGain_bounds (initial := 1) (total := 1) zero_lt_one zero_lt_one

end Transformer.Rotate90.CapriMicro
