module

public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpoch

/-!
# Rate shares that correct for the short division batch

Source: `review/flat_spectrum.md`, *Compensating for the short batch with positive rates*.
An exact summation by parts recovers the sample-weighted fresh gradient
from the first moments. The rate shares are positive for all ten actual
batches, and the incoming first moment has a specified coefficient.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

/-- The nine batches of 512 and the final batch of 48, with zero beyond the epoch. -/
def divisionEpochSampleCount (j : ℕ) : ℕ := min 512 (4656 - 512 * j)

/-- The share of the epoch's total rate at step `j`. The subtraction
inverts one step of the first-moment filter on the sample counts. -/
noncomputable def divisionEpochRateShare (j : ℕ) : ℝ :=
  ((divisionEpochSampleCount j : ℝ) - (9 / 10) * divisionEpochSampleCount (j + 1)) / (9264 / 10)

theorem divisionEpochRateShare_pos {j : ℕ} (h : j < 10) : 0 < divisionEpochRateShare j := by
  interval_cases j <;> norm_num [divisionEpochRateShare, divisionEpochSampleCount]

theorem divisionEpochRateShare_sum : ∑ j ∈ range 10, divisionEpochRateShare j = 1 := by
  rw [show (10 : ℕ) = 8 + 1 + 1 from rfl, sum_range_succ, sum_range_succ]
  have hlong (j : ℕ) (hj : j ∈ range 8) : divisionEpochRateShare j = 512 / 9264 := by
    have hj' := mem_range.mp hj
    interval_cases j <;> norm_num [divisionEpochRateShare, divisionEpochSampleCount]
  rw [sum_congr rfl hlong, sum_const, card_range]
  norm_num [divisionEpochRateShare, divisionEpochSampleCount]

example : 0 < divisionEpochRateShare 9 := divisionEpochRateShare_pos (by decide)

/-- At continuation time `10 * epoch + j`, the actual returned batch
has exactly the corresponding sample count, for every seed and state. -/
theorem division_scheduledEpochBatch_length (epoch j : ℕ) (hj : j < 10)
    {s : DivisionAdamWState} {sampler : Reference.Shuffle CapriMini.fullTraining.rows}
    {batch : List (Fin 9312)}
    (hb : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + (10 * epoch + j))
      s.table s.sampler = some (sampler, batch)) :
    batch.length = divisionEpochSampleCount j := by
  have hindex : (2000 + (10 * epoch + j)) % CapriMini.batchesPerEpoch CapriMini.fullTraining = j := by
    change (2000 + (10 * epoch + j)) % 10 = j
    omega
  rw [scheduledBatch_slots hb, hindex]
  simp only [CapriMini.batchSlots, List.length_map, Array.length_toList, Array.size_extract,
    Vector.size_toArray, CapriMini.batchSize, show (CapriMini.fullTraining.rows : ℕ) = 4656 from rfl,
    divisionEpochSampleCount]
  omega

example (s : DivisionAdamWState) :
    ∃ sampler batch, CapriMini.scheduledBatch CapriMini.fullTraining (2000 + (10 * 0 + 9))
      s.table s.sampler = some (sampler, batch) ∧ batch.length = 48 := by
  obtain ⟨⟨sampler, batch⟩, h⟩ := CapriMini.scheduledBatch_total CapriMini.fullTraining
    (2000 + (10 * 0 + 9)) s.table s.sampler
  exact ⟨sampler, batch, h, division_scheduledEpochBatch_length 0 9 (by decide) h⟩

private theorem sum_moment_differences (β : ℝ) (weight moment gradient : ℕ → ℝ) (n : ℕ)
    (h : ∀ j < n, moment (j + 1) = β * moment j + (1 - β) * gradient j) :
    (∑ j ∈ range n, (weight j - β * weight (j + 1)) * moment (j + 1)) =
      (1 - β) * (∑ j ∈ range n, weight j * gradient j) +
        β * (weight 0 * moment 0 - weight n * moment n) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ]
    have hprev := ih (fun j hj => h j (hj.trans (Nat.lt_succ_self _)))
    linear_combination hprev + weight n * h n (Nat.lt_succ_self _)

/-- With these positive rate shares, the mean first moment is exactly
`97/193` times the sample-weighted fresh gradient plus `96/193` times
the retained starting moment. The gradients can be at moving weights. -/
theorem divisionEpochRateShare_moment (moment gradient : ℕ → ℝ)
    (h : ∀ j < 10, moment (j + 1) = (9 / 10) * moment j + (1 - 9 / 10) * gradient j) :
    (∑ j ∈ range 10, divisionEpochRateShare j * moment (j + 1)) =
      (97 / 193) * ((∑ j ∈ range 10, (divisionEpochSampleCount j : ℝ) * gradient j) / 4656) +
        (96 / 193) * moment 0 := by
  have hb := sum_moment_differences (9 / 10) (fun j => (divisionEpochSampleCount j : ℝ))
    moment gradient 10 h
  norm_num only [show divisionEpochSampleCount 0 = 512 from rfl,
    show divisionEpochSampleCount 10 = 0 from rfl, Nat.cast_ofNat, Nat.cast_zero,
    zero_mul, sub_zero] at hb
  have he : (∑ j ∈ range 10, divisionEpochRateShare j * moment (j + 1)) =
      (∑ j ∈ range 10,
        ((divisionEpochSampleCount j : ℝ) - (9 / 10) * divisionEpochSampleCount (j + 1)) *
          moment (j + 1)) / (9264 / 10) := by
    rw [sum_div]
    apply sum_congr rfl
    intro j _
    unfold divisionEpochRateShare
    ring
  rw [he, hb]
  ring

example (m₀ : ℝ) :=
  divisionEpochRateShare_moment (fun _ => m₀) (fun _ => m₀) (fun _ _ => by ring)

end Transformer.Rotate90.CapriMicro
