module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Analysis.Convex.SpecificFunctions.Basic
public import Mathlib.Analysis.Convex.Jensen
public import Transformer.Rotate90.CapriNanoVersionTwo.RivalOffsets

/-!
# A loss floor for two additive cosine pairs

Source: `experiments/capri_nano/cosine_capacity.md`, "From two even gaps to
the loss". The scores are indexed relative to the sum, in units of the
first frequency, with the correct logit subtracted. The reflected offsets
have the same cosine. Their sine contributions can be arbitrary.

The bound uses an upper envelope for the even part of the mean training
profile. For two selected modes, take their positive cosine amplitudes
and bound the remaining contribution by twice the other positive mass.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Real (exp log)
open Finset

/-- Cross-entropy when offset zero has relative logit zero. -/
noncomputable def profileLoss (score : ℕ → ℝ) : ℝ :=
  log (∑ offset ∈ range 97, exp (score offset))

private theorem partitionPositive (score : ℕ → ℝ) :
    0 < ∑ offset ∈ range 97, exp (score offset) :=
  sum_pos (fun _ _ => Real.exp_pos _) ⟨0, mem_range.mpr (by decide)⟩

variable {Row : Type*} [Fintype Row]

/-- Convexity step in "From two even gaps to the loss". Subtracting each
row's loss normalizes its exponentials to sum to one. -/
theorem meanProfileLoss (score : Row → ℕ → ℝ) (weight : Row → ℝ)
    (nonnegative : ∀ row, 0 ≤ weight row) (unit : ∑ row, weight row = 1) :
    profileLoss (fun offset => ∑ row, weight row * score row offset) ≤
      ∑ row, weight row * profileLoss (score row) := by
  let average := ∑ row, weight row * profileLoss (score row)
  apply (Real.log_le_iff_le_exp (partitionPositive _)).mpr
  apply (div_le_one (Real.exp_pos average)).mp
  rw [sum_div]
  calc
    _ ≤ ∑ offset ∈ range 97, ∑ row,
        weight row * exp (score row offset - profileLoss (score row)) := by
      apply sum_le_sum
      intro offset _
      have bound := convexOn_exp.map_sum_le (fun row _ => nonnegative row) unit
        (fun row _ => Set.mem_univ (score row offset - profileLoss (score row)))
      simp only [smul_eq_mul, mul_sub, sum_sub_distrib] at bound
      rw [← Real.exp_sub]
      exact bound
    _ = 1 := by
      rw [sum_comm, ← unit]
      apply sum_congr rfl
      intro row _
      rw [← mul_sum]
      simp_rw [Real.exp_sub, ← sum_div, profileLoss, Real.exp_log (partitionPositive _),
        div_self (partitionPositive _).ne', mul_one]

example := meanProfileLoss (fun _ : Fin 1 => fun _ => 0) (fun _ => 1)
  (fun _ => by norm_num) (by simp)

/-- The even gap uses both rivals at equal distance from the sum. -/
noncomputable def evenGap (score : ℕ → ℝ) (offset : ℕ) : ℝ :=
  -(score offset + score (97 - offset)) / 2

private theorem oppositeTerms (score : ℕ → ℝ) (offset : ℕ) :
    2 * exp (-evenGap score offset) ≤ exp (score offset) + exp (score (97 - offset)) := by
  have bound := convexOn_exp.2 (Set.mem_univ (score offset))
    (Set.mem_univ (score (97 - offset))) (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
  simp only [smul_eq_mul] at bound
  rw [show -evenGap score offset =
    1 / 2 * score offset + 1 / 2 * score (97 - offset) by unfold evenGap; ring]
  linarith only [bound]

private theorem fourRivals {score : ℕ → ℝ} (correct : score 0 = 0)
    {first second : ℕ} (lower : 1 ≤ first) (ordered : first < second) (upper : second ≤ 48) :
    1 + 2 * exp (-evenGap score first) + 2 * exp (-evenGap score second) ≤
      ∑ offset ∈ range 97, exp (score offset) := by
  have subset : ({0, first, 97 - first, second, 97 - second} : Finset ℕ) ⊆ range 97 := by
    simp only [insert_subset_iff, singleton_subset_iff, mem_range]
    omega
  have bound := sum_le_sum_of_subset_of_nonneg (f := fun offset => exp (score offset))
    subset (fun _ _ _ => (Real.exp_pos _).le)
  simp only [sum_insert (by simp only [mem_insert, mem_singleton]; omega :
    (0 : ℕ) ∉ ({first, 97 - first, second, 97 - second} : Finset ℕ)),
    sum_insert (by simp only [mem_insert, mem_singleton]; omega :
    first ∉ ({97 - first, second, 97 - second} : Finset ℕ)),
    sum_insert (by simp only [mem_insert, mem_singleton]; omega :
    97 - first ∉ ({second, 97 - second} : Finset ℕ)),
    sum_pair (by omega : second ≠ 97 - second), correct, Real.exp_zero] at bound
  linarith only [bound, oppositeTerms score first, oppositeTerms score second]

example := fourRivals (score := fun _ => 0) rfl (first := 1) (second := 10)
  (by decide) (by decide) (by decide)

/-- From two even gaps to the loss, as in the capacity note. The envelope
allows arbitrary antisymmetric perturbations and a uniform residual cost.
Set the cost to twice the positive mass outside the two selected pairs. -/
theorem twoPairLossFloor {score : ℕ → ℝ} (correct : score 0 = 0)
    {ratio : ℕ} (small : ratio ≤ 48) {primary secondary cost : ℝ}
    (primarySign : 0 ≤ primary) (secondarySign : 0 ≤ secondary)
    (envelope : ∀ offset, 1 ≤ offset → offset ≤ 48 →
      evenGap score offset ≤ primary * angularGap (1 * offset) +
        secondary * angularGap (ratio * offset) + cost) :
    log (1 + 5 / 2 * exp (-(1113 / 10000 * (primary + secondary) + cost))) ≤
      profileLoss score := by
  obtain ⟨first, second, weight, conditions, primaryGap, secondaryGap⟩ :=
    simultaneousRivalGaps ratio small
  obtain ⟨lower, ordered, upper, minimumWeight, maximumWeight, _, _⟩ := conditions
  let share : ℝ := weight / 25
  have minimum : 5 ≤ (weight : ℝ) := by exact_mod_cast minimumWeight
  have maximum : (weight : ℝ) ≤ 20 := by exact_mod_cast maximumWeight
  have positive : 0 ≤ share := by unfold share; positivity
  have remainder : 0 ≤ 1 - share := by unfold share; linarith only [maximum]
  have gaps : -(1113 / 10000 * (primary + secondary) + cost) ≤
      share * -evenGap score first + (1 - share) * -evenGap score second := by
    have left := mul_le_mul_of_nonneg_left (envelope first lower (by omega)) positive
    have right := mul_le_mul_of_nonneg_left (envelope second (by omega) upper) remainder
    unfold rivalAverage at primaryGap secondaryGap
    unfold share at left right ⊢
    linarith only [left, right, mul_le_mul_of_nonneg_left primaryGap primarySign,
      mul_le_mul_of_nonneg_left secondaryGap secondarySign]
  have average := convexOn_exp.2 (Set.mem_univ (-evenGap score first))
    (Set.mem_univ (-evenGap score second)) positive remainder (by ring)
  simp only [smul_eq_mul] at average
  have firstWeight : 5 / 2 * share ≤ 2 := by unfold share; linarith only [maximum]
  have secondWeight : 5 / 2 * (1 - share) ≤ 2 := by unfold share; linarith only [minimum]
  apply Real.log_le_log (by positivity)
  apply le_trans _ (fourRivals correct lower ordered upper)
  linarith only [le_trans (Real.exp_le_exp.mpr gaps) average,
    mul_le_mul_of_nonneg_right firstWeight (Real.exp_pos (-evenGap score first)).le,
    mul_le_mul_of_nonneg_right secondWeight (Real.exp_pos (-evenGap score second)).le]

private noncomputable def twoCosines (offset : ℕ) : ℝ :=
  let distance := min offset (97 - offset)
  (-3 : ℝ) * angularGap distance - 4 * angularGap (10 * distance)

private theorem twoCosinesCorrect : twoCosines 0 = 0 := by
  norm_num [twoCosines, angularGap, residueDistance]

private theorem twoCosinesEnvelope (offset : ℕ) (upper : offset ≤ 48) :
    evenGap twoCosines offset ≤ 3 * angularGap (1 * offset) +
      4 * angularGap (10 * offset) + 0 := by
  have forward : min offset (97 - offset) = offset := min_eq_left (by omega)
  have backward : min (97 - offset) (97 - (97 - offset)) = offset := by
    rw [min_eq_right (by omega)]
    omega
  simp only [evenGap, twoCosines, forward, backward, one_mul]
  linarith

example := twoCosinesEnvelope 1 (by decide)

example := twoPairLossFloor twoCosinesCorrect (ratio := 10) (by decide)
  (primary := 3) (secondary := 4) (cost := 0) (by norm_num) (by norm_num)
  (fun offset _ upper => twoCosinesEnvelope offset upper)

/-- The mean training loss cannot cross the two-pair bound unless the
profile exceeds the envelope. This is the training-set form of "From
two even gaps to the loss" in the capacity note. -/
theorem trainingLossFloor (score : Row → ℕ → ℝ) (weight : Row → ℝ)
    (nonnegative : ∀ row, 0 ≤ weight row) (unit : ∑ row, weight row = 1)
    (correct : ∀ row, score row 0 = 0)
    {ratio : ℕ} (small : ratio ≤ 48) {primary secondary cost : ℝ}
    (primarySign : 0 ≤ primary) (secondarySign : 0 ≤ secondary)
    (envelope : ∀ offset, 1 ≤ offset → offset ≤ 48 →
      evenGap (fun index => ∑ row, weight row * score row index) offset ≤
        primary * angularGap (1 * offset) + secondary * angularGap (ratio * offset) + cost) :
    log (1 + 5 / 2 * exp (-(1113 / 10000 * (primary + secondary) + cost))) ≤
      ∑ row, weight row * profileLoss (score row) := by
  apply le_trans _ (meanProfileLoss score weight nonnegative unit)
  exact twoPairLossFloor (by simp [correct]) small primarySign secondarySign envelope

example := trainingLossFloor (fun _ : Fin 1 => twoCosines) (fun _ => 1)
  (fun _ => by norm_num) (by simp) (fun _ => twoCosinesCorrect) (ratio := 10) (by decide)
  (primary := 3) (secondary := 4) (cost := 0) (by norm_num) (by norm_num)
  (fun offset _ upper => by simpa using twoCosinesEnvelope offset upper)

end Transformer.Rotate90.CapriNanoVersionTwo
