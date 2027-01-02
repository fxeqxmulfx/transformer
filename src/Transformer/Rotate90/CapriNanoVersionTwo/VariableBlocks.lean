module

public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Analysis.Normed.Group.Continuity
public import Mathlib.Analysis.Normed.Group.Real
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Topology.Algebra.InfiniteSum.Real
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum

/-!
# From variable-length descent to stationarity and a first solution

Source: `experiments/capri_nano/convergence.md`, "What would a variable number of
steps buy us?" and "When does a finite deadline follow?" The coefficient absorbs
the constant learning rate. The energy can increase within a block. Only selected
epochs have to admit a next block. The times between them can be unbounded.

The gradient and minimum margin are sequences here. The obligations for an
actual training run are the hypotheses on the blocks and the cost of an error.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped Topology

variable {Space : Type*} [NormedAddCommGroup Space]
variable {gradient : ℕ → Space} {energy : ℕ → ℝ} {boundary : ℕ → Prop}
variable {lowerBound coefficient : ℝ}

/-- Equation (1) of the CAPRI Nano v2 convergence note, allowing a selected set
of block boundaries. Crossing any given epoch bounds its entire prefix cost. -/
theorem variableBlockStationarity
    (positive : 0 < coefficient)
    (initial : boundary 0)
    (bounded : ∀ epoch, boundary epoch → lowerBound ≤ energy epoch)
    (progress : ∀ start, boundary start → ∃ finish, start < finish ∧ boundary finish ∧
      coefficient * ∑ epoch ∈ Finset.Ico start finish, ‖gradient epoch‖ ^ 2 ≤
        energy start - energy finish) :
    (∀ count, ∑ epoch ∈ Finset.range count, ‖gradient epoch‖ ^ 2 ≤
        (energy 0 - lowerBound) / coefficient) ∧
    Summable (fun epoch => ‖gradient epoch‖ ^ 2) ∧ Tendsto gradient atTop (𝓝 0) := by
  have reachable : ∀ count : ℕ, ∃ terminal, count ≤ terminal ∧ boundary terminal ∧
      energy terminal + coefficient * ∑ epoch ∈ Finset.range terminal,
        ‖gradient epoch‖ ^ 2 ≤ energy 0 := by
    intro count
    induction count with
    | zero => exact ⟨0, by omega, initial, by simp⟩
    | succ count inductionHypothesis =>
      obtain ⟨start, reached, selected, stored⟩ := inductionHypothesis
      obtain ⟨finish, later, eligible, decrease⟩ := progress start selected
      rw [Finset.sum_Ico_eq_sub _ later.le] at decrease
      refine ⟨finish, by omega, eligible, ?_⟩
      linarith only [stored, decrease]
  have prefixBound : ∀ count, ∑ epoch ∈ Finset.range count, ‖gradient epoch‖ ^ 2 ≤
      (energy 0 - lowerBound) / coefficient := by
    intro count
    obtain ⟨terminal, reached, selected, stored⟩ := reachable count
    have remaining : 0 ≤ ∑ epoch ∈ Finset.Ico count terminal, ‖gradient epoch‖ ^ 2 :=
      Finset.sum_nonneg fun epoch _ => sq_nonneg ‖gradient epoch‖
    rw [Finset.sum_Ico_eq_sub _ reached] at remaining
    apply (le_div_iff₀ positive).mpr
    linarith only [stored, bounded terminal selected,
      mul_le_mul_of_nonneg_left remaining positive.le]
  have summable : Summable (fun epoch => ‖gradient epoch‖ ^ 2) :=
    summable_of_sum_range_le (fun epoch => sq_nonneg ‖gradient epoch‖) prefixBound
  refine ⟨prefixBound, summable, tendsto_zero_iff_norm_tendsto_zero.mpr ?_⟩
  simpa only [Real.sqrt_sq (norm_nonneg _), Real.sqrt_zero] using
    summable.tendsto_atTop_zero.sqrt

/-- Equation (2) of the CAPRI Nano v2 convergence note. If a nonpositive
minimum margin would use more than the available cost over the full inclusive
deadline, some state by that deadline has strictly positive minimum margin.
The stationarity conclusion concerns the continued, infinite trajectory. -/
theorem variableBlockSolution
    (positive : 0 < coefficient)
    (initial : boundary 0)
    (bounded : ∀ epoch, boundary epoch → lowerBound ≤ energy epoch)
    (progress : ∀ start, boundary start → ∃ finish, start < finish ∧ boundary finish ∧
      coefficient * ∑ epoch ∈ Finset.Ico start finish, ‖gradient epoch‖ ^ 2 ≤
        energy start - energy finish)
    {deadline : ℕ} {margin errorCost : ℕ → ℝ}
    (cost : ∀ epoch, epoch ≤ deadline → margin epoch ≤ 0 → errorCost epoch ≤ ‖gradient epoch‖ ^ 2)
    (insufficient : (energy 0 - lowerBound) / coefficient <
      ∑ epoch ∈ Finset.range (deadline + 1), errorCost epoch) :
    (∃ epoch, epoch ≤ deadline ∧ 0 < margin epoch) ∧ Tendsto gradient atTop (𝓝 0) := by
  obtain ⟨prefixBound, _, stationary⟩ := variableBlockStationarity positive initial bounded progress
  refine ⟨?_, stationary⟩
  by_contra noSolution
  have spent : ∑ epoch ∈ Finset.range (deadline + 1), errorCost epoch ≤
      ∑ epoch ∈ Finset.range (deadline + 1), ‖gradient epoch‖ ^ 2 := by
    apply Finset.sum_le_sum
    intro epoch membership
    have within : epoch ≤ deadline := by
      have before := Finset.mem_range.mp membership
      omega
    exact cost epoch within (le_of_not_gt fun solved => noSolution ⟨epoch, within, solved⟩)
  linarith only [insufficient, spent, prefixBound (deadline + 1)]

/-- Constant-cost obstruction following equation (2) of the convergence note.
A single failed epoch with a sufficiently small gradient prevents a constant
cost from exceeding even the initial gradient expense. -/
theorem constantCostObstruction
    {deadline epoch : ℕ} {margin : ℕ → ℝ} {cost budget : ℝ}
    (paid : ‖gradient 0‖ ^ 2 ≤ budget)
    (lower : ∀ time, time ≤ deadline → margin time ≤ 0 → cost ≤ ‖gradient time‖ ^ 2)
    (within : epoch ≤ deadline) (failure : margin epoch ≤ 0)
    (small : ∑ _ ∈ Finset.range (deadline + 1), ‖gradient epoch‖ ^ 2 ≤ ‖gradient 0‖ ^ 2) :
    ∑ _ ∈ Finset.range (deadline + 1), cost ≤ budget := by
  have possible : ∑ _ ∈ Finset.range (deadline + 1), cost ≤
      ∑ _ ∈ Finset.range (deadline + 1), ‖gradient epoch‖ ^ 2 :=
    Finset.sum_le_sum fun _ _ => lower epoch within failure
  exact le_trans possible (le_trans small paid)

/- A scalar example. The energy rises from five to six, then falls to zero.
The block from zero to two pays both squared gradients, one and four. -/

private def exampleEnergy (epoch : ℕ) : ℝ :=
  if epoch = 0 then 5 else if epoch = 1 then 6 else 0

private def exampleGradient (epoch : ℕ) : ℝ :=
  if epoch = 0 then 1 else if epoch = 1 then 2 else 0

private def exampleMargin (epoch : ℕ) : ℝ :=
  if epoch < 2 then 0 else 1

private theorem exampleLowerBound : ∀ epoch : ℕ, epoch ≠ 1 → 0 ≤ exampleEnergy epoch := by
  intro epoch selected
  simp only [exampleEnergy, ite_eq_right selected]
  split <;> norm_num

private theorem exampleProgress : ∀ start : ℕ, start ≠ 1 →
    ∃ finish, start < finish ∧ finish ≠ 1 ∧
      1 * ∑ epoch ∈ Finset.Ico start finish, ‖exampleGradient epoch‖ ^ 2 ≤
        exampleEnergy start - exampleEnergy finish := by
  intro start selected
  by_cases atZero : start = 0
  · subst start
    refine ⟨2, by omega, by omega, ?_⟩
    rw [Finset.sum_Ico_eq_sub _ (by omega)]
    norm_num [Finset.sum_range_succ, exampleEnergy, exampleGradient, Real.norm_eq_abs]
  · refine ⟨start + 1, by omega, by omega, ?_⟩
    simp [Nat.Ico_succ_singleton, exampleEnergy, exampleGradient, selected, atZero]

example : (∀ count, ∑ epoch ∈ Finset.range count, ‖exampleGradient epoch‖ ^ 2 ≤
        (exampleEnergy 0 - 0) / 1) ∧
    Summable (fun epoch => ‖exampleGradient epoch‖ ^ 2) ∧
    Tendsto exampleGradient atTop (𝓝 0) :=
  variableBlockStationarity (boundary := fun epoch => epoch ≠ 1)
    (by norm_num) (by decide) exampleLowerBound exampleProgress

example : (∃ epoch, epoch ≤ 2 ∧ 0 < exampleMargin epoch) ∧
    Tendsto exampleGradient atTop (𝓝 0) := by
  apply variableBlockSolution (coefficient := 1) (boundary := fun epoch => epoch ≠ 1)
    (errorCost := fun epoch => if epoch = 1 then 4 else 1)
    (by norm_num) (by decide) exampleLowerBound exampleProgress
  · intro epoch within failure
    have early : epoch < 2 := by
      by_contra late
      norm_num [exampleMargin, late] at failure
    have cases : epoch = 0 ∨ epoch = 1 := by omega
    rcases cases with first | second
    · norm_num [exampleGradient, first, Real.norm_eq_abs]
    · norm_num [exampleGradient, second, Real.norm_eq_abs]
  · norm_num [exampleEnergy, Finset.sum_range_succ]

example : ∑ _ ∈ Finset.range (2 + 1), (1 : ℝ) ≤ 4 := by
  apply constantCostObstruction (epoch := 1) (margin := exampleMargin)
    (gradient := fun epoch => if epoch = 0 then (2 : ℝ) else 1)
  · norm_num [Real.norm_eq_abs]
  · intro time
    split <;> norm_num [Real.norm_eq_abs]
  · decide
  · norm_num [exampleMargin]
  · norm_num [Finset.sum_range_succ, Real.norm_eq_abs]

end Transformer.Rotate90.CapriNanoVersionTwo
