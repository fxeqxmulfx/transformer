module

public import Transformer.Landscape.SaddleAvoidance.Sequences
public import Mathlib.Topology.Algebra.InfiniteSum.Real
public import Mathlib.Tactic

/-!
# Descent up to a memory is descent of a corrected energy

An energy that falls by `decrease · length²` at each step, up to an error
`perturbation · memory²`, need not fall. The memory of the past steps shrinks by the factor `ratio`
at each step except for what the new step adds, so its square pays for the error. With
`weight = (perturbation / (1 - ratio) + decrease (1 - ratio)) / 2` (`memoryWeight`) the corrected
energy `energy + weight · memory²` falls at each step by at least
`(decrease (1 - ratio)² - perturbation) / 2 · (length² + memory²)`
(`correctedEnergy_succ_le`). The factor is positive exactly when
`perturbation < decrease (1 - ratio)²`.

So, if the energy is bounded below, the lengths and the memory tend to `0`
(`tendsto_zero_of_drop`).

This is the energy part of the convergence proof of full-batch AdamW in this repository
(`tendsto_of_perturbed_descent`), where the memory is `geometricMemory`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ratio decrease perturbation length memory nextMemory energy nextEnergy : ℝ}

/-- **The square of the memory after one step**:
`ratio² (memory + length)² ≤ ratio · memory² + ratio² / (1 - ratio) · length²`. The difference of
the two sides is `ratio / (1 - ratio) · ((1 - ratio) · memory - ratio · length)²`. -/
theorem sq_memory_succ_le (ratio_nonneg : 0 ≤ ratio) (ratio_lt : ratio < 1)
    (next_nonneg : 0 ≤ nextMemory) (next_le : nextMemory ≤ ratio * (memory + length)) :
    nextMemory ^ 2 ≤ ratio * memory ^ 2 + ratio ^ 2 / (1 - ratio) * length ^ 2 := by
  have room : 0 < 1 - ratio := by linarith
  have difference : ratio * memory ^ 2 + ratio ^ 2 / (1 - ratio) * length ^ 2 -
      (ratio * (memory + length)) ^ 2 =
        ratio / (1 - ratio) * ((1 - ratio) * memory - ratio * length) ^ 2 := by
    field_simp
    ring
  have nonneg : 0 ≤ ratio / (1 - ratio) * ((1 - ratio) * memory - ratio * length) ^ 2 := by
    positivity
  linarith [pow_le_pow_left₀ next_nonneg next_le 2]

/-- The weight of the squared memory in the corrected energy: the midpoint of
`perturbation / (1 - ratio)` and `decrease (1 - ratio)`. For every weight between the two the
corrected energy falls, by `sq_memory_succ_le`: above the first the decay of the memory pays for
the error, and below the second a step gains more than it adds to the memory. -/
noncomputable def memoryWeight (ratio decrease perturbation : ℝ) : ℝ :=
  (perturbation / (1 - ratio) + decrease * (1 - ratio)) / 2

lemma memoryWeight_pos (ratio_lt : ratio < 1) (perturbation_nonneg : 0 ≤ perturbation)
    (absorbed : perturbation < decrease * (1 - ratio) ^ 2) :
    0 < memoryWeight ratio decrease perturbation := by
  have room : 0 < 1 - ratio := by linarith
  have decrease_pos : 0 < decrease :=
    pos_of_mul_pos_left (perturbation_nonneg.trans_lt absorbed) (sq_nonneg _)
  unfold memoryWeight
  positivity

/-- **Descent of the corrected energy**: a step that lowers the energy by `decrease · length²` up
to `perturbation · memory²` lowers `energy + weight · memory²` by at least
`(decrease (1 - ratio)² - perturbation) / 2 · (length² + memory²)`. -/
theorem correctedEnergy_succ_le (ratio_nonneg : 0 ≤ ratio) (ratio_lt : ratio < 1)
    (next_nonneg : 0 ≤ nextMemory) (next_le : nextMemory ≤ ratio * (memory + length))
    (perturbation_nonneg : 0 ≤ perturbation)
    (absorbed : perturbation < decrease * (1 - ratio) ^ 2)
    (descent : nextEnergy ≤ energy - decrease * length ^ 2 + perturbation * memory ^ 2) :
    nextEnergy + memoryWeight ratio decrease perturbation * nextMemory ^ 2 ≤
      energy + memoryWeight ratio decrease perturbation * memory ^ 2 -
        (decrease * (1 - ratio) ^ 2 - perturbation) / 2 * (length ^ 2 + memory ^ 2) := by
  have room : 0 < 1 - ratio := by linarith
  have weight_pos := memoryWeight_pos ratio_lt perturbation_nonneg absorbed
  have square := mul_le_mul_of_nonneg_left
    (sq_memory_succ_le ratio_nonneg ratio_lt next_nonneg next_le) weight_pos.le
  set weight := memoryWeight ratio decrease perturbation with weight_def
  set slack := decrease * (1 - ratio) ^ 2 - perturbation with slack_def
  have slack_pos : 0 < slack := sub_pos.2 absorbed
  -- what the memory gains by shrinking
  have memory_gain : weight * (1 - ratio) - perturbation = slack / 2 := by
    rw [weight_def, slack_def, memoryWeight]
    field_simp
    ring
  -- what the step leaves after paying for the new memory
  have length_gain : slack / 2 ≤ decrease - weight * (ratio ^ 2 / (1 - ratio)) := by
    have weight_div : weight / (1 - ratio) = decrease - slack / 2 / (1 - ratio) ^ 2 := by
      rw [weight_def, slack_def, memoryWeight]
      field_simp
      ring
    have ratio_sq : ratio ^ 2 ≤ 1 := pow_le_one₀ ratio_nonneg ratio_lt.le
    have room_sq : (1 - ratio) ^ 2 ≤ 1 := pow_le_one₀ room.le (by linarith)
    have shrink : weight * (ratio ^ 2 / (1 - ratio)) ≤ weight / (1 - ratio) := by
      rw [mul_div_assoc', mul_comm weight]
      gcongr
      exact mul_le_of_le_one_left weight_pos.le ratio_sq
    have grow : slack / 2 ≤ slack / 2 / (1 - ratio) ^ 2 :=
      le_div_self (half_pos slack_pos).le (by positivity) room_sq
    linarith
  have length_part := mul_le_mul_of_nonneg_right length_gain (sq_nonneg length)
  have memory_part : (weight * (1 - ratio) - perturbation) * memory ^ 2 =
      slack / 2 * memory ^ 2 := by rw [memory_gain]
  linarith

/-- **What the drops of a sequence bounded below control tends to zero**: if `value` falls at each
step by `margin · (length² + memory²)`, `margin > 0`, and stays above `floor`, then `length` and
`memory` tend to `0`, and `value` converges. -/
theorem tendsto_zero_of_drop {value lengths memories : ℕ → ℝ} {margin floor : ℝ}
    (margin_pos : 0 < margin) (above : ∀ step, floor ≤ value step)
    (drop : ∀ step, value (step + 1) ≤
      value step - margin * (lengths step ^ 2 + memories step ^ 2)) :
    Antitone value ∧ (∃ level, Tendsto value atTop (𝓝 level)) ∧
      Tendsto lengths atTop (𝓝 0) ∧ Tendsto memories atTop (𝓝 0) := by
  have falls : Antitone value := antitone_nat_of_succ_le fun step => by
    have := drop step
    have : 0 ≤ margin * (lengths step ^ 2 + memories step ^ 2) := by positivity
    linarith
  have converges := tendsto_atTop_ciInf falls ⟨floor, by rintro _ ⟨step, rfl⟩; exact above step⟩
  have gaps : Tendsto (fun step => (value step - value (step + 1)) / margin) atTop (𝓝 0) := by
    simpa using (converges.sub (converges.comp (tendsto_add_atTop_nat 1))).div_const margin
  have squares : ∀ step, lengths step ^ 2 + memories step ^ 2 ≤
      (value step - value (step + 1)) / margin := fun step => by
    rw [le_div_iff₀ margin_pos]
    linarith [drop step]
  have root : ∀ {sequence : ℕ → ℝ},
      (∀ step, sequence step ^ 2 ≤ (value step - value (step + 1)) / margin) →
      Tendsto sequence atTop (𝓝 0) := fun below => by
    have square_limit := squeeze_zero (fun step => sq_nonneg _) below gaps
    rw [tendsto_zero_iff_abs_tendsto_zero]
    simpa [Function.comp_def, Real.sqrt_sq_eq_abs] using
      (Real.continuous_sqrt.tendsto 0).comp square_limit
  exact ⟨falls, ⟨_, converges⟩,
    root fun step => (le_add_of_nonneg_right (sq_nonneg _)).trans (squares step),
    root fun step => (le_add_of_nonneg_left (sq_nonneg _)).trans (squares step)⟩

/-! The witnesses: ratio `1/2`, decrease `1`, perturbation `1/8 < (1 - 1/2)²`; the energy falls
from `1` to `1/4` in a step of length `1/2` with the memory `1`, which becomes `1/2`. -/

example := sq_memory_succ_le (ratio := 1 / 2) (nextMemory := 1 / 2) (memory := 1)
  (length := 1 / 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := memoryWeight_pos (ratio := 1 / 2) (decrease := 1) (perturbation := 1 / 8)
  (by norm_num) (by norm_num) (by norm_num)

example := correctedEnergy_succ_le (ratio := 1 / 2) (nextMemory := 1 / 2) (memory := 1)
  (length := 1 / 2) (decrease := 1) (perturbation := 1 / 8) (energy := 1) (nextEnergy := 1 / 4)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num)

example := tendsto_zero_of_drop (value := fun step => (1 / 4 : ℝ) ^ step)
  (lengths := fun step => (1 / 2) ^ (step + 1)) (memories := fun step => (1 / 2) ^ step)
  (margin := 1 / 2) (floor := 0) (by norm_num) (fun step => by positivity) fun step => by
    have square : ((1 / 2 : ℝ) ^ step) ^ 2 = (1 / 4) ^ step := by
      rw [← pow_mul, mul_comm, pow_mul]
      norm_num
    have := pow_nonneg (show (0 : ℝ) ≤ 1 / 4 by norm_num) step
    simp only [pow_succ (1 / 4 : ℝ), pow_succ (1 / 2 : ℝ) step, mul_pow, square]
    linarith

end Transformer.Grokking.Protocol.AdamConvergence
