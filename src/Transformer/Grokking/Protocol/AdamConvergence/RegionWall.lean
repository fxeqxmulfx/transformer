module

public import Transformer.Grokking.Protocol.AdamConvergence.PerturbedLimitPoint
public import Transformer.Grokking.Protocol.AdamConvergence.Memory
public import Mathlib.Analysis.Convex.Topology
public import Mathlib.Analysis.Normed.Module.Convex

/-!
# A path with short steps does not cross a wall of its energy

A path whose energy falls up to a geometric memory of its past steps can go up a little. So it can
leave a region of low energy only through a point of the frontier, and it cannot do that when the
energy on the frontier is high and the steps are short (`path_mem_of_wall`).

The numbers. Let the energy change by at most `steepness` times the distance, let every step from
the region have length at most `length`, and let the descent begin after `warmup` updates. Up to
update `warmup + 1` the energy rises by at most `(warmup + 1) · steepness · length`. After it the
corrected energy `energy + weight · memory²` does not increase, and the memory is at most
`length / (1 - ratio)`. So inside the region the energy is always at most

`level + (warmup + 1) · steepness · length + weight · (length / (1 - ratio))²`

when it starts at most at `level` (`energy_le_of_mem`). A step from the region to a point outside
crosses the frontier (`exists_mem_segment_frontier`) at a point whose energy is at most
`steepness · length` more. If that is below the least energy of the frontier, there is no such step.

For AdamW `length` is a multiple of the learning rate `rate`, and `weight` carries `1 / rate`, so
all three terms are multiples of `rate` (`memoryWeight_mul_sq_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Topology

/-- **A segment that leaves a set crosses its frontier.** -/
theorem exists_mem_segment_frontier {space : Type*} [NormedAddCommGroup space] [NormedSpace ℝ space]
    {region : Set space} {first second : space} (first_mem : first ∈ region)
    (second_notMem : second ∉ region) : ∃ crossing ∈ segment ℝ first second,
      crossing ∈ frontier region := by
  by_contra avoids
  push Not at avoids
  have cover : segment ℝ first second ⊆ interior region ∪ (closure region)ᶜ := by
    intro point member
    by_cases inner : point ∈ interior region
    · exact Or.inl inner
    · exact Or.inr fun close => avoids point member ⟨close, inner⟩
  have apart : Disjoint (interior region) (closure region)ᶜ :=
    Set.disjoint_compl_right_iff_subset.2 (interior_subset.trans subset_closure)
  rcases (convex_segment first second).isPreconnected.subset_or_subset isOpen_interior
    isClosed_closure.isOpen_compl apart cover with within | beyond
  · exact second_notMem (interior_subset (within (right_mem_segment ℝ first second)))
  · exact beyond (left_mem_segment ℝ first second) (subset_closure first_mem)

section

variable {space : Type*} [PseudoMetricSpace space] {region : Set space} {energy : space → ℝ}
  {path : ℕ → space} {ratio decrease perturbation steepness length level : ℝ} {warmup : ℕ}

/-- **The energy of a path inside the region**: at most the level of the start, the rise during the
warmup and what the memory of the steps can hide. -/
theorem energy_le_of_mem (ratio_nonneg : 0 ≤ ratio) (ratio_lt : ratio < 1)
    (perturbation_nonneg : 0 ≤ perturbation)
    (absorbed : perturbation < decrease * (1 - ratio) ^ 2)
    (steepness_nonneg : 0 ≤ steepness) (length_nonneg : 0 ≤ length) {step : ℕ}
    (short : ∀ past < step, dist (path (past + 1)) (path past) ≤ length)
    (rises : ∀ past < step, energy (path (past + 1)) ≤ energy (path past) + steepness * length)
    (descent : ∀ past < step, warmup < past → energy (path (past + 1)) ≤ energy (path past) -
      decrease * dist (path (past + 1)) (path past) ^ 2 +
        perturbation * geometricMemory ratio path past ^ 2)
    (start_le : energy (path 0) ≤ level) :
    energy (path step) ≤ level + (warmup + 1) * (steepness * length) +
      memoryWeight ratio decrease perturbation * (length / (1 - ratio)) ^ 2 := by
  have weight_pos := memoryWeight_pos ratio_lt perturbation_nonneg absorbed
  set weight := memoryWeight ratio decrease perturbation
  have rise_nonneg : 0 ≤ steepness * length := mul_nonneg steepness_nonneg length_nonneg
  have early : ∀ past ≤ step, energy (path past) ≤ level + past * (steepness * length) := by
    intro past before
    induction past with
    | zero => simpa using start_le
    | succ past previous =>
      refine (rises past before).trans ?_
      push_cast
      linarith [previous (Nat.le_of_succ_le before)]
  have memory_le : ∀ past ≤ step,
      geometricMemory ratio path past ^ 2 ≤ (length / (1 - ratio)) ^ 2 :=
    fun past before => pow_le_pow_left₀ (geometricMemory_nonneg ratio_nonneg path past)
      (geometricMemory_le ratio_nonneg ratio_lt length_nonneg fun older older_lt =>
        short older (older_lt.trans_le before)) 2
  suffices corrected : ∀ past ≤ step, energy (path past) +
      weight * geometricMemory ratio path past ^ 2 ≤ level + (warmup + 1) * (steepness * length) +
        weight * (length / (1 - ratio)) ^ 2 from
    (le_add_of_nonneg_right (mul_nonneg weight_pos.le (sq_nonneg _))).trans (corrected step le_rfl)
  intro past before
  induction past with
  | zero =>
    refine add_le_add (start_le.trans (le_add_of_nonneg_right (by positivity))) ?_
    exact mul_le_mul_of_nonneg_left (memory_le 0 before) weight_pos.le
  | succ past previous =>
    rcases lt_or_ge warmup past with late | soon
    · have drop := correctedEnergy_succ_le (energy := energy (path past))
        (nextEnergy := energy (path (past + 1))) ratio_nonneg ratio_lt
        (geometricMemory_nonneg ratio_nonneg path (past + 1)) (memory := geometricMemory ratio path
          past) (length := dist (path (past + 1)) (path past)) le_rfl perturbation_nonneg absorbed
        (descent past before late)
      have gain : 0 ≤ (decrease * (1 - ratio) ^ 2 - perturbation) / 2 *
          (dist (path (past + 1)) (path past) ^ 2 + geometricMemory ratio path past ^ 2) :=
        mul_nonneg (half_pos (sub_pos.2 absorbed)).le (by positivity)
      exact (drop.trans (sub_le_self _ gain)).trans (previous (Nat.le_of_succ_le before))
    · refine add_le_add ((early _ before).trans ?_)
        (mul_le_mul_of_nonneg_left (memory_le _ before) weight_pos.le)
      have count : ((past + 1 : ℕ) : ℝ) ≤ warmup + 1 := by exact_mod_cast Nat.succ_le_succ soon
      linarith [mul_le_mul_of_nonneg_right count rise_nonneg]

end

/-- **The weight of the memory times the squared rate is a multiple of the rate**, for the decrease
`decrease / rate` and the perturbation `perturbation · rate` of an update of AdamW. -/
theorem memoryWeight_mul_sq_le {ratio decrease perturbation rate : ℝ} (ratio_lt : ratio < 1)
    (perturbation_nonneg : 0 ≤ perturbation) (rate_pos : 0 < rate) (rate_le : rate ≤ 1) :
    memoryWeight ratio (decrease / rate) (perturbation * rate) * rate ^ 2 ≤
      rate * memoryWeight ratio decrease perturbation := by
  have room : 0 < 1 - ratio := by linarith
  have split : memoryWeight ratio (decrease / rate) (perturbation * rate) * rate ^ 2 =
      rate * ((perturbation / (1 - ratio) * rate ^ 2 + decrease * (1 - ratio)) / 2) := by
    unfold memoryWeight
    field_simp
  rw [split]
  refine mul_le_mul_of_nonneg_left ?_ rate_pos.le
  have square_le : rate ^ 2 ≤ 1 := pow_le_one₀ rate_pos.le rate_le
  have shrink : perturbation / (1 - ratio) * rate ^ 2 ≤ perturbation / (1 - ratio) :=
    mul_le_of_le_one_right (by positivity) square_le
  unfold memoryWeight
  linarith

/-! The witnesses: the segment from `0` to `2`, which leaves `[-1, 1]`; the path `(1/2) ^ step` with
the energy `x²` and the ratio `1/2`, whose steps are at most `1/2` long; and the constants of the
second with the rate `1/10`. -/

/-- The energy `x²` descends along `(1/2) ^ step`, whatever the memory. -/
lemma half_pow_descent_of_memory (step : ℕ) (memory : ℝ) : ((1 / 2 : ℝ) ^ (step + 1)) ^ 2 ≤
    ((1 / 2 : ℝ) ^ step) ^ 2 - 1 * dist ((1 / 2 : ℝ) ^ (step + 1)) ((1 / 2) ^ step) ^ 2 +
      1 / 8 * memory ^ 2 := by
  rw [dist_half_pow, pow_succ (1 / 2 : ℝ) step]
  nlinarith [sq_nonneg ((1 / 2 : ℝ) ^ step), sq_nonneg memory]

/-- The steps of `(1/2) ^ step` are at most `1/2` long. -/
lemma dist_half_pow_le (step : ℕ) : dist ((1 / 2 : ℝ) ^ (step + 1)) ((1 / 2) ^ step) ≤ 1 / 2 := by
  rw [dist_half_pow]
  linarith [(half_pow_mem_Icc step).2]

example := exists_mem_segment_frontier (region := Set.Icc (-1 : ℝ) 1) (first := 0) (second := 2)
  (by norm_num) (by norm_num)

example (step : ℕ) := energy_le_of_mem (energy := fun point : ℝ => point ^ 2) (warmup := 3)
  (path := fun step => (1 / 2 : ℝ) ^ step) (ratio := 1 / 2) (decrease := 1) (perturbation := 1 / 8)
  (steepness := 2) (length := 1 / 2) (level := 1) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (step := step) (fun past _ => dist_half_pow_le past)
  (fun past _ => by
    nlinarith [half_pow_descent_of_memory past 0,
      sq_nonneg (dist ((1 / 2 : ℝ) ^ (past + 1)) ((1 / 2) ^ past))])
  (fun past _ _ => half_pow_descent_of_memory past _) (by norm_num)

example := memoryWeight_mul_sq_le (ratio := 1 / 2) (decrease := 1) (perturbation := 1 / 8)
  (rate := 1 / 10) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
