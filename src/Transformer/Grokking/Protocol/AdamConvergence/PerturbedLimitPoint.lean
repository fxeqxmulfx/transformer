module

public import Transformer.Grokking.Protocol.AdamConvergence.PerturbedLength

/-!
# The limit points of a path under descent up to a memory

A path in a compact region has a limit point there. When its energy falls at each step by
`decrease · length²` up to `perturbation · memory²` with `perturbation < decrease (1 - ratio)²`, the
corrected energy `energy + memoryWeight · memory²` falls to the energy of that point, and the
lengths of the steps and the memory tend to `0` (`exists_limit_point`). No Łojasiewicz inequality
is used here; with one the path converges
(`Transformer.Grokking.Protocol.AdamConvergence.PerturbedDescent`).

This is a step of the convergence proof of full-batch AdamW in this repository; the memory is
`geometricMemory`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

section

variable {space : Type*} [PseudoMetricSpace space] {region : Set space} {energy : space → ℝ}
  {path : ℕ → space} {memory : ℕ → ℝ} {ratio decrease perturbation : ℝ}

/-- **A limit point and its energy**: under descent up to a memory a path in a compact region has a
limit point in the region, the lengths of its steps and its memory tend to `0`, and the corrected
energy falls to the energy of the limit point. -/
theorem exists_limit_point (compact : IsCompact region)
    (energy_continuous : ContinuousOn energy region) (path_mem : ∀ step, path step ∈ region)
    (ratio_nonneg : 0 ≤ ratio) (ratio_lt : ratio < 1) (memory_nonneg : ∀ step, 0 ≤ memory step)
    (memory_succ : ∀ step, memory (step + 1) ≤
      ratio * (memory step + dist (path (step + 1)) (path step)))
    (perturbation_nonneg : 0 ≤ perturbation)
    (absorbed : perturbation < decrease * (1 - ratio) ^ 2)
    (descent : ∀ step, energy (path (step + 1)) ≤ energy (path step) -
      decrease * dist (path (step + 1)) (path step) ^ 2 + perturbation * memory step ^ 2) :
    ∃ center ∈ region, MapClusterPt center atTop path ∧
      Tendsto (fun step => dist (path (step + 1)) (path step)) atTop (𝓝 0) ∧
      Tendsto memory atTop (𝓝 0) ∧
      (∀ step, energy center ≤
        energy (path step) + memoryWeight ratio decrease perturbation * memory step ^ 2) ∧
      Tendsto (fun step => energy (path step) +
        memoryWeight ratio decrease perturbation * memory step ^ 2) atTop (𝓝 (energy center)) := by
  set weight := memoryWeight ratio decrease perturbation with weight_def
  have weight_pos : 0 < weight := memoryWeight_pos ratio_lt perturbation_nonneg absorbed
  obtain ⟨floor, floor_le⟩ := compact.bddBelow_image energy_continuous
  obtain ⟨falls, ⟨level, converges⟩, lengths_zero, memory_zero⟩ := tendsto_zero_of_drop
    (value := fun step => energy (path step) + weight * memory step ^ 2)
    (lengths := fun step => dist (path (step + 1)) (path step)) (memories := memory)
    (margin := (decrease * (1 - ratio) ^ 2 - perturbation) / 2) (floor := floor)
    (half_pos (sub_pos.2 absorbed))
    (fun step => le_add_of_le_of_nonneg (floor_le ⟨_, path_mem step, rfl⟩) (by positivity))
    fun step => correctedEnergy_succ_le ratio_nonneg ratio_lt (memory_nonneg _) (memory_succ step)
      perturbation_nonneg absorbed (descent step)
  obtain ⟨center, center_mem, times, times_mono, near⟩ := compact.tendsto_subseq path_mem
  have energy_level : energy center = level := by
    refine tendsto_nhds_unique (((energy_continuous center center_mem).tendsto).comp
      (tendsto_nhdsWithin_iff.2 ⟨near, Eventually.of_forall fun _ => path_mem _⟩)) ?_
    have corrected := (converges.sub ((memory_zero.pow 2).const_mul weight)).comp
      times_mono.tendsto_atTop
    simpa [Function.comp_def] using corrected
  refine ⟨center, center_mem, near.mapClusterPt.of_comp times_mono.tendsto_atTop, lengths_zero,
    memory_zero, fun step => ?_, energy_level ▸ converges⟩
  exact energy_level ▸ falls.le_of_tendsto converges step

end

/-! The witness: the path `(1/2) ^ step` in the segment `[-1, 1]` with the energy `x²`, the memory
`(1/2) ^ step`, the ratio `1/2`, the decrease `1` and the perturbation `1/8`. A step from `x` has
length `x / 2` and lowers the energy by `3/4 · x²`, which is at least `length² - x² / 8`. -/

/-- The steps of `(1/2) ^ step` halve the value. -/
lemma dist_half_pow (step : ℕ) : dist ((1 / 2 : ℝ) ^ (step + 1)) ((1 / 2) ^ step) =
    (1 / 2) ^ step / 2 := by
  rw [dist_half_pow_succ, pow_succ]
  ring

/-- The path `(1/2) ^ step` stays in `[-1, 1]`. -/
lemma half_pow_mem_Icc (step : ℕ) : (1 / 2 : ℝ) ^ step ∈ Set.Icc (-1 : ℝ) 1 :=
  ⟨by linarith [pow_nonneg (show (0 : ℝ) ≤ 1 / 2 by norm_num) step],
    pow_le_one₀ (by norm_num) (by norm_num)⟩

/-- The memory `(1/2) ^ step` obeys the recursion of a geometric memory with the ratio `1/2`. -/
lemma half_pow_memory (step : ℕ) : (1 / 2 : ℝ) ^ (step + 1) ≤
    1 / 2 * ((1 / 2) ^ step + dist ((1 / 2 : ℝ) ^ (step + 1)) ((1 / 2) ^ step)) := by
  rw [dist_half_pow, pow_succ]
  linarith [pow_nonneg (show (0 : ℝ) ≤ 1 / 2 by norm_num) step]

/-- The energy `x²` descends along `(1/2) ^ step` up to the memory `(1/2) ^ step`. -/
lemma half_pow_descent (step : ℕ) : ((1 / 2 : ℝ) ^ (step + 1)) ^ 2 ≤ ((1 / 2 : ℝ) ^ step) ^ 2 -
    1 * dist ((1 / 2 : ℝ) ^ (step + 1)) ((1 / 2) ^ step) ^ 2 +
      1 / 8 * ((1 / 2 : ℝ) ^ step) ^ 2 := by
  rw [dist_half_pow, pow_succ (1 / 2 : ℝ) step]
  linarith [sq_nonneg ((1 / 2 : ℝ) ^ step)]

example := exists_limit_point (isCompact_Icc (a := (-1 : ℝ)) (b := 1))
  (energy := fun point => point ^ 2) (path := fun step => (1 / 2) ^ step)
  (memory := fun step => (1 / 2) ^ step) (ratio := 1 / 2) (decrease := 1) (perturbation := 1 / 8)
  (continuous_pow 2).continuousOn half_pow_mem_Icc (by norm_num) (by norm_num)
  (fun step => by positivity) half_pow_memory (by norm_num) (by norm_num) half_pow_descent

end Transformer.Grokking.Protocol.AdamConvergence
