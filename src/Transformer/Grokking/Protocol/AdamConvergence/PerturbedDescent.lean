module

public import Transformer.Grokking.Protocol.AdamConvergence.PerturbedLimitPoint
public import Mathlib.Analysis.SpecialFunctions.Pow.Continuity

/-!
# Convergence under descent up to a geometric memory

`tendsto_of_perturbed_descent`: a path in a compact region converges to a zero of `slope` when its
energy falls at each step by `decrease · length²` up to `perturbation · memory²`, the slope is at
most a multiple of `length + memory`, the memory shrinks by `ratio < 1` except for the new step,
`perturbation < decrease (1 - ratio)²`, and at each point of the region a Łojasiewicz inequality
holds with an exponent in `[1/2, 1)`.

The proof. The corrected energy `energy + weight · memory²` falls by a multiple of
`length² + memory²` (`correctedEnergy_succ_le`), so lengths and memory tend to `0` and the
corrected energy tends to the energy of a limit point, which compactness gives
(`exists_limit_point`). Near that point a step is at most the drop of a multiple of the power
`1 - exponent` of the corrected energy above its limit (`length_le_drop_rpow`). The path comes so
close to the point, with so little of this power left, that it cannot leave the neighbourhood
(`mem_ball_of_dist_le_drop`), so its length is finite and it converges.

This is the abstract part of the convergence of full-batch AdamW in this repository. The exponent
is at least `1/2` so that the squared memory obeys the bound of the energy gap; near a point where
the energy is continuous an inequality with a smaller exponent also holds with `1/2`. Without a
memory the argument is that of Theorem 3.2 of Absil, Mahony and Andrews, *Convergence of the
iterates of descent methods for analytic cost functions* (SIAM J. Optim. 16, 2005).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Metric

/-- **Convergence under descent up to a geometric memory**: a path in a compact region whose
energy falls by `decrease · length²` at each step up to `perturbation · memory²`, where the memory
shrinks by `ratio` except for the new step and `perturbation < decrease (1 - ratio)²`, converges to
a zero of `slope`, if `slope ≤ factor (length + memory)` along the path and `slope` bounds a power
of the energy gap near each point of the region, with an exponent in `[1/2, 1)`. -/
theorem tendsto_of_perturbed_descent {space : Type*} [MetricSpace space]
    {region : Set space} (compact : IsCompact region) {energy slope : space → ℝ}
    (energy_continuous : ContinuousOn energy region) (slope_continuous : ContinuousOn slope region)
    (slope_nonneg : ∀ point ∈ region, 0 ≤ slope point)
    (lojasiewicz : ∀ point ∈ region, ∃ exponent : ℝ, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ ∃ constant,
      ∀ᶠ nearby in 𝓝[region] point,
        |energy nearby - energy point| ^ exponent ≤ constant * slope nearby)
    {path : ℕ → space} (path_mem : ∀ step, path step ∈ region) {memory : ℕ → ℝ}
    {ratio decrease perturbation factor : ℝ} (ratio_nonneg : 0 ≤ ratio) (ratio_lt : ratio < 1)
    (memory_nonneg : ∀ step, 0 ≤ memory step)
    (memory_succ : ∀ step, memory (step + 1) ≤
      ratio * (memory step + dist (path (step + 1)) (path step)))
    (perturbation_nonneg : 0 ≤ perturbation)
    (absorbed : perturbation < decrease * (1 - ratio) ^ 2)
    (descent : ∀ step, energy (path (step + 1)) ≤ energy (path step) -
      decrease * dist (path (step + 1)) (path step) ^ 2 + perturbation * memory step ^ 2)
    (slope_le : ∀ step, slope (path step) ≤
      factor * (dist (path (step + 1)) (path step) + memory step)) :
    ∃ limit ∈ region, Tendsto path atTop (𝓝 limit) ∧ slope limit = 0 := by
  obtain ⟨center, center_mem, cluster, lengths_zero, memory_zero, above, corrected_limit⟩ :=
    exists_limit_point compact energy_continuous path_mem ratio_nonneg ratio_lt memory_nonneg
      memory_succ perturbation_nonneg absorbed descent
  set weight := memoryWeight ratio decrease perturbation with weight_def
  have weight_pos : 0 < weight := memoryWeight_pos ratio_lt perturbation_nonneg absorbed
  suffices converges : Tendsto path atTop (𝓝 center) by
    refine ⟨center, center_mem, converges, le_antisymm ?_ (slope_nonneg center center_mem)⟩
    refine le_of_tendsto_of_tendsto ((slope_continuous center center_mem).tendsto.comp
      (tendsto_nhdsWithin_iff.2 ⟨converges, Eventually.of_forall path_mem⟩)) ?_
      (Eventually.of_forall slope_le)
    simpa using (lengths_zero.add memory_zero).const_mul factor
  obtain ⟨exponent, half_le, exponent_lt, constant, near⟩ := lojasiewicz center center_mem
  obtain ⟨size, size_pos, inequality⟩ := Metric.mem_nhdsWithin_iff.1 near
  have room : 0 < 1 - exponent := by linarith
  set margin := (decrease * (1 - ratio) ^ 2 - perturbation) / 2 with margin_def
  have margin_pos : 0 < margin := half_pos (sub_pos.2 absorbed)
  set scale := 2 * (|constant| * |factor| + weight ^ exponent) / (margin * (1 - exponent))
  set value : ℕ → ℝ := fun step => energy (path step) - energy center + weight * memory step ^ 2
    with value_def
  have value_nonneg : ∀ step, 0 ≤ value step := fun step => by
    have := above step
    simp only [value_def]
    linarith
  have scale_nonneg : 0 ≤ scale := by positivity
  set potential : ℕ → ℝ := fun step => scale * value step ^ (1 - exponent) with potential_def
  have potential_nonneg : ∀ step, 0 ≤ potential step := fun step =>
    mul_nonneg scale_nonneg (Real.rpow_nonneg (value_nonneg step) _)
  have potential_zero : Tendsto potential atTop (𝓝 0) := by
    have value_zero : Tendsto value atTop (𝓝 0) := by
      have shifted := corrected_limit.sub_const (energy center)
      rw [sub_self] at shifted
      exact shifted.congr fun step => by simp only [value_def]; ring
    simpa using (value_zero.rpow_const_nhds_zero room).const_mul scale
  -- a step from inside the ball, once the memory is at most `1`, is bounded by a drop
  have short : ∀ step, memory step ≤ 1 → path step ∈ ball center size →
      dist (path (step + 1)) (path step) ≤ potential step - potential (step + 1) :=
    fun step memory_le inside => by
    have total_nonneg : 0 ≤ dist (path (step + 1)) (path step) + memory step :=
      add_nonneg dist_nonneg (memory_nonneg step)
    have local_bound : |energy (path step) - energy center| ^ exponent ≤
        |constant| * |factor| * (dist (path (step + 1)) (path step) + memory step) :=
      calc |energy (path step) - energy center| ^ exponent
          ≤ constant * slope (path step) := inequality ⟨inside, path_mem step⟩
        _ ≤ |constant| * slope (path step) :=
            mul_le_mul_of_nonneg_right (le_abs_self _) (slope_nonneg _ (path_mem step))
        _ ≤ |constant| * (|factor| * (dist (path (step + 1)) (path step) + memory step)) :=
            mul_le_mul_of_nonneg_left ((slope_le step).trans
              (mul_le_mul_of_nonneg_right (le_abs_self _) total_nonneg)) (abs_nonneg _)
        _ = _ := (mul_assoc _ _ _).symm
    have corrected := correctedEnergy_succ_le ratio_nonneg ratio_lt (memory_nonneg _)
      (memory_succ step) perturbation_nonneg absorbed (descent step)
    rw [← weight_def, ← margin_def] at corrected
    simp only [potential_def, ← mul_sub]
    refine length_le_drop_rpow margin_pos (by positivity) (by linarith) exponent_lt dist_nonneg
      (memory_nonneg step) (value_nonneg _) ?_ (correctedGap_rpow_le half_le exponent_lt.le
        weight_pos.le dist_nonneg (memory_nonneg step) memory_le (value_nonneg step) local_bound)
    simp only [value_def]
    linarith
  -- a late time at which the path is close to the center and little potential is left
  obtain ⟨late, small_memory⟩ := eventually_atTop.1 (memory_zero.eventually_le_const one_pos)
  obtain ⟨first, close, first_late, little⟩ := ((cluster.frequently
    (ball_mem_nhds center (half_pos size_pos))).and_eventually ((eventually_ge_atTop late).and
      (potential_zero.eventually_lt_const (half_pos size_pos)))).exists
  have tail_memory : ∀ step, memory (step + first) ≤ 1 := fun step => small_memory _ (by omega)
  have shift : ∀ step, step + 1 + first = step + first + 1 := fun step => by omega
  have tail_mem := mem_ball_of_dist_le_drop (path := fun step => path (step + first))
    (potential := fun step => potential (step + first)) (center := center) (size := size)
    (fun step => potential_nonneg _)
    (fun step inside => by
      simp only [shift]
      exact short _ (tail_memory step) inside)
    (by simpa using (add_lt_add (mem_ball.1 close) little).trans_eq (add_halves size))
  have tail_cauchy := cauchySeq_of_dist_le_drop (path := fun step => path (step + first))
    (potential := fun step => potential (step + first)) (fun step => potential_nonneg _)
    fun step => by
      simp only [shift]
      exact short _ (tail_memory step) (tail_mem step)
  exact le_nhds_of_cauchy_adhp ((cauchySeq_shift first).1 tail_cauchy) cluster

/-! The witness: the path, energy and memory of `PerturbedLimitPoint` with the slope `|x|` and the
factor `1`. The Łojasiewicz inequality holds with the exponent `1/2`: at `0` with the constant `1`,
and near another point because `|x|` does not vanish there. -/

/-- The Łojasiewicz inequality of `x²` on `[-1, 1]` with the exponent `1/2`. -/
lemma sq_lojasiewicz_on_Icc (point : ℝ) (point_mem : point ∈ Set.Icc (-1 : ℝ) 1) :
    ∃ exponent : ℝ, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ ∃ constant,
      ∀ᶠ nearby in 𝓝[Set.Icc (-1 : ℝ) 1] point,
        |nearby ^ 2 - point ^ 2| ^ exponent ≤ constant * |nearby| := by
  refine ⟨1 / 2, le_rfl, by norm_num, ?_⟩
  rcases eq_or_ne point 0 with rfl | nonzero
  · refine ⟨1, Eventually.of_forall fun nearby => ?_⟩
    rw [zero_pow two_ne_zero, sub_zero, abs_of_nonneg (sq_nonneg _), ← Real.sqrt_eq_rpow,
      Real.sqrt_sq_eq_abs, one_mul]
  · have positive := abs_pos.2 nonzero
    refine ⟨2 / |point|, ?_⟩
    have far : ∀ᶠ nearby in 𝓝[Set.Icc (-1 : ℝ) 1] point, |point| / 2 < |nearby| :=
      (continuous_abs.continuousWithinAt.tendsto).eventually_const_lt (half_lt_self positive)
    filter_upwards [far, self_mem_nhdsWithin] with nearby far_nearby nearby_mem
    have nearby_sq : nearby ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one _).2 (abs_le.2 nearby_mem)
    have point_sq : point ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one _).2 (abs_le.2 point_mem)
    have gap_le : |nearby ^ 2 - point ^ 2| ≤ 1 :=
      abs_le.2 ⟨by nlinarith [sq_nonneg nearby], by nlinarith [sq_nonneg point]⟩
    calc |nearby ^ 2 - point ^ 2| ^ (1 / 2 : ℝ) ≤ 1 :=
          Real.rpow_le_one (abs_nonneg _) gap_le (by norm_num)
      _ ≤ 2 / |point| * |nearby| := by
          rw [div_mul_eq_mul_div, le_div_iff₀ positive]
          linarith

example : ∃ limit ∈ Set.Icc (-1 : ℝ) 1,
    Tendsto (fun step => (1 / 2 : ℝ) ^ step) atTop (𝓝 limit) ∧ |limit| = 0 :=
  tendsto_of_perturbed_descent isCompact_Icc (energy := fun point => point ^ 2)
    (continuous_pow 2).continuousOn continuous_abs.continuousOn (fun _ _ => abs_nonneg _)
    sq_lojasiewicz_on_Icc half_pow_mem_Icc (memory := fun step => (1 / 2) ^ step) (ratio := 1 / 2)
    (decrease := 1) (perturbation := 1 / 8) (factor := 1) (by norm_num) (by norm_num)
    (fun step => by positivity) half_pow_memory (by norm_num) (by norm_num) half_pow_descent
    fun step => by
      have positive := pow_pos (show (0 : ℝ) < 1 / 2 by norm_num) step
      rw [dist_half_pow, abs_of_pos positive]
      linarith

end Transformer.Grokking.Protocol.AdamConvergence
