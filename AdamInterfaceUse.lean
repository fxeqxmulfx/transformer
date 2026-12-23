import Transformer.Grokking.Protocol.AdamConvergence.Box

/-!
# The interface implies the convergence of full-batch AdamW

`adamW_converges_of_interface` has as hypotheses the statements of `AdamInterface.lean` for one loss
and one set of constants, and the statement of T5 (`target_adamW` of `Targets.lean`) as its
conclusion. The rate is small enough for the box (A1, A3), for the descent (A4) and for
`perturbation · rate < decrease / rate · (1 - ratio)²`, which `rate < 1` and
`rate · (perturbation + 1) < decrease · (1 - ratio)²` give. After warmup the path satisfies the
hypotheses of B with the memory of A4, the Łojasiewicz inequality is C, and a critical point in
the box is the limit identity (`penalizedGradient_eq_zero_iff`).
-/

open Filter Topology
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence
open scoped NNReal

namespace AdamInterface

theorem adamW_converges_of_interface {ι : Type} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : ι → ℝ) (inside : ∀ i, decay * |start i| < 1)
    -- A1
    (exists_radius : (∀ coordinate, decay * |start coordinate| < 1) →
      ∃ radius bound : ℝ, decay * radius < 1 ∧
      (∀ coordinate, |start coordinate| ≤ radius) ∧ 0 ≤ bound ∧
      bound / (bound + eps) < decay * radius ∧
      ∀ point ∈ closedBox ι radius, ∀ coordinate, |gradient loss point coordinate| ≤ bound)
    -- A3
    (path_mem_closedBox : 0 ≤ beta2 → ∀ {radius bound : ℝ} {smoothness : ℝ≥0},
      LipschitzOnWith smoothness (gradient loss) (closedBox ι radius) →
      (∀ coordinate, |start coordinate| ≤ radius) → 0 ≤ bound →
      bound / (bound + eps) < decay * radius →
      (∀ point ∈ closedBox ι radius, ∀ coordinate, |gradient loss point coordinate| ≤ bound) →
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ step,
        adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start step ∈ closedBox ι radius)
    -- A4
    (path_descent : ∀ {radius : ℝ}, decay * radius < 1 →
      ∃ decrease > 0, ∃ perturbation ≥ 0, ∃ factor ≥ 0, ∃ rateBound > 0,
      ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
        let path := adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start
        let memory := geometricMemory (momentMemoryRatio beta1 beta2) path
        (∀ step, path step ∈ closedBox ι radius) → ∀ step, warmup < step →
          penalizedLoss loss eps decay (path (step + 1)) ≤
            penalizedLoss loss eps decay (path step) -
              decrease / rate * dist (path (step + 1)) (path step) ^ 2 +
              perturbation * rate * memory step ^ 2 ∧
          ‖penalizedGradient loss eps decay (path step)‖ ≤
            factor * (dist (path (step + 1)) (path step) / rate + memory step))
    -- B
    (tendsto_of_perturbed_descent : ∀ {region : Set (EuclideanSpace ℝ ι)}, IsCompact region →
      ∀ {energy slope : EuclideanSpace ℝ ι → ℝ}, ContinuousOn energy region →
      ContinuousOn slope region → (∀ point ∈ region, 0 ≤ slope point) →
      (∀ point ∈ region, ∃ exponent, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ ∃ constant,
        ∀ᶠ nearby in 𝓝[region] point,
          |energy nearby - energy point| ^ exponent ≤ constant * slope nearby) →
      ∀ {path : ℕ → EuclideanSpace ℝ ι}, (∀ step, path step ∈ region) → ∀ {memory : ℕ → ℝ}
      {ratio decrease perturbation factor : ℝ}, 0 ≤ ratio → ratio < 1 →
      (∀ step, 0 ≤ memory step) →
      (∀ step, memory (step + 1) ≤
        ratio * (memory step + dist (path (step + 1)) (path step))) →
      0 ≤ perturbation → perturbation < decrease * (1 - ratio) ^ 2 →
      (∀ step, energy (path (step + 1)) ≤ energy (path step) -
        decrease * dist (path (step + 1)) (path step) ^ 2 + perturbation * memory step ^ 2) →
      (∀ step, slope (path step) ≤
        factor * (dist (path (step + 1)) (path step) + memory step)) →
      ∃ limit ∈ region, Tendsto path atTop (𝓝 limit) ∧ slope limit = 0)
    -- C
    (penalizedLoss_lojasiewicz : ∀ {point : EuclideanSpace ℝ ι}, AnalyticAt ℝ loss point →
      point ∈ decayBox ι decay →
      ∃ exponent, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ ∃ constant, ∀ᶠ nearby in 𝓝 point,
        |penalizedLoss loss eps decay nearby - penalizedLoss loss eps decay point| ^ exponent ≤
          constant * ‖penalizedGradient loss eps decay nearby‖) :
    let field : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∃ limit : ι → ℝ,
      Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ (fun _ => field)
        start step).params) atTop (𝓝 limit) ∧
      ∀ i, decay * limit i = -(field limit i / (|field limit i| + eps)) := by
  intro field
  obtain ⟨radius, bound, radius_lt, start_le, bound_nonneg, room, bounded⟩ :=
    exists_radius inside
  obtain ⟨smoothness, lipschitz⟩ := exists_lipschitzOnWith_gradient analytic radius
  obtain ⟨boxRate, boxRate_pos, stays⟩ :=
    path_mem_closedBox beta2_nonneg lipschitz start_le bound_nonneg room bounded
  obtain ⟨decrease, decrease_pos, perturbation, perturbation_nonneg, factor, factor_nonneg,
    descentRate, descentRate_pos, descends⟩ := path_descent radius_lt
  set ratio := momentMemoryRatio beta1 beta2
  have ratio_nonneg : 0 ≤ ratio := beta1_nonneg.trans (le_max_left _ _)
  have ratio_lt : ratio < 1 := max_lt beta1_lt ((Real.sqrt_lt' one_pos).2 (by simpa using beta2_lt))
  have slack : 0 < decrease * (1 - ratio) ^ 2 := mul_pos decrease_pos (pow_pos (by linarith) 2)
  refine ⟨min (min boxRate descentRate) (min 1 (decrease * (1 - ratio) ^ 2 / (perturbation + 1))),
    by positivity, fun rate rate_pos rate_lt => ?_⟩
  simp only [lt_min_iff] at rate_lt
  obtain ⟨⟨rate_lt_box, rate_lt_descent⟩, rate_lt_one, rate_lt_slack⟩ := rate_lt
  rw [lt_div_iff₀ (by positivity)] at rate_lt_slack
  have member := stays rate rate_pos rate_lt_box
  have facts := descends rate rate_pos rate_lt_descent start member
  set path := adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start with path_def
  have absorbed : perturbation * rate < decrease / rate * (1 - ratio) ^ 2 := by
    rw [div_mul_eq_mul_div, lt_div_iff₀ rate_pos]
    nlinarith [mul_nonneg perturbation_nonneg rate_pos.le]
  have late : ∀ step, warmup < step + (warmup + 1) := fun step => by omega
  have shift : ∀ step, step + 1 + (warmup + 1) = step + (warmup + 1) + 1 := fun step => by omega
  obtain ⟨limit, limit_mem, converges, critical⟩ := tendsto_of_perturbed_descent
    (isCompact_closedBox ι radius)
    (energy := penalizedLoss loss eps decay)
    (slope := fun point => ‖penalizedGradient loss eps decay point‖)
    (continuousOn_penalizedLoss analytic decay_pos radius_lt)
    (continuousOn_penalizedGradient analytic decay_pos radius_lt).norm
    (fun _ _ => norm_nonneg _)
    (fun point point_mem => by
      obtain ⟨exponent, half_le, lt_one, constant, near⟩ := penalizedLoss_lojasiewicz
        (analytic point) (closedBox_subset_decayBox decay_pos.le radius_lt point_mem)
      exact ⟨exponent, half_le, lt_one, constant, near.filter_mono nhdsWithin_le_nhds⟩)
    (path := fun step => path (step + (warmup + 1))) (fun step => member _)
    (memory := fun step => geometricMemory ratio path (step + (warmup + 1)))
    (factor := factor * (1 / rate + 1)) ratio_nonneg ratio_lt
    (fun step => geometricMemory_nonneg ratio_nonneg path _)
    (fun step => by simp only [shift]; exact le_rfl)
    (mul_nonneg perturbation_nonneg rate_pos.le) absorbed
    (fun step => by simp only [shift]; exact (facts _ (late step)).1)
    (fun step => by
      simp only [shift]
      refine (facts _ (late step)).2.trans ?_
      have length_nonneg := dist_nonneg (x := path (step + (warmup + 1) + 1))
        (y := path (step + (warmup + 1)))
      have memory_nonneg := geometricMemory_nonneg ratio_nonneg path (step + (warmup + 1))
      rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ factor_nonneg
      have inverse_nonneg : 0 ≤ 1 / rate := by positivity
      rw [div_eq_mul_one_div]
      nlinarith [mul_nonneg inverse_nonneg memory_nonneg])
  refine ⟨WithLp.ofLp limit, ?_, ?_⟩
  · exact ((PiLp.continuous_ofLp 2 _).tendsto limit).comp
      ((tendsto_add_atTop_iff_nat (warmup + 1)).1 converges)
  · exact (penalizedGradient_eq_zero_iff eps_pos decay_pos
      (closedBox_subset_decayBox decay_pos.le radius_lt limit_mem)).1 (norm_eq_zero.1 critical)

end AdamInterface
