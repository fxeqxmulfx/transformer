module

public import Transformer.Grokking.Protocol.AdamConvergence.Descent
public import Transformer.Grokking.Protocol.AdamConvergence.Lojasiewicz
public import Transformer.Grokking.Protocol.AdamConvergence.PerturbedDescent

/-!
# Full-batch AdamW converges

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, items WD13
and WD17. WD13 computes the limit of a run that is assumed to converge. Here the convergence is
proved (`adamW_converges`): for an analytic loss, both moments, `ε > 0`, decoupled weight decay
and warmup, every start in the open box `decay · |x i| < 1` has a bound on the learning rate
below which the run converges, to a point where the decay balances the normalized gradient.

The proof. Write `x t` for the parameters, `F = loss + ε Σ h` for the Lyapunov function, `d t` for
the length of the step from `x t` and `M t` for the geometric memory of the past steps with
the ratio `max β₁ √β₂`.

1. A closed box `|x i| ≤ radius` with `decay · radius < 1` holds the start, and for a small rate
   the path never leaves it (`exists_radius`, `path_mem_closedBox`).
2. In this box, after the warmup, `F` falls by `decrease / rate · (d t)²` up to
   `perturbation · rate · (M t)²`, and `‖∇F (x t)‖ ≤ factor · (d t / rate + M t)`
   (`path_descent`).
3. The error is absorbed when `perturbation · rate < decrease / rate · (1 - ratio)²`. Since the
   decrease carries `1 / rate` and the error carries `rate`, this holds for a small rate:
   `rate < 1` and `rate · (perturbation + 1) < decrease · (1 - ratio)²` suffice.
4. `F` satisfies the Łojasiewicz inequality at every point of the box
   (`penalizedLoss_lojasiewicz`), so the path has finite length and converges to a zero of `∇F`
   (`tendsto_of_perturbed_descent`).
5. The zeros of `∇F` in the box are the points with
   `decay · x i = -g i / (|g i| + ε)` (`penalizedGradient_eq_zero_iff`).

The bound on the rate is positive and depends on the loss, the constants and the start; its value is
not computed, because the bounds of the gradient and of its Lipschitz constant come from
compactness. The limit is a critical point of `F`. That it is a minimizer is not claimed.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {eps decay : ℝ}

/-- **The Łojasiewicz inequality of the Lyapunov function of AdamW** at a point of the open box,
with the explicit gradient `g i + ε h'(x i)`: `exists_gradient_inequality_add_adamPenalty` for
`penalizedLoss` and `penalizedGradient`. Its source, `review/flat_spectrum.md`, item WD17, defines
the penalty; the inequality is added here. -/
theorem penalizedLoss_lojasiewicz (decay_pos : 0 < decay) {point : EuclideanSpace ℝ ι}
    (analytic : AnalyticAt ℝ loss point) (inside : point ∈ decayBox ι decay) :
    ∃ exponent : ℝ, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ ∃ constant, ∀ᶠ nearby in 𝓝 point,
      |penalizedLoss loss eps decay nearby - penalizedLoss loss eps decay point| ^ exponent ≤
        constant * ‖penalizedGradient loss eps decay nearby‖ := by
  obtain ⟨exponent, constant, half_le, lt_one, -, inequality⟩ :=
    exists_gradient_inequality_add_adamPenalty analytic eps decay_pos inside
  have box : ∀ᶠ nearby in 𝓝 point, nearby ∈ decayBox ι decay :=
    eventually_all.2 fun coordinate => ContinuousAt.eventually_lt
      (continuousAt_const.mul (PiLp.continuous_apply 2 (fun _ => ℝ) coordinate).continuousAt.abs)
      continuousAt_const (inside coordinate)
  refine ⟨exponent, half_le, lt_one, constant, ?_⟩
  filter_upwards [inequality, box, analytic.eventually_analyticAt] with nearby bound within smooth
  rw [← (hasGradientAt_penalizedLoss (eps := eps) decay_pos smooth.differentiableAt
    within).gradient]
  exact bound

/-- **Full-batch AdamW converges** (openai/grok, `CustomAdamW.step`; `review/flat_spectrum.md`,
items WD13 and WD17). The loss is analytic, `0 ≤ β₁, β₂ < 1`, `ε > 0`, the weight decay is
positive and the warmup is any number of updates. For every start in the open box
`decay · |x i| < 1` there is a positive bound on the learning rate below which the parameters of
the run converge, and in every coordinate of the limit
`decay · x i = -g i / (|g i| + ε)` for the gradient `g` of the loss at the limit. -/
theorem adamW_converges (analytic : ∀ point, AnalyticAt ℝ loss point)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : ι → ℝ) (inside : ∀ i, decay * |start i| < 1) :
    let field : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∃ limit : ι → ℝ,
      Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ (fun _ => field)
        start step).params) atTop (𝓝 limit) ∧
      ∀ i, decay * limit i = -(field limit i / (|field limit i| + eps)) := by
  intro field
  obtain ⟨radius, bound, radius_lt, start_le, bound_nonneg, room, bounded⟩ :=
    exists_radius analytic eps_pos decay_pos inside
  obtain ⟨smoothness, lipschitz⟩ := exists_lipschitzOnWith_gradient analytic radius
  obtain ⟨boxRate, boxRate_pos, stays⟩ := path_mem_closedBox warmup beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos lipschitz start_le bound_nonneg room bounded
  obtain ⟨decrease, decrease_pos, perturbation, perturbation_nonneg, factor, factor_nonneg,
    descentRate, descentRate_pos, descends⟩ := path_descent analytic warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos radius_lt
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have slack : 0 < decrease * (1 - ratio) ^ 2 := mul_pos decrease_pos (pow_pos (by linarith) 2)
  refine ⟨min (min boxRate descentRate) (min 1 (decrease * (1 - ratio) ^ 2 / (perturbation + 1))),
    by positivity, fun rate rate_pos rate_lt => ?_⟩
  simp only [lt_min_iff] at rate_lt
  obtain ⟨⟨rate_lt_box, rate_lt_descent⟩, rate_lt_one, rate_lt_slack⟩ := rate_lt
  rw [lt_div_iff₀ (by positivity)] at rate_lt_slack
  have member := stays rate rate_pos rate_lt_box
  have facts := descends rate rate_pos rate_lt_descent start member
  set path := adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start
  -- the error is absorbed at this rate
  have absorbed : perturbation * rate < decrease / rate * (1 - ratio) ^ 2 := by
    rw [div_mul_eq_mul_div, lt_div_iff₀ rate_pos]
    nlinarith [mul_nonneg perturbation_nonneg rate_pos.le]
  -- the path after the warmup
  have late : ∀ step, warmup < step + (warmup + 1) := fun step => by omega
  have shift : ∀ step, step + 1 + (warmup + 1) = step + (warmup + 1) + 1 := fun step => by omega
  obtain ⟨limit, limit_mem, converges, critical⟩ := tendsto_of_perturbed_descent
    (isCompact_closedBox ι radius) (energy := penalizedLoss loss eps decay)
    (slope := fun point => ‖penalizedGradient loss eps decay point‖)
    (continuousOn_penalizedLoss analytic decay_pos radius_lt)
    (continuousOn_penalizedGradient analytic decay_pos radius_lt).norm
    (fun _ _ => norm_nonneg _)
    (fun point point_mem => by
      obtain ⟨exponent, half_le, lt_one, constant, near⟩ := penalizedLoss_lojasiewicz (eps := eps)
        decay_pos (analytic point) (closedBox_subset_decayBox decay_pos.le radius_lt point_mem)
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
      have inverse_nonneg : 0 ≤ 1 / rate := by positivity
      rw [mul_assoc, div_eq_mul_one_div]
      refine mul_le_mul_of_nonneg_left ?_ factor_nonneg
      nlinarith [mul_nonneg inverse_nonneg memory_nonneg])
  refine ⟨WithLp.ofLp limit, ?_, ?_⟩
  · exact ((PiLp.continuous_ofLp 2 _).tendsto limit).comp
      ((tendsto_add_atTop_iff_nat (warmup + 1)).1 converges)
  · exact (penalizedGradient_eq_zero_iff eps_pos decay_pos
      (closedBox_subset_decayBox decay_pos.le radius_lt limit_mem)).1 (norm_eq_zero.1 critical)

/-! The witnesses: the loss `(x₀ x₁ - 1)²` on two coordinates, which is not convex, with the
source's moment decays, warmup and `ε` and weight decay `1`, from the start `(1/2, -1/4)`. -/

example := penalizedLoss_lojasiewicz (eps := 1 / 10 ^ 8) one_pos (analyticAt_product_loss 0)
  fun _ => by simp

example := adamW_converges analyticAt_product_loss (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1 / 10 ^ 8) (decay := 1) 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) one_pos ![1 / 2, -1 / 4] fun i => by fin_cases i <;> norm_num [abs_of_neg]

end Transformer.Grokking.Protocol.AdamConvergence
