module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersUniform

/-!
# Full-batch AdamW converges, with one rate bound for all starts of a box

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`; `review/flat_spectrum.md`,
items WD13 and WD17. The proof is that of `adamW_converges`: the Lyapunov function `loss + ε Σ h`
falls up to a memory error that a small rate absorbs, and its Łojasiewicz inequality makes the path
finite in length. The constants of `path_descent` do not depend on the start, and with
`path_mem_closedBox_uniform` neither does the box. So the bound on the learning rate depends on the
loss, the constants and the box of the starts alone (`adamW_converges_uniformly`), and the runs stay
in a box that is the same for all of them.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}

/-- **Full-batch AdamW converges from every start of a box, below one bound on the rate**
(openai/grok, `CustomAdamW.step`; `review/flat_spectrum.md`, items WD13 and WD17). The loss is
analytic, `0 ≤ β₁, β₂ < 1`, `ε > 0`, the weight decay is positive, and `decay · size < 1`. For every
smaller rate, every run that starts with `|x i| ≤ size` stays in the box of a common `radius` with
`decay · radius < 1` and converges, and `decay · x i = -g i / (|g i| + ε)` in every coordinate of
the limit. -/
theorem adamW_converges_uniformly (analytic : ∀ point, AnalyticAt ℝ loss point)
    {beta1 beta2 eps decay size : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (size_lt : decay * size < 1) :
    ∃ radius : ℝ, 0 ≤ radius ∧ decay * radius < 1 ∧ ∃ rateBound > 0, ∀ rate, 0 < rate →
      rate < rateBound → ∀ start : ι → ℝ, (∀ coordinate, |start coordinate| ≤ size) →
        (∀ step, adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start step ∈
          closedBox ι radius) ∧
        ∃ limit : ι → ℝ, Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
          (fun _ => lossField loss) start step).params) atTop (𝓝 limit) ∧
          ∀ i, decay * limit i = -(lossField loss limit i / (|lossField loss limit i| + eps)) := by
  obtain ⟨radius, bound, radius_lt, size_le, bound_nonneg, room, bounded⟩ :=
    exists_common_radius analytic eps_pos decay_pos size_lt
  have radius_nonneg : 0 ≤ radius := by
    have : 0 ≤ bound / (bound + eps) := by positivity
    by_contra negative
    nlinarith [not_le.1 negative]
  obtain ⟨smoothness, lipschitz⟩ := exists_lipschitzOnWith_gradient analytic radius
  obtain ⟨boxRate, boxRate_pos, stays⟩ := path_mem_closedBox_uniform warmup beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos lipschitz bound_nonneg room bounded
  obtain ⟨decrease, decrease_pos, perturbation, perturbation_nonneg, factor, factor_nonneg,
    descentRate, descentRate_pos, descends⟩ := path_descent analytic warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos radius_lt
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have slack : 0 < decrease * (1 - ratio) ^ 2 := mul_pos decrease_pos (pow_pos (by linarith) 2)
  refine ⟨radius, radius_nonneg, radius_lt, min (min boxRate descentRate)
    (min 1 (decrease * (1 - ratio) ^ 2 / (perturbation + 1))), by positivity,
    fun rate rate_pos rate_lt start start_le => ?_⟩
  simp only [lt_min_iff] at rate_lt
  obtain ⟨⟨rate_lt_box, rate_lt_descent⟩, rate_lt_one, rate_lt_slack⟩ := rate_lt
  rw [lt_div_iff₀ (by positivity)] at rate_lt_slack
  have member := stays rate rate_pos rate_lt_box start fun i => (start_le i).trans size_le
  have facts := descends rate rate_pos rate_lt_descent start member
  refine ⟨member, ?_⟩
  set path := adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start
  have absorbed : perturbation * rate < decrease / rate * (1 - ratio) ^ 2 := by
    rw [div_mul_eq_mul_div, lt_div_iff₀ rate_pos]
    nlinarith [mul_nonneg perturbation_nonneg rate_pos.le]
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
  exact ⟨WithLp.ofLp limit, ((PiLp.continuous_ofLp 2 _).tendsto limit).comp
      ((tendsto_add_atTop_iff_nat (warmup + 1)).1 converges),
    (penalizedGradient_eq_zero_iff eps_pos decay_pos
      (closedBox_subset_decayBox decay_pos.le radius_lt limit_mem)).1 (norm_eq_zero.1 critical)⟩

/-- The loss `(x₀ x₁ - 1)²` on two coordinates, which is not convex, with the source's moment decays,
warmup and `ε` and weight decay `1`, from all starts with `|x i| ≤ 1/2`. -/
example := adamW_converges_uniformly analyticAt_product_loss (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1 / 10 ^ 8) (decay := 1) (size := 1 / 2) 10 (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
