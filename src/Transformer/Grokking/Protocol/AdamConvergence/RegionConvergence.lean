module

public import Transformer.Grokking.Protocol.AdamConvergence.PartialDescent
public import Transformer.Grokking.Protocol.AdamConvergence.PerturbedDescent
public import Transformer.Grokking.Protocol.AdamConvergence.RegionStays

/-!
# A run of AdamW from a walled region stays in it and converges in it

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `Layout` and `finish_backward`,
which `experiments/capri_milli_v3` shares, for the update; `review/flat_spectrum.md`, items WD13 and
WD17, for the energy and the limits of AdamW; Absil, Mahony and Andrews, *Convergence of the
iterates of descent methods for analytic cost functions* (SIAM J. Optim. 16, 2005), Theorem 3.2, for
the convergence from a Łojasiewicz inequality without a memory.

`partialAdamW_converges_of_mem` is the convergence of a run that stays in the region.

`partialAdamW_converges` says that a run of the partially decayed AdamW converges or an undecayed
coordinate reaches a chosen bound, and it does not say where the limit is. Here a condition on the
start removes the alternative and places the limit (`partialAdamW_converges_in_region`). The
condition: the start is in a compact region, inside the open box of the decay, on whose frontier the
energy `loss + ε Σ h` is at least `barrier`, and the energy of the start is at most
`level < barrier`. Then for every small rate the run stays in the region
(`partialAdamPath_mem_region`), so it has a limit point there, and by the descent of the energy and
its Łojasiewicz inequality it converges to that point (`tendsto_of_perturbed_descent`).

What the condition is. It is about the energy as a function of the weights, not about the run: the
energy of given weights can be computed, and the height of a wall is the least value of a continuous
function on a compact set. A compact set of local minima whose energy is less than that of the other
points near it has such regions around it (`exists_walled_region`). For a trained network the
theorem gives no region, and it does not say that the run of a given seed starts in one. The bound
of the rate is positive and depends on the region, the loss and the constants, not on the start; it
is not computed, because the bounds of the loss on the region come from compactness. The limit is a
critical point of the energy in the region, not always a minimizer.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*} [Fintype ι]

/-- **A run that stays in a compact region of the decay box converges in it**, for every small rate,
to a point where a decayed coordinate balances the decay against the normalized gradient and the
gradient of every other coordinate is `0`. -/
theorem partialAdamW_converges_of_mem {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1) :
    let slope : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    let field : (ι → ℝ) → ι → ℝ := fun point i =>
      damping (WithLp.toLp 2 point) i * slope point i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      let run := partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays field start
      (∀ step, WithLp.toLp 2 (run step).params ∈ region) →
      ∃ limit : ι → ℝ, WithLp.toLp 2 limit ∈ region ∧
        Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 := by
  intro slope field
  obtain ⟨radius, bound, margin, -, radius_lt, margin_pos, around⟩ :=
    exists_box_around_region decay_pos compact inside
  have region_subset : region ⊆ coordinateBox (partialRadii decays radius bound) :=
    fun point member => around point member point (by rw [dist_self]; exact margin_pos.le)
  obtain ⟨decrease, decrease_pos, perturbation, perturbation_nonneg, factor, factor_nonneg,
    descentRate, descentRate_pos, descends⟩ := partialAdamPath_descent analytic damping_pos
      damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt beta2_nonneg
      beta2_lt eps_pos decay_pos radius_lt bound
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have slack : 0 < decrease * (1 - ratio) ^ 2 := mul_pos decrease_pos (pow_pos (by linarith) 2)
  refine ⟨min descentRate (min 1 (decrease * (1 - ratio) ^ 2 / (perturbation + 1))), by positivity,
    fun rate rate_pos rate_lt start => ?_⟩
  intro run member
  simp only [lt_min_iff] at rate_lt
  obtain ⟨rate_lt_descent, rate_lt_one, rate_lt_slack⟩ := rate_lt
  rw [lt_div_iff₀ (by positivity)] at rate_lt_slack
  have facts := descends rate rate_pos rate_lt_descent start fun step => region_subset (member step)
  set path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
    (dampedField loss damping) start
  have absorbed : perturbation * rate < decrease / rate * (1 - ratio) ^ 2 := by
    rw [div_mul_eq_mul_div, lt_div_iff₀ rate_pos]
    nlinarith [mul_nonneg perturbation_nonneg rate_pos.le]
  have late : ∀ step, warmup < step + (warmup + 1) := fun step => by omega
  have shift : ∀ step, step + 1 + (warmup + 1) = step + (warmup + 1) + 1 := fun step => by omega
  obtain ⟨gradientConstant, gradient_lipschitz⟩ :=
    (contDiff_gradient_of_analytic analytic).contDiffOn.exists_lipschitzOnWith one_ne_zero
      (convex_coordinateBox (partialRadii decays radius bound)) (isCompact_coordinateBox _)
  obtain ⟨limit, limit_mem, converges, critical⟩ := tendsto_of_perturbed_descent compact
    (energy := partialPenalizedLoss loss eps decay decays)
    (slope := fun point => ‖partialPenalizedGradient loss eps decay decays point‖)
    (fun point point_mem => (hasGradientAt_partialPenalizedLoss decay_pos
      (analytic point).differentiableAt (inside point point_mem)).continuousAt.continuousWithinAt)
    ((lipschitzOnWith_partialPenalizedGradient eps_pos.le decay_pos.le radius_lt
      gradient_lipschitz).continuousOn.mono region_subset).norm
    (fun _ _ => norm_nonneg _)
    (fun point point_mem => by
      obtain ⟨exponent, constant, half_le, lt_one, -, near⟩ :=
        exists_gradient_inequality_partialPenalizedLoss (analytic point) eps decay_pos
          (inside point point_mem)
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
  exact ⟨WithLp.ofLp limit, limit_mem, ((PiLp.continuous_ofLp 2 _).tendsto limit).comp
    ((tendsto_add_atTop_iff_nat (warmup + 1)).1 converges),
    (partialPenalizedGradient_eq_zero_iff eps_pos decay_pos (inside limit limit_mem)).1
      (norm_eq_zero.1 critical)⟩

/-- **A walled region keeps the run, and the run converges in it.** Let the energy be at least
`barrier` on the frontier of a compact region inside the decay box. Then for every small rate each
run that starts inside the region with energy at most `level < barrier` stays in the region and
converges in it, to a point where a decayed coordinate balances the decay against the normalized
gradient and the gradient of every other coordinate is `0`. -/
theorem partialAdamW_converges_in_region {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point) :
    let slope : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    let field : (ι → ℝ) → ι → ℝ := fun point i =>
      damping (WithLp.toLp 2 point) i * slope point i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      WithLp.toLp 2 start ∈ region → energy loss decays eps decay (WithLp.toLp 2 start) ≤ level →
      let run := partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays field start
      (∀ step, WithLp.toLp 2 (run step).params ∈ region) ∧
      ∃ limit : ι → ℝ, WithLp.toLp 2 limit ∈ region ∧
        Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 := by
  intro slope field
  obtain ⟨regionRate, regionRate_pos, stays⟩ := partialAdamPath_mem_region analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos compact inside gap wall
  obtain ⟨limitRate, limitRate_pos, converges⟩ := partialAdamW_converges_of_mem analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos compact inside
  refine ⟨min regionRate limitRate, lt_min regionRate_pos limitRate_pos,
    fun rate rate_pos rate_lt start start_mem start_le => ?_⟩
  obtain ⟨rate_lt_region, rate_lt_limit⟩ := lt_min_iff.1 rate_lt
  have member := stays rate rate_pos rate_lt_region start start_mem start_le
  exact ⟨member, converges rate rate_pos rate_lt_limit start member⟩

/-! The witness: that of `partialAdamPath_mem_region`, the loss `‖x‖² / 2` in the ball of radius
`1/2`. -/

example := partialAdamW_converges_of_mem (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1) (decay := 1) analyticAt_half_mul_norm_sq (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (isCompact_closedBall 0 (1 / 2))
  fun _ member index _ => one_mul_abs_lt_of_mem_closedBall_half member index

example := partialAdamW_converges_in_region (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1) (decay := 1) analyticAt_half_mul_norm_sq (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (isCompact_closedBall 0 (1 / 2))
  (fun _ member index _ => one_mul_abs_lt_of_mem_closedBall_half member index) (level := 1 / 16)
  (barrier := 1 / 8) (by norm_num) fun _ member => eighth_le_energy_of_mem_frontier _ member

end Transformer.Grokking.Protocol.AdamConvergence
