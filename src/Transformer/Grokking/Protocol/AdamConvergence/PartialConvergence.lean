module

public import Transformer.Grokking.Protocol.AdamConvergence.PartialDescent
public import Transformer.Grokking.Protocol.AdamConvergence.PerturbedDescent

/-!
# Convergence of a full-batch AdamW that decays only some coordinates

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `Layout` and `finish_backward`, for
the update: Capri-Milli decays its table and its matrices, not the LeRoPE offsets and the SSMax
gains, and divides the gradient of the offsets by `max 1 ‖·‖`. `review/flat_spectrum.md`, items WD13
and WD17, for the limits of AdamW and the penalty `h`; Absil, Mahony and Andrews, *Convergence of
the iterates of descent methods for analytic cost functions* (SIAM J. Optim. 16, 2005), Theorem 3.2,
for the last step without a memory.

`partialAdamW_converges`: for an analytic loss, any bound on the undecayed coordinates and every
small learning rate, either an undecayed coordinate reaches the bound or the parameters converge to
a point where a decayed coordinate balances the decay against the normalized gradient and the
gradient of every other coordinate is `0`. `adamW_converges_of_partialAdamW`: when every coordinate
is decayed there is no coordinate that could reach the bound, so the run converges from every start
in the open box of the decay.

The proof. Suppose no undecayed coordinate reaches the bound. For a rate below the constants of
`partialAdamPath_mem_coordinateBox` the path stays in the compact box with `|x i| ≤ radius` at the
decayed coordinates and `|x i| ≤ bound` at the others. There `loss + ε Σ h`, with the penalties of
the decayed coordinates, falls after the warmup by `decrease / rate · step²` up to
`perturbation · rate · memory²` (`partialAdamPath_descent`) and satisfies a Łojasiewicz inequality
at every point (`exists_gradient_inequality_partialPenalizedLoss`). The memory shrinks by
`ratio = max β₁ √β₂` except for the new step, and
`perturbation · rate < decrease / rate · (1 - ratio)²` for a small rate, so
`tendsto_of_perturbed_descent` gives a limit at which the gradient of `loss + ε Σ h` vanishes.

The first alternative cannot be left out for a general loss: `PartialEscape` has a loss on one
undecayed coordinate for which the coordinate passes every bound.

"Small" means below a bound that depends on the loss, the constants, the bound of the undecayed
coordinates and the start; it is not computed. The warmup is that of openai/grok (`PartialDefs`),
and `CapriMilli.V3.scheduledAdamW_converges` has the statement for the program's. The minibatches
and the cooldown of the recorded runs are not covered.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*} [Fintype ι]

/-- **Convergence of the partially decayed AdamW, for any analytic loss.** Full-batch AdamW that
decays only some coordinates, with the gradient of the others scaled by a positive Lipschitz factor
(the cap of the offsets' gradient at norm one is such a factor, `locallyLipschitz_gradientCap`). For
every bound on the undecayed coordinates and every rate below a number that depends on the start and
on this bound, either one of them reaches the bound or the run converges, and its limit is critical.
The start may have any undecayed coordinates: one that is not below the bound reaches it at step
`0`. The warmup is `(t - 1) / warmup`, as in openai/grok. -/
theorem partialAdamW_converges {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : ι → ℝ) (inside : ∀ i, decays i → decay * |start i| < 1)
    (bound : ℝ) :
    let slope : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    let field : (ι → ℝ) → ι → ℝ := fun point i =>
      damping (WithLp.toLp 2 point) i * slope point i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let run := partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays field start
      (∃ step i, ¬ decays i ∧ bound ≤ |(run step).params i|) ∨
      ∃ limit : ι → ℝ, Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 := by
  intro slope field
  obtain ⟨radius, size, radius_lt, start_le, size_nonneg, room, bounded⟩ :=
    exists_partialRadius analytic damping_lipschitz eps_pos decay_pos inside bound
  have compact := isCompact_coordinateBox (partialRadii decays radius bound)
  obtain ⟨smoothness, lipschitz⟩ :=
    exists_lipschitzOnWith_dampedField analytic damping_lipschitz compact
  obtain ⟨boxRate, boxRate_pos, stays⟩ := partialAdamPath_mem_coordinateBox decays warmup
    beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos lipschitz start_le size_nonneg
    room bounded
  obtain ⟨decrease, decrease_pos, perturbation, perturbation_nonneg, factor, factor_nonneg,
    descentRate, descentRate_pos, descends⟩ := partialAdamPath_descent analytic damping_pos
      damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt beta2_nonneg
      beta2_lt eps_pos decay_pos radius_lt bound
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have slack : 0 < decrease * (1 - ratio) ^ 2 := mul_pos decrease_pos (pow_pos (by linarith) 2)
  refine ⟨min (min boxRate descentRate) (min 1 (decrease * (1 - ratio) ^ 2 / (perturbation + 1))),
    by positivity, fun rate rate_pos rate_lt => ?_⟩
  simp only [lt_min_iff] at rate_lt
  obtain ⟨⟨rate_lt_box, rate_lt_descent⟩, rate_lt_one, rate_lt_slack⟩ := rate_lt
  rw [lt_div_iff₀ (by positivity)] at rate_lt_slack
  intro run
  refine or_iff_not_imp_left.2 fun free => ?_
  have member := stays rate rate_pos rate_lt_box fun step coordinate undecayed =>
    (not_le.1 fun reaches => free ⟨step, coordinate, undecayed, reaches⟩).le
  have facts := descends rate rate_pos rate_lt_descent start member
  set path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
    (dampedField loss damping) start with path_def
  have absorbed : perturbation * rate < decrease / rate * (1 - ratio) ^ 2 := by
    rw [div_mul_eq_mul_div, lt_div_iff₀ rate_pos]
    nlinarith [mul_nonneg perturbation_nonneg rate_pos.le]
  have late : ∀ step, warmup < step + (warmup + 1) := fun step => by omega
  have shift : ∀ step, step + 1 + (warmup + 1) = step + (warmup + 1) + 1 := fun step => by omega
  have within : ∀ point ∈ coordinateBox (partialRadii decays radius bound),
      ∀ coordinate, decays coordinate → decay * |point coordinate| < 1 :=
    fun point point_mem => decay_mul_abs_lt_of_mem decay_pos.le radius_lt point_mem
  obtain ⟨gradientConstant, gradient_lipschitz⟩ :=
    (contDiff_gradient_of_analytic analytic).contDiffOn.exists_lipschitzOnWith one_ne_zero
      (convex_coordinateBox (partialRadii decays radius bound)) compact
  obtain ⟨limit, limit_mem, converges, critical⟩ := tendsto_of_perturbed_descent compact
    (energy := partialPenalizedLoss loss eps decay decays)
    (slope := fun point => ‖partialPenalizedGradient loss eps decay decays point‖)
    (fun point point_mem => (hasGradientAt_partialPenalizedLoss decay_pos
      (analytic point).differentiableAt (within point point_mem)).continuousAt.continuousWithinAt)
    (lipschitzOnWith_partialPenalizedGradient eps_pos.le decay_pos.le radius_lt
      gradient_lipschitz).continuousOn.norm
    (fun _ _ => norm_nonneg _)
    (fun point point_mem => by
      obtain ⟨exponent, constant, half_le, lt_one, -, near⟩ :=
        exists_gradient_inequality_partialPenalizedLoss (analytic point) eps decay_pos
          (within point point_mem)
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
  exact ⟨WithLp.ofLp limit, ((PiLp.continuous_ofLp 2 _).tendsto limit).comp
    ((tendsto_add_atTop_iff_nat (warmup + 1)).1 converges),
    (partialPenalizedGradient_eq_zero_iff eps_pos decay_pos (within limit limit_mem)).1
      (norm_eq_zero.1 critical)⟩

/-- **Convergence of full-batch AdamW that decays every coordinate**: with both moments, `ε > 0`,
decoupled decay and warmup it converges from every start in the open box `decay * |θ i| < 1`, for
every small constant rate, and its limit balances the decay against the normalized gradient. This is
`partialAdamW_converges` without undecayed coordinates, so that its first alternative is void. -/
theorem adamW_converges_of_partialAdamW {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : ι → ℝ) (inside : ∀ i, decay * |start i| < 1) :
    let field : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∃ limit : ι → ℝ,
      Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ (fun _ => field)
        start step).params) atTop (𝓝 limit) ∧
      ∀ i, decay * limit i = -(field limit i / (|field limit i| + eps)) := by
  intro field
  obtain ⟨rateBound, rateBound_pos, alternative⟩ := partialAdamW_converges analytic
    (fun _ => true) (damping := fun _ _ => 1) (fun _ _ => one_pos) (fun _ _ => le_rfl)
    (fun _ _ _ => rfl) (fun _ => LocallyLipschitz.const 1) warmup beta1_nonneg beta1_lt beta2_nonneg
    beta2_lt eps_pos decay_pos start (fun coordinate _ => inside coordinate) 0
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  rcases alternative rate rate_pos rate_lt with ⟨_, _, undecayed, _⟩ | ⟨limit, converges, critical⟩
  · exact absurd rfl undecayed
  · simp only [one_mul, partialAdamRun_of_forall_decays _ fun _ => rfl, ite_true]
      at converges critical
    exact ⟨limit, converges, critical⟩

/-! The witnesses: the loss `‖x‖² / 2` on two coordinates with the source's `β`, `ε = 10⁻⁸` and
decay `1`, from the start `(1/2, 1/2)`; in the first the second coordinate has no decay, a capped
gradient and the bound `7`. -/

example := partialAdamW_converges (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1 / 10 ^ 8) (decay := 1) analyticAt_half_mul_norm_sq (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) one_pos (fun _ => 1 / 2)
  (fun _ _ => by norm_num [abs_of_pos]) 7

example := adamW_converges_of_partialAdamW (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1 / 10 ^ 8) (decay := 1) analyticAt_half_mul_norm_sq 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) one_pos (fun _ => 1 / 2)
  fun _ => by norm_num [abs_of_pos]

end Transformer.Grokking.Protocol.AdamConvergence
