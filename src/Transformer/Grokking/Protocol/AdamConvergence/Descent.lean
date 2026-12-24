module

public import Transformer.Grokking.Protocol.AdamConvergence.DescentBox
public import Transformer.Grokking.Protocol.AdamConvergence.DescentExact
public import Transformer.Grokking.Protocol.AdamConvergence.DescentLyapunov
public import Transformer.Grokking.Protocol.AdamConvergence.DescentPerturbed

/-!
# AdamW lowers its Lyapunov function up to the memory of the path

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, items WD13
and WD17. Let a run of AdamW on the full batch of an analytic loss stay in a closed box
`|x i| ≤ radius` with `decay · radius < 1`. It does so at a small learning rate when the start is in
the box and the gradient there is small enough for its border (`path_mem_closedBox`); a box of this
kind exists for every start with `decay · |x i| < 1` (`exists_radius`). After the warmup an update
`-rate · (u + δ)` lowers the Lyapunov function `loss + ε Σ h` by a multiple of the squared step over
the rate, up to a multiple of `rate · M²` for the memory `M` of the past steps, and the gradient of
the Lyapunov function is at most a multiple of `step / rate + M` (`path_descent`).

The constants, with `K` the Lipschitz constant of the gradient of the loss on the box, `L` that of
the gradient of the Lyapunov function, and `B` a bound of the coordinates of the gradient of the
loss and of `ε h'`: `E = √card · 2 K / ε` bounds the moment error, `C = (B + ε)² / ε` the ratio of
the gradient to `u`, and

`decrease = ε / 8`, `perturbation = (ε / 2 + C² / (2 ε)) E²`, `factor = C · max 1 E`,
`rateBound = ε / (8 (L + 1))`.

None of them depends on the rate or the start. Nothing here says that the run converges: that needs
the absorption of the memory and the Łojasiewicz inequality.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {beta1 beta2 eps decay radius : ℝ}

/-- **Descent of the Lyapunov function of AdamW and the bound of its gradient**, after warmup and
for every start whose path stays in the box. The constants do not depend on the rate or the
start. -/
theorem path_descent (analytic : ∀ point, AnalyticAt ℝ loss point) (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (radius_lt : decay * radius < 1) :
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
            factor * (dist (path (step + 1)) (path step) / rate + memory step) := by
  obtain ⟨smoothness, lipschitz⟩ := exists_lipschitzOnWith_gradient analytic radius
  have total_lipschitz :=
    lipschitzOnWith_penalizedGradient eps_pos.le decay_pos.le radius_lt lipschitz
  set total := smoothness + (eps * (decay / (1 - decay * radius) ^ 2)).toNNReal
  obtain ⟨size, size_le⟩ := (isCompact_closedBox ι radius).exists_bound_of_continuousOn
    (contDiff_gradient_of_analytic analytic).continuous.continuousOn
  set bound := max size (eps * (1 / (1 - decay * radius)))
  set steepness := (bound + eps) ^ 2 / eps
  set drift := √(Fintype.card ι) * (2 * smoothness / eps)
  have steepness_nonneg : 0 ≤ steepness := by positivity
  have drift_nonneg : 0 ≤ drift := by positivity
  refine ⟨eps / 8, by positivity, (eps / 2 + steepness ^ 2 / (2 * eps)) * drift ^ 2, by positivity,
    steepness * max 1 drift, by positivity, eps / (8 * (total + 1)), by positivity,
    fun rate rate_pos rate_lt start => ?_⟩
  intro path memory visited step late
  have inside := closedBox_subset_decayBox (ι := ι) decay_pos.le radius_lt
  have regular : Hyper.Regular ⟨rate, warmup, beta1, beta2, eps, decay⟩ :=
    ⟨rate_pos.ne', beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩
  have move := adamPath_sub_eq (hyper := ⟨rate, warmup, beta1, beta2, eps, decay⟩) loss start late
  have error_le := norm_momentError_le regular lipschitz (step := step) fun past _ => visited past
  set error := momentError ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start step
  set direction := exactDirection loss eps decay (path step) with direction_def
  change path (step + 1) - path step = -(rate • (direction + error)) at move
  change ‖error‖ ≤ drift * memory step at error_le
  have slope_le : ‖penalizedGradient loss eps decay (path step)‖ ≤ steepness * ‖direction‖ :=
    norm_penalizedGradient_le eps_pos decay_pos.le (inside (visited step))
      (fun coordinate => (PiLp.norm_apply_le (gradient loss (path step)) coordinate).trans
        ((size_le _ (visited step)).trans (le_max_left _ _)))
      fun coordinate => by
        rw [abs_mul, abs_of_pos eps_pos]
        exact (mul_le_mul_of_nonneg_left (abs_penaltySlope_le decay_pos.le radius_lt
          (visited step coordinate)) eps_pos.le).trans (le_max_right _ _)
  have small : total * rate ≤ eps / 8 := by
    rw [lt_div_iff₀ (by positivity)] at rate_lt
    nlinarith
  refine ⟨?_, ?_⟩
  · have descent := perturbed_step_le eps_pos rate_pos small move
      (eps_mul_sq_exactDirection_le eps_pos decay_pos.le (inside (visited step))) slope_le error_le
      (le_add_inner_add_of_lipschitzOnWith (convex_closedBox ι radius)
        (fun point member => hasGradientAt_penalizedLoss decay_pos (analytic point).differentiableAt
          (inside member)) total_lipschitz (visited step) (visited (step + 1)))
    rw [dist_eq_norm]
    refine descent.trans_eq ?_
    ring
  · have memory_nonneg : 0 ≤ memory step :=
      geometricMemory_nonneg (momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt).1 _ _
    have length : dist (path (step + 1)) (path step) / rate = ‖direction + error‖ := by
      rw [dist_eq_norm, move, norm_neg, norm_smul, Real.norm_of_nonneg rate_pos.le,
        mul_div_cancel_left₀ _ rate_pos.ne']
    have direction_le : ‖direction‖ ≤ ‖direction + error‖ + ‖error‖ := by
      simpa using norm_sub_le (direction + error) error
    rw [length, mul_assoc]
    refine slope_le.trans (mul_le_mul_of_nonneg_left ?_ steepness_nonneg)
    calc ‖direction‖ ≤ 1 * ‖direction + error‖ + drift * memory step := by linarith
      _ ≤ max 1 drift * ‖direction + error‖ + max 1 drift * memory step := by
          gcongr
          · exact le_max_left _ _
          · exact le_max_right _ _
      _ = max 1 drift * (‖direction + error‖ + memory step) := by ring

/-! The witnesses: the loss `‖x‖² / 2` on two coordinates with `ε = 1`, decay `1` and the box of
radius `3/4`. From `(1/2, 1/2)` a run with a small learning rate stays in the box, so every
update after the warmup satisfies the descent. -/

example := path_descent (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (decay := 1)
  (radius := 3 / 4) analyticAt_half_mul_norm_sq 10 (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) one_pos one_pos (by norm_num)

example : ∃ rate > 0, ∃ decrease > 0, ∃ perturbation ≥ 0,
    let loss : EuclideanSpace ℝ (Fin 2) → ℝ := fun point => 1 / 2 * ‖point‖ ^ 2
    let path := adamPath ⟨rate, 10, 9 / 10, 49 / 50, 1, 1⟩ loss fun _ => 1 / 2
    ∀ step, 10 < step → penalizedLoss loss 1 1 (path (step + 1)) ≤
      penalizedLoss loss 1 1 (path step) -
        decrease / rate * dist (path (step + 1)) (path step) ^ 2 +
        perturbation * rate *
          geometricMemory (momentMemoryRatio (9 / 10) (49 / 50)) path step ^ 2 := by
  obtain ⟨boxRate, boxRate_pos, stays⟩ := path_mem_closedBox (ι := Fin 2) (beta1 := 9 / 10)
    (beta2 := 49 / 50) (eps := 1) (decay := 1) (radius := 3 / 4) (bound := 3 / 4) 10 (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) one_pos one_pos (start := fun _ => 1 / 2)
    (lipschitzOnWith_gradient_half_mul_norm_sq _) (fun _ => by norm_num [abs_of_pos])
    (by norm_num) (by norm_num) fun _ => abs_gradient_half_mul_norm_sq_le
  obtain ⟨decrease, decrease_pos, perturbation, perturbation_nonneg, _, _, descentRate,
    descentRate_pos, descends⟩ := path_descent (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
    (eps := 1) (decay := 1) (radius := 3 / 4) analyticAt_half_mul_norm_sq 10 (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) one_pos one_pos (by norm_num)
  have rate_pos := half_pos (lt_min boxRate_pos descentRate_pos)
  have rate_lt := half_lt_self (lt_min boxRate_pos descentRate_pos)
  exact ⟨min boxRate descentRate / 2, rate_pos, decrease, decrease_pos, perturbation,
    perturbation_nonneg, fun step late => (descends _ rate_pos (rate_lt.trans_le (min_le_right _ _))
      _ (stays _ rate_pos (rate_lt.trans_le (min_le_left _ _))) step late).1⟩

end Transformer.Grokking.Protocol.AdamConvergence
