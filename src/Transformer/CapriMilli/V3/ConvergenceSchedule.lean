module

public import Transformer.CapriMilli.V3.ConvergenceGradient
public import Transformer.CapriMilli.V3.StaysBox
public import Transformer.CapriMilli.V3.StaysDescent
public import Transformer.Grokking.Protocol.AdamConvergence.PartialConvergence

/-!
# Convergence of a partially decayed AdamW whose rate changes

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `wsd` and `finish_backward`, which
Capri-Milli v3 shares; `review/flat_spectrum.md`, items WD13 and WD17; Absil, Mahony and Andrews,
*Convergence of the iterates of descent methods for analytic cost functions* (SIAM J. Optim. 16,
2005), Theorem 3.2, for the last step without a memory.

`scheduledAdamW_converges` is `partialAdamW_converges` for any schedule of rates in `[0, rateBound]`
that is, from some update on, at least a positive number: a warmup of any form is covered, and so is
a rate that goes on changing. A rate that falls to `0` is not: from a start that is
not critical, rates with a small sum give a limit that is not critical either
(`exists_budget_limit_not_critical`).

The proof. Suppose no undecayed coordinate reaches the bound. The path stays in a compact box
(`exists_rateBound_mem_coordinateBox`). With `r₀` the bound of the rates every update lowers
`loss + ε Σ h` by `ε / (8 r₀) · ℓ²` up to `P r₀ M²` (`exists_scheduled_descent`), for its length `ℓ`
and the memory `M` of the past steps, and from the update on at which the rates are at least `r₁`
the gradient of this function is at most `factor · (1 / r₁ + 1) (ℓ + M)`
(`exists_scheduled_gradient_le`). For `r₀ ≤ 1` and `r₀ (P + 1) ≤ ε (1 - ρ)² / 8`, with
`ρ = max β₁ √β₂`, the memory is absorbed, `P r₀ < ε (1 - ρ)² / (8 r₀)`, and
`tendsto_of_perturbed_descent` with the Łojasiewicz inequality of `loss + ε Σ h` gives the limit.
`r₁` enters the length of the path but not `r₀`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {damping : EuclideanSpace ℝ ι → ι → ℝ} {decays : ι → Bool}
  {beta1 beta2 eps decay startRadius : ℝ}

/-- **Convergence of the partially decayed AdamW for every schedule of small rates that stay away
from `0`.** For an analytic loss, a damping of the gradient as in T7 and any bound on the undecayed
coordinates there is one bound for the rates such that every run with rates below it either has an
undecayed coordinate that reaches `bound` or converges to a critical point. The bound of the rates
depends on neither the schedule nor the start. -/
theorem scheduledAdamW_converges (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_pos : ∀ point coordinate, 0 < damping point coordinate)
    (damping_le : ∀ point coordinate, damping point coordinate ≤ 1)
    (damping_decayed : ∀ point coordinate, decays coordinate → damping point coordinate = 1)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) :
    let slope : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ lowest > 0, (∀ᶠ update in atTop, lowest ≤ rates update) →
      ∀ path, IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => dampedField loss damping) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      (∃ step i, ¬ decays i ∧ bound ≤ |path step i|) ∨
      ∃ limit : ι → ℝ, Tendsto path atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 := by
  intro slope
  obtain ⟨radius, size, radius_lt, start_le, size_nonneg, room, bounded⟩ :=
    exists_partialRadius (decays := decays) (start := fun _ => max startRadius 0) analytic
      damping_lipschitz eps_pos decay_pos (fun _ _ => by
        rw [abs_of_nonneg (le_max_right _ _), mul_max_of_nonneg _ _ decay_pos.le, mul_zero]
        exact max_lt startRadius_lt one_pos) bound
  have compact := isCompact_coordinateBox (partialRadii decays radius bound)
  obtain ⟨smoothness, lipschitz⟩ :=
    exists_lipschitzOnWith_dampedField analytic damping_lipschitz compact
  obtain ⟨boxRate, boxRate_pos, stays⟩ := exists_rateBound_mem_coordinateBox decays beta1_nonneg
    beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos lipschitz size_nonneg room bounded
  obtain ⟨perturbation, perturbation_nonneg, descentRate, descentRate_pos, descends⟩ :=
    exists_scheduled_descent analytic damping_pos damping_le damping_decayed damping_lipschitz
      beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos radius_lt bound
  obtain ⟨factor, factor_nonneg, gradient_le⟩ := exists_scheduled_gradient_le analytic damping_pos
    damping_le damping_decayed damping_lipschitz beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
      decay_pos radius_lt bound
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have forget : 0 < 1 - ratio := by linarith
  set top := min (min boxRate descentRate)
    (min 1 (eps / 8 * (1 - ratio) ^ 2 / (perturbation + 1)))
  have top_pos : 0 < top := by positivity
  have top_box : top ≤ boxRate := (min_le_left _ _).trans (min_le_left _ _)
  have top_descent : top ≤ descentRate := (min_le_left _ _).trans (min_le_right _ _)
  have top_one : top ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have absorbed : perturbation * top < eps / 8 / top * (1 - ratio) ^ 2 := by
    have scaled := (le_div_iff₀ (by positivity)).1 ((min_le_right _ _).trans (min_le_right _ _) :
      top ≤ eps / 8 * (1 - ratio) ^ 2 / (perturbation + 1))
    rw [div_mul_eq_mul_div, lt_div_iff₀ top_pos]
    nlinarith [mul_nonneg perturbation_nonneg top_pos.le]
  refine ⟨top, top_pos, fun rates rates_mem lowest lowest_pos away path run near =>
    or_iff_not_imp_left.2 fun free => ?_⟩
  obtain ⟨last, away⟩ := eventually_atTop.1 away
  have member (step : ℕ) : euclideanPath path step ∈
      coordinateBox (partialRadii decays radius bound) :=
    stays rates (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans top_box⟩) path run
      (fun coordinate decayed => (near coordinate decayed).trans
        ((le_max_left _ _).trans ((le_abs_self _).trans (start_le coordinate decayed)))) step
      (fun past _ coordinate undecayed =>
        (not_le.1 fun reaches => free ⟨past, coordinate, undecayed, reaches⟩).le) step le_rfl
  have within : ∀ point ∈ coordinateBox (partialRadii decays radius bound),
      ∀ coordinate, decays coordinate → decay * |point coordinate| < 1 :=
    fun point point_mem => decay_mul_abs_lt_of_mem decay_pos.le radius_lt point_mem
  obtain ⟨gradientConstant, gradient_lipschitz⟩ :=
    (contDiff_gradient_of_analytic analytic).contDiffOn.exists_lipschitzOnWith one_ne_zero
      (convex_coordinateBox (partialRadii decays radius bound)) compact
  have shift (step : ℕ) : step + 1 + last = step + last + 1 := by omega
  have memory_nonneg := geometricMemory_nonneg ratio_nonneg (euclideanPath path)
  obtain ⟨limit, limit_mem, converges, critical⟩ := tendsto_of_perturbed_descent compact
    (energy := partialPenalizedLoss loss eps decay decays)
    (slope := fun point => ‖partialPenalizedGradient loss eps decay decays point‖)
    (fun point point_mem => (hasGradientAt_partialPenalizedLoss decay_pos
      (analytic point).differentiableAt (within point point_mem)).continuousAt.continuousWithinAt)
    (lipschitzOnWith_partialPenalizedGradient eps_pos.le decay_pos.le radius_lt
      gradient_lipschitz).continuousOn.norm
    (fun _ _ => norm_nonneg _)
    (fun point point_mem => by
      obtain ⟨exponent, constant, half_le, lt_one, -, close⟩ :=
        exists_gradient_inequality_partialPenalizedLoss (analytic point) eps decay_pos
          (within point point_mem)
      exact ⟨exponent, half_le, lt_one, constant, close.filter_mono nhdsWithin_le_nhds⟩)
    (path := fun step => euclideanPath path (step + last)) (fun step => member _)
    (memory := fun step => geometricMemory ratio (euclideanPath path) (step + last))
    (factor := factor * (1 / lowest + 1)) ratio_nonneg ratio_lt (fun step => memory_nonneg _)
    (fun step => by simp only [shift]; exact le_rfl)
    (mul_nonneg perturbation_nonneg top_pos.le) absorbed
    (fun step => by
      simp only [shift]
      exact descends rates path run top top_pos top_descent _ (rates_mem _).1 (rates_mem _).2
        fun past _ => member past)
    (fun step => by
      simp only [shift]
      have lowest_le := away (step + last + 1) (by omega)
      refine (gradient_le rates path run _ (lowest_pos.trans_le lowest_le) fun past _ =>
        member past).trans ?_
      have length_nonneg := dist_nonneg (x := euclideanPath path (step + last + 1))
        (y := euclideanPath path (step + last))
      have scaled : dist (euclideanPath path (step + last + 1)) (euclideanPath path (step + last)) /
          rates (step + last + 1) ≤ 1 / lowest *
            dist (euclideanPath path (step + last + 1)) (euclideanPath path (step + last)) := by
        rw [one_div_mul_eq_div]
        gcongr
      rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ factor_nonneg
      have inverse_nonneg : 0 ≤ 1 / lowest := by positivity
      nlinarith [mul_nonneg inverse_nonneg (memory_nonneg (step + last))])
  exact ⟨WithLp.ofLp limit, ((PiLp.continuous_ofLp 2 _).tendsto limit).comp
    ((tendsto_add_atTop_iff_nat last).1 converges),
    (partialPenalizedGradient_eq_zero_iff eps_pos decay_pos (within limit limit_mem)).1
      (norm_eq_zero.1 critical)⟩

/-! The witness: the loss `‖x‖² / 2` on two numbers with `ε = 1`, of which the first has the decay
`1` and the second has the capped gradient and the bound `7`. The run starts at `(1 / 2, 1 / 2)`
and has the largest rate and a third of it in turn, so its rate never settles. -/

example : ∃ rateBound > 0,
    let loss : EuclideanSpace ℝ (Fin 2) → ℝ := fun point => 1 / 2 * ‖point‖ ^ 2
    let rates : ℕ → ℝ := fun update => if Even update then rateBound else rateBound / 3
    let run := scheduledAdamRun rates (coordinateDecay 1 fun index : Fin 2 => index = 0) (9 / 10)
      (49 / 50) 1 (fun _ => dampedField loss (gradientCap loss fun index => index = 1))
        fun _ => 1 / 2
    (∃ step, 7 ≤ |(run step).params 1|) ∨
      ∃ limit, Tendsto (fun step => (run step).params) atTop (𝓝 limit) := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := scheduledAdamW_converges (ι := Fin 2)
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (decay := 1) (startRadius := 1 / 2)
    (decays := fun index => index = 0) analyticAt_half_mul_norm_sq
    (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
    (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
    (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) one_pos one_pos (by norm_num) 7
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro loss rates run
  have third (update : ℕ) : rateBound / 3 ≤ rates update ∧ rates update ≤ rateBound := by
    simp only [rates]
    split_ifs <;> constructor <;> linarith
  refine (converges rates (fun update => ⟨(by positivity : 0 ≤ rateBound / 3).trans (third _).1,
    (third _).2⟩) (rateBound / 3) (by positivity) (Eventually.of_forall fun _ => (third _).1) _
      (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ fun _ => 1 / 2) fun _ _ => ?_).imp ?_ ?_
  · exact (abs_of_pos one_half_pos).le
  · rintro ⟨step, index, undecayed, reaches⟩
    exact ⟨step, Fin.eq_one_of_ne_zero index (by simpa using undecayed) ▸ reaches⟩
  · exact fun ⟨limit, converges, _⟩ => ⟨limit, converges⟩

end Transformer.CapriMilli.V3
