module

public import Transformer.Grokking.Protocol.AdamConvergence.DescentPerturbed
public import Transformer.Grokking.Protocol.AdamConvergence.PartialExact

/-!
# One update of a partially decayed AdamW that has been in a box so far

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `finish_backward`;
`review/flat_spectrum.md`, items WD13 and WD17. `partialAdamPath_descent` bounds the Lyapunov
function along a run that never leaves its box. To show that a run does not leave a region, the
bound of an update is needed before anything is known of the later ones. Here update `step + 1` is
bounded when the run has been in the box up to and including that update
(`partialAdamPath_succ_descent`): the moments remember only earlier steps, so the later ones play no
part in the proof, which is otherwise that of `partialAdamPath_descent`.

The constants are the same: let `K` be the Lipschitz constant of the coordinates of the damped
gradient on the box, `L` that of the gradient of the Lyapunov function, `B` a bound of the damped
gradient and of `ε h'` there, and `c₀ > 0` a lower bound of the factors. With
`E = √card · 2 K / ε` and `C = (B + ε)² / (ε c₀)`: `decrease = ε / 8`,
`perturbation = (ε / 2 + C² / (2 ε)) E²`, `factor = C · max 1 E`, for the rates below
`ε / (8 (L + 1))`. They do not depend on the rate or the start.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {damping : EuclideanSpace ℝ ι → ι → ℝ} {decays : ι → Bool}
  {beta1 beta2 eps decay radius : ℝ}

/-- **Descent of the Lyapunov function in one update after the warmup**, and the bound of its
gradient, for a run that has been in the box up to and including that update. -/
theorem partialAdamPath_succ_descent (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_pos : ∀ point coordinate, 0 < damping point coordinate)
    (damping_le : ∀ point coordinate, damping point coordinate ≤ 1)
    (damping_decayed : ∀ point coordinate, decays coordinate → damping point coordinate = 1)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (radius_lt : decay * radius < 1) (bound : ℝ) :
    ∃ decrease > 0, ∃ perturbation ≥ 0, ∃ factor ≥ 0, ∃ rateBound > 0,
      ∀ rate, 0 < rate → rate < rateBound → ∀ (start : ι → ℝ) (step : ℕ), warmup < step →
        let path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
          (dampedField loss damping) start
        let memory := geometricMemory (momentMemoryRatio beta1 beta2) path
        (∀ past ≤ step + 1, path past ∈ coordinateBox (partialRadii decays radius bound)) →
          partialPenalizedLoss loss eps decay decays (path (step + 1)) ≤
            partialPenalizedLoss loss eps decay decays (path step) -
              decrease / rate * dist (path (step + 1)) (path step) ^ 2 +
              perturbation * rate * memory step ^ 2 ∧
          ‖partialPenalizedGradient loss eps decay decays (path step)‖ ≤
            factor * (dist (path (step + 1)) (path step) / rate + memory step) := by
  have compact := isCompact_coordinateBox (partialRadii decays radius bound)
  have convex := convex_coordinateBox (partialRadii decays radius bound)
  obtain ⟨smoothness, lipschitz⟩ :=
    exists_lipschitzOnWith_dampedField analytic damping_lipschitz compact
  obtain ⟨gradientConstant, gradient_lipschitz⟩ :=
    (contDiff_gradient_of_analytic analytic).contDiffOn.exists_lipschitzOnWith one_ne_zero
      convex compact
  have total_lipschitz := lipschitzOnWith_partialPenalizedGradient (decays := decays)
    (bound := bound) eps_pos.le decay_pos.le radius_lt gradient_lipschitz
  set total := gradientConstant + (eps * (decay / (1 - decay * radius) ^ 2)).toNNReal
  obtain ⟨least, least_pos, least_le, le_damping⟩ :=
    exists_le_damping damping_pos damping_le damping_lipschitz compact
  obtain ⟨fieldBound, fieldBound_nonneg, field_le⟩ :=
    exists_abs_dampedField_le analytic damping_lipschitz compact
  set size := max fieldBound (eps * (1 / (1 - decay * radius)))
  set steepness := (size + eps) ^ 2 / eps / least
  set drift := √(Fintype.card ι) * (2 * smoothness / eps)
  have steepness_nonneg : 0 ≤ steepness := by positivity
  have drift_nonneg : 0 ≤ drift := by positivity
  refine ⟨eps / 8, by positivity, (eps / 2 + steepness ^ 2 / (2 * eps)) * drift ^ 2, by positivity,
    steepness * max 1 drift, by positivity, eps / (8 * (total + 1)), by positivity,
    fun rate rate_pos rate_lt start step late => ?_⟩
  intro path memory visited
  have inside : ∀ point ∈ coordinateBox (partialRadii decays radius bound),
      ∀ coordinate, decays coordinate → decay * |point coordinate| < 1 :=
    fun point member => decay_mul_abs_lt_of_mem decay_pos.le radius_lt member
  have before := visited step (Nat.le_succ step)
  have after := visited (step + 1) le_rfl
  have regular : Hyper.Regular ⟨rate, warmup, beta1, beta2, eps, decay⟩ :=
    ⟨rate_pos.ne', beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩
  have move := partialAdamPath_sub_eq (hyper := ⟨rate, warmup, beta1, beta2, eps, decay⟩) decays
    (dampedField loss damping) start late
  have error_le := norm_partialMomentError_le regular lipschitz (step := step)
    fun past earlier => visited past (earlier.trans (Nat.le_succ step))
  set error := partialMomentError ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
    (dampedField loss damping) start step
  set direction := dampedDirection (dampedField loss damping) eps decay decays (path step)
  change path (step + 1) - path step = -(rate • (direction + error)) at move
  change ‖error‖ ≤ drift * memory step at error_le
  have slope_le : ‖partialPenalizedGradient loss eps decay decays (path step)‖ ≤
      steepness * ‖direction‖ :=
    norm_partialPenalizedGradient_le eps_pos decay_pos.le least_pos least_le
      (le_damping _ before) (damping_decayed _) (inside _ before)
      (fun coordinate => (field_le _ before coordinate).trans (le_max_left _ _))
      fun coordinate => (abs_eps_mul_penaltySlope_le eps_pos.le decay_pos.le radius_lt
        before coordinate).trans (le_max_right _ _)
  have small : total * rate ≤ eps / 8 := by
    rw [lt_div_iff₀ (by positivity)] at rate_lt
    nlinarith
  refine ⟨?_, ?_⟩
  · have descent := perturbed_step_le eps_pos rate_pos small move
      (eps_mul_sq_norm_dampedDirection_le eps_pos decay_pos.le (damping_pos _) (damping_le _)
        (damping_decayed _) (inside _ before)) slope_le error_le
      (le_add_inner_add_of_lipschitzOnWith convex
        (fun point member => hasGradientAt_partialPenalizedLoss decay_pos
          (analytic point).differentiableAt (inside point member)) total_lipschitz before after)
    rw [dist_eq_norm]
    exact descent.trans_eq (by ring)
  · have memory_nonneg : 0 ≤ memory step :=
      geometricMemory_nonneg (momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt).1 _ _
    have length : dist (path (step + 1)) (path step) / rate = ‖direction + error‖ := by
      rw [dist_eq_norm, move, norm_neg, norm_smul, Real.norm_of_nonneg rate_pos.le,
        mul_div_cancel_left₀ _ rate_pos.ne']
    have direction_le : ‖direction‖ ≤ ‖direction + error‖ + drift * memory step := by
      have triangle : ‖direction‖ ≤ ‖direction + error‖ + ‖error‖ := by
        simpa using norm_sub_le (direction + error) error
      exact triangle.trans (by gcongr)
    rw [length, mul_assoc]
    refine slope_le.trans (mul_le_mul_of_nonneg_left (direction_le.trans ?_) steepness_nonneg)
    rw [mul_add]
    exact add_le_add (le_mul_of_one_le_left (norm_nonneg _) (le_max_left _ _))
      (mul_le_mul_of_nonneg_right (le_max_right _ _) memory_nonneg)

/-! The witness: the loss `‖x‖² / 2` on two coordinates with `ε = 1`, of which the first has the
decay `1` and the radius `1/2`, and the second has the capped gradient and the bound `7`. -/

example := partialAdamPath_succ_descent (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (radius := 1 / 2) (decays := fun index => index = 0) analyticAt_half_mul_norm_sq
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (by norm_num) 7

end Transformer.Grokking.Protocol.AdamConvergence
