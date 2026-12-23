module

public import Transformer.CapriMilli.V3.StaysRun
public import Transformer.Grokking.Protocol.AdamConvergence.PartialDescent

/-!
# Convergence at a rate that changes: the gradient of the Lyapunov function

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `wsd` and `finish_backward`, which
Capri-Milli v3 shares; `review/flat_spectrum.md`, items WD13 and WD17. The setting is that of
`StaysDescent`: an analytic loss, a gradient damped by a factor in `(0, 1]`, the full batch at every
update, and a run that has been in the box of its decay so far.

`exists_scheduled_gradient_le`: the gradient of `loss + ε Σ h` before an update of length `ℓ` at the
rate `r > 0` is at most `C max(1, E) (ℓ / r + M)` for the memory `M` of the past steps, with the
constants `C` and `E` of `StaysDescent`. The gradient is at most `C` times the direction `u` of
exact moments (`norm_partialPenalizedGradient_le`), the update is `-r (u + δ)`, and the error `δ` of
the moments has norm at most `E M`. This is the second half of `partialAdamPath_descent` for a rate
that changes; `exists_scheduled_descent` is the first.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.Protocol.AdamConvergence
open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {damping : EuclideanSpace ℝ ι → ι → ℝ} {decays : ι → Bool}
  {beta1 beta2 eps decay radius : ℝ}

/-- **The gradient of the Lyapunov function is at most a multiple of the step over the rate plus the
memory**, before every update with a positive rate, for any schedule of rates and any start, if the
path has been in the box. The factor depends on neither. -/
theorem exists_scheduled_gradient_le (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_pos : ∀ point coordinate, 0 < damping point coordinate)
    (damping_le : ∀ point coordinate, damping point coordinate ≤ 1)
    (damping_decayed : ∀ point coordinate, decays coordinate → damping point coordinate = 1)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (radius_lt : decay * radius < 1) (bound : ℝ) :
    ∃ factor ≥ 0, ∀ (rates : ℕ → ℝ) (path : ℕ → ι → ℝ),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => dampedField loss damping) path → ∀ step, 0 < rates (step + 1) →
        (∀ past ≤ step,
          euclideanPath path past ∈ coordinateBox (partialRadii decays radius bound)) →
        ‖partialPenalizedGradient loss eps decay decays (euclideanPath path step)‖ ≤
          factor * (dist (euclideanPath path (step + 1)) (euclideanPath path step) /
            rates (step + 1) +
              geometricMemory (momentMemoryRatio beta1 beta2) (euclideanPath path) step) := by
  have compact := isCompact_coordinateBox (partialRadii decays radius bound)
  obtain ⟨smoothness, lipschitz⟩ :=
    exists_lipschitzOnWith_dampedField analytic damping_lipschitz compact
  obtain ⟨least, least_pos, least_le, le_damping⟩ :=
    exists_le_damping damping_pos damping_le damping_lipschitz compact
  obtain ⟨fieldBound, fieldBound_nonneg, field_le⟩ :=
    exists_abs_dampedField_le analytic damping_lipschitz compact
  set size := max fieldBound (eps * (1 / (1 - decay * radius)))
  set steepness := (size + eps) ^ 2 / eps / least
  set drift := √(Fintype.card ι) * (2 * smoothness / eps)
  have steepness_nonneg : 0 ≤ steepness := by positivity
  refine ⟨steepness * max 1 drift, by positivity, fun rates path run step rate_pos visited => ?_⟩
  have present := visited step le_rfl
  have memory_nonneg : 0 ≤ geometricMemory (momentMemoryRatio beta1 beta2) (euclideanPath path)
      step := geometricMemory_nonneg (momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt).1 _ _
  have move := euclideanPath_sub_eq run step
  have error_le := norm_scheduleError_le beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
    lipschitz visited
  have slope_le := norm_partialPenalizedGradient_le eps_pos decay_pos.le least_pos least_le
    (le_damping _ present) (damping_decayed _)
    (decay_mul_abs_lt_of_mem decay_pos.le radius_lt present)
    (fun coordinate => (field_le _ present coordinate).trans (le_max_left _ _))
    fun coordinate => (abs_eps_mul_penaltySlope_le eps_pos.le decay_pos.le radius_lt present
      coordinate).trans (le_max_right _ _)
  set memory := geometricMemory (momentMemoryRatio beta1 beta2) (euclideanPath path) step
  set current := rates (step + 1)
  set direction := dampedDirection (dampedField loss damping) eps decay decays
    (euclideanPath path step)
  set error := scheduleError beta1 beta2 eps (dampedField loss damping) path step
  have length : dist (euclideanPath path (step + 1)) (euclideanPath path step) / current =
      ‖direction + error‖ := by
    rw [dist_eq_norm, move, norm_neg, norm_smul, Real.norm_of_nonneg rate_pos.le,
      mul_div_cancel_left₀ _ rate_pos.ne']
  have direction_le : ‖direction‖ ≤ ‖direction + error‖ + ‖error‖ := by
    simpa using norm_sub_le (direction + error) error
  rw [length, mul_assoc]
  refine slope_le.trans (mul_le_mul_of_nonneg_left ?_ steepness_nonneg)
  calc ‖direction‖ ≤ 1 * ‖direction + error‖ + drift * memory := by linarith
    _ ≤ max 1 drift * ‖direction + error‖ + max 1 drift * memory := by
        gcongr
        · exact le_max_left _ _
        · exact le_max_right _ _
    _ = max 1 drift * (‖direction + error‖ + memory) := by ring

/-! The witness: the loss `‖x‖² / 2` on two numbers with `ε = 1`, of which the first has the
decay `1` and the second has the capped gradient and the bound `7`. -/

example := exists_scheduled_gradient_le (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (radius := 1 / 2) (decays := fun index => index = 0) analyticAt_half_mul_norm_sq
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (by norm_num) 7

end Transformer.CapriMilli.V3
