module

public import Transformer.CapriMilli.V3.StaysRun
public import Transformer.Grokking.Protocol.AdamConvergence.PartialDescent

/-!
# Training keeps the right answers: one update at a rate that changes

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `wsd` and `finish_backward`, which
Capri-Milli v3 shares; `review/flat_spectrum.md`, items WD13 and WD17. The loss is analytic, every
coordinate of its gradient is multiplied by a factor in `(0, 1]` that is locally Lipschitz and is
`1` at the decayed numbers, and every update sees the full batch.

The constants. Let `K` be the Lipschitz constant of the coordinates of the damped gradient on the
box, `L` that of the gradient of `loss + ε Σ h`, `B` a bound of the damped gradient and of `ε h'`
there, `c₀ > 0` a lower bound of the factors, `E = √card · 2 K / ε`, `C = (B + ε)² / (ε c₀)` and
`P = (ε / 2 + C² / (2 ε)) E²`. Let `r₀ ≤ ε / (8 (L + 1))`. At any rate in `[0, r₀]` an update of
length `ℓ` lowers `loss + ε Σ h` by `ε / (8 r₀) · ℓ²` up to `P r₀ M²` for the memory `M` of the
past steps (`exists_scheduled_descent`): the error of the moments has norm at most `E M`, and
`perturbed_step_le` gives `ε / (8 r) · ℓ²` and `P r M²` at the rate `r`, which only gain when `r` is
replaced by `r₀`. At the rate `0` nothing moves.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.Protocol.AdamConvergence
open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {damping : EuclideanSpace ℝ ι → ι → ℝ} {decays : ι → Bool}
  {beta1 beta2 eps decay radius : ℝ}

/-- **One update at any rate below `top`** lowers `loss + ε Σ h` by `ε / (8 top)` times the squared
step, up to a multiple of `top` times the squared memory, if the path has been in the box. This is
the first half of `partialAdamPath_descent` for a rate that changes, and at one step. -/
theorem exists_scheduled_descent (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_pos : ∀ point coordinate, 0 < damping point coordinate)
    (damping_le : ∀ point coordinate, damping point coordinate ≤ 1)
    (damping_decayed : ∀ point coordinate, decays coordinate → damping point coordinate = 1)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (radius_lt : decay * radius < 1) (bound : ℝ) :
    ∃ perturbation ≥ 0, ∃ rateBound > 0, ∀ (rates : ℕ → ℝ) (path : ℕ → ι → ℝ),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => dampedField loss damping) path → ∀ top, 0 < top → top ≤ rateBound → ∀ step,
        0 ≤ rates (step + 1) → rates (step + 1) ≤ top →
        (∀ past ≤ step + 1,
          euclideanPath path past ∈ coordinateBox (partialRadii decays radius bound)) →
        partialPenalizedLoss loss eps decay decays (euclideanPath path (step + 1)) ≤
          partialPenalizedLoss loss eps decay decays (euclideanPath path step) -
            eps / 8 / top * dist (euclideanPath path (step + 1)) (euclideanPath path step) ^ 2 +
            perturbation * top * geometricMemory (momentMemoryRatio beta1 beta2)
              (euclideanPath path) step ^ 2 := by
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
  refine ⟨(eps / 2 + steepness ^ 2 / (2 * eps)) * drift ^ 2, by positivity,
    eps / (8 * (total + 1)), by positivity, fun rates path run top top_pos top_le step
      rate_nonneg rate_le visited => ?_⟩
  set memory := geometricMemory (momentMemoryRatio beta1 beta2) (euclideanPath path) step
  have move := euclideanPath_sub_eq run step
  set current := rates (step + 1)
  rcases rate_nonneg.eq_or_lt with zero | rate_pos
  · rw [← zero, zero_smul, neg_zero, sub_eq_zero] at move
    rw [move, dist_self]
    have : 0 ≤ (eps / 2 + steepness ^ 2 / (2 * eps)) * drift ^ 2 * top * memory ^ 2 := by positivity
    linarith
  have present := visited step (Nat.le_succ step)
  have inside : ∀ point ∈ coordinateBox (partialRadii decays radius bound),
      ∀ coordinate, decays coordinate → decay * |point coordinate| < 1 :=
    fun point member => decay_mul_abs_lt_of_mem decay_pos.le radius_lt member
  have small : total * current ≤ eps / 8 := by
    have scaled := (le_div_iff₀ (by positivity)).1 (rate_le.trans top_le)
    nlinarith
  have descent := perturbed_step_le eps_pos rate_pos small move
    (eps_mul_sq_norm_dampedDirection_le eps_pos decay_pos.le (damping_pos _) (damping_le _)
      (damping_decayed _) (inside _ present))
    (norm_partialPenalizedGradient_le eps_pos decay_pos.le least_pos least_le
      (le_damping _ present) (damping_decayed _) (inside _ present)
      (fun coordinate => (field_le _ present coordinate).trans (le_max_left _ _))
      fun coordinate => (abs_eps_mul_penaltySlope_le eps_pos.le decay_pos.le radius_lt present
        coordinate).trans (le_max_right _ _))
    (norm_scheduleError_le beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos lipschitz
      fun past before => visited past (before.trans (Nat.le_succ step)))
    (le_add_inner_add_of_lipschitzOnWith convex
      (fun point member => hasGradientAt_partialPenalizedLoss decay_pos
        (analytic point).differentiableAt (inside point member)) total_lipschitz present
          (visited (step + 1) le_rfl))
  rw [← dist_eq_norm] at descent
  have length_part : eps / 8 / top *
      dist (euclideanPath path (step + 1)) (euclideanPath path step) ^ 2 ≤ eps / 8 / current *
        dist (euclideanPath path (step + 1)) (euclideanPath path step) ^ 2 := by gcongr
  have memory_part : current * ((eps / 2 + steepness ^ 2 / (2 * eps)) * (drift * memory) ^ 2) ≤
      top * ((eps / 2 + steepness ^ 2 / (2 * eps)) * (drift * memory) ^ 2) := by gcongr
  linarith

/-! The witnesses: the loss `‖x‖² / 2` on two numbers with `ε = 1`, of which the first has the
decay `1` and the second has the capped gradient and the bound `7`. -/

example := exists_scheduled_descent (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (radius := 1 / 2) (decays := fun index => index = 0) analyticAt_half_mul_norm_sq
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (by norm_num) 7

end Transformer.CapriMilli.V3
