module

public import Transformer.Grokking.Protocol.AdamConvergence.Box
public import Transformer.Grokking.Protocol.AdamConvergence.DescentStep
public import Transformer.Grokking.Protocol.AdamConvergence.PartialDefs

/-!
# The cap on the gradient of the offsets is an admissible factor

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `finish_backward`: before the update the
gradient of the LeRoPE offsets is divided by `max 1 ‖·‖`, the larger of `1` and its Euclidean norm.
So the update sees the gradient of the loss multiplied by `gradientCap loss capped`, which is
`1 / max 1 ‖(g i) for i capped‖` at the capped coordinates and `1` at the others.

The convergence theorem of the partially decayed AdamW asks four things of such a factor, and the
cap has them: it is positive (`gradientCap_pos`), at most `1` (`gradientCap_le_one`), `1` at the
coordinates that are not capped (`gradientCap_of_not_capped`), and locally Lipschitz when the loss
is analytic (`locallyLipschitz_gradientCap`), because `t ↦ 1 / max 1 t` and the norm are
`1`-Lipschitz and the gradient is continuously differentiable.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {capped : ι → Bool}

/-- The gradient at the capped coordinates, and `0` at the others. -/
noncomputable def cappedPart (loss : EuclideanSpace ℝ ι → ℝ) (capped : ι → Bool)
    (point : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun coordinate => if capped coordinate then gradient loss point coordinate else 0

/-- **The factor of the cap**: `1 / max 1 ‖·‖` of the capped part of the gradient at the capped
coordinates, and `1` at the others. -/
noncomputable def gradientCap (loss : EuclideanSpace ℝ ι → ℝ) (capped : ι → Bool)
    (point : EuclideanSpace ℝ ι) (coordinate : ι) : ℝ :=
  if capped coordinate then (max 1 ‖cappedPart loss capped point‖)⁻¹ else 1

theorem gradientCap_pos (loss : EuclideanSpace ℝ ι → ℝ) (capped : ι → Bool)
    (point : EuclideanSpace ℝ ι) (coordinate : ι) :
    0 < gradientCap loss capped point coordinate := by
  unfold gradientCap
  split_ifs <;> positivity

theorem gradientCap_le_one (loss : EuclideanSpace ℝ ι → ℝ) (capped : ι → Bool)
    (point : EuclideanSpace ℝ ι) (coordinate : ι) :
    gradientCap loss capped point coordinate ≤ 1 := by
  unfold gradientCap
  split_ifs
  exacts [inv_le_one_of_one_le₀ (le_max_left _ _), le_rfl]

theorem gradientCap_of_not_capped (loss : EuclideanSpace ℝ ι → ℝ) (point : EuclideanSpace ℝ ι)
    {coordinate : ι} (free : ¬ capped coordinate) : gradientCap loss capped point coordinate = 1 :=
  ite_eq_right free

/-- `t ↦ 1 / max 1 t` is `1`-Lipschitz. -/
lemma lipschitzWith_inv_max_one : LipschitzWith 1 fun size : ℝ => (max 1 size)⁻¹ := by
  refine LipschitzWith.of_dist_le_mul fun first second => ?_
  rw [NNReal.coe_one, one_mul, Real.dist_eq, Real.dist_eq]
  have first_ge : 1 ≤ max 1 first := le_max_left _ _
  have second_ge : 1 ≤ max 1 second := le_max_left _ _
  have first_pos : 0 < max 1 first := one_pos.trans_le first_ge
  have second_pos : 0 < max 1 second := one_pos.trans_le second_ge
  rw [inv_sub_inv first_pos.ne' second_pos.ne', abs_div,
    abs_of_pos (mul_pos first_pos second_pos), abs_sub_comm (max 1 second)]
  refine (div_le_self (abs_nonneg _) (one_le_mul_of_one_le_of_one_le first_ge second_ge)).trans ?_
  simpa [max_comm] using abs_max_sub_max_le_abs first second 1

/-- **The factor of the cap is locally Lipschitz** for an analytic loss. -/
theorem locallyLipschitz_gradientCap (analytic : ∀ point, AnalyticAt ℝ loss point)
    (capped : ι → Bool) (coordinate : ι) :
    LocallyLipschitz fun point => gradientCap loss capped point coordinate := by
  unfold gradientCap
  split_ifs
  · have part : ContDiff ℝ 1 (cappedPart loss capped) := by
      refine contDiff_euclidean.2 fun other => ?_
      rcases decision : capped other
      · simpa [cappedPart, decision] using contDiff_const
      · simpa [cappedPart, decision] using contDiff_euclidean.1
          (contDiff_gradient_of_analytic analytic) other
    exact lipschitzWith_inv_max_one.locallyLipschitz.comp
      (lipschitzWith_one_norm.locallyLipschitz.comp part.locallyLipschitz)
  · exact LocallyLipschitz.const 1

/-! The witnesses: the loss `‖x‖² / 2` on two coordinates with the cap on the second, whose gradient
is `x`. -/

example := gradientCap_pos (fun point => 1 / 2 * ‖point‖ ^ 2) (fun index : Fin 2 => index = 1) 0 1

example := gradientCap_le_one (fun point => 1 / 2 * ‖point‖ ^ 2) (fun index : Fin 2 => index = 1)
  0 1

example := gradientCap_of_not_capped (capped := fun index : Fin 2 => index = 1)
  (fun point => 1 / 2 * ‖point‖ ^ 2) 0 (coordinate := 0) (by simp)

example := locallyLipschitz_gradientCap (ι := Fin 2) analyticAt_half_mul_norm_sq
  (fun index => index = 1) 1

end Transformer.Grokking.Protocol.AdamConvergence
