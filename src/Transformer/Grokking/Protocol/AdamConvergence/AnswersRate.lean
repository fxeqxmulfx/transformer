module

public import Mathlib.Analysis.Calculus.ContDiff.Basic
public import Mathlib.Analysis.Calculus.MeanValue
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersGrowth

/-!
# Small rates are tame

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*. A gradient field with a continuous
derivative is bounded and Lipschitz on every ball (`exists_lipschitz_bound`). With such a field,
the conditions `TameHyper` on the constants of AdamW hold for every small rate and every warmup
(`exists_rate_tameHyper`): `drift` does not depend on the rate, so with
`rate · drift ≤ (1 - max β₁ β₂) / 12` the factor `growth = 1 + 2 · rate · drift` has
`β growth² ≤ β + (1 - max β₁ β₂) / 2 ≤ (1 + max β₁ β₂) / 2 = fade²`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Metric

variable {ι : Type*} [Fintype ι] {field : (ι → ℝ) → ι → ℝ} {radius lipschitz bound : ℝ}

/-- A field with a continuous derivative is bounded and Lipschitz on every ball. -/
theorem exists_lipschitz_bound (smooth : ContDiff ℝ 1 field) (radius : ℝ) :
    ∃ lipschitz bound : ℝ, 0 ≤ lipschitz ∧ 0 ≤ bound ∧
      (∀ first ∈ closedBall (0 : ι → ℝ) radius, ∀ second ∈ closedBall (0 : ι → ℝ) radius,
        ‖field first - field second‖ ≤ lipschitz * ‖first - second‖) ∧
      (∀ point ∈ closedBall (0 : ι → ℝ) radius, ‖field point‖ ≤ bound) ∧
      ∀ point ∈ closedBall (0 : ι → ℝ) radius, ‖fderiv ℝ field point‖ ≤ lipschitz := by
  obtain ⟨slope, slopes⟩ := (isCompact_closedBall (0 : ι → ℝ) radius).exists_bound_of_continuousOn
    (smooth.continuous_fderiv one_ne_zero).continuousOn
  obtain ⟨size, sizes⟩ := (isCompact_closedBall (0 : ι → ℝ) radius).exists_bound_of_continuousOn
    smooth.continuous.continuousOn
  refine ⟨max slope 0, max size 0, le_max_right _ _, le_max_right _ _,
    fun first inside second inside' => ?_, fun point inside => (sizes point inside).trans
      (le_max_left _ _), fun point inside => (slopes point inside).trans (le_max_left _ _)⟩
  exact Convex.norm_image_sub_le_of_norm_fderiv_le
    (fun point _ => smooth.differentiable one_ne_zero point)
    (fun point inside'' => (slopes point inside'').trans (le_max_left _ _))
    (convex_closedBall 0 radius) inside' inside

/-- The ratio at which the comparison of two runs fades: `√((1 + max β₁ β₂) / 2) < 1`. -/
noncomputable def fadeRatio (beta1 beta2 : ℝ) : ℝ := √((1 + max beta1 beta2) / 2)

lemma fadeRatio_lt_one {beta1 beta2 : ℝ} (beta1_lt : beta1 < 1) (beta2_lt : beta2 < 1) :
    fadeRatio beta1 beta2 < 1 := by
  rw [fadeRatio, Real.sqrt_lt' one_pos]
  linarith [max_lt beta1_lt beta2_lt]

/-- **Small rates are tame**: with `0 ≤ β₁, β₂ < 1`, `ε > 0` and a nonnegative decay, a field that
is bounded and Lipschitz on the ball satisfies `TameHyper` for every small rate and every warmup. -/
theorem exists_rate_tameHyper {beta1 beta2 eps decay : ℝ} (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (decay_nonneg : 0 ≤ decay) (lipschitz_nonneg : 0 ≤ lipschitz) (bound_nonneg : 0 ≤ bound)
    (field_sub_le : ∀ first ∈ closedBall (0 : ι → ℝ) radius,
      ∀ second ∈ closedBall (0 : ι → ℝ) radius,
        ‖field first - field second‖ ≤ lipschitz * ‖first - second‖)
    (field_le : ∀ point ∈ closedBall (0 : ι → ℝ) radius, ‖field point‖ ≤ bound) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound → ∀ warmup : ℕ,
      TameHyper ⟨rate, warmup, beta1, beta2, eps, decay⟩ field radius lipschitz bound
        (fadeRatio beta1 beta2) := by
  have fade_lt := fadeRatio_lt_one beta1_lt beta2_lt
  have fade_nonneg : 0 ≤ fadeRatio beta1 beta2 := Real.sqrt_nonneg _
  have fade_room : 0 < 1 - fadeRatio beta1 beta2 := by linarith
  have largest_lt := max_lt beta1_lt beta2_lt
  have largest_nonneg : 0 ≤ max beta1 beta2 := beta1_nonneg.trans (le_max_left _ _)
  obtain ⟨drift, drift_eq⟩ : ∃ drift, drift = decay + (1 / eps + bound / eps ^ 2) *
      (lipschitz / (1 - fadeRatio beta1 beta2)) := ⟨_, rfl⟩
  have drift_nonneg : 0 ≤ drift := by
    rw [drift_eq]
    positivity
  refine ⟨(1 - max beta1 beta2) / (12 * (drift + 1)), by
    have : 0 < 1 - max beta1 beta2 := by linarith
    positivity, fun rate rate_nonneg rate_le warmup => ?_⟩
  rw [le_div_iff₀ (by positivity)] at rate_le
  have same : driftConstant ⟨rate, warmup, beta1, beta2, eps, decay⟩ lipschitz bound
      (fadeRatio beta1 beta2) = drift := drift_eq.symm
  have product_nonneg : 0 ≤ rate * drift := mul_nonneg rate_nonneg drift_nonneg
  have product_le : rate * drift ≤ (1 - max beta1 beta2) / 12 := by nlinarith
  have square : fadeRatio beta1 beta2 ^ 2 = (1 + max beta1 beta2) / 2 :=
    Real.sq_sqrt (by positivity)
  have memory {beta : ℝ} (nonneg : 0 ≤ beta) (below : beta ≤ max beta1 beta2) :
      beta * (1 + 2 * (rate * drift)) ^ 2 ≤ fadeRatio beta1 beta2 ^ 2 := by
    rw [square]
    have growth : (1 + 2 * (rate * drift)) ^ 2 ≤ 1 + 6 * (rate * drift) := by nlinarith
    calc beta * (1 + 2 * (rate * drift)) ^ 2 ≤ beta * (1 + 6 * (rate * drift)) :=
          mul_le_mul_of_nonneg_left growth nonneg
      _ ≤ (1 + max beta1 beta2) / 2 := by nlinarith [mul_nonneg nonneg product_nonneg]
  exact ⟨beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos, decay_nonneg, rate_nonneg,
    lipschitz_nonneg, field_sub_le, bound_nonneg, field_le, fade_nonneg, fade_lt,
    by rw [same]; linarith, by rw [growthFactor, same]; exact memory beta1_nonneg (le_max_left _ _),
    by rw [growthFactor, same]; exact memory beta2_nonneg (le_max_right _ _)⟩

/-! The witnesses: the field `point ↦ point` of two coordinates on the unit ball. -/

example := exists_lipschitz_bound (field := fun point : Fin 2 → ℝ => point) contDiff_id 1

example := exists_rate_tameHyper (field := fun point : Fin 2 → ℝ => point) (radius := 1)
  (lipschitz := 1) (bound := 1) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (decay := 1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos zero_le_one zero_le_one
  zero_le_one (fun _ _ _ _ => by rw [one_mul]) fun point inside => by simpa using inside

end Transformer.Grokking.Protocol.AdamConvergence
