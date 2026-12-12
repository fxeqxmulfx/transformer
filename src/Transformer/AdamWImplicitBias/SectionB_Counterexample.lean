module

public import Transformer.AdamWImplicitBias.Section1_Introduction

/-!
# Appendix B.3: AdamW with `β₁ > β₂` can converge outside the ball

Xie and Li, arXiv:2404.04454, Appendix B.3, cited in §4 for "the condition `β₁ ≤ β₂` is
necessary for the conclusion [of Lemma 4.1] to hold".

The source's example runs AdamW on `L(x) = (x − x̃)²/2` in one dimension, with
`x̃ = −(1/λ)·((1 − β₁)/(1 − λη − β₁)) / √((1 − β₂)/((1 − λη)² − β₂))`
(`counterexampleLimit`), starting from the buffers
`m_0 = (1 − β₁)/(1 − λη − β₁)·g_1` and `v_0 = (1 − β₂)/((1 − λη)² − β₂)·g_1²`. Then
`m_t/√v_t = −λx̃` and `x_t − x̃ = (1 − λη)^t(x_0 − x̃)` (`counterexample_run`), and for
`β₁ > β₂` and small `η`, `|x̃| > 1/λ` (`exists_counterexample_rate`). The source leaves
`1 − λη − β₁ > 0`, `(1 − λη)² > β₂` and `x_0 > x̃` to "sufficiently small `η`" and the
choice of `x_0`, and states them here. Its numbers, `β₁ = 0.99`, `β₂ = 0.9`, `λ = 0.1` and
`η = 0.01`, give `|x̃| ≈ 10.9995`, which the source truncates to "`|x̃| = 10.999`"
(`counterexampleLimit_numeric`).

These buffers are not Algorithm 1's `m_0 = v_0 = 0`, so the example does not bear on Lemma 4.1
as stated. A run of Algorithm 1 itself does: with `β₁ = 1/4 > β₂ = 1/16`, `λ = 1`, `η = 1/2`,
`L(x) = max(0, x − 1)²/2` and `x_0 = 4`, the iterates enter `x ≤ 1` at `t = 2`, where the
gradient vanishes and `Δ_t = (β₁/√β₂)^{t−2}Δ_2 = Δ_2 > 1` stays constant; they converge to
`−Δ_2`, outside the ball (`adamW_limit_outside_ball`).
-/

@[expose] public section

noncomputable section

open Filter Topology

namespace Transformer.AdamWImplicitBias

/-- The limit `x̃` of the example of Appendix B.3. -/
def counterexampleLimit (β₁ β₂ decay η : ℝ) : ℝ :=
  -(1 / decay) * ((1 - β₁) / (1 - decay * η - β₁)) /
    √((1 - β₂) / ((1 - decay * η) ^ 2 - β₂))

/-- Appendix B.3: AdamW on `L(x) = (x − x̃)²/2` from `x_0 > x̃` with the buffers
`m_0 = (1 − β₁)/(1 − λη − β₁)·g_1` and `v_0 = (1 − β₂)/((1 − λη)² − β₂)·g_1²` has
`m_t/√v_t = −λx̃` and `x_t − x̃ = (1 − λη)^t(x_0 − x̃)` for every `t`, and converges to `x̃`. -/
theorem counterexample_run {β₁ β₂ decay η xt : ℝ} {x m v : ℕ → Fin 1 → ℝ} (hβ₁ : 0 ≤ β₁)
    (hdecay : 0 < decay) (hη : 0 < η) (h1 : β₁ < 1 - decay * η)
    (h2 : β₂ < (1 - decay * η) ^ 2) (hxt : xt = counterexampleLimit β₁ β₂ decay η)
    (hx0 : xt < x 0 0) (hm0 : m 0 0 = (1 - β₁) / (1 - decay * η - β₁) * (x 0 0 - xt))
    (hv0 : v 0 0 = (1 - β₂) / ((1 - decay * η) ^ 2 - β₂) * (x 0 0 - xt) ^ 2)
    (hrun : AdamWRecursion β₁ β₂ decay (fun _ => η)
      (fun t => coordGrad (fun y => (y 0 - xt) ^ 2 / 2) (x (t - 1))) x m v) :
    (∀ t, adamDirection (m (t + 1)) (v (t + 1)) 0 = -decay * xt) ∧
      (∀ t, x t 0 - xt = (1 - decay * η) ^ t * (x 0 0 - xt)) ∧
      Tendsto (fun t => x t 0) atTop (𝓝 xt) := by
  sorry

/-- Appendix B.3: for `λ > 0` and `β₂ < β₁ < 1`, every small enough `η > 0` meets the
conditions of `counterexample_run` and has `|x̃| > 1/λ`. -/
theorem exists_counterexample_rate {β₁ β₂ decay : ℝ} (hdecay : 0 < decay) (hβ : β₂ < β₁)
    (hβ₁ : β₁ < 1) :
    ∃ η₀ > 0, ∀ η, 0 < η → η < η₀ → β₁ < 1 - decay * η ∧ β₂ < (1 - decay * η) ^ 2 ∧
      1 / decay < |counterexampleLimit β₁ β₂ decay η| := by
  sorry

example := exists_counterexample_rate (β₁ := 0.99) (β₂ := 0.9) (decay := 0.1) (by norm_num)
  (by norm_num) (by norm_num)

/-- Appendix B.3, the numbers: for `β₁ = 0.99`, `β₂ = 0.9`, `λ = 0.1` and `η = 0.01` the
conditions of `counterexample_run` hold and `10.999 < |x̃| < 11`; the source writes
"`|x̃| = 10.999`". -/
theorem counterexampleLimit_numeric :
    (0.99 : ℝ) < 1 - 0.1 * 0.01 ∧ (0.9 : ℝ) < (1 - 0.1 * 0.01) ^ 2 ∧
      10.999 < |counterexampleLimit 0.99 0.9 0.1 0.01| ∧
      |counterexampleLimit 0.99 0.9 0.1 0.01| < 11 := by
  sorry

/-- Appendix B.3 for Algorithm 1 itself: with `β₁ = 1/4 > β₂ = 1/16`, `λ = 1`, constant
`η = 1/2`, `L(x) = max(0, x − 1)²/2` and `x_0 = 4`, AdamW from zero buffers converges to a point
with `‖x∞‖_∞ > 1/λ`, which is not a KKT point. -/
theorem adamW_limit_outside_ball :
    ∃ (x m v : ℕ → Fin 1 → ℝ) (xinf : Fin 1 → ℝ),
      ContDiff ℝ 1 (fun y : Fin 1 → ℝ => max 0 (y 0 - 1) ^ 2 / 2) ∧ x 0 = (fun _ => 4) ∧
      IsAdamW (fun y => max 0 (y 0 - 1) ^ 2 / 2) (1 / 4) (1 / 16) 1 (fun _ => 1 / 2) x m v ∧
      Tendsto x atTop (𝓝 xinf) ∧ 1 / 1 < ‖xinf‖ ∧
      ¬ IsKKT (fun y : Fin 1 → ℝ => max 0 (y 0 - 1) ^ 2 / 2) 1 xinf := by
  sorry

end Transformer.AdamWImplicitBias
