module

public import Transformer.AdamWImplicitBias.Section3_ConvexSetting
public import Transformer.AdamWImplicitBias.Section3_DescentLemma

/-!
# §3.1 Convergence rates in the convex setting

Xie and Li, arXiv:2404.04454, §3.1, with the proofs of Appendix A.2. The loss is convex with an
`H`-lipschitz gradient: `0 < H`, `L` differentiable and `‖∇L(x) − ∇L(y)‖_* ≤ H ‖x − y‖`. The
weight decay `λ` is positive and the learning rates are nonnegative, as the source assumes
without stating.

* Theorem 3.4 (`tendsto_loss_nsdwd`): with `η_t → 0` and `∑ η_t = ∞`, `L(x_t) → L(x*)`.
* Theorem 3.5 (`loss_sub_le_harmonic`): the `O(1/t)` rate for `η_t = 2/(λ(t + 1))`. Its proof
  bounds `‖x_t‖` by Lemma 3.1 at `λη_1 = 1`, outside the lemma's `λη_t < 1`; the bound holds
  for `λη_t ≤ 1` as well.
-/

@[expose] public section

noncomputable section

open Filter Topology

namespace Transformer.AdamWImplicitBias

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Theorem 3.4: for a convex `L` with `H`-lipschitz gradient and learning rates with
`η_t → 0` and `∑ η_t = ∞`, a run of eq. (1) has `L(x_t) → L(x*)`, with `x*` a minimizer of
`L` over the ball `‖x‖ ≤ 1/λ`. -/
theorem tendsto_loss_nsdwd {L : E → ℝ} {H decay : ℝ} {η : ℕ → ℝ} {x Δ : ℕ → E} {xstar : E}
    (hconv : ConvexOn ℝ Set.univ L) (hdiff : Differentiable ℝ L) (hH : 0 < H)
    (hlip : ∀ y z, ‖fderiv ℝ L y - fderiv ℝ L z‖ ≤ H * ‖y - z‖) (hdecay : 0 < decay)
    (hη : ∀ t, 0 ≤ η (t + 1)) (hη0 : Tendsto η atTop (𝓝 0))
    (hsum : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, η t) atTop atTop)
    (hrun : IsNSDWD L decay η x Δ) (hstar : ‖xstar‖ ≤ 1 / decay)
    (hmin : ∀ y, ‖y‖ ≤ 1 / decay → L xstar ≤ L y) :
    Tendsto (fun t => L (x t)) atTop (𝓝 (L xstar)) := by
  sorry

example :=
  tendsto_loss_nsdwd (E := ℝ) (H := 1) (decay := 1) (η := fun t => 1 / (t : ℝ))
    (x := fun _ => 0) (Δ := fun _ => 0) (xstar := 0) (convexOn_const 0 convex_univ) (differentiable_const 0) one_pos
    (fun _ _ => by simp) one_pos (fun t => by positivity) harmonic_rates.1 harmonic_rates.2
    (isNSDWD_const 0 1 _) (by simp) fun _ _ => le_rfl

/-- The right side `2H(1 + λB)²/((t + 2)λ²)` of Theorem 3.5. -/
def harmonicRateBound (H decay B : ℝ) (t : ℕ) : ℝ :=
  2 * H * (1 + decay * B) ^ 2 / ((t + 2) * decay ^ 2)

/-- Theorem 3.5: with `η_t = 2/(λ(t + 1))` and `B = max(‖x_0‖, 1/λ)`, a run of eq. (1) on a
convex `L` with `H`-lipschitz gradient has
`L(x_t) − L(x*) ≤ 2H(1 + λB)²/((t + 2)λ²)` for `t ≥ 1`, for every `x*` in the ball. -/
theorem loss_sub_le_harmonic {L : E → ℝ} {H decay : ℝ} {x Δ : ℕ → E} {xstar : E}
    (hconv : ConvexOn ℝ Set.univ L) (hdiff : Differentiable ℝ L) (hH : 0 < H)
    (hlip : ∀ y z, ‖fderiv ℝ L y - fderiv ℝ L z‖ ≤ H * ‖y - z‖) (hdecay : 0 < decay)
    (hrun : IsNSDWD L decay (fun t => 2 / (decay * (t + 1))) x Δ)
    (hstar : ‖xstar‖ ≤ 1 / decay) {t : ℕ} (ht : 1 ≤ t) :
    L (x t) - L xstar ≤ harmonicRateBound H decay (max ‖x 0‖ (1 / decay)) t := by
  sorry

example :=
  loss_sub_le_harmonic (E := ℝ) (H := 1) (decay := 1) (x := fun _ => 0) (Δ := fun _ => 0)
    (xstar := 0) (convexOn_const 0 convex_univ) (differentiable_const 0) one_pos
    (fun _ _ => by simp) one_pos (isNSDWD_const 0 1 _) (by simp) le_rfl

end Transformer.AdamWImplicitBias
