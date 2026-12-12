module

public import Transformer.AdamWImplicitBias.Section3_DescentLemma
public import Transformer.AdamWImplicitBias.SectionA_RateLemma

/-!
# §3.1 Bounds behind Theorem 3.4

Xie and Li, arXiv:2404.04454, §3.1, Theorem 3.4, whose proof in Appendix A.2 applies Lemma A.1
to `L(x_t) − L(x*)`. That sequence can be negative while `x_t` lies outside the ball, where
Lemma A.1 as stated fails (`not_lr_convergence`); these bounds supply the two sides the proof
needs instead.

* With `η_t → 0`, `η_t ≥ 0` and `‖Δ_t‖ ≤ 1`, the iterates of eq. (1) stay in a ball of radius
  at least `1/λ` (`exists_norm_le_of_run`).
* Their excess `(‖x_t‖ − 1/λ)⁺` tends to `0` when `∑ η_t = ∞` (`tendsto_excess_of_run`).
* A convex `L` with `H`-lipschitz gradient and a minimizer `x*` over the ball has
  `L(z) − L(x*) ≥ −(‖∇L(0)‖_* + H/λ)(‖z‖ − 1/λ)⁺` (`sub_ge_of_minimizer`), by the tangent at the
  radial projection of `z` onto the ball.
-/

@[expose] public section

noncomputable section

open Filter Topology

namespace Transformer.AdamWImplicitBias

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The iterates of eq. (1) with `η_t → 0`, `η_t ≥ 0` and `‖Δ_t‖ ≤ 1` are bounded, by some
`M ≥ 1/λ`. -/
theorem exists_norm_le_of_run {decay : ℝ} {η : ℕ → ℝ} {x Δ : ℕ → E} (hdecay : 0 < decay)
    (hη : ∀ t, 0 ≤ η (t + 1)) (hη0 : Tendsto η atTop (𝓝 0)) (hΔ : ∀ t, ‖Δ (t + 1)‖ ≤ 1)
    (hx : ∀ t, x (t + 1) = (1 - decay * η (t + 1)) • x t - η (t + 1) • Δ (t + 1)) :
    ∃ M, 1 / decay ≤ M ∧ ∀ t, ‖x t‖ ≤ M := by
  obtain ⟨N, hN⟩ := eventually_atTop.1
    ((hη0.const_mul decay).eventually (ge_mem_nhds (by rw [mul_zero]; exact one_pos)))
  set M := 1 / decay + ∑ t ∈ Finset.range (N + 1), ‖x t‖
  have hM : 1 / decay ≤ M := le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => norm_nonneg _)
  have hdM : 1 ≤ decay * M := by
    rw [div_le_iff₀ hdecay] at hM
    linarith
  have hle (t : ℕ) (ht : t ≤ N) : ‖x t‖ ≤ M := by
    have := Finset.single_le_sum (fun i _ => norm_nonneg (x i))
      (Finset.mem_range.2 (Nat.lt_succ_of_le ht))
    have : 0 ≤ 1 / decay := by positivity
    simp only [M]
    linarith
  have hge (t : ℕ) (ht : N ≤ t) : ‖x t‖ ≤ M := by
    induction t, ht using Nat.le_induction with
    | base => exact hle N le_rfl
    | succ t ht ih =>
      have hr : 0 ≤ 1 - decay * η (t + 1) := by linarith [hN (t + 1) (by omega)]
      rw [hx t]
      calc _ ≤ ‖(1 - decay * η (t + 1)) • x t‖ + ‖η (t + 1) • Δ (t + 1)‖ := norm_sub_le _ _
        _ = (1 - decay * η (t + 1)) * ‖x t‖ + η (t + 1) * ‖Δ (t + 1)‖ := by
          rw [norm_smul, norm_smul, Real.norm_of_nonneg hr, Real.norm_of_nonneg (hη t)]
        _ ≤ M := by
          nlinarith [mul_le_mul_of_nonneg_left ih hr, mul_le_mul_of_nonneg_left (hΔ t) (hη t),
            mul_le_mul_of_nonneg_left hdM (hη t)]
  exact ⟨M, hM, fun t => (le_total t N).elim (hle t) (hge t)⟩

example := exists_norm_le_of_run (η := fun _ => 0) (x := fun _ => (0 : ℝ)) (Δ := fun _ => 0)
  one_pos (fun _ => le_rfl) tendsto_const_nhds (fun _ => by simp) (fun _ => by simp)

/-- The excess `(‖x_t‖ − 1/λ)⁺` of the iterates of eq. (1) over the ball tends to `0` when
`η_t → 0`, `η_t ≥ 0`, `∑ η_t = ∞` and `‖Δ_t‖ ≤ 1`. -/
theorem tendsto_excess_of_run {decay : ℝ} {η : ℕ → ℝ} {x Δ : ℕ → E} (hdecay : 0 < decay)
    (hη : ∀ t, 0 ≤ η (t + 1)) (hη0 : Tendsto η atTop (𝓝 0))
    (hsum : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, η t) atTop atTop)
    (hΔ : ∀ t, ‖Δ (t + 1)‖ ≤ 1)
    (hx : ∀ t, x (t + 1) = (1 - decay * η (t + 1)) • x t - η (t + 1) • Δ (t + 1)) {δ : ℝ}
    (hδ : 0 < δ) : ∀ᶠ t in atTop, max (‖x t‖ - 1 / decay) 0 ≤ δ := by
  have hη' : Tendsto (fun t => decay * η t) atTop (𝓝 0) := by
    simpa using hη0.const_mul decay
  have hsum' : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, decay * η t) atTop atTop := by
    simpa [Finset.mul_sum] using hsum.const_mul_atTop hdecay
  refine eventually_le_of_rate (C := 0) (fun t => mul_nonneg hdecay.le (hη t)) hη' hsum'
    ⟨0, by rintro _ ⟨t, rfl⟩; exact le_max_right _ _⟩ ?_ hδ
  filter_upwards [(hη'.comp (tendsto_add_atTop_nat 1)).eventually (ge_mem_nhds one_pos)]
    with t ht
  simp only [Function.comp_apply] at ht
  have hr : 0 ≤ 1 - decay * η (t + 1) := by linarith
  have h1 : ‖x (t + 1)‖ ≤ (1 - decay * η (t + 1)) * ‖x t‖ + η (t + 1) := by
    rw [hx t]
    calc _ ≤ ‖(1 - decay * η (t + 1)) • x t‖ + ‖η (t + 1) • Δ (t + 1)‖ := norm_sub_le _ _
      _ = (1 - decay * η (t + 1)) * ‖x t‖ + η (t + 1) * ‖Δ (t + 1)‖ := by
        rw [norm_smul, norm_smul, Real.norm_of_nonneg hr, Real.norm_of_nonneg (hη t)]
      _ ≤ _ := by nlinarith [hΔ t, hη t]
  have hstep : ‖x (t + 1)‖ - 1 / decay ≤ (1 - decay * η (t + 1)) * (‖x t‖ - 1 / decay) := by
    have : (1 - decay * η (t + 1)) * (‖x t‖ - 1 / decay) =
        (1 - decay * η (t + 1)) * ‖x t‖ + η (t + 1) - 1 / decay := by
      field_simp
      ring
    linarith
  rw [zero_mul, add_zero]
  exact max_le (hstep.trans (mul_le_mul_of_nonneg_left (le_max_left _ _) hr))
    (mul_nonneg hr (le_max_right _ _))

example := tendsto_excess_of_run (η := fun t => 1 / (t : ℝ)) (x := fun _ => (0 : ℝ))
  (Δ := fun _ => 0) one_pos (fun t => by positivity) harmonic_rates.1 harmonic_rates.2
  (fun _ => by simp) (fun _ => by simp) one_pos

/-- A convex `L` with `H`-lipschitz gradient, minimized over the ball `‖y‖ ≤ 1/λ` at `x*`, has
`L(z) − L(x*) ≥ −(‖∇L(0)‖_* + H/λ)(‖z‖ − 1/λ)⁺` for every `z`. -/
theorem sub_ge_of_minimizer {L : E → ℝ} {H decay : ℝ} {xstar : E}
    (hconv : ConvexOn ℝ Set.univ L) (hdiff : Differentiable ℝ L)
    (hlip : ∀ y z, ‖fderiv ℝ L y - fderiv ℝ L z‖ ≤ H * ‖y - z‖) (hdecay : 0 < decay)
    (hmin : ∀ y, ‖y‖ ≤ 1 / decay → L xstar ≤ L y) (z : E) :
    -((‖fderiv ℝ L 0‖ + H / decay) * max (‖z‖ - 1 / decay) 0) ≤ L z - L xstar := by
  rcases le_or_gt ‖z‖ (1 / decay) with hz | hz
  · rw [max_eq_right (by linarith)]
    linarith [hmin z hz]
  · have hzpos : 0 < ‖z‖ := lt_of_le_of_lt (by positivity) hz
    have hdz : 1 < decay * ‖z‖ := by
      rw [div_lt_iff₀ hdecay] at hz
      linarith
    set y := (1 / (decay * ‖z‖)) • z
    have hy : ‖y‖ = 1 / decay := by
      rw [norm_smul, Real.norm_of_nonneg (by positivity)]
      field_simp
    have hzy : ‖z - y‖ = ‖z‖ - 1 / decay := by
      rw [show z - y = (1 - 1 / (decay * ‖z‖)) • z by simp only [y, sub_smul, one_smul],
        norm_smul, Real.norm_of_nonneg]
      · field_simp
      · rw [sub_nonneg, div_le_one (by positivity)]
        exact hdz.le
    have hG : ‖fderiv ℝ L y‖ ≤ ‖fderiv ℝ L 0‖ + H / decay := by
      have h1 := hlip y 0
      rw [sub_zero, hy] at h1
      have h2 := norm_sub_norm_le (fderiv ℝ L y) (fderiv ℝ L 0)
      have : H * (1 / decay) = H / decay := by ring
      linarith
    have htan := convexOn_first_order hconv (hdiff y) z
    have hop := (fderiv ℝ L y).le_opNorm (z - y)
    rw [Real.norm_eq_abs] at hop
    have habs := neg_abs_le (fderiv ℝ L y (z - y))
    rw [max_eq_left (by linarith), ← hzy]
    nlinarith [hmin y hy.le, mul_le_mul_of_nonneg_right hG (norm_nonneg (z - y))]

example := sub_ge_of_minimizer (L := fun _ : ℝ => (0 : ℝ)) (H := 0) (xstar := 0)
  (convexOn_const 0 convex_univ) (differentiable_const 0) (fun _ _ => by simp) one_pos
  (fun _ _ => le_rfl) 1

end Transformer.AdamWImplicitBias
