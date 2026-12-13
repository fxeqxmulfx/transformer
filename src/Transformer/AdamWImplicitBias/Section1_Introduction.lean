module

public import Transformer.AdamWImplicitBias.Section4_Limit

/-!
# §1 The implicit bias of AdamW

Xie and Li, arXiv:2404.04454, §1.

* Theorem 1.1 (`adamW_isKKT`, `adamW_isMinOn`): if full-batch AdamW on a continuously
  differentiable `L`, with `β₁ ≤ β₂ < 1` and non-increasing learning rates of divergent sum,
  converges to `x∞`, then `x∞` is a KKT point of `min_{‖x‖_∞ ≤ 1/λ} L(x)`, and a constrained
  minimizer when `L` is convex. As in §4, "a direct combination of Lemma 3.8 and Lemma 4.1".
  The source leaves `λ > 0` implicit in `1/λ`; `0 ≤ β₁` is Algorithm 1's `β₁ > 0`, relaxed.
* The paragraph before Theorem 1.1: if Adam with `ℓ2` regularization converges, its limit is a
  stationary point of the regularized loss `L(x) + (λ/2)‖x‖₂²` (`adamL2_stationary`). The source
  says "intuitively"; here `0 ≤ β₁, β₂ < 1`, nonnegative learning rates of divergent sum and a
  continuously differentiable `L` make it a theorem.
-/

@[expose] public section

noncomputable section

open Filter Finset Topology

namespace Transformer.AdamWImplicitBias

variable {d : ℕ}

/-- Theorem 1.1: the limit of a convergent run of AdamW, under the hypotheses of Lemma 4.1 and
`λ > 0`, is a KKT point of `min_{‖x‖_∞ ≤ 1/λ} L(x)`. -/
theorem adamW_isKKT {L : (Fin d → ℝ) → ℝ} {β₁ β₂ decay : ℝ} {η : ℕ → ℝ}
    {x m v : ℕ → Fin d → ℝ} {xinf : Fin d → ℝ} (hdecay : 0 < decay) (hL : ContDiff ℝ 1 L)
    (hβ₁ : 0 ≤ β₁) (hβ : β₁ ≤ β₂) (hβ₂ : β₂ < 1) (hmono : ∀ t, η (t + 2) ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Icc 1 T, η t) atTop atTop)
    (hrun : IsAdamW L β₁ β₂ decay η x m v) (hlim : Tendsto x atTop (𝓝 xinf)) :
    IsKKT L decay xinf := by
  obtain ⟨-, h2, h3⟩ := adamW_limit hL hβ₁ hβ hβ₂ hmono hsum hrun hlim
  refine (isKKT_iff hdecay xinf).2 ⟨?_, by rw [h2, opNorm_eq_sum_abs]⟩
  rw [norm_smul, norm_neg, Real.norm_eq_abs, abs_of_pos hdecay] at h3
  rw [le_div_iff₀ hdecay]
  linarith

example := adamW_isKKT (d := 2) (L := fun _ => 0) (β₁ := 1 / 2) (β₂ := 1 / 2) (decay := 1)
  (η := fun _ => 1) one_pos contDiff_const (by norm_num) le_rfl (by norm_num) (fun _ => le_rfl)
  (by simpa using tendsto_natCast_atTop_atTop) (isAdamW_const 0 _ _ 1 _) tendsto_const_nhds

/-- Theorem 1.1, convex case: the limit lies in the ball `‖x‖_∞ ≤ 1/λ` and minimizes `L` there. -/
theorem adamW_isMinOn {L : (Fin d → ℝ) → ℝ} {β₁ β₂ decay : ℝ} {η : ℕ → ℝ}
    {x m v : ℕ → Fin d → ℝ} {xinf : Fin d → ℝ} (hdecay : 0 < decay) (hL : ContDiff ℝ 1 L)
    (hconv : ConvexOn ℝ Set.univ L) (hβ₁ : 0 ≤ β₁) (hβ : β₁ ≤ β₂) (hβ₂ : β₂ < 1)
    (hmono : ∀ t, η (t + 2) ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Icc 1 T, η t) atTop atTop)
    (hrun : IsAdamW L β₁ β₂ decay η x m v) (hlim : Tendsto x atTop (𝓝 xinf)) :
    xinf ∈ Metric.closedBall 0 (1 / decay) ∧
      IsMinOn L (Metric.closedBall 0 (1 / decay)) xinf := by
  have h := adamW_isKKT hdecay hL hβ₁ hβ hβ₂ hmono hsum hrun hlim
  refine ⟨mem_closedBall_zero_iff.2 h.choose_spec.2.1, isMinOn_iff.2 fun y hy => ?_⟩
  exact h.le_of_convexOn hconv (hL.differentiable one_ne_zero xinf)
    (mem_closedBall_zero_iff.1 hy)

example := adamW_isMinOn (d := 2) (L := fun _ => 0) (β₁ := 1 / 2) (β₂ := 1 / 2) (decay := 1)
  (η := fun _ => 1) one_pos contDiff_const (convexOn_const 0 convex_univ) (by norm_num) le_rfl
  (by norm_num) (fun _ => le_rfl) (by simpa using tendsto_natCast_atTop_atTop)
  (isAdamW_const 0 _ _ 1 _) tendsto_const_nhds

/-- §1, before Theorem 1.1: the limit of a convergent run of Adam with `ℓ2` regularization is a
stationary point of `L(x) + (λ/2)‖x‖₂²`: `∂_jL(x∞) + λx∞_j = 0` for every `j`. -/
theorem adamL2_stationary {L : (Fin d → ℝ) → ℝ} {β₁ β₂ decay : ℝ} {η : ℕ → ℝ}
    {x m v : ℕ → Fin d → ℝ} {xinf : Fin d → ℝ} (hL : ContDiff ℝ 1 L) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hη : ∀ t, 0 ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Icc 1 T, η t) atTop atTop)
    (hrun : IsAdamL2 L β₁ β₂ decay η x m v) (hlim : Tendsto x atTop (𝓝 xinf)) (j : Fin d) :
    fderiv ℝ L xinf (Pi.single j 1) + decay * xinf j = 0 := by
  obtain ⟨_, _, hrec⟩ := hrun
  have h1 : Tendsto (weightedAverage η fun t => adamDirection (m t) (v t)) atTop
      (𝓝 (-(0 : ℝ) • xinf)) :=
    tendsto_weightedAverage_run hη hsum
      (fun t => by rw [(hrec t).2.2, sub_smul, one_smul, sub_right_comm]) hlim
  have hcoord : Tendsto (weightedAverage η fun t => m t j / √(v t j)) atTop (𝓝 0) := by
    have h := tendsto_pi_nhds.1 h1 j
    simp only [neg_zero, zero_smul, Pi.zero_apply] at h
    exact h.congr fun T => by simp [weightedAverage, adamDirection, Finset.sum_apply]
  set c := fderiv ℝ L xinf (Pi.single j 1) + decay * xinf j
  have hx1 := hlim.comp (tendsto_sub_atTop_nat 1)
  have hgrad : Tendsto (fun t => coordGrad L (x (t - 1)) j + decay * x (t - 1) j) atTop
      (𝓝 c) :=
    ((((hL.continuous_fderiv one_ne_zero).clm_apply continuous_const).tendsto xinf).comp
      hx1).add ((((continuous_apply j).tendsto xinf).comp hx1).const_mul decay)
  have hm' (t : ℕ) : m (t + 1) j = β₁ * m t j + (1 - β₁) *
      (fun t => coordGrad L (x (t - 1)) j + decay * x (t - 1) j) (t + 1) := by
    have h := congr_fun (hrec t).1 j
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Nat.add_sub_cancel] at h
    exact h
  have hv' (t : ℕ) : v (t + 1) j = β₂ * v t j + (1 - β₂) *
      (fun t => coordGrad L (x (t - 1)) j + decay * x (t - 1) j) (t + 1) ^ 2 := by
    have h := congr_fun (hrec t).2.1 j
    simp only [Pi.add_apply, Pi.smul_apply, Pi.pow_apply, smul_eq_mul, Nat.add_sub_cancel] at h
    exact h
  by_contra hc
  have hc' : c ≠ 0 := hc
  have hmlim := tendsto_ema (a := fun t => m t j) hβ₁ hβ₁' hm' hgrad
  have hvlim := tendsto_ema (a := fun t => v t j)
    (b := fun t => (coordGrad L (x (t - 1)) j + decay * x (t - 1) j) ^ 2) hβ₂ hβ₂' hv'
    (hgrad.pow 2)
  have hΔ : Tendsto (fun t => m t j / √(v t j)) atTop (𝓝 (c / |c|)) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact hmlim.div hvlim.sqrt (Real.sqrt_ne_zero'.2 (by positivity))
  have h0 := tendsto_nhds_unique (tendsto_weightedAverage hη hsum hΔ) hcoord
  rw [div_eq_zero_iff, abs_eq_zero, or_self] at h0
  exact hc' h0

example := adamL2_stationary (d := 2) (L := fun _ => 0) (β₁ := 1 / 2) (β₂ := 1 / 2)
  (decay := 1) (η := fun _ => 1) contDiff_const (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (fun _ => zero_le_one) (by simpa using tendsto_natCast_atTop_atTop)
  (isAdamL2_const 0 _ _ 1 _) tendsto_const_nhds 0

end Transformer.AdamWImplicitBias
