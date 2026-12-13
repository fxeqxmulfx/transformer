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
as stated; `SectionB_OutsideBall` gives a run of Algorithm 1 itself that does.
-/

@[expose] public section

noncomputable section

open Filter Topology

namespace Transformer.AdamWImplicitBias

/-- The limit `x̃` of the example of Appendix B.3. -/
def counterexampleLimit (β₁ β₂ decay η : ℝ) : ℝ :=
  -(1 / decay) * ((1 - β₁) / (1 - decay * η - β₁)) /
    √((1 - β₂) / ((1 - decay * η) ^ 2 - β₂))

/-- The derivative of `L(x) = (x − x̃)²/2` is `x − x̃`. -/
theorem coordGrad_sq_half (xt : ℝ) (z : Fin 1 → ℝ) :
    coordGrad (fun y : Fin 1 → ℝ => (y 0 - xt) ^ 2 / 2) z 0 = z 0 - xt := by
  have h0 : HasFDerivAt (fun y : Fin 1 → ℝ => y 0)
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 1 => ℝ) 0) z := hasFDerivAt_apply 0 z
  have h : HasFDerivAt (fun y : Fin 1 → ℝ => (y 0 - xt) ^ 2 / 2)
      ((z 0 - xt) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 1 => ℝ) 0) z := by
    simp only [div_eq_mul_inv]
    convert ((h0.sub_const xt).pow 2).mul_const (2⁻¹ : ℝ) using 1
    ext v
    simp only [smul_apply, smul_eq_mul, nsmul_eq_mul]
    push_cast
    ring
  simp only [coordGrad, h.fderiv]
  simp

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
  obtain ⟨r, hr⟩ : ∃ r, 1 - decay * η = r := ⟨_, rfl⟩
  rw [counterexampleLimit, hr] at hxt
  rw [hr] at h1 h2 hm0 hv0 ⊢
  obtain ⟨A, hA⟩ : ∃ A, (1 - β₁) / (r - β₁) = A := ⟨_, rfl⟩
  obtain ⟨B, hB⟩ : ∃ B, (1 - β₂) / (r ^ 2 - β₂) = B := ⟨_, rfl⟩
  rw [hA] at hxt hm0
  rw [hB] at hxt hv0
  have hr0 : 0 < r := by linarith
  have hr1 : r < 1 := by linarith [mul_pos hdecay hη]
  have hg : 0 < x 0 0 - xt := by linarith
  have hA' : A * (r - β₁) = 1 - β₁ := by rw [← hA]; field_simp [(by linarith : r - β₁ ≠ 0)]
  have hB' : B * (r ^ 2 - β₂) = 1 - β₂ := by rw [← hB]; field_simp [(by linarith : r ^ 2 - β₂ ≠ 0)]
  have hBpos : 0 < B := by rw [← hB]; exact div_pos (by nlinarith) (by linarith)
  have hΔ : -decay * xt = A / √B := by rw [hxt]; field_simp
  have hdir (t : ℕ) (hm : m t 0 = A * (r ^ t * (x 0 0 - xt)))
      (hv : v t 0 = B * (r ^ t * (x 0 0 - xt)) ^ 2) :
      adamDirection (m t) (v t) 0 = -decay * xt := by
    have hy : 0 < r ^ t * (x 0 0 - xt) := mul_pos (pow_pos hr0 t) hg
    rw [adamDirection, hm, hv, Real.sqrt_mul hBpos.le, Real.sqrt_sq hy.le,
      mul_div_mul_right _ _ hy.ne', hΔ]
  have key (t : ℕ) : x t 0 - xt = r ^ t * (x 0 0 - xt) ∧ m t 0 = A * (r ^ t * (x 0 0 - xt)) ∧
      v t 0 = B * (r ^ t * (x 0 0 - xt)) ^ 2 := by
    induction t with
    | zero => simp [hm0, hv0]
    | succ t ih =>
      obtain ⟨⟨hx, hm, hv⟩, hm', hv', hx'⟩ := And.intro ih (hrun t)
      have em : m (t + 1) 0 = A * (r ^ (t + 1) * (x 0 0 - xt)) := by
        have h := congr_fun hm' 0
        simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Nat.add_sub_cancel,
          coordGrad_sq_half] at h
        rw [h, hm, hx, pow_succ]
        linear_combination (-(r ^ t * (x 0 0 - xt))) * hA'
      have ev : v (t + 1) 0 = B * (r ^ (t + 1) * (x 0 0 - xt)) ^ 2 := by
        have h := congr_fun hv' 0
        simp only [Pi.add_apply, Pi.smul_apply, Pi.pow_apply, smul_eq_mul, Nat.add_sub_cancel,
          coordGrad_sq_half] at h
        rw [h, hv, hx, pow_succ]
        linear_combination (-(r ^ t * (x 0 0 - xt)) ^ 2) * hB'
      refine ⟨?_, em, ev⟩
      have h := congr_fun hx' 0
      simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at h
      rw [h, hdir (t + 1) em ev, pow_succ]
      linear_combination (1 - decay * η) * hx + (r ^ t * (x 0 0 - xt)) * hr
  refine ⟨fun t => hdir (t + 1) (key (t + 1)).2.1 (key (t + 1)).2.2, fun t => (key t).1, ?_⟩
  have h := ((tendsto_pow_atTop_nhds_zero_of_lt_one hr0.le hr1).mul_const (x 0 0 - xt)).const_add xt
  rw [zero_mul, add_zero] at h
  exact h.congr fun t => by linarith [(key t).1]

example := counterexample_run (β₁ := 0) (β₂ := 0) (decay := 1) (η := 1 / 2) (xt := -1)
    (x := fun t _ => -1 + (1 / 2) ^ t) (m := fun t _ => 2 * (1 / 2) ^ t)
    (v := fun t _ => 4 * ((1 / 2) ^ t) ^ 2) le_rfl one_pos (by norm_num) (by norm_num)
    (by norm_num) (by
      have h4 : √(4 : ℝ) = 2 := by
        rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
      rw [counterexampleLimit]
      norm_num [h4]) (by norm_num) (by norm_num) (by norm_num) fun t => by
  have hs : √(4 * ((1 / 2 : ℝ) ^ (t + 1)) ^ 2) = 2 * (1 / 2) ^ (t + 1) := by
    rw [show 4 * ((1 / 2 : ℝ) ^ (t + 1)) ^ 2 = (2 * (1 / 2) ^ (t + 1)) ^ 2 by ring,
      Real.sqrt_sq (by positivity)]
  refine ⟨?_, ?_, ?_⟩ <;> ext j <;> obtain rfl := Subsingleton.elim j 0
  · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Nat.add_sub_cancel, coordGrad_sq_half]
    ring
  · simp only [Pi.add_apply, Pi.smul_apply, Pi.pow_apply, smul_eq_mul, Nat.add_sub_cancel,
      coordGrad_sq_half]
    ring
  · simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, adamDirection, hs]
    rw [div_self (by positivity)]
    ring

/-- Appendix B.3: for `λ > 0` and `β₂ < β₁ < 1`, every small enough `η > 0` meets the
conditions of `counterexample_run` and has `|x̃| > 1/λ`. -/
theorem exists_counterexample_rate {β₁ β₂ decay : ℝ} (hdecay : 0 < decay) (hβ : β₂ < β₁)
    (hβ₁ : β₁ < 1) :
    ∃ η₀ > 0, ∀ η, 0 < η → η < η₀ → β₁ < 1 - decay * η ∧ β₂ < (1 - decay * η) ^ 2 ∧
      1 / decay < |counterexampleLimit β₁ β₂ decay η| := by
  have hp : 0 < 1 - β₁ := by linarith
  have hq : 0 < 1 - β₂ := by linarith
  have hc : 0 < min (1 - β₁) (min ((1 - β₂) / 2) (2 * (1 - β₁) * (β₁ - β₂) / (1 - β₂))) :=
    lt_min hp (lt_min (by positivity) (div_pos (by nlinarith) hq))
  refine ⟨min (1 - β₁) (min ((1 - β₂) / 2) (2 * (1 - β₁) * (β₁ - β₂) / (1 - β₂))) / decay,
    div_pos hc hdecay, fun η hη hηη₀ => ?_⟩
  rw [lt_div_iff₀ hdecay] at hηη₀
  obtain ⟨s, hs⟩ : ∃ s, decay * η = s := ⟨_, rfl⟩
  rw [mul_comm, hs] at hηη₀
  have hs0 : 0 < s := hs ▸ mul_pos hdecay hη
  have hs1 : s < 1 - β₁ := hηη₀.trans_le (min_le_left _ _)
  have hs2 : s < (1 - β₂) / 2 := hηη₀.trans_le ((min_le_right _ _).trans (min_le_left _ _))
  have hs3 : s * (1 - β₂) < 2 * (1 - β₁) * (β₁ - β₂) :=
    (lt_div_iff₀ hq).1 (hηη₀.trans_le ((min_le_right _ _).trans (min_le_right _ _)))
  rw [hs, counterexampleLimit, hs]
  have hD1 : 0 < 1 - s - β₁ := by linarith
  have hD2 : 0 < (1 - s) ^ 2 - β₂ := by nlinarith
  refine ⟨by linarith, by linarith, ?_⟩
  have hA : 0 < (1 - β₁) / (1 - s - β₁) := div_pos hp hD1
  have hB : 0 < (1 - β₂) / ((1 - s) ^ 2 - β₂) := div_pos hq hD2
  have hBA : (1 - β₂) / ((1 - s) ^ 2 - β₂) < ((1 - β₁) / (1 - s - β₁)) ^ 2 := by
    rw [div_pow, div_lt_div_iff₀ hD2 (pow_pos hD1 2)]
    have key : (1 - β₁) ^ 2 * ((1 - s) ^ 2 - β₂) - (1 - β₂) * (1 - s - β₁) ^ 2 =
        s * (2 * (1 - β₁) * (β₁ - β₂) + s * ((1 - β₁) ^ 2 - (1 - β₂))) := by ring
    have hpos : 0 < 2 * (1 - β₁) * (β₁ - β₂) + s * ((1 - β₁) ^ 2 - (1 - β₂)) := by
      nlinarith [mul_nonneg hs0.le (sq_nonneg (1 - β₁))]
    nlinarith [mul_pos hs0 hpos]
  have hsq := (Real.sqrt_lt' hA).2 hBA
  have hpos := Real.sqrt_pos.2 hB
  calc 1 / decay < 1 / decay * ((1 - β₁) / (1 - s - β₁) / √((1 - β₂) / ((1 - s) ^ 2 - β₂))) :=
        lt_mul_of_one_lt_right (by positivity) ((one_lt_div hpos).2 hsq)
    _ = -(-(1 / decay) * ((1 - β₁) / (1 - s - β₁)) / √((1 - β₂) / ((1 - s) ^ 2 - β₂))) := by
        ring
    _ ≤ _ := neg_le_abs _

example := exists_counterexample_rate (β₁ := 0.99) (β₂ := 0.9) (decay := 0.1) (by norm_num)
  (by norm_num) (by norm_num)

/-- Appendix B.3, the numbers: for `β₁ = 0.99`, `β₂ = 0.9`, `λ = 0.1` and `η = 0.01` the
conditions of `counterexample_run` hold and `10.999 < |x̃| < 11`; the source writes
"`|x̃| = 10.999`". -/
theorem counterexampleLimit_numeric :
    (0.99 : ℝ) < 1 - 0.1 * 0.01 ∧ (0.9 : ℝ) < (1 - 0.1 * 0.01) ^ 2 ∧
      10.999 < |counterexampleLimit 0.99 0.9 0.1 0.01| ∧
      |counterexampleLimit 0.99 0.9 0.1 0.01| < 11 := by
  have hx : counterexampleLimit 0.99 0.9 0.1 0.01 = -(100 / 9) / √(100000 / 98001) := by
    rw [counterexampleLimit]
    norm_num
  have hs : 0 < √(100000 / 98001 : ℝ) := by positivity
  have hsq := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 100000 / 98001)
  rw [hx, abs_div, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 100 / 9), abs_of_pos hs]
  refine ⟨by norm_num, by norm_num, ?_, ?_⟩
  · rw [lt_div_iff₀ hs]
    nlinarith
  · rw [div_lt_iff₀ hs]
    nlinarith

end Transformer.AdamWImplicitBias
