module

public import Transformer.AdamWImplicitBias.Section4_IterateBound
public import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# §4.1 The remarks after Lemma 4.3

Xie and Li, arXiv:2404.04454, §4.1, after Lemma 4.3.

* The remark after Lemma 4.3 says that for `β₁ = β₂`, `T = Ω(log‖x_0‖_∞/(λη))` "guarantees that
  `|x_{T,j}|` is no larger than `1/λ`". That is false: a run with `β₁ = β₂` stays outside the
  ball for every `T` (`exists_abs_iterate_gt_of_eq`). What the bound gives is
  `|x_{T,j}| ≤ 1/λ + (1 − λη)^T|x_{0,j}|` (`abs_iterate_le_of_eq`), so
  `λη T ≥ ln(‖x_0‖_∞/δ)` brings `x_T` within `δ` of the ball (`abs_iterate_le_of_log_le`).
* For `β₁ < 1 − λη` the right side of Lemma 4.3 tends to
  `Cλη(β₂ − β₁)/((1 − β₂)(1 − λη − β₁))`, the term the source calls dominating
  (`tendsto_iterate_bound`).
-/

@[expose] public section

noncomputable section

open Filter Finset Real Topology

namespace Transformer.AdamWImplicitBias

variable {d : ℕ}

/-- The coordinates of a run of `AdamWRecursion` with `β₁ = β₂` and zero buffers have updates of
size at most `1`. -/
theorem abs_adamDirection_le_one {β decay : ℝ} {η : ℕ → ℝ} {g x m v : ℕ → Fin d → ℝ}
    (hβ₀ : 0 ≤ β) (hβ₁ : β < 1) (hm0 : m 0 = 0) (hv0 : v 0 = 0)
    (hrun : AdamWRecursion β β decay η g x m v) (t : ℕ) (j : Fin d) :
    |m t j / √(v t j)| ≤ 1 := by
  have hm t : m (t + 1) j = β * m t j + (1 - β) * g (t + 1) j := by
    simpa using congrFun (hrun t).1 j
  have hv t : v (t + 1) j = β * v t j + (1 - β) * g (t + 1) j ^ 2 := by
    simpa using congrFun (hrun t).2.1 j
  exact abs_div_sqrt_le_one (g := fun t => g t j) (m := fun t => m t j) (v := fun t => v t j)
    hβ₀ hβ₁.le (by simp [hv0]) (fun t => by simp only [hv t]; linarith) (by simp [hm0, hv0])
    hm t

example := abs_adamDirection_le_one (d := 1) (β := 1 / 2) (decay := 1) (η := fun _ => 1)
  (g := fun _ => 0) (x := fun _ => 0) (m := fun _ => 0) (v := fun _ => 0) (by norm_num)
  (by norm_num) rfl rfl (fun _ => by simp) 0 0

/-- §4.1, the remark after Lemma 4.3, corrected: for `β₁ = β₂`,
`|x_{T,j}| ≤ 1/λ + (1 − λη)^T|x_{0,j}|`. -/
theorem abs_iterate_le_of_eq {β decay η : ℝ} {g x m v : ℕ → Fin d → ℝ} (hβ₀ : 0 ≤ β)
    (hβ₁ : β < 1) (hdecay : 0 < decay) (hη : 0 ≤ η) (hηd : decay * η ≤ 1) (hm0 : m 0 = 0)
    (hv0 : v 0 = 0) (hrun : AdamWRecursion β β decay (fun _ => η) g x m v) (T : ℕ)
    (j : Fin d) : |x T j| ≤ 1 / decay + (1 - decay * η) ^ T * |x 0 j| := by
  have hx t : x (t + 1) j =
      (1 - decay * η) * x t j - η * (m (t + 1) j / √(v (t + 1) j)) := by
    have := congrFun (hrun t).2.2 j
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, adamDirection] at this
    rw [this]
    ring
  have hr : 0 ≤ 1 - decay * η := by linarith
  have key : ∀ T, |x T j| - 1 / decay ≤ (1 - decay * η) ^ T * (|x 0 j| - 1 / decay) := by
    intro T
    induction T with
    | zero => simp
    | succ T ih =>
      have hΔ := abs_adamDirection_le_one hβ₀ hβ₁ hm0 hv0 hrun (T + 1) j
      have h1 : |x (T + 1) j| ≤ (1 - decay * η) * |x T j| + η := by
        rw [hx T]
        refine (abs_sub _ _).trans ?_
        rw [abs_mul, abs_mul, abs_of_nonneg hr, abs_of_nonneg hη]
        nlinarith
      have h2 : (1 - decay * η) / decay + η - 1 / decay = 0 := by
        field_simp
        ring
      calc |x (T + 1) j| - 1 / decay
          ≤ (1 - decay * η) * (|x T j| - 1 / decay) := by
            have : (1 - decay * η) * (|x T j| - 1 / decay) =
                (1 - decay * η) * |x T j| + η - 1 / decay := by
              rw [← sub_eq_zero]
              linear_combination -h2
            linarith
        _ ≤ (1 - decay * η) * ((1 - decay * η) ^ T * (|x 0 j| - 1 / decay)) :=
            mul_le_mul_of_nonneg_left ih hr
        _ = (1 - decay * η) ^ (T + 1) * (|x 0 j| - 1 / decay) := by ring
  have := key T
  have : 0 ≤ (1 - decay * η) ^ T * (1 / decay) := by positivity
  nlinarith

example := abs_iterate_le_of_eq (d := 1) (β := 1 / 2) (decay := 1) (η := 1 / 2)
  (g := fun _ => 0) (x := fun _ => 0) (m := fun _ => 0) (v := fun _ => 0) (by norm_num)
  (by norm_num) one_pos (by norm_num) (by norm_num) rfl rfl (fun _ => by simp) 3 0

/-- §4.1, the remark after Lemma 4.3, corrected: for `β₁ = β₂` and `δ > 0`, once
`λη T ≥ ln(‖x_0‖_∞/δ)`, `|x_{T,j}| ≤ 1/λ + δ`. -/
theorem abs_iterate_le_of_log_le {β decay η δ : ℝ} {g x m v : ℕ → Fin d → ℝ} (hβ₀ : 0 ≤ β)
    (hβ₁ : β < 1) (hdecay : 0 < decay) (hη : 0 ≤ η) (hηd : decay * η ≤ 1) (hm0 : m 0 = 0)
    (hv0 : v 0 = 0) (hrun : AdamWRecursion β β decay (fun _ => η) g x m v) (hδ : 0 < δ)
    {T : ℕ} (hT : log (‖x 0‖ / δ) ≤ decay * η * T) (j : Fin d) :
    |x T j| ≤ 1 / decay + δ := by
  have h := abs_iterate_le_of_eq hβ₀ hβ₁ hdecay hη hηd hm0 hv0 hrun T j
  have hx0 : |x 0 j| ≤ ‖x 0‖ := by simpa using norm_le_pi_norm (x 0) j
  have hr : 0 ≤ 1 - decay * η := by linarith
  have hexp : (1 - decay * η) ^ T ≤ exp (-(decay * η * T)) := by
    calc (1 - decay * η) ^ T ≤ exp (-(decay * η)) ^ T :=
          pow_le_pow_left₀ hr (by linarith [add_one_le_exp (-(decay * η))]) T
      _ = exp (-(decay * η * T)) := by rw [← exp_natCast_mul]; ring_nf
  rcases (norm_nonneg (x 0)).eq_or_lt with h0 | hpos
  · have : |x 0 j| = 0 := le_antisymm (h0 ▸ hx0) (abs_nonneg _)
    rw [this, mul_zero] at h
    linarith
  · have hle : exp (-(decay * η * T)) ≤ δ / ‖x 0‖ := by
      rw [← exp_log (div_pos hδ hpos)]
      refine exp_le_exp.2 ?_
      rw [log_div hδ.ne' hpos.ne']
      rw [log_div hpos.ne' hδ.ne'] at hT
      linarith
    have : (1 - decay * η) ^ T * |x 0 j| ≤ δ / ‖x 0‖ * ‖x 0‖ :=
      mul_le_mul (hexp.trans hle) hx0 (abs_nonneg _) (by positivity)
    rw [div_mul_cancel₀ _ hpos.ne'] at this
    linarith

example := abs_iterate_le_of_log_le (d := 1) (β := 1 / 2) (decay := 1) (η := 1 / 2) (δ := 1)
  (g := fun _ => 0) (x := fun _ => 0) (m := fun _ => 0) (v := fun _ => 0) (T := 0) (by norm_num)
  (by norm_num) one_pos (by norm_num) (by norm_num) rfl rfl (fun _ => by simp) one_pos
  (by simp) 0

/-- §4.1, the remark after Lemma 4.3 is false as stated. The source says: "When β₁ = β₂, we only
need `T = Ω(log ‖x_0‖_∞ / (λη))` to guarantee that `|x_{T,j}|` is no larger than `1/λ` for any
`λη ≤ 1`." With `β₁ = β₂ = 1/4`, `λ = 1`, `η = 1/2`, `L(x) = −x` and `x_0 = 2`, AdamW keeps
`|x_T| > 1/λ` for every `T`: Lemma 4.3 only gives `|x_T| ≤ 1/λ + (1 − λη)^T |x_0|`. -/
theorem exists_abs_iterate_gt_of_eq :
    ∃ (L : (Fin 1 → ℝ) → ℝ) (x m v : ℕ → Fin 1 → ℝ), ContDiff ℝ 1 L ∧
      IsAdamW L (1 / 4) (1 / 4) 1 (fun _ => 1 / 2) x m v ∧ ∀ T, 1 / 1 < |x T 0| := by
  let y : ℕ → ℝ := fun t => Nat.rec (2 : ℝ) (fun t yt => yt / 2 + √(1 - (1 / 4) ^ (t + 1)) / 2) t
  have hy0 : y 0 = 2 := rfl
  have hys (t : ℕ) : y (t + 1) = y t / 2 + √(1 - (1 / 4 : ℝ) ^ (t + 1)) / 2 := rfl
  have hderiv (z : Fin 1 → ℝ) :
      fderiv ℝ (fun z : Fin 1 → ℝ => -z 0) z (Pi.single 0 1) = -1 := by
    have h : HasFDerivAt (fun z : Fin 1 → ℝ => -z 0)
        (-ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 1 => ℝ) 0) z :=
      (hasFDerivAt_apply 0 z).neg
    rw [h.fderiv]
    simp
  refine ⟨fun z => -z 0, fun t _ => y t, fun t _ => -(1 - (1 / 4) ^ t),
    fun t _ => 1 - (1 / 4) ^ t, (by fun_prop),
    ⟨by ext; simp, by ext; simp, fun t => ⟨?_, ?_, ?_⟩⟩, fun T => ?_⟩
  · ext j
    obtain rfl := Subsingleton.elim j 0
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, coordGrad, hderiv]
    ring
  · ext j
    obtain rfl := Subsingleton.elim j 0
    simp only [Pi.add_apply, Pi.smul_apply, Pi.pow_apply, smul_eq_mul, coordGrad, hderiv]
    ring
  · ext j
    obtain rfl := Subsingleton.elim j 0
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, adamDirection, hys]
    rw [neg_div, Real.div_sqrt]
    ring
  -- `y_t − 1 ≥ (2^{−t} + 4^{−t})/2`
  have key (T : ℕ) : ((1 / 2 : ℝ) ^ T + (1 / 4) ^ T) / 2 ≤ y T - 1 := by
    induction T with
    | zero => norm_num [hy0]
    | succ T ih =>
      rw [hys]
      have ha : (1 / 4 : ℝ) ^ (T + 1) ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have hs : 1 - (1 / 4 : ℝ) ^ (T + 1) ≤ √(1 - (1 / 4) ^ (T + 1)) := by
        calc 1 - (1 / 4 : ℝ) ^ (T + 1) = √((1 - (1 / 4) ^ (T + 1)) ^ 2) :=
              (Real.sqrt_sq (by linarith)).symm
          _ ≤ √(1 - (1 / 4) ^ (T + 1)) :=
              Real.sqrt_le_sqrt (by nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 4) (T + 1)])
      have e1 : (1 / 2 : ℝ) ^ (T + 1) = (1 / 2) ^ T * (1 / 2) := pow_succ _ _
      have e2 : (1 / 4 : ℝ) ^ (T + 1) = (1 / 4) ^ T * (1 / 4) := pow_succ _ _
      linarith
  have hT := key T
  have hpos : 0 < ((1 / 2 : ℝ) ^ T + (1 / 4) ^ T) / 2 := by positivity
  show 1 / 1 < |y T|
  rw [abs_of_pos (by linarith)]
  linarith

/-- §4.1, after Lemma 4.3: for `0 ≤ β₁ < 1 − λη`, `0 < λη` and `β₂ < 1`, the right side of
Lemma 4.3 tends to `Cλη(β₂ − β₁)/((1 − β₂)(1 − λη − β₁))` as `T → ∞`, for every `|x_{0,j}| = a`. -/
theorem tendsto_iterate_bound {β₁ β₂ decay η C a : ℝ} (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1 - decay * η) (hβ₂ : β₂ < 1) (hpos : 0 < decay * η) :
    Tendsto (fun T : ℕ => (1 - decay * η) ^ T * decay * a +
      decay * η * (β₂ - β₁) * (2 * C + β₁ ^ T + (1 - decay * η) ^ T) /
        (2 * (1 - β₂) * |1 - decay * η - β₁|)) atTop
      (𝓝 (C * decay * η * (β₂ - β₁) / ((1 - β₂) * (1 - decay * η - β₁)))) := by
  have hr : Tendsto (fun T : ℕ => (1 - decay * η) ^ T) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have hb : Tendsto (fun T : ℕ => β₁ ^ T) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hβ₁ (by linarith)
  have h := (hr.mul_const (decay * a)).add
    ((((hb.add hr).const_add (2 * C)).const_mul (decay * η * (β₂ - β₁))).div_const
      (2 * (1 - β₂) * |1 - decay * η - β₁|))
  rw [abs_of_pos (by linarith : 0 < 1 - decay * η - β₁)] at h ⊢
  convert h using 1
  · ext T
    ring
  · have : 1 - β₂ ≠ 0 := by linarith
    have : 1 - decay * η - β₁ ≠ 0 := by linarith
    congr 1
    field_simp
    ring

example := tendsto_iterate_bound (β₁ := 0.9) (β₂ := 0.95) (decay := 1) (η := 0.01) (C := 1)
  (a := 1) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end Transformer.AdamWImplicitBias
