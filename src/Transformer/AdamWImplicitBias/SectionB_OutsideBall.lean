module

public import Transformer.AdamWImplicitBias.SectionB_Counterexample

/-!
# Appendix B.3 for Algorithm 1: a limit outside the ball

Xie and Li, arXiv:2404.04454, §4 after Lemma 4.1: "the condition `β₁ ≤ β₂` is necessary for the
conclusion to hold", citing Appendix B.3. The example there starts from buffers other than
Algorithm 1's `m_0 = v_0 = 0` (`SectionB_Counterexample`). A run of Algorithm 1 itself, with
`β₁ = 1/4 > β₂ = 1/16`, `λ = 1`, `η = 1/2`, `L(x) = max(0, x − 1)²/2` and `x_0 = 4`:

* `Δ_1 = m_1/√v_1 = √(3/5)` and `x_1 = 2 − Δ_1/2 ∈ (1, 2)`;
* `Δ_2 = m_2/√v_2 > 1` and `x_2 = (x_1 − Δ_2)/2 < 1`;
* from then on the gradient vanishes, `m_t = 4^{2−t}m_2` and `v_t = 16^{2−t}v_2`, so
  `Δ_t = (β₁/√β₂)^{t−2}Δ_2 = Δ_2` and `x_t = −Δ_2 + (x_2 + Δ_2)/2^{t−2} → −Δ_2`
  (`adamW_limit_outside_ball`).

The loss is `C¹`: `max(0, u − 1)²/2` has derivative `max(0, u − 1)` (`hasDerivAt_hinge_sq`).
-/

@[expose] public section

noncomputable section

open Filter Topology

namespace Transformer.AdamWImplicitBias

/-- `u ↦ max(0, u − 1)²/2` has derivative `max(0, u − 1)` everywhere. -/
theorem hasDerivAt_hinge_sq (u : ℝ) :
    HasDerivAt (fun w : ℝ => max 0 (w - 1) ^ 2 / 2) (max 0 (u - 1)) u := by
  rw [hasDerivAt_iff_isLittleO]
  have hb (w : ℝ) : |max 0 (w - 1) ^ 2 / 2 - max 0 (u - 1) ^ 2 / 2 - (w - u) • max 0 (u - 1)| ≤
      (w - u) ^ 2 := by
    rw [smul_eq_mul, abs_le]
    rcases le_total 0 (u - 1) with hu | hu <;> rcases le_total 0 (w - 1) with hw | hw <;>
      simp only [max_eq_right hu, max_eq_left hu, max_eq_right hw, max_eq_left hw] <;>
      constructor <;> nlinarith [sq_nonneg (w - u), sq_nonneg (u - 1), sq_nonneg (w - 1)]
  have hO : (fun w => max 0 (w - 1) ^ 2 / 2 - max 0 (u - 1) ^ 2 / 2 - (w - u) • max 0 (u - 1))
      =O[𝓝 u] fun w => (w - u) ^ 2 :=
    Asymptotics.IsBigO.of_bound 1 (Eventually.of_forall fun w => by
      rw [Real.norm_eq_abs, Real.norm_eq_abs, one_mul, abs_of_nonneg (sq_nonneg (w - u))]
      exact hb w)
  have hu : Tendsto (fun w : ℝ => w - u) (𝓝 u) (𝓝 0) := by
    simpa using (tendsto_id (x := 𝓝 u)).sub_const u
  exact hO.trans_isLittleO ((Asymptotics.isLittleO_pow_id one_lt_two).comp_tendsto hu)

/-- `L(x) = max(0, x_0 − 1)²/2` is continuously differentiable. -/
theorem contDiff_hinge_sq : ContDiff ℝ 1 (fun y : Fin 1 → ℝ => max 0 (y 0 - 1) ^ 2 / 2) := by
  have h : ContDiff ℝ 1 (fun w : ℝ => max 0 (w - 1) ^ 2 / 2) := by
    rw [contDiff_one_iff_deriv]
    refine ⟨fun u => (hasDerivAt_hinge_sq u).differentiableAt, ?_⟩
    rw [show deriv (fun w : ℝ => max 0 (w - 1) ^ 2 / 2) = fun u => max 0 (u - 1) from
      funext fun u => (hasDerivAt_hinge_sq u).deriv]
    exact continuous_const.max (continuous_id.sub continuous_const)
  exact h.comp (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 1 => ℝ) 0).contDiff

/-- The gradient of `L(x) = max(0, x_0 − 1)²/2` is `max(0, x_0 − 1)`. -/
theorem coordGrad_hinge_sq (z : Fin 1 → ℝ) :
    coordGrad (fun y : Fin 1 → ℝ => max 0 (y 0 - 1) ^ 2 / 2) z 0 = max 0 (z 0 - 1) := by
  have h : HasFDerivAt (fun y : Fin 1 → ℝ => max 0 (y 0 - 1) ^ 2 / 2)
      (max 0 (z 0 - 1) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 1 => ℝ) 0) z :=
    HasDerivAt.comp_hasFDerivAt (f := fun y : Fin 1 → ℝ => y 0) z (hasDerivAt_hinge_sq (z 0))
      (hasFDerivAt_apply 0 z)
  simp only [coordGrad, h.fderiv]
  simp

/-- Appendix B.3 for Algorithm 1 itself: with `β₁ = 1/4 > β₂ = 1/16`, `λ = 1`, constant
`η = 1/2`, `L(x) = max(0, x − 1)²/2` and `x_0 = 4`, AdamW from zero buffers converges to a point
with `‖x∞‖_∞ > 1/λ`, which is not a KKT point. -/
theorem adamW_limit_outside_ball :
    ∃ (x m v : ℕ → Fin 1 → ℝ) (xinf : Fin 1 → ℝ),
      ContDiff ℝ 1 (fun y : Fin 1 → ℝ => max 0 (y 0 - 1) ^ 2 / 2) ∧ x 0 = (fun _ => 4) ∧
      IsAdamW (fun y => max 0 (y 0 - 1) ^ 2 / 2) (1 / 4) (1 / 16) 1 (fun _ => 1 / 2) x m v ∧
      Tendsto x atTop (𝓝 xinf) ∧ 1 / 1 < ‖xinf‖ ∧
      ¬ IsKKT (fun y : Fin 1 → ℝ => max 0 (y 0 - 1) ^ 2 / 2) 1 xinf := by
  -- The first two steps, in closed form.
  obtain ⟨D1, hD1⟩ : ∃ D1 : ℝ, D1 = 9 / 4 / √(135 / 16) := ⟨_, rfl⟩
  have hD1pos : 0 < D1 := hD1 ▸ div_pos (by norm_num) (Real.sqrt_pos.2 (by norm_num))
  have hD1sq : D1 ^ 2 = 3 / 5 := by
    rw [hD1, div_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  have hD1lt : D1 < 1 := by nlinarith
  obtain ⟨X1, hX1⟩ : ∃ X1 : ℝ, X1 = 4 - 1 / 2 * D1 - 1 * (1 / 2) * 4 := ⟨_, rfl⟩
  obtain ⟨M2, hM2⟩ : ∃ M2 : ℝ, M2 = 1 / 4 * (9 / 4) + (1 - 1 / 4) * (X1 - 1) := ⟨_, rfl⟩
  obtain ⟨V2, hV2⟩ : ∃ V2 : ℝ, V2 = 1 / 16 * (135 / 16) + (1 - 1 / 16) * (X1 - 1) ^ 2 :=
    ⟨_, rfl⟩
  obtain ⟨D2, hD2⟩ : ∃ D2 : ℝ, D2 = M2 / √V2 := ⟨_, rfl⟩
  obtain ⟨X2, hX2⟩ : ∃ X2 : ℝ, X2 = X1 - 1 / 2 * D2 - 1 * (1 / 2) * X1 := ⟨_, rfl⟩
  have hM2pos : 0 < M2 := by rw [hM2, hX1]; nlinarith
  have hV2pos : 0 < V2 := by rw [hV2]; positivity
  have hD2gt : 1 < D2 := by
    rw [hD2, one_lt_div (Real.sqrt_pos.2 hV2pos), Real.sqrt_lt' hM2pos, hV2, hM2, hX1]
    nlinarith
  have hΔ (k : ℕ) : (1 / 4 : ℝ) ^ k * M2 / √(((1 / 4) ^ k) ^ 2 * V2) = D2 := by
    rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by positivity),
      mul_div_mul_left _ _ (by positivity), hD2]
  -- The run.
  obtain ⟨X, hX0, hX1', hXs⟩ : ∃ X : ℕ → ℝ, X 0 = 4 ∧ X 1 = X1 ∧
      ∀ t, X (t + 2) = -D2 + (X2 + D2) * (1 / 2) ^ t :=
    ⟨fun t => match t with | 0 => 4 | 1 => X1 | t + 2 => -D2 + (X2 + D2) * (1 / 2) ^ t,
      rfl, rfl, fun _ => rfl⟩
  obtain ⟨M, hM0, hM1, hMs⟩ : ∃ M : ℕ → ℝ, M 0 = 0 ∧ M 1 = 9 / 4 ∧
      ∀ t, M (t + 2) = (1 / 4) ^ t * M2 :=
    ⟨fun t => match t with | 0 => 0 | 1 => 9 / 4 | t + 2 => (1 / 4) ^ t * M2,
      rfl, rfl, fun _ => rfl⟩
  obtain ⟨V, hV0, hV1, hVs⟩ : ∃ V : ℕ → ℝ, V 0 = 0 ∧ V 1 = 135 / 16 ∧
      ∀ t, V (t + 2) = ((1 / 4) ^ t) ^ 2 * V2 :=
    ⟨fun t => match t with | 0 => 0 | 1 => 135 / 16 | t + 2 => ((1 / 4) ^ t) ^ 2 * V2,
      rfl, rfl, fun _ => rfl⟩
  have hXle (t : ℕ) : X (t + 2) ≤ 1 := by
    have hp : (1 / 2 : ℝ) ^ t ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    have hc : 0 ≤ X2 + D2 := by rw [hX2]; nlinarith
    rw [hXs]
    nlinarith
  refine ⟨fun t _ => X t, fun t _ => M t, fun t _ => V t, fun _ => -D2, contDiff_hinge_sq,
    funext fun _ => hX0, ⟨funext fun _ => hM0, funext fun _ => hV0, fun t => ?_⟩, ?_, ?_, ?_⟩
  · rcases t with _ | _ | t
    · refine ⟨?_, ?_, ?_⟩ <;> ext j <;> obtain rfl := Subsingleton.elim j 0 <;>
        simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, Pi.pow_apply, smul_eq_mul,
          coordGrad_hinge_sq, adamDirection, Nat.zero_add, Nat.sub_self, hX0, hM0, hM1, hV0, hV1]
      · norm_num
      · norm_num
      · rw [hX1', hX1, hD1]
    · have hg : max 0 (X1 - 1) = X1 - 1 := max_eq_right (by rw [hX1]; linarith)
      refine ⟨?_, ?_, ?_⟩ <;> ext j <;> obtain rfl := Subsingleton.elim j 0 <;>
        simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, Pi.pow_apply, smul_eq_mul,
          coordGrad_hinge_sq, adamDirection, Nat.add_sub_cancel, hX1', hM1, hV1, hg, hMs 0,
          hVs 0, hXs 0]
      · rw [pow_zero, one_mul, hM2]
      · rw [pow_zero, one_pow, one_mul, hV2]
      · rw [hΔ 0, hX2]
        ring
    · have hg : max 0 (X (t + 2) - 1) = 0 := max_eq_left (by linarith [hXle t])
      refine ⟨?_, ?_, ?_⟩ <;> ext j <;> obtain rfl := Subsingleton.elim j 0 <;>
        simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, Pi.pow_apply, smul_eq_mul,
          coordGrad_hinge_sq, adamDirection, Nat.add_sub_cancel, hg]
      · rw [show t + 1 + 1 + 1 = t + 1 + 2 from rfl, hMs, show t + 1 + 1 = t + 2 from rfl, hMs]
        ring
      · rw [show t + 1 + 1 + 1 = t + 1 + 2 from rfl, hVs, show t + 1 + 1 = t + 2 from rfl, hVs]
        ring
      · rw [show t + 1 + 1 + 1 = t + 1 + 2 from rfl, hMs, hVs, hΔ, hXs,
          show t + 1 + 1 = t + 2 from rfl, hXs]
        ring
  · refine tendsto_pi_nhds.2 fun _ => (tendsto_add_atTop_iff_nat 2).1 ?_
    have h := ((tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 1 / 2)
      (by norm_num)).const_mul (X2 + D2)).const_add (-D2)
    rw [mul_zero, add_zero] at h
    exact h.congr fun t => (hXs t).symm
  · rw [pi_norm_const, norm_neg, Real.norm_eq_abs, abs_of_pos (by linarith)]
    linarith
  · rintro ⟨_, _, hle, _⟩
    rw [pi_norm_const, norm_neg, Real.norm_eq_abs, abs_of_pos (by linarith)] at hle
    linarith

end Transformer.AdamWImplicitBias
