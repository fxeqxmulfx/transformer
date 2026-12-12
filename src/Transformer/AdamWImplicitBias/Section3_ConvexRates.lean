module

public import Transformer.AdamWImplicitBias.Section3_ConvexSetting
public import Transformer.AdamWImplicitBias.Section3_RunBounds

/-!
# §3.1 Convergence rates in the convex setting

Xie and Li, arXiv:2404.04454, §3.1, with the proofs of Appendix A.2. The loss is convex with an
`H`-lipschitz gradient: `0 < H`, `L` differentiable and `‖∇L(x) − ∇L(y)‖_* ≤ H ‖x − y‖`. The
weight decay `λ` is positive and the learning rates are nonnegative, as the source assumes
without stating.

* Theorem 3.4 (`tendsto_loss_nsdwd`): with `η_t → 0` and `∑ η_t = ∞`, `L(x_t) → L(x*)`. The
  source applies Lemma A.1 to `L(x_t) − L(x*)`, which can be negative outside the ball, where
  the lemma fails; the proof here takes the upper limit from its upper half and the lower limit
  from `Section3_RunBounds`.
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
  have hΔ (t : ℕ) : ‖Δ (t + 1)‖ ≤ 1 := (hrun t).1.1
  have hx (t : ℕ) := (hrun t).2
  obtain ⟨M, hM, hxM⟩ := exists_norm_le_of_run hdecay hη hη0 hΔ hx
  set G0 := ‖fderiv ℝ L 0‖ + H / decay
  have hG0 : 0 ≤ G0 := by positivity
  have hlow (t : ℕ) := sub_ge_of_minimizer hconv hdiff hlip hdecay hmin (x t)
  have hη' : Tendsto (fun t => decay * η t) atTop (𝓝 0) := by
    simpa using hη0.const_mul decay
  have hsum' : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, decay * η t) atTop atTop := by
    simpa [Finset.mul_sum] using hsum.const_mul_atTop hdecay
  -- `L(x_t) − L(x*)` is eventually below every `ε > 0`, by Lemmas 3.3 and A.1.
  have hupper (ε : ℝ) (hε : 0 < ε) : ∀ᶠ t in atTop, L (x t) - L xstar ≤ ε := by
    set C := H / 2 * (1 + decay * M) ^ 2 / decay ^ 2
    refine eventually_le_of_rate (a := fun t => L (x t) - L xstar) (C := C)
      (fun t => mul_nonneg hdecay.le (hη t)) hη' hsum' ⟨-(G0 * M), ?_⟩
      (Eventually.of_forall fun t => ?_) hε
    · rintro _ ⟨t, rfl⟩
      have h2 : max (‖x t‖ - 1 / decay) 0 ≤ M :=
        max_le (by linarith [hxM t, one_div_pos.2 hdecay]) (by linarith [one_div_pos.2 hdecay])
      nlinarith [hlow t, mul_le_mul_of_nonneg_left h2 hG0]
    · have h := loss_sub_le_of_step hconv hdiff hH hlip hdecay (hη t) hstar (hrun t).1
      rw [← hx t] at h
      have hK : (1 + decay * ‖x t‖) ^ 2 ≤ (1 + decay * M) ^ 2 :=
        pow_le_pow_left₀ (by positivity) (by nlinarith [hxM t]) 2
      have hC : C * (decay * η (t + 1)) ^ 2 = H / 2 * η (t + 1) ^ 2 * (1 + decay * M) ^ 2 := by
        simp only [C]
        field_simp
      rw [hC]
      nlinarith [mul_le_mul_of_nonneg_left hK (by positivity : 0 ≤ H / 2 * η (t + 1) ^ 2)]
  -- `L(x_t) − L(x*)` is eventually above every `−δ < 0`, as `x_t` approaches the ball.
  have hlower (δ : ℝ) (hδ : 0 < δ) : ∀ᶠ t in atTop, -δ ≤ L (x t) - L xstar := by
    filter_upwards [tendsto_excess_of_run hdecay hη hη0 hsum hΔ hx
      (by positivity : 0 < δ / (G0 + 1))] with t ht
    have h1 : G0 * max (‖x t‖ - 1 / decay) 0 ≤ (G0 + 1) * (δ / (G0 + 1)) :=
      mul_le_mul (by linarith) ht (le_max_right _ _) (by positivity)
    have h2 : (G0 + 1) * (δ / (G0 + 1)) = δ := by field_simp
    linarith [hlow t]
  refine tendsto_order.2 ⟨fun b hb => ?_, fun b hb => ?_⟩
  · filter_upwards [hlower ((L xstar - b) / 2) (by linarith)] with t ht
    linarith
  · filter_upwards [hupper ((b - L xstar) / 2) (by linarith)] with t ht
    linarith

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
  set η : ℕ → ℝ := fun t => 2 / (decay * (t + 1)) with hηdef
  set B := max ‖x 0‖ (1 / decay)
  have hdB : 1 ≤ decay * B := by
    have := le_max_right ‖x 0‖ (1 / decay)
    rw [div_le_iff₀ hdecay] at this
    linarith
  have hdη (t : ℕ) : decay * η (t + 1) = 2 / ((t : ℝ) + 2) := by
    simp only [hηdef]
    push_cast
    field_simp
    ring
  have hη0 (t : ℕ) : 0 ≤ η (t + 1) := by
    simp only [hηdef]
    positivity
  have hr (t : ℕ) : 0 ≤ 1 - decay * η (t + 1) := by
    rw [hdη, sub_nonneg, div_le_one (by positivity)]
    linarith [(Nat.cast_nonneg t : (0 : ℝ) ≤ t)]
  -- Every iterate lies in the ball of radius `B`.
  have hxB (t : ℕ) : ‖x t‖ ≤ B := by
    induction t with
    | zero => exact le_max_left _ _
    | succ t ih =>
      obtain ⟨hΔ, hx⟩ := hrun t
      rw [hx]
      calc _ ≤ ‖(1 - decay * η (t + 1)) • x t‖ + ‖η (t + 1) • Δ (t + 1)‖ := norm_sub_le _ _
        _ = (1 - decay * η (t + 1)) * ‖x t‖ + η (t + 1) * ‖Δ (t + 1)‖ := by
          rw [norm_smul, norm_smul, Real.norm_of_nonneg (hr t), Real.norm_of_nonneg (hη0 t)]
        _ ≤ B := by
          nlinarith [mul_le_mul_of_nonneg_left ih (hr t),
            mul_le_mul_of_nonneg_left hΔ.1 (hη0 t), mul_le_mul_of_nonneg_left hdB (hη0 t)]
  set K := (1 + decay * B) ^ 2
  have hstep (t : ℕ) : L (x (t + 1)) - L xstar ≤
      (1 - decay * η (t + 1)) * (L (x t) - L xstar) + H / 2 * η (t + 1) ^ 2 * K := by
    obtain ⟨hΔ, hx⟩ := hrun t
    have h := loss_sub_le_of_step hconv hdiff hH hlip hdecay (hη0 t) hstar hΔ
    rw [← hx] at h
    have hK : (1 + decay * ‖x t‖) ^ 2 ≤ K :=
      pow_le_pow_left₀ (by positivity) (by nlinarith [hxB t]) 2
    nlinarith [mul_le_mul_of_nonneg_left hK (by positivity : 0 ≤ H / 2 * η (t + 1) ^ 2)]
  set c := H * K / decay ^ 2
  have hc : 0 ≤ c := by positivity
  have hq (t : ℕ) : H / 2 * η (t + 1) ^ 2 * K = 2 * c / ((t : ℝ) + 2) ^ 2 := by
    simp only [hηdef, c]
    push_cast
    field_simp
    ring
  have htarget (t : ℕ) : harmonicRateBound H decay B t = 2 * c / ((t : ℝ) + 2) := by
    simp only [harmonicRateBound, c, K]
    field_simp
  rw [htarget]
  induction t, ht using Nat.le_induction with
  | base =>
    have h := hstep 0
    rw [hq, hdη] at h
    norm_num at h ⊢
    linarith
  | succ t ht ih =>
    have h := hstep t
    rw [hq, hdη] at h
    have hts : (1 : ℝ) ≤ t := by exact_mod_cast ht
    have hcoef : 0 ≤ 1 - 2 / ((t : ℝ) + 2) := by
      rw [sub_nonneg, div_le_one (by positivity)]
      linarith
    have h2 := mul_le_mul_of_nonneg_left ih hcoef
    have h3 : (1 - 2 / ((t : ℝ) + 2)) * (2 * c / ((t : ℝ) + 2)) + 2 * c / ((t : ℝ) + 2) ^ 2 ≤
        2 * c / (((t + 1 : ℕ) : ℝ) + 2) := by
      push_cast
      rw [show (1 - 2 / ((t : ℝ) + 2)) * (2 * c / ((t : ℝ) + 2)) + 2 * c / ((t : ℝ) + 2) ^ 2 =
          2 * c * (t + 1) / ((t : ℝ) + 2) ^ 2 by field_simp; ring,
        div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    linarith

example :=
  loss_sub_le_harmonic (E := ℝ) (H := 1) (decay := 1) (x := fun _ => 0) (Δ := fun _ => 0)
    (xstar := 0) (convexOn_const 0 convex_univ) (differentiable_const 0) one_pos
    (fun _ _ => by simp) one_pos (isNSDWD_const 0 1 _) (by simp) le_rfl

end Transformer.AdamWImplicitBias
