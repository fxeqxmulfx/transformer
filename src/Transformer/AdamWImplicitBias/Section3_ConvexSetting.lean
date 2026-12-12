module

public import Transformer.AdamWImplicitBias.Section2_Preliminaries
public import Transformer.AdamWImplicitBias.SectionA_RateLemma
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Analysis.Convex.Function

/-!
# §3.1 The convex setting: normalized steepest descent with weight decay is Frank–Wolfe

Xie and Li, arXiv:2404.04454, §3.1, with the proofs of Appendices A.1 and A.2.

Throughout, the weight decay `λ` (`decay`) is positive and the learning rates are nonnegative,
as the source assumes without stating; `1/λ` is the radius of the norm ball. "`L` has an
`H`-lipschitz gradient" (§2) is `0 < H`, `L` differentiable and
`‖∇L(x) − ∇L(y)‖_* ≤ H ‖x − y‖`.

* Lemma 3.1 (`norm_sub_le_of_bounded_updates`): every run with `‖Δ_t‖ ≤ 1` and `λη_t < 1`
  enters the ball `‖x‖ ≤ 1/λ` at an exponential rate in `λ ∑ η_t`.
* Theorem 3.2 (`nsdwd_step_eq_frankWolfe_step`): a step of eq. (1) is a Frank–Wolfe step over
  the ball with `γ_t = λη_t`. The next iterates agree for every `x_{t−1}` and `η_t`; the
  source's `‖x_{t−1}‖ ≤ 1/λ` and `η_t < 1/λ` only keep the Frank–Wolfe iterate in the ball,
  with `γ_t ∈ [0, 1)`, and are not hypotheses here.
* Lemma 3.3 (`loss_sub_le_of_step`): the descent lemma. The source's `x*` is the constrained
  minimizer; its proof uses only `‖x*‖ ≤ 1/λ` (written `‖x*‖ ≤ 1` there), which is all that is
  assumed here.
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

/-- Lemma 3.1: for learning rates with `λη_t < 1` and updates with `‖Δ_t‖ ≤ 1`, not necessarily
steepest, `‖x_t‖ − 1/λ ≤ max(exp(−λ ∑_{i=1}^t η_i)(‖x_0‖ − 1/λ), 0)`. -/
theorem norm_sub_le_of_bounded_updates {decay : ℝ} {η : ℕ → ℝ} {x Δ : ℕ → E}
    (hdecay : 0 < decay) (hη : ∀ t, 0 ≤ η (t + 1)) (hηd : ∀ t, decay * η (t + 1) < 1)
    (hΔ : ∀ t, ‖Δ (t + 1)‖ ≤ 1)
    (hx : ∀ t, x (t + 1) = (1 - decay * η (t + 1)) • x t - η (t + 1) • Δ (t + 1)) (t : ℕ) :
    ‖x t‖ - 1 / decay ≤
      max (Real.exp (-decay * ∑ i ∈ Finset.Icc 1 t, η i) * (‖x 0‖ - 1 / decay)) 0 := by
  -- One step contracts `‖x‖ − 1/λ` by `1 − λη ≤ exp(−λη)`.
  have hstep (t : ℕ) :
      ‖x (t + 1)‖ - 1 / decay ≤ (1 - decay * η (t + 1)) * (‖x t‖ - 1 / decay) := by
    have hr : 0 ≤ 1 - decay * η (t + 1) := by linarith [hηd t]
    have h1 : ‖x (t + 1)‖ ≤ (1 - decay * η (t + 1)) * ‖x t‖ + η (t + 1) := by
      rw [hx t]
      calc _ ≤ ‖(1 - decay * η (t + 1)) • x t‖ + ‖η (t + 1) • Δ (t + 1)‖ := norm_sub_le _ _
        _ = (1 - decay * η (t + 1)) * ‖x t‖ + η (t + 1) * ‖Δ (t + 1)‖ := by
          rw [norm_smul, norm_smul, Real.norm_of_nonneg hr, Real.norm_of_nonneg (hη t)]
        _ ≤ _ := by nlinarith [hΔ t, hη t]
    have : (1 - decay * η (t + 1)) * (‖x t‖ - 1 / decay) =
        (1 - decay * η (t + 1)) * ‖x t‖ + η (t + 1) - 1 / decay := by
      field_simp
      ring
    linarith
  induction t with
  | zero => simp
  | succ t ih =>
    rw [Finset.sum_Icc_succ_top (by omega)]
    set S := ∑ i ∈ Finset.Icc 1 t, η i
    have hr : 0 ≤ 1 - decay * η (t + 1) := by linarith [hηd t]
    rcases le_or_gt (‖x t‖ - 1 / decay) 0 with hneg | hpos
    · exact le_max_of_le_right (by nlinarith [hstep t, mul_nonneg hr (neg_nonneg.2 hneg)])
    · have he : ‖x t‖ - 1 / decay ≤ Real.exp (-decay * S) * (‖x 0‖ - 1 / decay) := by
        rcases le_max_iff.1 ih with h | h
        · exact h
        · linarith
      refine le_max_of_le_left ?_
      calc ‖x (t + 1)‖ - 1 / decay ≤ (1 - decay * η (t + 1)) * (‖x t‖ - 1 / decay) := hstep t
        _ ≤ Real.exp (-(decay * η (t + 1))) * (‖x t‖ - 1 / decay) :=
          mul_le_mul_of_nonneg_right
            (by linarith [Real.add_one_le_exp (-(decay * η (t + 1)))]) hpos.le
        _ ≤ Real.exp (-(decay * η (t + 1))) * (Real.exp (-decay * S) * (‖x 0‖ - 1 / decay)) :=
          mul_le_mul_of_nonneg_left he (Real.exp_pos _).le
        _ = Real.exp (-decay * (S + η (t + 1))) * (‖x 0‖ - 1 / decay) := by
          rw [show -decay * (S + η (t + 1)) = -(decay * η (t + 1)) + -decay * S by ring,
            Real.exp_add]
          ring

example (t : ℕ) :=
  norm_sub_le_of_bounded_updates (η := fun _ => 0) (x := fun _ => (0 : ℝ)) (Δ := fun _ => 0)
    one_pos (fun _ => le_rfl) (fun _ => by norm_num) (fun _ => by simp) (fun _ => by simp) t

/-- Algorithm 2, Frank–Wolfe over the ball `X = {‖y‖ ≤ r}`: `y ∈ argmin_{y ∈ X} ⟨G, y⟩`. -/
def IsBallMinimizer (G : StrongDual ℝ E) (r : ℝ) (y : E) : Prop :=
  ‖y‖ ≤ r ∧ ∀ y', ‖y'‖ ≤ r → G y ≤ G y'

/-- Theorem 3.2: a step of eq. (1) from `x` with learning rate `η` and a Frank–Wolfe step over
the ball of radius `1/λ` with step size `γ = ηλ` have the same next iterates. -/
theorem nsdwd_step_eq_frankWolfe_step {decay : ℝ} (hdecay : 0 < decay) (G : StrongDual ℝ E)
    (x : E) (η : ℝ) :
    {x' | ∃ Δ, IsNormalizedStep G Δ ∧ x' = (1 - decay * η) • x - η • Δ} =
      {x' | ∃ y, IsBallMinimizer G (1 / decay) y ∧
        x' = (1 - η * decay) • x + (η * decay) • y} := by
  have key (y : E) : IsBallMinimizer G (1 / decay) y ↔ IsNormalizedStep G (-decay • y) := by
    have hd : decay ≠ 0 := hdecay.ne'
    have hn (z : E) : ‖-decay • z‖ ≤ 1 ↔ ‖z‖ ≤ 1 / decay := by
      rw [norm_smul, norm_neg, Real.norm_eq_abs, abs_of_pos hdecay, le_div_iff₀ hdecay, mul_comm]
    constructor
    · rintro ⟨hy, hmin⟩
      refine ⟨(hn y).2 hy, fun Δ' hΔ' => ?_⟩
      have h1 := hmin (-decay⁻¹ • Δ')
        (by rw [← hn, smul_smul, neg_mul_neg, mul_inv_cancel₀ hd, one_smul]; exact hΔ')
      rw [map_smul, smul_eq_mul] at h1
      rw [map_smul, smul_eq_mul]
      have h2 : decay * G y ≤ decay * (-decay⁻¹ * G Δ') :=
        mul_le_mul_of_nonneg_left h1 hdecay.le
      rw [← mul_assoc, mul_neg, mul_inv_cancel₀ hd] at h2
      linarith
    · rintro ⟨hy, hmax⟩
      refine ⟨(hn y).1 hy, fun y' hy' => ?_⟩
      have h1 := hmax (-decay • y') ((hn y').2 hy')
      rw [map_smul, map_smul, smul_eq_mul, smul_eq_mul] at h1
      nlinarith
  ext x'
  constructor
  · rintro ⟨Δ, hΔ, rfl⟩
    refine ⟨-decay⁻¹ • Δ, (key _).2 (by
      rwa [smul_smul, neg_mul_neg, mul_inv_cancel₀ hdecay.ne', one_smul]), ?_⟩
    rw [smul_smul, show η * decay * -decay⁻¹ = -η by field_simp, mul_comm η decay, neg_smul,
      sub_eq_add_neg]
  · rintro ⟨y, hy, rfl⟩
    exact ⟨-decay • y, (key y).1 hy, by
      rw [neg_smul, smul_neg, sub_neg_eq_add, smul_smul, mul_comm η decay]⟩

example :=
  nsdwd_step_eq_frankWolfe_step one_pos (0 : StrongDual ℝ ℝ) (0 : ℝ) 1

/-- Lemma 3.3, the descent lemma: for a convex `L` with `H`-lipschitz gradient, a step of
eq. (1) has
`L(x_t) − L(x*) ≤ (1 − λη_t)(L(x_{t−1}) − L(x*)) + (H/2) η_t² (1 + λ‖x_{t−1}‖)²`. -/
theorem loss_sub_le_of_step {L : E → ℝ} {H decay η : ℝ} {x xstar Δ : E}
    (hconv : ConvexOn ℝ Set.univ L) (hdiff : Differentiable ℝ L) (hH : 0 < H)
    (hlip : ∀ y z, ‖fderiv ℝ L y - fderiv ℝ L z‖ ≤ H * ‖y - z‖) (hdecay : 0 < decay)
    (hη : 0 ≤ η) (hstar : ‖xstar‖ ≤ 1 / decay) (hΔ : IsNormalizedStep (fderiv ℝ L x) Δ) :
    L ((1 - decay * η) • x - η • Δ) - L xstar ≤
      (1 - decay * η) * (L x - L xstar) + H / 2 * η ^ 2 * (1 + decay * ‖x‖) ^ 2 := by
  sorry

example :=
  loss_sub_le_of_step (H := 1) (decay := 1) (η := 0) (x := (0 : ℝ)) (xstar := 0) (Δ := 0)
    (convexOn_const 0 convex_univ) (differentiable_const 0) one_pos
    (fun _ _ => by simp) one_pos le_rfl (by simp) (by simpa using isNormalizedStep_zero)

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
