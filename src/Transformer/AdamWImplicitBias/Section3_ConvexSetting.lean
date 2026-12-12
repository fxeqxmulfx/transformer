module

public import Transformer.AdamWImplicitBias.Section2_Preliminaries
public import Transformer.AdamWImplicitBias.SectionA_RateLemma
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Analysis.Convex.Function

/-!
# §3.1 The convex setting: normalized steepest descent with weight decay is Frank–Wolfe

Xie and Li, arXiv:2404.04454, §3.1, with the proof of Appendix A.2.

Throughout, the weight decay `λ` (`decay`) is positive and the learning rates are nonnegative,
as the source assumes without stating; `1/λ` is the radius of the norm ball.

* Lemma 3.1 (`norm_sub_le_of_bounded_updates`): every run with `‖Δ_t‖ ≤ 1` and `λη_t < 1`
  enters the ball `‖x‖ ≤ 1/λ` at an exponential rate in `λ ∑ η_t`.
* Theorem 3.2 (`nsdwd_step_eq_frankWolfe_step`): a step of eq. (1) is a Frank–Wolfe step over
  the ball with `γ_t = λη_t`. The next iterates agree for every `x_{t−1}` and `η_t`; the
  source's `‖x_{t−1}‖ ≤ 1/λ` and `η_t < 1/λ` only keep the Frank–Wolfe iterate in the ball,
  with `γ_t ∈ [0, 1)`, and are not hypotheses here.

Lemma 3.3 is in `Section3_DescentLemma`, Theorems 3.4 and 3.5 in `Section3_ConvexRates`.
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

end Transformer.AdamWImplicitBias
