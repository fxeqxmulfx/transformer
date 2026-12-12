module

public import Mathlib.Analysis.Normed.Module.HahnBanach
public import Mathlib.Analysis.Normed.Module.DoubleDual
public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Tactic

/-!
# §2 Preliminaries: subgradients and normalized steepest descent

Xie and Li, *Implicit Bias of AdamW: ℓ∞-Norm Constrained Optimization*, arXiv:2404.04454, §2.

The source works in `ℝ^d` with a general norm and pairs a gradient with a vector by the inner
product, measuring gradients in the dual norm. Here the space is any real normed space `E`: the
gradient of `L` at `x` is `fderiv ℝ L x : StrongDual ℝ E`, its pairing with `v` is
`fderiv ℝ L x v`, and the dual norm `‖·‖_*` is the operator norm.

* Lemma 2.1 is false at `x = 0` (`not_norm_subgradient_eq`). It holds at `x ≠ 0`
  (`isSubgradient_norm_iff_of_ne_zero`), and at every `x` with `‖Δ‖_* ≤ 1` in place of
  `‖Δ‖_* = 1` (`isSubgradient_norm_iff`).
* A steepest descent direction `v` has `⟨v, ∇L(x)⟩ = −‖∇L(x)‖_*`
  (`IsSteepestDescentDir.apply_eq`).
* Eq. (1), normalized steepest descent with decoupled weight decay, is `IsNSDWD`.
-/

@[expose] public section

noncomputable section

open scoped BigOperators

namespace Transformer.AdamWImplicitBias

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- §2, *Notations*: `g` is a subgradient of `f` at `x`, `f y ≥ f x + ⟨y − x, g⟩` for every
`y`. -/
def IsSubgradient (f : E → ℝ) (x : E) (g : StrongDual ℝ E) : Prop :=
  ∀ y, f x + g (y - x) ≤ f y

/-- Lemma 2.1, corrected: `∂‖x‖ = {Δ | ‖Δ‖_* ≤ 1, ⟨Δ, x⟩ = ‖x‖}` at every `x`. The source
writes `‖Δ‖_* = 1`, which fails at `x = 0` (`not_norm_subgradient_eq`). -/
theorem isSubgradient_norm_iff (x : E) (Δ : StrongDual ℝ E) :
    IsSubgradient (fun y => ‖y‖) x Δ ↔ ‖Δ‖ ≤ 1 ∧ Δ x = ‖x‖ := by
  constructor
  · intro h
    have h0 := h 0
    have h2 := h ((2 : ℝ) • x)
    simp only [zero_sub, map_neg, norm_zero, two_smul, add_sub_cancel_right] at h0 h2
    have hx : Δ x = ‖x‖ := by
      have : ‖x + x‖ ≤ 2 * ‖x‖ := by linarith [norm_add_le x x]
      linarith
    refine ⟨ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun y => ?_, hx⟩
    have hy := h y
    have hny := h (-y)
    simp only [map_sub, map_neg, norm_neg, hx] at hy hny
    rw [Real.norm_eq_abs, one_mul, abs_le]
    constructor <;> linarith
  · rintro ⟨hn, hx⟩ y
    have hy : Δ y ≤ ‖y‖ :=
      (le_abs_self _).trans ((Δ.le_opNorm y).trans (by nlinarith [norm_nonneg y]))
    simp only [map_sub, hx]
    linarith

/-- Lemma 2.1 as stated, at `x ≠ 0`: `∂‖x‖ = {Δ | ‖Δ‖_* = 1, ⟨Δ, x⟩ = ‖x‖}`. -/
theorem isSubgradient_norm_iff_of_ne_zero {x : E} (hx : x ≠ 0) (Δ : StrongDual ℝ E) :
    IsSubgradient (fun y => ‖y‖) x Δ ↔ ‖Δ‖ = 1 ∧ Δ x = ‖x‖ := by
  rw [isSubgradient_norm_iff]
  refine ⟨fun ⟨hn, hΔ⟩ => ⟨le_antisymm hn ?_, hΔ⟩, fun ⟨hn, hΔ⟩ => ⟨hn.le, hΔ⟩⟩
  have hpos : 0 < ‖x‖ := norm_pos_iff.2 hx
  have := (le_abs_self _).trans (Δ.le_opNorm x)
  rw [hΔ] at this
  nlinarith

example : IsSubgradient (fun y : ℝ => ‖y‖) 1 (ContinuousLinearMap.id ℝ ℝ) :=
  (isSubgradient_norm_iff_of_ne_zero one_ne_zero _).2 ⟨ContinuousLinearMap.norm_id, by simp⟩

/-- Lemma 2.1 as stated, `∂‖x‖ = {Δ | ‖Δ‖_* = 1, ⟨Δ, x⟩ = ‖x‖}` for every `x`, is false: on `ℝ`
the zero functional is a subgradient of `|·|` at `0`, of dual norm `0`. -/
theorem not_norm_subgradient_eq :
    ¬ ∀ (x : ℝ) (Δ : StrongDual ℝ ℝ),
      (IsSubgradient (fun y => ‖y‖) x Δ ↔ ‖Δ‖ = 1 ∧ Δ x = ‖x‖) := by
  intro h
  have := (h 0 0).1 ((isSubgradient_norm_iff 0 0).2 ⟨by simp, by simp⟩)
  simp at this

/-- A functional exceeds every `r < ‖G‖_*` at some point of the open unit ball, with either
sign. -/
theorem exists_lt_apply (G : StrongDual ℝ E) {r : ℝ} (hr : r < ‖G‖) :
    ∃ u : E, ‖u‖ < 1 ∧ r < G u := by
  obtain ⟨y, hy, hry⟩ := G.exists_lt_apply_of_lt_opNorm hr
  rw [Real.norm_eq_abs] at hry
  rcases abs_cases (G y) with ⟨hG, -⟩ | ⟨hG, -⟩
  · exact ⟨y, hy, hG ▸ hry⟩
  · exact ⟨-y, by rwa [norm_neg], by rw [map_neg, ← hG]; exact hry⟩

/-- §2, *Steepest Descent*: `v` is a steepest descent direction for the gradient `G`: `‖v‖ = 1`
and `⟨v, G⟩` is least over the unit ball. -/
def IsSteepestDescentDir (G : StrongDual ℝ E) (v : E) : Prop :=
  ‖v‖ = 1 ∧ ∀ v', ‖v'‖ ≤ 1 → G v ≤ G v'

/-- §2: every steepest descent direction has `⟨v, G⟩ = −‖G‖_*`. -/
theorem IsSteepestDescentDir.apply_eq {G : StrongDual ℝ E} {v : E}
    (h : IsSteepestDescentDir G v) : G v = -‖G‖ := by
  refine le_antisymm (le_of_not_gt fun hlt => ?_) ?_
  · obtain ⟨u, hu, hru⟩ := exists_lt_apply G (show -G v < ‖G‖ by linarith)
    have := h.2 (-u) (by rw [norm_neg]; exact hu.le)
    rw [map_neg] at this
    linarith
  · have := (neg_abs_le (G v)).trans' (neg_le_neg ((G.le_opNorm v).trans_eq (by rw [h.1, mul_one])))
    exact this

/-- Eq. (1): `Δ ∈ argmax_{‖Δ‖≤1} ⟨G, Δ⟩`, the update of normalized steepest descent. -/
def IsNormalizedStep (G : StrongDual ℝ E) (Δ : E) : Prop :=
  ‖Δ‖ ≤ 1 ∧ ∀ Δ', ‖Δ'‖ ≤ 1 → G Δ' ≤ G Δ

/-- A normalized step attains the dual norm, `⟨G, Δ⟩ = ‖G‖_*`. -/
theorem IsNormalizedStep.apply_eq {G : StrongDual ℝ E} {Δ : E} (h : IsNormalizedStep G Δ) :
    G Δ = ‖G‖ := by
  refine le_antisymm ((le_abs_self _).trans ((G.le_opNorm Δ).trans ?_))
    (le_of_not_gt fun hlt => ?_)
  · nlinarith [h.1, norm_nonneg G]
  · obtain ⟨u, hu, hru⟩ := exists_lt_apply G hlt
    linarith [h.2 u hu.le]

theorem isNormalizedStep_zero : IsNormalizedStep (0 : StrongDual ℝ E) 0 :=
  ⟨by simp, fun _ _ => by simp⟩

/-- Eq. (1), normalized steepest descent with decoupled weight decay `decay` (the source's `λ`)
and learning rates `η`: `x_t = (1 − λ η_t) x_{t−1} − η_t Δ_t` with
`Δ_t ∈ argmax_{‖Δ‖≤1} ⟨∇L(x_{t−1}), Δ⟩`. Indices follow the source: `η t` and `Δ t` enter
from `t = 1`. -/
def IsNSDWD (L : E → ℝ) (decay : ℝ) (η : ℕ → ℝ) (x Δ : ℕ → E) : Prop :=
  ∀ t, IsNormalizedStep (fderiv ℝ L (x t)) (Δ (t + 1)) ∧
    x (t + 1) = (1 - decay * η (t + 1)) • x t - η (t + 1) • Δ (t + 1)

/-- On a constant loss the run from `0` with zero updates stays at `0`. -/
theorem isNSDWD_const (c decay : ℝ) (η : ℕ → ℝ) :
    IsNSDWD (fun _ : E => c) decay η (fun _ => 0) (fun _ => 0) :=
  fun _ => ⟨by simpa using isNormalizedStep_zero, by simp⟩

example : ∃ u : ℝ, ‖u‖ < 1 ∧ 0 < ContinuousLinearMap.id ℝ ℝ u :=
  exists_lt_apply _ (by simp)

example : ContinuousLinearMap.id ℝ ℝ (-1) = -‖ContinuousLinearMap.id ℝ ℝ‖ :=
  IsSteepestDescentDir.apply_eq ⟨by norm_num, fun v' hv' => by
    rw [Real.norm_eq_abs] at hv'; simpa using (abs_le.1 hv').1⟩

example : ContinuousLinearMap.id ℝ ℝ 1 = ‖ContinuousLinearMap.id ℝ ℝ‖ :=
  IsNormalizedStep.apply_eq ⟨by norm_num, fun Δ' hΔ' => by
    rw [Real.norm_eq_abs] at hΔ'; simpa using (abs_le.1 hΔ').2⟩

end Transformer.AdamWImplicitBias
