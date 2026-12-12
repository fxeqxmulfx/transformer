module

public import Transformer.AdamWImplicitBias.Section4_IterateBound

/-!
# §4 The limit of AdamW

Xie and Li, arXiv:2404.04454, §4, Lemma 4.1, with the proof of Appendix B.2.

Lemma 4.1 (`adamW_limit`) is the analogue of Lemma 3.9 for AdamW under the `ℓ∞` norm, with
`Δ_t = m_t/√v_t`: if a run of Algorithm 1 with non-increasing learning rates of divergent sum and
`β₁ ≤ β₂` converges to `x∞`, then the `η`-weighted averages of `Δ_t` converge to `Δ∞ = −λx∞`,
`⟨∇L(x∞), Δ∞⟩ = ‖∇L(x∞)‖₁` and `‖Δ∞‖_∞ ≤ 1`.

The source assumes `L` continuously differentiable (Theorem 1.1) and `β₂ < 1`; `0 ≤ β₁` is
Algorithm 1's `β₁ > 0`, relaxed. Non-increasing rates of divergent sum are nonnegative, so the
source's implicit `η_t ≥ 0` follows. The source's schedule `{η_t}_{t=0}^∞` is non-increasing
from `t = 0`; `η_0` never enters Algorithm 1, and here the schedule need only be non-increasing
from `t = 1`. That the condition `β₁ ≤ β₂` cannot be dropped is
`adamW_limit_outside_ball` (Appendix B.3).
-/

@[expose] public section

noncomputable section

open Filter Finset Topology

namespace Transformer.AdamWImplicitBias

variable {d : ℕ}

/-- Lemma 4.1: if a run of AdamW on a continuously differentiable `L`, with `0 ≤ β₁ ≤ β₂ < 1`
and non-increasing learning rates of divergent sum, converges to `x∞`, then
1. `Δ∞ = lim_T ∑_{t=1}^T η_tΔ_t / ∑_{t=1}^T η_t` exists and equals `−λx∞`;
2. `⟨∇L(x∞), Δ∞⟩ = ‖∇L(x∞)‖₁`;
3. `‖Δ∞‖_∞ ≤ 1`. -/
theorem adamW_limit {L : (Fin d → ℝ) → ℝ} {β₁ β₂ decay : ℝ} {η : ℕ → ℝ}
    {x m v : ℕ → Fin d → ℝ} {xinf : Fin d → ℝ} (hL : ContDiff ℝ 1 L) (hβ₁ : 0 ≤ β₁)
    (hβ : β₁ ≤ β₂) (hβ₂ : β₂ < 1) (hmono : ∀ t, η (t + 2) ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Icc 1 T, η t) atTop atTop)
    (hrun : IsAdamW L β₁ β₂ decay η x m v) (hlim : Tendsto x atTop (𝓝 xinf)) :
    Tendsto (weightedAverage η fun t => adamDirection (m t) (v t)) atTop
        (𝓝 (-decay • xinf)) ∧
      fderiv ℝ L xinf (-decay • xinf) = ∑ j, |fderiv ℝ L xinf (Pi.single j 1)| ∧
      ‖-decay • xinf‖ ≤ 1 := by
  sorry

example := adamW_limit (d := 2) (L := fun _ => 0) (β₁ := 1 / 2) (β₂ := 1 / 2) (decay := 1)
  (η := fun _ => 1) contDiff_const (by norm_num) le_rfl (by norm_num) (fun _ => le_rfl)
  (by simpa using tendsto_natCast_atTop_atTop) (isAdamW_const 0 _ _ 1 _) tendsto_const_nhds

/-- A non-increasing schedule whose partial sums diverge is nonnegative from `t = 1` on. -/
theorem nonneg_of_antitone_of_tendsto {η : ℕ → ℝ} (hmono : ∀ t, η (t + 2) ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Icc 1 T, η t) atTop atTop) (t : ℕ) : 0 ≤ η (t + 1) := by
  refine le_of_not_gt fun hneg => ?_
  have hle : ∀ s, η (t + 1 + s) ≤ η (t + 1) := by
    intro s
    induction s with
    | zero => simp
    | succ s ih =>
      have h := hmono (t + s)
      rw [show t + s + 2 = t + 1 + (s + 1) by omega, show t + s + 1 = t + 1 + s by omega] at h
      exact h.trans ih
  have hbound : ∀ s, ∑ i ∈ Icc 1 (t + 1 + s), η i ≤
      ∑ i ∈ Icc 1 (t + 1), η i + s * η (t + 1) := by
    intro s
    induction s with
    | zero => simp
    | succ s ih =>
      rw [← Nat.add_assoc, Finset.sum_Icc_succ_top (by omega), Nat.cast_succ]
      have := hle (s + 1)
      rw [← Nat.add_assoc] at this
      linarith
  obtain ⟨N, hN⟩ := (tendsto_atTop.1 hsum (∑ i ∈ Icc 1 (t + 1), η i)).exists_forall_of_atTop
  have h := hbound (N + 1)
  have h' := hN (t + 1 + (N + 1)) (by omega)
  have : ((N + 1 : ℕ) : ℝ) * η (t + 1) < 0 :=
    mul_neg_of_pos_of_neg (by positivity) hneg
  linarith

example := nonneg_of_antitone_of_tendsto (η := fun _ => 1) (fun _ => le_rfl)
  (by simpa using tendsto_natCast_atTop_atTop) 0

end Transformer.AdamWImplicitBias
