module

public import Transformer.AdamWImplicitBias.Section4_IterateBound
public import Transformer.AdamWImplicitBias.Section4_Restart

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

The proof follows Appendix B.2: part 1 as for Lemma 3.9 (`tendsto_weightedAverage_run`), part 2
from `m_t → ∇L(x∞)_j` and `v_t → ∇L(x∞)_j²` (`tendsto_ema`), part 3 on a coordinate with
`∇L(x∞)_j = 0` from Lemma 4.2 (`abs_le_one_of_tendsto_zero`). There the source applies Lemma 4.2
from `t = 0`, which needs `v_{1,j} > 0`; the proof restarts the coordinate where it first moves.
-/

@[expose] public section

noncomputable section

open Filter Finset Topology

namespace Transformer.AdamWImplicitBias

variable {d : ℕ}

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
  have hη := nonneg_of_antitone_of_tendsto hmono hsum
  obtain ⟨hm0, hv0, hrec⟩ := hrun
  have hβ₂0 : 0 ≤ β₂ := hβ₁.trans hβ
  have h1 : Tendsto (weightedAverage η fun t => adamDirection (m t) (v t)) atTop
      (𝓝 (-decay • xinf)) :=
    tendsto_weightedAverage_run hη hsum
      (fun t => by rw [(hrec t).2.2, sub_smul, one_smul, sub_right_comm]) hlim
  set G := fderiv ℝ L xinf
  have hgrad (j : Fin d) :
      Tendsto (fun t => coordGrad L (x (t - 1)) j) atTop (𝓝 (G (Pi.single j 1))) :=
    (((hL.continuous_fderiv one_ne_zero).clm_apply continuous_const).tendsto xinf).comp
      (hlim.comp (tendsto_sub_atTop_nat 1))
  have hm' (j : Fin d) (t : ℕ) : m (t + 1) j = β₁ * m t j +
      (1 - β₁) * (fun t => coordGrad L (x (t - 1)) j) (t + 1) := by
    simpa using congr_fun (hrec t).1 j
  have hv' (j : Fin d) (t : ℕ) : v (t + 1) j = β₂ * v t j +
      (1 - β₂) * (fun t => coordGrad L (x (t - 1)) j) (t + 1) ^ 2 := by
    simpa using congr_fun (hrec t).2.1 j
  have hvlim (j : Fin d) : Tendsto (fun t => v t j) atTop (𝓝 (G (Pi.single j 1) ^ 2)) :=
    tendsto_ema (a := fun t => v t j) (b := fun t => coordGrad L (x (t - 1)) j ^ 2) hβ₂0 hβ₂
      (hv' j) ((hgrad j).pow 2)
  have hcoord (j : Fin d) : Tendsto (weightedAverage η fun t => m t j / √(v t j)) atTop
      (𝓝 ((-decay • xinf) j)) :=
    (tendsto_pi_nhds.1 h1 j).congr fun T => by
      simp [weightedAverage, adamDirection, Finset.sum_apply]
  -- Part 2: on a coordinate with `∇L(x∞)_j ≠ 0`, `Δ_t → sign ∇L(x∞)_j`.
  have hsign (j : Fin d) (hj : G (Pi.single j 1) ≠ 0) :
      (-decay • xinf) j = G (Pi.single j 1) / |G (Pi.single j 1)| := by
    have hmlim := tendsto_ema (a := fun t => m t j) hβ₁ (hβ.trans_lt hβ₂) (hm' j) (hgrad j)
    have hΔ : Tendsto (fun t => m t j / √(v t j)) atTop
        (𝓝 (G (Pi.single j 1) / |G (Pi.single j 1)|)) := by
      rw [← Real.sqrt_sq_eq_abs]
      exact hmlim.div (hvlim j).sqrt (Real.sqrt_ne_zero'.2 (by positivity))
    exact tendsto_nhds_unique (hcoord j) (tendsto_weightedAverage hη hsum hΔ)
  refine ⟨h1, ?_, ?_⟩
  · rw [apply_eq_sum_mul G]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hj : G (Pi.single j 1) = 0
    · simp [hj]
    · rw [hsign j hj, div_mul_eq_mul_div, ← sq, ← sq_abs, sq, mul_self_div_self]
  -- Part 3.
  rcases hβ.eq_or_lt with rfl | hlt
  · refine le_of_tendsto' h1.norm fun T => norm_weightedAverage_le hη (fun t => ?_) T
    refine (pi_norm_le_iff_of_nonneg zero_le_one).2 fun j => ?_
    rw [Real.norm_eq_abs]
    exact abs_div_sqrt_le_one (g := fun t => coordGrad L (x (t - 1)) j) (m := fun t => m t j)
      (v := fun t => v t j) hβ₁ hβ₂.le (by simp [hv0]) (fun t => le_of_eq (by rw [hv' j t]; ring))
      (by simp [hm0, hv0]) (hm' j) (t + 1)
  refine (pi_norm_le_iff_of_nonneg zero_le_one).2 fun j => ?_
  rw [Real.norm_eq_abs]
  by_cases hj : G (Pi.single j 1) = 0
  · exact abs_le_one_of_tendsto_zero (g := fun t => coordGrad L (x (t - 1)) j)
      (m := fun t => m t j) (v := fun t => v t j) hβ₁ hlt hβ₂ hη hmono hsum (by simp [hm0])
      (by simp [hv0]) (hv' j) (hm' j) (by simpa [hj] using hvlim j) (hcoord j)
  · rw [hsign j hj, abs_div, abs_abs, div_self (abs_ne_zero.2 hj)]

example := adamW_limit (d := 2) (L := fun _ => 0) (β₁ := 1 / 2) (β₂ := 1 / 2) (decay := 1)
  (η := fun _ => 1) contDiff_const (by norm_num) le_rfl (by norm_num) (fun _ => le_rfl)
  (by simpa using tendsto_natCast_atTop_atTop) (isAdamW_const 0 _ _ 1 _) tendsto_const_nhds

end Transformer.AdamWImplicitBias
