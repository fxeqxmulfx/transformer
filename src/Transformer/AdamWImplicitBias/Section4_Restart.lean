module

public import Transformer.AdamWImplicitBias.Section4_Coordinate

/-!
# §4 Lemma 4.1, part 3, on a coordinate whose gradient vanishes in the limit

Xie and Li, arXiv:2404.04454, Appendix B.2, part 3. On one coordinate of Algorithm 1, with
`m_0 = v_0 = 0` and `v_t → 0`, every limit of the averages `∑_{t=1}^T η_tΔ_t / ∑_{t=1}^T η_t` lies
in `[−1, 1]` (`abs_le_one_of_tendsto_zero`).

The source applies Lemma 4.2 from `t = 0`, which needs `v_1 > 0`. Algorithm 1 has
`v_1 = (1 − β₂)g_1²`, which vanishes when `g_1 = 0`. If `v_t = 0` for every `t`, all updates
vanish. Otherwise let `t₀ + 1` be the first `t` with `v_t > 0`: up to `t₀` the gradients, `m_t`,
`v_t` and the updates vanish, and Lemma 4.2 applies to the sequences restarted at `t₀`.
-/

@[expose] public section

noncomputable section

open Filter Finset Real Topology

namespace Transformer.AdamWImplicitBias

/-- Appendix B.2, part 3: on one coordinate of Algorithm 1 with `0 ≤ β₁ < β₂ < 1`, `m_0 = v_0 = 0`,
non-increasing learning rates of divergent sum and `v_t → 0`, a limit `a` of the averages of
`Δ_t = m_t/√v_t` has `|a| ≤ 1`. -/
theorem abs_le_one_of_tendsto_zero {β₁ β₂ a : ℝ} {η g m v : ℕ → ℝ} (hβ₁ : 0 ≤ β₁)
    (hβ : β₁ < β₂) (hβ₂ : β₂ < 1) (hη : ∀ t, 0 ≤ η (t + 1))
    (hmono : ∀ t, η (t + 2) ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Icc 1 T, η t) atTop atTop) (hm0 : m 0 = 0) (hv0 : v 0 = 0)
    (hv : ∀ t, v (t + 1) = β₂ * v t + (1 - β₂) * g (t + 1) ^ 2)
    (hm : ∀ t, m (t + 1) = β₁ * m t + (1 - β₁) * g (t + 1)) (hlim : Tendsto v atTop (𝓝 0))
    (ha : Tendsto (weightedAverage η fun t => m t / √(v t)) atTop (𝓝 a)) : |a| ≤ 1 := by
  have hβ₂0 : 0 < β₂ := hβ₁.trans_lt hβ
  have hvnn (t : ℕ) : 0 ≤ v t := by
    induction t with
    | zero => rw [hv0]
    | succ t ih =>
      rw [hv t]
      exact add_nonneg (mul_nonneg hβ₂0.le ih) (mul_nonneg (sub_nonneg.2 hβ₂.le) (sq_nonneg _))
  have hS0 (T : ℕ) : 0 ≤ ∑ t ∈ Icc 1 T, η t := sum_nonneg fun t ht => by
    obtain ⟨k, rfl⟩ : ∃ k, t = k + 1 := ⟨t - 1, by have := (mem_Icc.1 ht).1; omega⟩
    exact hη k
  suffices H : ∀ ε > 0, ∀ᶠ T in atTop,
      |∑ t ∈ Icc 1 T, η t * (m t / √(v t))| ≤ (1 + ε) * ∑ t ∈ Icc 1 T, η t by
    refine le_of_forall_pos_le_add fun ε hε => le_of_tendsto ha.abs ?_
    filter_upwards [H ε hε, hsum.eventually_gt_atTop 0] with T hT hS
    simp only [weightedAverage, smul_eq_mul]
    rw [abs_mul, abs_inv, abs_of_pos hS, inv_mul_le_iff₀ hS]
    linarith
  intro ε hε
  by_cases hz : ∀ t, v (t + 1) = 0
  · refine Eventually.of_forall fun T => ?_
    rw [sum_eq_zero fun t ht => ?_, abs_zero]
    · exact mul_nonneg (by linarith) (hS0 T)
    · obtain ⟨k, rfl⟩ : ∃ k, t = k + 1 := ⟨t - 1, by have := (mem_Icc.1 ht).1; omega⟩
      simp [hz k]
  obtain ⟨t₁, ht₁⟩ := not_forall.1 hz
  have hex : ∃ t, 0 < v (t + 1) := ⟨t₁, lt_of_le_of_ne (hvnn _) (Ne.symm ht₁)⟩
  classical
  set t₀ := Nat.find hex
  have hpos : 0 < v (t₀ + 1) := Nat.find_spec hex
  have hzero : ∀ s ≤ t₀, v s = 0 ∧ m s = 0 := by
    intro s hs
    induction s with
    | zero => exact ⟨hv0, hm0⟩
    | succ s ih =>
      obtain ⟨hvs', hms'⟩ := ih (by omega)
      have hvs : v (s + 1) = 0 :=
        le_antisymm (le_of_not_gt (Nat.find_min hex (by omega : s < t₀))) (hvnn _)
      have hg : g (s + 1) = 0 := by
        have h := hv s
        rw [hvs, hvs'] at h
        have h2 : (1 - β₂) * g (s + 1) ^ 2 = 0 := by linarith
        exact (pow_eq_zero_iff two_ne_zero).1 ((mul_eq_zero.1 h2).resolve_left (by linarith))
      exact ⟨hvs, by rw [hm s, hms', hg]; ring⟩
  have hsum' : Tendsto (fun T => ∑ s ∈ Icc 1 T, η (t₀ + s)) atTop atTop := by
    refine (tendsto_atTop_add_const_right _ (-∑ t ∈ Icc 1 t₀, η t)
      (hsum.comp (tendsto_add_atTop_nat t₀))).congr fun T => ?_
    simp only [Function.comp_apply]
    rw [add_comm T t₀, sum_Icc_one_add]
    ring
  have key := eventually_abs_sum_le (η := fun s => η (t₀ + s)) (g := fun s => g (t₀ + s))
    (m := fun s => m (t₀ + s)) (v := fun s => v (t₀ + s)) hβ₁ hβ hβ₂ (fun s => hη (t₀ + s))
    (fun s => hmono (t₀ + s)) hsum' (hvnn _) hpos (fun s => hv (t₀ + s))
    (by simp [(hzero t₀ le_rfl).1, (hzero t₀ le_rfl).2]) (fun s => hm (t₀ + s))
    (by simpa only [add_comm t₀] using (tendsto_add_atTop_iff_nat t₀).2 hlim) hε
  filter_upwards [(tendsto_sub_atTop_nat t₀).eventually key, eventually_ge_atTop t₀]
    with T h1 h2
  obtain ⟨T, rfl⟩ : ∃ T', T = t₀ + T' := ⟨T - t₀, by omega⟩
  rw [Nat.add_sub_cancel_left] at h1
  have hpre : ∑ t ∈ Icc 1 t₀, η t * (m t / √(v t)) = 0 :=
    sum_eq_zero fun t ht => by simp [(hzero t (mem_Icc.1 ht).2).1]
  rw [sum_Icc_one_add, sum_Icc_one_add, hpre, zero_add]
  nlinarith [h1, hS0 t₀]

example := abs_le_one_of_tendsto_zero (β₁ := 1 / 4) (β₂ := 1 / 2) (a := 0) (η := fun _ => 1)
  (g := fun _ => 0) (m := fun _ => 0) (v := fun _ => 0) (by norm_num) (by norm_num)
  (by norm_num) (fun _ => zero_le_one) (fun _ => le_rfl)
  (by simpa using tendsto_natCast_atTop_atTop) rfl rfl (fun _ => by ring) (fun _ => by ring)
  tendsto_const_nhds (tendsto_const_nhds.congr fun T => by simp [weightedAverage])

end Transformer.AdamWImplicitBias
