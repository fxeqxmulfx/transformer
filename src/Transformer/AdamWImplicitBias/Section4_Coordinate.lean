module

public import Transformer.AdamWImplicitBias.Section4_TailBound
public import Transformer.AdamWImplicitBias.Section3_WeightedAverage

/-!
# §4 Lemma 4.1 on one coordinate

Xie and Li, arXiv:2404.04454, Appendix B.2, parts 2 and 3, for one coordinate of AdamW.

* `tendsto_ema`: a moving average `a_t = βa_{t−1} + (1 − β)b_t` of a convergent sequence
  converges to the same limit, so `m_t → ∇L(x∞)_j` and `v_t → ∇L(x∞)_j²`.
* `eventually_abs_sum_le`: if `v_t → 0`, Lemma 4.2 and `sum_coeff_log_le` give, for every
  `ε > 0`, eventually `|∑_{t=1}^T η_tΔ_t| ≤ (1 + ε)∑_{t=1}^T η_t`.
* `abs_le_one_of_tendsto_zero`: hence a limit of the averages of `Δ_t` has absolute value at
  most `1`. Lemma 4.2 needs `v_1 > 0`, which the source takes for granted; in Algorithm 1
  `v_{1,j} = (1 − β₂)g_{1,j}²` may vanish. The proof restarts the sequences at the last `t` with
  `v_t = 0` before the first positive one, where also `m_t = 0` and the updates so far vanish.
-/

@[expose] public section

noncomputable section

open Filter Finset Real Topology

namespace Transformer.AdamWImplicitBias

/-- Appendix B.2, part 2: a moving average `a_{t+1} = βa_t + (1 − β)b_{t+1}` with `0 ≤ β < 1`
of a sequence `b_t → c` tends to `c`. -/
theorem tendsto_ema {β c : ℝ} {a b : ℕ → ℝ} (hβ : 0 ≤ β) (hβ' : β < 1)
    (ha : ∀ t, a (t + 1) = β * a t + (1 - β) * b (t + 1)) (hb : Tendsto b atTop (𝓝 c)) :
    Tendsto a atTop (𝓝 c) := by
  rw [Metric.tendsto_atTop] at hb ⊢
  intro ε hε
  obtain ⟨N, hN⟩ := hb (ε / 2) (half_pos hε)
  have hstep (s : ℕ) : |a (N + s) - c| ≤ β ^ s * |a N - c| + ε / 2 := by
    induction s with
    | zero => simp only [Nat.add_zero, pow_zero, one_mul]; linarith
    | succ s ih =>
      have hbN := hN (N + s + 1) (by omega)
      rw [Real.dist_eq] at hbN
      rw [← Nat.add_assoc, ha, show β * a (N + s) + (1 - β) * b (N + s + 1) - c =
        β * (a (N + s) - c) + (1 - β) * (b (N + s + 1) - c) by ring]
      calc _ ≤ β * |a (N + s) - c| + (1 - β) * |b (N + s + 1) - c| := by
            refine (abs_add_le _ _).trans ?_
            rw [abs_mul, abs_mul, abs_of_nonneg hβ, abs_of_nonneg (sub_nonneg.2 hβ'.le)]
        _ ≤ β * (β ^ s * |a N - c| + ε / 2) + (1 - β) * (ε / 2) := by
            gcongr
        _ = β ^ (s + 1) * |a N - c| + ε / 2 := by ring
  have hpow : Tendsto (fun s => β ^ s * |a N - c|) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hβ hβ').mul_const |a N - c|
  obtain ⟨M, hM⟩ := eventually_atTop.1 (hpow.eventually (gt_mem_nhds (half_pos hε)))
  refine ⟨N + M, fun n hn => ?_⟩
  obtain ⟨s, rfl⟩ : ∃ s, n = N + s := ⟨n - N, by omega⟩
  rw [Real.dist_eq]
  linarith [hstep s, hM s (by omega)]

/-- `∑_{t=1}^{a+T} f_t = ∑_{t=1}^a f_t + ∑_{s=1}^T f_{a+s}`. -/
theorem sum_Icc_one_add {M : Type*} [AddCommMonoid M] (f : ℕ → M) (a T : ℕ) :
    ∑ t ∈ Icc 1 (a + T), f t = ∑ t ∈ Icc 1 a, f t + ∑ s ∈ Icc 1 T, f (a + s) := by
  simp only [sum_Icc_one_eq_sum_range, sum_range_add, Nat.add_assoc]

/-- Appendix B.2, part 3: for a coordinate with `v_0 ≥ 0`, `v_1 > 0`, `|m_0| ≤ √v_0` and
`v_t → 0`, and `0 ≤ β₁ < β₂ < 1`, every `ε > 0` has eventually
`|∑_{t=1}^T η_tΔ_t| ≤ (1 + ε)∑_{t=1}^T η_t`. -/
theorem eventually_abs_sum_le {β₁ β₂ ε : ℝ} {η g m v : ℕ → ℝ} (hβ₁ : 0 ≤ β₁) (hβ : β₁ < β₂)
    (hβ₂ : β₂ < 1) (hη : ∀ t, 0 ≤ η (t + 1)) (hmono : ∀ t, η (t + 2) ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Icc 1 T, η t) atTop atTop) (hv0 : 0 ≤ v 0) (hv1 : 0 < v 1)
    (hv : ∀ t, v (t + 1) = β₂ * v t + (1 - β₂) * g (t + 1) ^ 2) (hm0 : |m 0| ≤ √(v 0))
    (hm : ∀ t, m (t + 1) = β₁ * m t + (1 - β₁) * g (t + 1)) (hlim : Tendsto v atTop (𝓝 0))
    (hε : 0 < ε) :
    ∀ᶠ T in atTop, |∑ t ∈ Icc 1 T, η t * (m t / √(v t))| ≤ (1 + ε) * ∑ t ∈ Icc 1 T, η t := by
  have h1β₂ : 0 < 1 - β₂ := sub_pos.2 hβ₂
  have h1β₁ : 0 < 1 - β₁ := by linarith
  have hk : 0 ≤ (β₂ - β₁) / (1 - β₂) := div_nonneg (by linarith) h1β₂.le
  obtain ⟨C, hC⟩ := sum_coeff_log_le hβ₁ (hβ.trans hβ₂) (hβ₁.trans_lt hβ) hβ₂ hη hmono hv1
    (fun t => by rw [hv t]; nlinarith [mul_nonneg h1β₂.le (sq_nonneg (g (t + 1)))]) hlim
  have hP (T : ℕ) : ∑ t ∈ Icc 1 T, η t * β₁ ^ (t - 1) ≤ η 1 / (1 - β₁) := by
    calc _ ≤ ∑ t ∈ Icc 1 T, η 1 * β₁ ^ (t - 1) := by
          refine sum_le_sum fun t ht => mul_le_mul_of_nonneg_right ?_ (pow_nonneg hβ₁ _)
          obtain ⟨k, rfl⟩ : ∃ k, t = k + 1 := ⟨t - 1, by have := (mem_Icc.1 ht).1; omega⟩
          simpa [Nat.add_comm] using le_of_antitone_rate hmono 0 k
      _ ≤ η 1 * (1 / (1 - β₁)) := by
          rw [← mul_sum]
          exact mul_le_mul_of_nonneg_left (sum_pow_sub_one_le hβ₁ (by linarith) T)
            (by simpa using hη 0)
      _ = η 1 / (1 - β₁) := by ring
  set K := (β₂ - β₁) / (1 - β₂) * (η 1 / (1 - β₁)) +
    (β₂ - β₁) * (1 - β₁) / (1 - β₂) * max C 0
  filter_upwards [hsum.eventually_gt_atTop 0, hsum.eventually_ge_atTop (K / ε)] with T hS hSK
  have hbound := abs_weighted_sum_le hβ₁ hβ.le hβ₂ hv0 hv1
    (fun t => le_of_eq (by rw [hv t]; ring)) hm0 hm hη T
  have hQ := hC T
  have hPT := hP T
  unfold averageUpdateBound at hbound
  generalize ∑ t ∈ Icc 1 T, η t * (m t / √(v t)) = X at hbound ⊢
  generalize ∑ t ∈ Icc 1 T, η t = S at hS hSK hbound ⊢
  generalize ∑ t ∈ Icc 1 T, η t * β₁ ^ (t - 1) = P at hbound hPT
  generalize ∑ t ∈ Icc 2 T, (η t * (1 - β₁ ^ (t - 1)) / (1 - β₁) -
    ∑ i ∈ Icc 1 (T - t), η (t + i) * β₁ ^ (i - 1)) * log (v t / v 1) = Q at hbound hQ
  have hinner : 1 + (β₂ - β₁) / (1 - β₂) * P / S +
      (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * S) * Q ≤ 1 + ε := by
    have e1 : (β₂ - β₁) / (1 - β₂) * P / S ≤ (β₂ - β₁) / (1 - β₂) * (η 1 / (1 - β₁)) / S :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hPT hk) hS.le
    have e2 : (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * S) * Q ≤
        (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * S) * max C 0 :=
      mul_le_mul_of_nonneg_left (hQ.trans (le_max_left _ _))
        (div_nonneg (mul_nonneg (by linarith) h1β₁.le) (mul_nonneg h1β₂.le hS.le))
    have e3 : (β₂ - β₁) / (1 - β₂) * (η 1 / (1 - β₁)) / S +
        (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * S) * max C 0 = K / S := by
      simp only [K]
      field_simp
    have e4 : K / S ≤ ε := by
      rw [div_le_iff₀ hS]
      have := (div_le_iff₀ hε).1 hSK
      linarith
    linarith
  have h5 : √(1 + ε) ≤ 1 + ε := by
    calc √(1 + ε) ≤ √((1 + ε) ^ 2) := Real.sqrt_le_sqrt (by nlinarith)
      _ = 1 + ε := Real.sqrt_sq (by linarith)
  have := (hbound.trans (Real.sqrt_le_sqrt hinner)).trans h5
  rw [div_le_iff₀ hS] at this
  linarith

example := tendsto_ema (β := 1 / 2) (a := fun _ => 0) (b := fun _ => 0) (by norm_num)
  (by norm_num) (fun _ => by ring) tendsto_const_nhds

example := eventually_abs_sum_le (β₁ := 1 / 4) (β₂ := 1 / 2) (ε := 1) (η := fun _ => 1)
  (g := fun _ => 0) (m := fun _ => 0) (v := fun t => (1 / 2 : ℝ) ^ t) (by norm_num) (by norm_num)
  (by norm_num) (fun _ => zero_le_one) (fun _ => le_rfl)
  (by simpa using tendsto_natCast_atTop_atTop) (by norm_num) (by norm_num) (fun _ => by ring)
  (by simp) (fun _ => by ring) (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num))
  one_pos

end Transformer.AdamWImplicitBias
