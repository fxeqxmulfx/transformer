module

public import Transformer.AdamWImplicitBias.Section4_UpdateBound
public import Transformer.AdamWImplicitBias.Section4_IterateSums

/-!
# §4.1 Lemma 4.3: the `ℓ∞` norm of AdamW's iterates

Xie and Li, arXiv:2404.04454, §4.1, "Relationship of `ℓ∞` norm and hyperparameters", with the
proof of Appendix B.4. The gradients `g_t` are arbitrary, as the source allows ("it allows any
sequence of gradients", §5.1).

Lemma 4.3 (`iterate_bound`): for constant `η` and `λ`,
`λ|x_{T,j}| − 1 ≤ (1 − λη)^T λ|x_{0,j}|
  + λη(β₂ − β₁)(2C + β₁^T + (1 − λη)^T)/(2(1 − β₂)|1 − λη − β₁|)`, for every `C` bounding
`|ln(v_{t,j}/v_{1,j})|` over `1 ≤ t ≤ T`; the source's `C` is the least one. The hypotheses
`0 ≤ β₁ ≤ β₂ < 1` (those of Lemma 4.2), `λ > 0`, `η > 0`, `λη ≤ 1`, `v_{1,j} > 0`,
`1 − λη − β₁ ≠ 0` and `T ≥ 1` are implicit in the source and its proof. The remarks after the
lemma are in `Section4_IterateRemarks`.
-/

@[expose] public section

noncomputable section

open Finset Real

namespace Transformer.AdamWImplicitBias

variable {d : ℕ}

/-- Lemma 4.3. -/
theorem iterate_bound {β₁ β₂ decay η C : ℝ} {g x m v : ℕ → Fin d → ℝ} (hβ₁ : 0 ≤ β₁)
    (hβ : β₁ ≤ β₂) (hβ₂ : β₂ < 1) (hdecay : 0 < decay) (hη : 0 < η) (hηd : decay * η ≤ 1)
    (hne : 1 - decay * η - β₁ ≠ 0) (hm0 : m 0 = 0) (hv0 : v 0 = 0)
    (hrun : AdamWRecursion β₁ β₂ decay (fun _ => η) g x m v) {j : Fin d} (hv1 : 0 < v 1 j)
    {T : ℕ} (hT : 1 ≤ T) (hC : ∀ t ∈ Icc 1 T, |log (v t j / v 1 j)| ≤ C) :
    decay * |x T j| - 1 ≤ (1 - decay * η) ^ T * decay * |x 0 j| +
      decay * η * (β₂ - β₁) * (2 * C + β₁ ^ T + (1 - decay * η) ^ T) /
        (2 * (1 - β₂) * |1 - decay * η - β₁|) := by
  obtain ⟨N, rfl⟩ : ∃ N, T = N + 1 := ⟨T - 1, by omega⟩
  have hdη : 0 < decay * η := mul_pos hdecay hη
  set r := 1 - decay * η with hr_def
  have hr0 : 0 ≤ r := by linarith
  have hr1 : r < 1 := by linarith
  have h1β₂ : 0 < 1 - β₂ := sub_pos.2 hβ₂
  have h1β₁ : 0 < 1 - β₁ := by linarith
  have hk : 0 ≤ (β₂ - β₁) / (1 - β₂) := div_nonneg (by linarith) h1β₂.le
  have hrβ : 0 < |r - β₁| := abs_pos.2 hne
  have hm t : m (t + 1) j = β₁ * m t j + (1 - β₁) * g (t + 1) j := by
    simpa using congrFun (hrun t).1 j
  have hv t : v (t + 1) j = β₂ * v t j + (1 - β₂) * g (t + 1) j ^ 2 := by
    simpa using congrFun (hrun t).2.1 j
  have hx t : x (t + 1) j = r * x t j - η * (m (t + 1) j / √(v (t + 1) j)) := by
    have := congrFun (hrun t).2.2 j
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, adamDirection] at this
    rw [this]
    ring
  have hxT := iterate_eq_sum (y := fun t => x t j) (Δ := fun t => m t j / √(v t j)) hx (N + 1)
  have h42 := abs_weighted_sum_le (g := fun t => g t j) (m := fun t => m t j)
    (v := fun t => v t j) (η := fun t => η * r ^ (N + 1 - t)) hβ₁ hβ hβ₂ (by simp [hv0]) hv1
    (fun t => le_of_eq (by rw [hv t]; ring)) (by simp [hm0, hv0]) hm
    (fun t => mul_nonneg hη.le (pow_nonneg hr0 _)) (N + 1)
  have hC0 : 0 ≤ C := (abs_nonneg _).trans (hC 1 (by simp))
  -- `λ∑_{t=1}^T η_t = 1 − r^T`
  have hS : decay * ∑ t ∈ Icc 1 (N + 1), η * r ^ (N + 1 - t) = 1 - r ^ (N + 1) := by
    rw [← mul_sum, ← mul_assoc, show decay * η = 1 - r by rw [hr_def]; ring,
      one_sub_mul_sum_pow]
  -- the second term of eq. (4)
  have hP : ∑ t ∈ Icc 1 (N + 1), η * r ^ (N + 1 - t) * β₁ ^ (t - 1) ≤
      η * (β₁ ^ (N + 1) + r ^ (N + 1)) / |r - β₁| := by
    have h := sub_mul_sum_pow_mul_pow r β₁ (N + 1)
    rw [le_div_iff₀ hrβ]
    have e : ∑ t ∈ Icc 1 (N + 1), η * r ^ (N + 1 - t) * β₁ ^ (t - 1) =
        η * ∑ t ∈ Icc 1 (N + 1), r ^ (N + 1 - t) * β₁ ^ (t - 1) := by
      rw [mul_sum]
      exact sum_congr rfl fun t _ => by ring
    rw [e]
    calc η * (∑ t ∈ Icc 1 (N + 1), r ^ (N + 1 - t) * β₁ ^ (t - 1)) * |r - β₁|
        ≤ η * |(r - β₁) * ∑ t ∈ Icc 1 (N + 1), r ^ (N + 1 - t) * β₁ ^ (t - 1)| := by
          rw [abs_mul, mul_comm |r - β₁|, ← mul_assoc]
          exact mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left (le_abs_self _) hη.le) hrβ.le
      _ ≤ η * (β₁ ^ (N + 1) + r ^ (N + 1)) := by
          rw [h]
          refine mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (le_of_eq ?_)) hη.le
          rw [abs_of_nonneg (pow_nonneg hr0 _), abs_of_nonneg (pow_nonneg hβ₁ _), add_comm]
  -- the last term of eq. (4)
  have hQ : ∑ t ∈ Icc 2 (N + 1), (η * r ^ (N + 1 - t) * (1 - β₁ ^ (t - 1)) / (1 - β₁) -
      ∑ i ∈ Icc 1 (N + 1 - t), η * r ^ (N + 1 - (t + i)) * β₁ ^ (i - 1)) *
        log (v t j / v 1 j) ≤ 2 * η / ((1 - β₁) * |r - β₁|) * C := by
    have hmul := mul_le_mul_of_nonneg_right
      (sum_abs_coeff_le hβ₁ (by linarith) hr0 hr1.le hne hη.le N) hC0
    rw [sum_mul] at hmul
    refine (sum_le_sum fun t ht => ?_).trans hmul
    refine (le_abs_self _).trans ?_
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (hC t (mem_Icc.2 ⟨by have := (mem_Icc.1 ht).1; omega,
      (mem_Icc.1 ht).2⟩)) (abs_nonneg _)
  unfold averageUpdateBound at h42
  rw [hxT]
  generalize ∑ t ∈ Icc 1 (N + 1), η * r ^ (N + 1 - t) * (m t j / √(v t j)) = X at h42 ⊢
  generalize ∑ t ∈ Icc 1 (N + 1), η * r ^ (N + 1 - t) = S at h42 hS
  generalize ∑ t ∈ Icc 1 (N + 1), η * r ^ (N + 1 - t) * β₁ ^ (t - 1) = P at h42 hP
  generalize ∑ t ∈ Icc 2 (N + 1), (η * r ^ (N + 1 - t) * (1 - β₁ ^ (t - 1)) / (1 - β₁) -
      ∑ i ∈ Icc 1 (N + 1 - t), η * r ^ (N + 1 - (t + i)) * β₁ ^ (i - 1)) *
        log (v t j / v 1 j) = Q at h42 hQ
  have hrT : r ^ (N + 1) < 1 := pow_lt_one₀ hr0 hr1 (by omega)
  have hSpos : 0 < S := by
    by_contra hneg
    nlinarith [mul_le_mul_of_nonneg_left (le_of_not_gt hneg) hdecay.le]
  have hdS : decay * S ≤ 1 := by linarith [pow_nonneg hr0 (N + 1)]
  set Z := (β₂ - β₁) / (1 - β₂) * (η * (2 * C + β₁ ^ (N + 1) + r ^ (N + 1)) / |r - β₁|)
  have hZ : 0 ≤ Z := mul_nonneg hk (div_nonneg (mul_nonneg hη.le (by positivity)) hrβ.le)
  have hinner : 1 + (β₂ - β₁) / (1 - β₂) * P / S +
      (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * S) * Q ≤ 1 + Z / S := by
    have e1 : (β₂ - β₁) / (1 - β₂) * P / S ≤
        (β₂ - β₁) / (1 - β₂) * (η * (β₁ ^ (N + 1) + r ^ (N + 1)) / |r - β₁|) / S :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hP hk) hSpos.le
    have e2 : (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * S) * Q ≤
        (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * S) * (2 * η / ((1 - β₁) * |r - β₁|) * C) :=
      mul_le_mul_of_nonneg_left hQ
        (div_nonneg (mul_nonneg (by linarith) h1β₁.le) (mul_nonneg h1β₂.le hSpos.le))
    have e3 : (β₂ - β₁) / (1 - β₂) * (η * (β₁ ^ (N + 1) + r ^ (N + 1)) / |r - β₁|) / S +
        (β₂ - β₁) * (1 - β₁) / ((1 - β₂) * S) * (2 * η / ((1 - β₁) * |r - β₁|) * C) =
          Z / S := by
      simp only [Z]
      field_simp
      ring
    linarith
  have hX : |X| ≤ S * √(1 + Z / S) := by
    have := h42.trans (Real.sqrt_le_sqrt hinner)
    rwa [div_le_iff₀ hSpos, mul_comm] at this
  have hsq : (decay * S * √(1 + Z / S)) ^ 2 ≤ (1 + decay * Z / 2) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    have e : (decay * S) ^ 2 * (1 + Z / S) = (decay * S) ^ 2 + decay * Z * (decay * S) := by
      field_simp
    rw [e]
    nlinarith [mul_le_mul_of_nonneg_left hdS (mul_nonneg hdecay.le hZ),
      mul_le_mul hdS hdS (by positivity) zero_le_one, sq_nonneg (decay * Z)]
  have hdX : decay * |X| ≤ 1 + decay * Z / 2 := by
    refine le_trans ?_ ((pow_le_pow_iff_left₀ (by positivity) (by positivity)
      two_ne_zero).1 hsq)
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left hX hdecay.le
  have habs : |r ^ (N + 1) * x 0 j - X| ≤ r ^ (N + 1) * |x 0 j| + |X| := by
    refine (abs_sub _ _).trans (le_of_eq ?_)
    rw [abs_mul, abs_of_nonneg (pow_nonneg hr0 _)]
  have hfin : decay * Z / 2 = decay * η * (β₂ - β₁) * (2 * C + β₁ ^ (N + 1) + r ^ (N + 1)) /
      (2 * (1 - β₂) * |r - β₁|) := by
    simp only [Z]
    field_simp
  rw [← hfin]
  nlinarith [mul_le_mul_of_nonneg_left habs hdecay.le]

example := iterate_bound (d := 1) (β₁ := 0) (β₂ := 0) (decay := 1) (η := 1 / 2) (C := 0)
  (g := fun _ _ => 1) (x := fun _ _ => -1) (m := fun t _ => if t = 0 then 0 else 1)
  (v := fun t _ => if t = 0 then 0 else 1) (j := 0) (T := 1) le_rfl le_rfl one_pos one_pos
  (by norm_num) (by norm_num) (by norm_num) (by ext; simp) (by ext; simp)
  (fun t => ⟨by ext; simp, by ext; simp, by ext; norm_num [adamDirection]⟩) (by simp) le_rfl
  (fun t ht => by
    obtain rfl : t = 1 := by simp at ht; omega
    simp)

end Transformer.AdamWImplicitBias
