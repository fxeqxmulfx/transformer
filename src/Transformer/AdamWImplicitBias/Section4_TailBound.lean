module

public import Transformer.AdamWImplicitBias.Section4_UpdateBound
public import Mathlib.Analysis.SpecificLimits.Normed

/-!
# §4 Lemma 4.1, part 3: the bound of Lemma 4.2 tends to `1`

Xie and Li, arXiv:2404.04454, Appendix B.2, part 3, for one coordinate whose second moment
`v_t` tends to `0`. The learning rates are nonnegative and non-increasing from `t = 1`.

* `sum_coeff_log_le`: for `0 ≤ β₁ < 1`, `0 < β₂ < 1`, `v_1 > 0`, `v_{t+1} ≥ β₂v_t` and
  `v_t → 0`, the last sum of Lemma 4.2, `∑_{t=2}^T α_t ln(v_t/v_1)`, is bounded above uniformly
  in `T`. As in the source: `α_t ≤ η_t/(1 − β₁)`, `α_t ≥ −β₁^{t−1}η_{t+1}/(1 − β₁)`,
  `ln(v_t/v_1) ≥ (t − 1) ln β₂`, and `ln(v_t/v_1) ≤ 0` from some `t'` on.
* `eventually_abs_sum_le`: hence, for every `ε > 0`, eventually
  `|∑_{t=1}^T η_tΔ_t| ≤ (1 + ε)∑_{t=1}^T η_t`.
-/

@[expose] public section

noncomputable section

open Filter Finset Real Topology

namespace Transformer.AdamWImplicitBias

/-- Non-increasing learning rates: `η_{t+1+i} ≤ η_{t+1}`. -/
theorem le_of_antitone_rate {η : ℕ → ℝ} (hmono : ∀ t, η (t + 2) ≤ η (t + 1)) (t i : ℕ) :
    η (t + 1 + i) ≤ η (t + 1) := by
  induction i with
  | zero => simp
  | succ i ih =>
    have := hmono (t + i)
    rw [show t + i + 2 = t + 1 + (i + 1) by omega, show t + i + 1 = t + 1 + i by omega] at this
    exact this.trans ih

/-- `∑_{i=1}^M β^{i−1} ≤ 1/(1 − β)` for `0 ≤ β < 1`. -/
theorem sum_pow_sub_one_le {β : ℝ} (hβ : 0 ≤ β) (hβ' : β < 1) (M : ℕ) :
    ∑ i ∈ Icc 1 M, β ^ (i - 1) ≤ 1 / (1 - β) := by
  rw [sum_Icc_one_eq_sum_range, le_div_iff₀ (sub_pos.2 hβ')]
  simp only [Nat.add_sub_cancel]
  rw [mul_comm, mul_neg_geom_sum]
  linarith [pow_nonneg hβ M]

/-- Appendix B.2, part 3: the last sum of Lemma 4.2 is bounded above uniformly in `T` when
`v_t → 0`. -/
theorem sum_coeff_log_le {β₁ β₂ : ℝ} {η v : ℕ → ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hη : ∀ t, 0 ≤ η (t + 1))
    (hmono : ∀ t, η (t + 2) ≤ η (t + 1)) (hv1 : 0 < v 1) (hv : ∀ t, β₂ * v t ≤ v (t + 1))
    (hlim : Tendsto v atTop (𝓝 0)) :
    ∃ C, ∀ T, ∑ t ∈ Icc 2 T, (η t * (1 - β₁ ^ (t - 1)) / (1 - β₁) -
        ∑ i ∈ Icc 1 (T - t), η (t + i) * β₁ ^ (i - 1)) * log (v t / v 1) ≤ C := by
  have h1β₁ : 0 < 1 - β₁ := sub_pos.2 hβ₁'
  have hη1 (t : ℕ) : η (t + 1) ≤ η 1 := by
    simpa [Nat.add_comm] using le_of_antitone_rate hmono 0 t
  have hvpos (n : ℕ) : 0 < v (n + 1) := by
    induction n with
    | zero => exact hv1
    | succ n ih => exact (mul_pos hβ₂ ih).trans_le (hv (n + 1))
  have hvlow (n : ℕ) : β₂ ^ n * v 1 ≤ v (n + 1) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [pow_succ', mul_assoc]
      exact (mul_le_mul_of_nonneg_left ih hβ₂.le).trans (hv (n + 1))
  have hℓ (n : ℕ) : n * log β₂ ≤ log (v (n + 1) / v 1) := by
    rw [← Real.log_pow]
    exact Real.log_le_log (pow_pos hβ₂ n) (by rw [le_div_iff₀ hv1]; exact hvlow n)
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hlim.eventually (ge_mem_nhds hv1))
  have hlogβ : log β₂ < 0 := Real.log_neg hβ₂ hβ₂'
  set g : ℕ → ℝ := fun t => ((t - 1 : ℕ) : ℝ) * β₁ ^ (t - 1)
  have hg0 (t : ℕ) : 0 ≤ g t := mul_nonneg (Nat.cast_nonneg _) (pow_nonneg hβ₁ _)
  have hgs : Summable g := (summable_nat_add_iff 1).1 (by
    simpa [g] using summable_pow_mul_geometric_of_norm_lt_one 1
      (by rw [Real.norm_of_nonneg hβ₁]; exact hβ₁'))
  refine ⟨η 1 / (1 - β₁) * (∑ t ∈ range N, max (log (v t / v 1)) 0 + -log β₂ * ∑' t, g t),
    fun T => ?_⟩
  have hc0 : 0 ≤ η 1 / (1 - β₁) := div_nonneg (by simpa using hη 0) h1β₁.le
  have hterm : ∀ t ∈ Icc 2 T, (η t * (1 - β₁ ^ (t - 1)) / (1 - β₁) -
      ∑ i ∈ Icc 1 (T - t), η (t + i) * β₁ ^ (i - 1)) * log (v t / v 1) ≤
        η 1 / (1 - β₁) * (max (log (v t / v 1)) 0 + -log β₂ * g t) := by
    intro t ht
    obtain ⟨n, rfl⟩ : ∃ n, t = n + 1 := ⟨t - 1, by have := (mem_Icc.1 ht).1; omega⟩
    simp only [Nat.add_sub_cancel, g]
    have hpos_i : ∀ i ∈ Icc 1 (T - (n + 1)), 0 ≤ η (n + 1 + i) := fun i hi => by
      have := hη (n + i)
      rwa [show n + i + 1 = n + 1 + i by omega] at this
    have hinner0 : 0 ≤ ∑ i ∈ Icc 1 (T - (n + 1)), η (n + 1 + i) * β₁ ^ (i - 1) :=
      sum_nonneg fun i hi => mul_nonneg (hpos_i i hi) (pow_nonneg hβ₁ _)
    have hinner : ∑ i ∈ Icc 1 (T - (n + 1)), η (n + 1 + i) * β₁ ^ (i - 1) ≤
        η (n + 2) / (1 - β₁) := by
      calc _ ≤ ∑ i ∈ Icc 1 (T - (n + 1)), η (n + 2) * β₁ ^ (i - 1) := by
            refine sum_le_sum fun i hi => mul_le_mul_of_nonneg_right ?_ (pow_nonneg hβ₁ _)
            have := le_of_antitone_rate hmono (n + 1) (i - 1)
            rwa [show n + 1 + 1 + (i - 1) = n + 1 + i by have := (mem_Icc.1 hi).1; omega]
              at this
        _ ≤ η (n + 2) * (1 / (1 - β₁)) := by
            rw [← mul_sum]
            exact mul_le_mul_of_nonneg_left (sum_pow_sub_one_le hβ₁ hβ₁' _) (hη (n + 1))
        _ = η (n + 2) / (1 - β₁) := by ring
    have hup : η (n + 1) * (1 - β₁ ^ n) / (1 - β₁) -
        ∑ i ∈ Icc 1 (T - (n + 1)), η (n + 1 + i) * β₁ ^ (i - 1) ≤ η 1 / (1 - β₁) := by
      have : η (n + 1) * (1 - β₁ ^ n) / (1 - β₁) ≤ η 1 / (1 - β₁) :=
        div_le_div_of_nonneg_right (by nlinarith [pow_nonneg hβ₁ n, hη n, hη1 n]) h1β₁.le
      linarith
    have hlow : -(β₁ ^ n * η 1 / (1 - β₁)) ≤ η (n + 1) * (1 - β₁ ^ n) / (1 - β₁) -
        ∑ i ∈ Icc 1 (T - (n + 1)), η (n + 1 + i) * β₁ ^ (i - 1) := by
      have key : -(β₁ ^ n * η 1) ≤ η (n + 1) * (1 - β₁ ^ n) - η (n + 2) := by
        nlinarith [mul_nonneg (sub_nonneg.2 (hmono n))
            (sub_nonneg.2 (pow_le_one₀ (n := n) hβ₁ hβ₁'.le)),
          mul_nonneg (pow_nonneg hβ₁ n) (sub_nonneg.2 (hη1 (n + 1)))]
      have := div_le_div_of_nonneg_right key h1β₁.le
      rw [neg_div, sub_div] at this
      linarith
    rcases le_total 0 (log (v (n + 1) / v 1)) with hpos | hneg
    · rw [max_eq_left hpos]
      have e1 := mul_le_mul_of_nonneg_right hup hpos
      have e2 : 0 ≤ η 1 / (1 - β₁) * (-log β₂ * (n * β₁ ^ n)) :=
        mul_nonneg hc0 (mul_nonneg (neg_nonneg.2 hlogβ.le)
          (mul_nonneg n.cast_nonneg (pow_nonneg hβ₁ n)))
      rw [mul_add]
      linarith
    · rw [max_eq_right hneg]
      have e1 := mul_le_mul_of_nonpos_right hlow hneg
      have e2 := mul_le_mul_of_nonneg_left (neg_le_neg (hℓ n))
        (div_nonneg (mul_nonneg (pow_nonneg hβ₁ n) (by simpa using hη 0)) h1β₁.le)
      rw [show η 1 / (1 - β₁) * (0 + -log β₂ * (n * β₁ ^ n)) =
        β₁ ^ n * η 1 / (1 - β₁) * -(n * log β₂) by ring]
      linarith
  have hmax : ∑ t ∈ Icc 2 T, max (log (v t / v 1)) 0 ≤ ∑ t ∈ range N, max (log (v t / v 1)) 0 := by
    rw [← sum_filter_of_ne (p := (· < N)) fun t ht hne => ?_]
    · exact sum_le_sum_of_subset_of_nonneg (fun t ht => mem_range.2 (mem_filter.1 ht).2)
        fun t _ _ => le_max_right _ _
    · by_contra hNt
      obtain ⟨k, rfl⟩ : ∃ k, t = k + 1 := ⟨t - 1, by have := (mem_Icc.1 ht).1; omega⟩
      refine hne (max_eq_right (Real.log_nonpos (div_nonneg (hvpos k).le hv1.le) ?_))
      exact (div_le_one hv1).2 (hN _ (le_of_not_gt hNt))
  calc _ ≤ ∑ t ∈ Icc 2 T, η 1 / (1 - β₁) * (max (log (v t / v 1)) 0 + -log β₂ * g t) :=
        sum_le_sum hterm
    _ = η 1 / (1 - β₁) * (∑ t ∈ Icc 2 T, max (log (v t / v 1)) 0 +
        -log β₂ * ∑ t ∈ Icc 2 T, g t) := by rw [← mul_sum, sum_add_distrib, ← mul_sum]
    _ ≤ _ := mul_le_mul_of_nonneg_left (add_le_add hmax (mul_le_mul_of_nonneg_left
        (hgs.sum_le_tsum _ fun t _ => hg0 t) (neg_nonneg.2 hlogβ.le))) hc0

example := le_of_antitone_rate (η := fun _ => 1) (fun _ => le_rfl) 2 3

example := sum_pow_sub_one_le (β := 1 / 2) (by norm_num) (by norm_num) 5

example := sum_coeff_log_le (β₁ := 1 / 4) (β₂ := 1 / 2) (η := fun _ => 1)
  (v := fun t => (1 / 2 : ℝ) ^ t) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (fun _ => zero_le_one) (fun _ => le_rfl) (by norm_num) (fun t => (pow_succ' _ t).ge)
  (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num))

end Transformer.AdamWImplicitBias
