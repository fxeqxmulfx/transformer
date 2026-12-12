module

public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Analysis.PSeries
public import Mathlib.Tactic

/-!
# Appendix A.2: the rate lemma, Lemma A.1

Xie and Li, arXiv:2404.04454, Appendix A.2, Lemma A.1: if `η_t ≥ 0`, `η_t → 0`,
`∑ η_t = ∞`, `C > 0`, `a_0 ≥ 0` and `a_t ≤ (1 − η_t) a_{t−1} + C η_t²`, then `a_t → 0`.

As stated the lemma is false (`not_lr_convergence`): `a_t = −1` for `t ≥ 1` satisfies the
recursion. The proof only bounds `a_t` from above, and its step `(1 − η_t) a_{t−1} ≤
exp(−η_t) a_{t−1}` needs `a_{t−1} ≥ 0`. With `a_t ≥ 0` for every `t` it holds
(`tendsto_zero_of_rate`). Its upper half holds for every sequence bounded below
(`eventually_le_of_rate`); Theorem 3.4 uses that form, since there
`a_t = L(x_t) − L(x*)` can be negative while `x_t` lies outside the ball.

Sums `∑_{t=1}^T` are over `Finset.Icc 1 T`, and `η 0` never enters.
-/

@[expose] public section

noncomputable section

open Filter Topology

namespace Transformer.AdamWImplicitBias

/-- `∑_{t=1}^T f t` as a sum over `range T`. -/
theorem sum_Icc_one_eq_sum_range {M : Type*} [AddCommMonoid M] (f : ℕ → M) (T : ℕ) :
    ∑ t ∈ Finset.Icc 1 T, f t = ∑ t ∈ Finset.range T, f (t + 1) := by
  induction T with
  | zero => simp
  | succ T ih => rw [Finset.sum_Icc_succ_top (by omega), ih, Finset.sum_range_succ]

/-- The harmonic rates `η_t = 1/t` tend to zero and have a divergent sum. -/
theorem harmonic_rates :
    Tendsto (fun t : ℕ => 1 / (t : ℝ)) atTop (𝓝 0) ∧
      Tendsto (fun T : ℕ => ∑ t ∈ Finset.Icc 1 T, 1 / ((t : ℕ) : ℝ)) atTop atTop := by
  refine ⟨tendsto_one_div_atTop_nhds_zero_nat, ?_⟩
  simp_rw [sum_Icc_one_eq_sum_range, Nat.cast_add, Nat.cast_one]
  exact Real.tendsto_sum_range_one_div_nat_succ_atTop

/-- Lemma A.1, upper half: for a sequence bounded below, every `ε > 0` eventually bounds
`a_t`. The source's `C > 0` is not needed, and the recursion need only hold eventually. -/
theorem eventually_le_of_rate {η a : ℕ → ℝ} {C : ℝ} (hη : ∀ t, 0 ≤ η (t + 1))
    (hη0 : Tendsto η atTop (𝓝 0))
    (hsum : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, η t) atTop atTop)
    (hbdd : BddBelow (Set.range a))
    (ha : ∀ᶠ t in atTop, a (t + 1) ≤ (1 - η (t + 1)) * a t + C * η (t + 1) ^ 2) {ε : ℝ}
    (hε : 0 < ε) : ∀ᶠ t in atTop, a t ≤ ε := by
  obtain ⟨B, hB⟩ := hbdd
  have hlow (t : ℕ) : B ≤ a t := hB ⟨t, rfl⟩
  have h1 : ∀ᶠ t in atTop, η t ≤ 1 := hη0.eventually (ge_mem_nhds one_pos)
  have h2 : ∀ᶠ t in atTop, C * η t ≤ ε / 2 :=
    (hη0.const_mul C).eventually (ge_mem_nhds (by rw [mul_zero]; exact half_pos hε))
  obtain ⟨N₁, hN₁⟩ := eventually_atTop.1 (h1.and h2)
  obtain ⟨N₂, hN₂⟩ := eventually_atTop.1 ha
  set N := max N₁ N₂
  have hN (t : ℕ) (ht : N ≤ t) := hN₁ t (le_of_max_le_left ht)
  have ha' (t : ℕ) (ht : N ≤ t) := hN₂ t (le_of_max_le_right ht)
  -- Past `N`, a value at most `ε` stays at most `ε`.
  have hstay (t : ℕ) (ht : N ≤ t) (hat : a t ≤ ε) : a (t + 1) ≤ ε := by
    obtain ⟨hη1, hCη⟩ := hN (t + 1) (by omega)
    have h := ha' t ht
    nlinarith [mul_le_mul_of_nonneg_left hat (sub_nonneg.2 hη1),
      mul_le_mul_of_nonneg_left hCη (hη t), mul_nonneg (hη t) hε.le]
  -- Past `N`, a value above `ε` drops by at least `η_{t+1} ε/2`.
  have hdrop (t : ℕ) (ht : N ≤ t) (hat : ε < a t) :
      a (t + 1) ≤ a t - ε / 2 * η (t + 1) := by
    obtain ⟨-, hCη⟩ := hN (t + 1) (by omega)
    have h := ha' t ht
    nlinarith [mul_le_mul_of_nonneg_left hat.le (hη t),
      mul_le_mul_of_nonneg_left hCη (hη t)]
  set S : ℕ → ℝ := fun T => ∑ t ∈ Finset.Icc 1 T, η t
  have hS (T : ℕ) : S (T + 1) = S T + η (T + 1) := Finset.sum_Icc_succ_top (by omega) _
  -- Since `∑ η_t = ∞` and `a` is bounded below, `a` cannot stay above `ε` past `N`.
  have hex : ∃ t, N ≤ t ∧ a t ≤ ε := by
    by_contra hcon
    simp only [not_exists, not_and, not_le] at hcon
    have hk (k : ℕ) : a (N + k) ≤ a N - ε / 2 * (S (N + k) - S N) := by
      induction k with
      | zero => simp
      | succ k ih =>
        have := hdrop (N + k) (by omega) (hcon _ (by omega))
        rw [← Nat.add_assoc, hS]
        linarith
    obtain ⟨T₀, hT₀⟩ := eventually_atTop.1
      (hsum.eventually (eventually_ge_atTop (S N + 2 * (a N - B) / ε + 1)))
    have hT := hT₀ (N + T₀) (by omega)
    have := hk T₀
    have hlt : a N - ε / 2 * (S (N + T₀) - S N) < B := by
      have : ε / 2 * (S (N + T₀) - S N) ≥ ε / 2 * (2 * (a N - B) / ε + 1) :=
        mul_le_mul_of_nonneg_left (by simp only [S] at hT ⊢; linarith) (by positivity)
      have : ε / 2 * (2 * (a N - B) / ε + 1) = a N - B + ε / 2 := by
        field_simp
      linarith
    linarith [hlow (N + T₀)]
  obtain ⟨t₀, ht₀N, ht₀⟩ := hex
  refine eventually_atTop.2 ⟨t₀, fun t ht => ?_⟩
  induction t, ht using Nat.le_induction with
  | base => exact ht₀
  | succ t ht ih => exact hstay t (by omega) ih

example := eventually_le_of_rate (η := fun t => 1 / (t : ℝ)) (a := fun _ => 0) (C := 1)
  (fun t => by positivity) harmonic_rates.1 harmonic_rates.2
  ⟨0, by rintro _ ⟨t, rfl⟩; exact le_rfl⟩
  (Eventually.of_forall fun t => by simp only [mul_zero, zero_add, one_mul]; positivity)
  one_pos

/-- Lemma A.1 with the missing hypothesis `a_t ≥ 0` for every `t` (the source assumes only
`a_0 ≥ 0`): then `a_t → 0`. The source's `C > 0` is not needed. -/
theorem tendsto_zero_of_rate {η a : ℕ → ℝ} {C : ℝ} (hη : ∀ t, 0 ≤ η (t + 1))
    (hη0 : Tendsto η atTop (𝓝 0))
    (hsum : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, η t) atTop atTop)
    (hnn : ∀ t, 0 ≤ a t)
    (ha : ∀ t, a (t + 1) ≤ (1 - η (t + 1)) * a t + C * η (t + 1) ^ 2) :
    Tendsto a atTop (𝓝 0) := by
  refine tendsto_order.2 ⟨fun b hb => Eventually.of_forall fun t => hb.trans_le (hnn t),
    fun b hb => ?_⟩
  filter_upwards [eventually_le_of_rate hη hη0 hsum ⟨0, by rintro _ ⟨t, rfl⟩; exact hnn t⟩
    (Eventually.of_forall ha) (half_pos hb)] with t ht
  linarith

example : Tendsto (fun _ : ℕ => (0 : ℝ)) atTop (𝓝 0) :=
  tendsto_zero_of_rate (η := fun t => 1 / (t : ℝ)) (C := 1) (fun t => by positivity)
    harmonic_rates.1 harmonic_rates.2 (fun _ => le_rfl) fun t => by
      simp only [mul_zero, zero_add, one_mul]; positivity

/-- Lemma A.1 as stated is false: `η_t = 1/t`, `C = 1`, `a_0 = 0` and `a_t = −1` for `t ≥ 1`
satisfy every hypothesis, and `a_t → −1`. -/
theorem not_lr_convergence :
    ¬ ∀ (η a : ℕ → ℝ) (C : ℝ), (∀ t, 0 ≤ η t) → Tendsto η atTop (𝓝 0) →
      Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, η t) atTop atTop → 0 < C → 0 ≤ a 0 →
      (∀ t, a (t + 1) ≤ (1 - η (t + 1)) * a t + C * η (t + 1) ^ 2) →
      Tendsto a atTop (𝓝 0) := by
  intro h
  have hlim := h (fun t => 1 / (t : ℝ)) (fun t => if t = 0 then 0 else -1) 1
    (fun t => by positivity) harmonic_rates.1 harmonic_rates.2 one_pos (by simp)
    fun t => by
      rcases t with _ | t
      · norm_num
      · simp only [Nat.succ_ne_zero, ↓reduceIte]
        have : (0 : ℝ) ≤ 1 / ((t + 1 + 1 : ℕ) : ℝ) := by positivity
        nlinarith
  have hc : Tendsto (fun t : ℕ => if t = 0 then (0 : ℝ) else -1) atTop (𝓝 (-1)) :=
    tendsto_const_nhds.congr' ((eventually_ne_atTop 0).mono fun t ht => by simp [ht])
  have := tendsto_nhds_unique hlim hc
  norm_num at this

end Transformer.AdamWImplicitBias
