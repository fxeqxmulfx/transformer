module

public import Transformer.AdamWImplicitBias.Section2_Preliminaries
public import Transformer.AdamWImplicitBias.SectionA_RateLemma
public import Mathlib.Analysis.Asymptotics.SpecificAsymptotics

/-!
# §3.2 Weighted averages of the updates

Xie and Li, arXiv:2404.04454: the averages `∑_{t=1}^T η_t Δ_t / ∑_{t=1}^T η_t` of Lemmas 3.9
and 4.1, and the facts about them that the proof of Lemma 3.9 (Appendix A.3) uses.

* A weighted Cesàro lemma (`tendsto_weightedAverage`): nonnegative weights with a divergent
  sum average a convergent sequence to its limit.
* Averages of vectors of norm at most `1` have norm at most `1` (`norm_weightedAverage_le`).
* Averages of real sequences are monotone (`weightedAverage_mono`) and commute with linear
  functionals (`map_weightedAverage`).
* Along a run `x_t = (1 − λη_t)x_{t−1} − η_tΔ_t` that converges to `x∞`, of eq. (1) or of
  Algorithm 1, the averaged updates tend to `−λx∞` (`tendsto_weightedAverage_run`): the first
  step of the proofs of Lemmas 3.9 and 4.1.
-/

@[expose] public section

noncomputable section

open Filter Topology

namespace Transformer.AdamWImplicitBias

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The `η`-weighted average `∑_{t=1}^T η_t Δ_t / ∑_{t=1}^T η_t` of Lemmas 3.9 and 4.1. -/
def weightedAverage (η : ℕ → ℝ) (Δ : ℕ → E) (T : ℕ) : E :=
  (∑ t ∈ Finset.Icc 1 T, η t)⁻¹ • ∑ t ∈ Finset.Icc 1 T, η t • Δ t

/-- Weighted Cesàro lemma: nonnegative weights `w_t` with `∑_{t=1}^T w_t → ∞` average a sequence
`y_t → a` to `a`. -/
theorem tendsto_weightedAverage {w : ℕ → ℝ} {y : ℕ → E} {a : E} (hw : ∀ t, 0 ≤ w (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, w t) atTop atTop)
    (hy : Tendsto y atTop (𝓝 a)) : Tendsto (weightedAverage w y) atTop (𝓝 a) := by
  have hsum' : Tendsto (fun T => ∑ t ∈ Finset.range T, w (t + 1)) atTop atTop := by
    simpa only [sum_Icc_one_eq_sum_range] using hsum
  have ho : (fun t => w (t + 1) • (y (t + 1) - a)) =o[atTop] fun t => w (t + 1) := by
    have h1 : (fun t => y (t + 1) - a) =o[atTop] fun _ => (1 : ℝ) :=
      (Asymptotics.isLittleO_one_iff ℝ).2 (by
        simpa using ((tendsto_add_atTop_iff_nat 1).2 hy).sub_const a)
    simpa using (Asymptotics.isBigO_refl (fun t => w (t + 1)) atTop).smul_isLittleO h1
  have h2 := (ho.sum_range (fun t => hw t) hsum').tendsto_inv_smul_nhds_zero
  refine (by simpa using h2.add_const a : Tendsto _ atTop (𝓝 a)).congr' ?_
  filter_upwards [hsum'.eventually_gt_atTop 0] with T hT
  simp only [weightedAverage, sum_Icc_one_eq_sum_range, smul_sub, Finset.sum_sub_distrib,
    ← Finset.sum_smul, smul_smul, inv_mul_cancel₀ hT.ne', one_smul, sub_add_cancel]

/-- An average, with nonnegative weights, of vectors of norm at most `1` has norm at most `1`. -/
theorem norm_weightedAverage_le {w : ℕ → ℝ} {y : ℕ → E} (hw : ∀ t, 0 ≤ w (t + 1))
    (hy : ∀ t, ‖y (t + 1)‖ ≤ 1) (T : ℕ) : ‖weightedAverage w y T‖ ≤ 1 := by
  simp only [weightedAverage, sum_Icc_one_eq_sum_range]
  set S := ∑ t ∈ Finset.range T, w (t + 1)
  have hS : 0 ≤ S := Finset.sum_nonneg fun t _ => hw t
  have hA : ‖∑ t ∈ Finset.range T, w (t + 1) • y (t + 1)‖ ≤ S :=
    (norm_sum_le _ _).trans (Finset.sum_le_sum fun t _ => by
      rw [norm_smul, Real.norm_of_nonneg (hw t)]
      exact mul_le_of_le_one_right (hw t) (hy t))
  rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.2 hS)]
  refine (mul_le_mul_of_nonneg_left hA (inv_nonneg.2 hS)).trans ?_
  rcases hS.eq_or_lt with h | h
  · simp [← h]
  · rw [inv_mul_cancel₀ h.ne']

/-- Averages, with nonnegative weights, are monotone in the averaged real sequence. -/
theorem weightedAverage_mono {w u v : ℕ → ℝ} (hw : ∀ t, 0 ≤ w (t + 1))
    (huv : ∀ t, u (t + 1) ≤ v (t + 1)) (T : ℕ) : weightedAverage w u T ≤ weightedAverage w v T := by
  simp only [weightedAverage, sum_Icc_one_eq_sum_range, smul_eq_mul]
  exact mul_le_mul_of_nonneg_left
    (Finset.sum_le_sum fun t _ => mul_le_mul_of_nonneg_left (huv t) (hw t))
    (inv_nonneg.2 (Finset.sum_nonneg fun t _ => hw t))

/-- A linear functional commutes with averages. -/
theorem map_weightedAverage (G : StrongDual ℝ E) (w : ℕ → ℝ) (y : ℕ → E) (T : ℕ) :
    G (weightedAverage w y T) = weightedAverage w (fun t => G (y t)) T := by
  simp [weightedAverage, map_sum, map_smul]

/-- Appendix A.3, first step of the proof of Lemma 3.9, and part 1 of Lemma 4.1: along a run
`x_t = (1 − λη_t)x_{t−1} − η_tΔ_t` with nonnegative learning rates of divergent sum that
converges to `x∞`, the averaged updates tend to `−λx∞`. -/
theorem tendsto_weightedAverage_run {decay : ℝ} {η : ℕ → ℝ} {x Δ : ℕ → E}
    {xinf : E} (hη : ∀ t, 0 ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, η t) atTop atTop)
    (hx : ∀ t, x (t + 1) = (1 - decay * η (t + 1)) • x t - η (t + 1) • Δ (t + 1))
    (hlim : Tendsto x atTop (𝓝 xinf)) :
    Tendsto (weightedAverage η Δ) atTop (𝓝 (-decay • xinf)) := by
  have hstep (t : ℕ) :
      η (t + 1) • Δ (t + 1) = (x t - x (t + 1)) - decay • (η (t + 1) • x t) := by
    rw [hx t, sub_smul, one_smul, smul_smul]
    abel
  have hid (T : ℕ) : weightedAverage η Δ T = (∑ t ∈ Finset.Icc 1 T, η t)⁻¹ • (x 0 - x T) -
      decay • weightedAverage η (fun t => x (t - 1)) T := by
    simp only [weightedAverage, sum_Icc_one_eq_sum_range, hstep]
    rw [Finset.sum_sub_distrib, Finset.sum_range_sub', ← Finset.smul_sum, smul_sub]
    simp only [Nat.add_sub_cancel]
    rw [smul_comm decay]
  have h1 : Tendsto (fun T => (∑ t ∈ Finset.Icc 1 T, η t)⁻¹ • (x 0 - x T)) atTop (𝓝 0) := by
    simpa using hsum.inv_tendsto_atTop.smul (tendsto_const_nhds.sub hlim)
  have h2 : Tendsto (weightedAverage η fun t => x (t - 1)) atTop (𝓝 xinf) :=
    tendsto_weightedAverage hη hsum (hlim.comp (tendsto_sub_atTop_nat 1))
  have h3 := h1.sub (h2.const_smul decay)
  rw [zero_sub, ← neg_smul] at h3
  exact h3.congr fun T => (hid T).symm

example := tendsto_weightedAverage (E := ℝ) (w := fun _ => 1) (fun _ => zero_le_one)
  (by simpa using tendsto_natCast_atTop_atTop) (tendsto_const_nhds (x := (0 : ℝ)))

example := norm_weightedAverage_le (E := ℝ) (w := fun _ => 1) (y := fun _ => 0)
  (fun _ => zero_le_one) (fun _ => by simp) 3

example := weightedAverage_mono (w := fun _ => 1) (u := fun _ => 0) (v := fun _ => 1)
  (fun _ => zero_le_one) (fun _ => zero_le_one) 3

example := tendsto_weightedAverage_run (E := ℝ) (decay := 1) (η := fun _ => 1) (x := fun _ => 0)
  (Δ := fun _ => 0) (fun _ => zero_le_one) (by simpa using tendsto_natCast_atTop_atTop)
  (fun _ => by simp) tendsto_const_nhds

end Transformer.AdamWImplicitBias
