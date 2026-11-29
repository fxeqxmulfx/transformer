module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.AttentionRatioConcentration
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.PrimeSignedProduct
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BatchConcentration

/-!
# Attention ratios for flat and prime quotient laws

Hold the score and value at each class and lag fixed. A relative
perturbation of every class mass controls each weighted sum and hence
the ratio. The sampled ratio has the additional Bernstein error.
-/

@[expose] public section

open Finset MeasureTheory ProbabilityTheory Set

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local instance (priority := 2000) instAttentionLawUnitsSpace97 : MeasurableSpace Units97 :=
  unitQuotientMeasurableSpace97
local instance instAttentionLawSingleton97 : MeasurableSingletonClass Units97 := ⟨fun _ => trivial⟩

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private theorem integral_of_quotient_law (draw : Ω → Units97) (hm : Measurable draw)
    (p : Units97 → ℝ) (hp : ∀ q, μ.real {ω | draw ω = q} = p q) (f : Units97 → ℝ) :
    (∫ ω, f (draw ω) ∂μ) = ∑ q, p q * f q := by
  let S (q : Units97) := {ω | draw ω = q}
  have hS (q : Units97) : MeasurableSet (S q) := (measurableSet_singleton q).preimage hm
  have he (ω : Ω) : f (draw ω) =
      ∑ q : Units97, (S q).indicator (fun _ => f q) ω := by
    classical
    simp only [S, Set.indicator, Set.mem_ofPred_eq]
    simp
  simp_rw [he]
  rw [integral_finsetSum _ (fun q _ => (integrable_const _).indicator (hS q))]
  simp_rw [integral_indicator_const _ (hS _), smul_eq_mul, S, hp]

private theorem abs_law_weight_sum_sub_le {N : ℕ} {η : ℝ}
    (p f : Fin N → Units97 → ℝ) (hp : ∀ i q, |96 * p i q - 1| ≤ η)
    (hf : ∀ i q, 0 ≤ f i q) :
    |(∑ i, ∑ q, p i q * f i q) - ∑ i, ∑ q, (1 / 96 : ℝ) * f i q| ≤
      η * (∑ i, ∑ q, (1 / 96 : ℝ) * f i q) := by
  rw [← sum_sub_distrib]
  simp_rw [← sum_sub_distrib, ← sub_mul, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ =>
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun q _ => ?_))
  rw [abs_mul, abs_of_nonneg (hf i q),
    show p i q - 1 / 96 = (96 * p i q - 1) / 96 by ring,
    abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 96)]
  exact (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (hp i q) (by norm_num)) (hf i q))
    |>.trans_eq (by ring)

private theorem abs_normalized_law_sub_le {A D A₀ D₀ η : ℝ}
    (hη₀ : 0 ≤ η) (hη : η < 1) (hD : 0 < D)
    (hA₀ : 0 ≤ A₀) (hA₀D₀ : A₀ ≤ D₀)
    (hA : |A - A₀| ≤ η * A₀) (h₀ : |D - D₀| ≤ η * D₀) :
    |A / D - A₀ / D₀| ≤ 2 * η / (1 - η) := by
  have hD₀ : 0 < D₀ := by
    by_contra! hb
    have hh := mul_nonpos_of_nonneg_of_nonpos hη₀ hb
    linarith only [(abs_le.mp h₀).2, hh, hD, hb]
  have hlow : (1 - η) * D₀ ≤ D := by linarith only [(abs_le.mp h₀).1]
  have heq : A / D - A₀ / D₀ = ((A - A₀) - (A₀ / D₀) * (D - D₀)) / D := by
    field_simp
    ring
  have hquot : |A₀ / D₀| ≤ 1 := by
    rw [abs_of_nonneg (div_nonneg hA₀ hD₀.le)]
    exact (div_le_one hD₀).mpr hA₀D₀
  rw [heq, abs_div, abs_of_pos hD]
  have hb : |(A - A₀) - (A₀ / D₀) * (D - D₀)| ≤ 2 * η * D₀ := by
    refine (abs_sub _ _).trans ?_
    rw [abs_mul]
    have hh := mul_le_mul hquot h₀ (abs_nonneg _) zero_le_one
    have hA' := mul_le_mul_of_nonneg_left hA₀D₀ hη₀
    nlinarith only [hA, hh, hA']
  calc
    _ ≤ (2 * η * D₀) / D := div_le_div_of_nonneg_right hb hD.le
    _ ≤ (2 * η * D₀) / ((1 - η) * D₀) :=
      div_le_div_of_nonneg_left (by positivity) (mul_pos (sub_pos.mpr hη) hD₀) hlow
    _ = _ := by field_simp

/-- The population ratio for uniform quotient mass at each lag, holding the
weight and value functions fixed. -/
noncomputable def uniformQuotientAttention97 {N : ℕ} (W V : Fin N → Units97 → ℝ) : ℝ :=
  (∑ i, ∑ q, (1 / 96 : ℝ) * (W i q * V i q)) / ∑ i, ∑ q, (1 / 96 : ℝ) * W i q

/-- Independent quotient keys have both a Bernstein sampling error and
a deterministic error from changing the quotient law. -/
theorem measureReal_primeQuotientAttention_deviation_le {N : ℕ}
    (draw : Fin N → Ω → Units97) (hd : ∀ i, Measurable (draw i)) (hi : iIndepFun draw μ)
    (p W V : Fin N → Units97 → ℝ) (hLaw : ∀ i q, μ.real {ω | draw i ω = q} = p i q)
    (hW : ∀ i q, W i q ∈ Set.Icc (0 : ℝ) 1) (hV : ∀ i q, V i q ∈ Set.Icc (0 : ℝ) 1)
    {η t : ℝ} (hη₀ : 0 ≤ η) (hη : η < 1) (hp : ∀ i q, |96 * p i q - 1| ≤ η)
    (ht : 0 < t) (hSmall : t ≤ (∑ i, ∫ ω, W i (draw i ω) ∂μ) / 2) :
    let S := ∑ i, ∫ ω, W i (draw i ω) ∂μ
    μ.real {ω | 4 * t / S + 2 * η / (1 - η) <
      |((∑ i, W i (draw i ω) * V i (draw i ω)) / ∑ i, W i (draw i ω)) -
        uniformQuotientAttention97 W V|} ≤
      4 * Real.exp (-t ^ 2 / (2 * (S + t / 3))) := by
  dsimp only
  let w (i : Fin N) (ω : Ω) := W i (draw i ω)
  let v (i : Fin N) (ω : Ω) := V i (draw i ω)
  let S := ∑ i, ∫ ω, w i ω ∂μ
  let A := ∑ i, ∫ ω, w i ω * v i ω ∂μ
  let S₀ := ∑ i, ∑ q, (1 / 96 : ℝ) * W i q
  let A₀ := ∑ i, ∑ q, (1 / 96 : ℝ) * (W i q * V i q)
  have hi' : iIndepFun (fun i ω => (w i ω, v i ω)) μ :=
    hi.comp (fun i q => (W i q, V i q)) (fun _ => measurable_of_countable _)
  have hw (i : Fin N) : Measurable (w i) := (measurable_of_countable _).comp (hd i)
  have hv (i : Fin N) : Measurable (v i) := (measurable_of_countable _).comp (hd i)
  have hS : 0 < S := by linarith
  have hSi (i : Fin N) := integral_of_quotient_law (draw i) (hd i) (p i) (hLaw i) (W i)
  have hAi (i : Fin N) := integral_of_quotient_law (draw i) (hd i) (p i) (hLaw i)
    (fun q => W i q * V i q)
  have hSb : |S - S₀| ≤ η * S₀ := by
    dsimp [S, S₀, w]
    simp_rw [hSi]
    exact abs_law_weight_sum_sub_le p W hp (fun i q => (hW i q).1)
  have hAb : |A - A₀| ≤ η * A₀ := by
    dsimp [A, A₀, w, v]
    simp_rw [hAi]
    exact abs_law_weight_sum_sub_le p (fun i q => W i q * V i q) hp
      (fun i q => mul_nonneg (hW i q).1 (hV i q).1)
  have hA₀ : 0 ≤ A₀ := by
    exact sum_nonneg fun i _ => sum_nonneg fun q _ =>
      mul_nonneg (by norm_num) (mul_nonneg (hW i q).1 (hV i q).1)
  have hA₀S₀ : A₀ ≤ S₀ := by
    exact sum_le_sum fun i _ => sum_le_sum fun q _ =>
      mul_le_mul_of_nonneg_left (mul_le_of_le_one_right (hW i q).1 (hV i q).2) (by norm_num)
  have hb := abs_normalized_law_sub_le hη₀ hη hS hA₀ hA₀S₀ hAb hSb
  have hprob := measureReal_attentionRatio_deviation_le w v hi' hw hv
    (fun i ω => hW i (draw i ω)) (fun i ω => hV i (draw i ω)) ht hSmall
  let R (ω : Ω) := (∑ i, w i ω * v i ω) / ∑ i, w i ω
  have hsub : {ω | 4 * t / S + 2 * η / (1 - η) < |R ω - uniformQuotientAttention97 W V|} ⊆
      {ω | 4 * t / S < |R ω - A / S|} := by
    intro ω hω
    have htriangle := abs_sub_le (R ω) (A / S) (A₀ / S₀)
    change 4 * t / S + 2 * η / (1 - η) < |R ω - A₀ / S₀| at hω
    change 4 * t / S < |R ω - A / S|
    linarith only [htriangle, hω, hb]
  exact (measureReal_mono hsub (measure_ne_top _ _)).trans hprob

end Transformer.Grokking.FiniteRecovery
