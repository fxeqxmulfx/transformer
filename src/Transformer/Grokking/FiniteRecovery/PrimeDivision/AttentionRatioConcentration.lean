module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BernsteinBound
import Mathlib.Probability.Moments.Variance

/-!
# Bernstein bounds for a normalized weighted context

Weights and values can depend on the same key. Independence is needed
only between the pairs at different positions. Each centered summand's
variance is bounded by the mean weight at that position.
-/

@[expose] public section

open Filter Finset MeasureTheory ProbabilityTheory Set
open scoped ENNReal

namespace Transformer.Grokking.FiniteRecovery

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private theorem measureReal_abs_weight_sum_sub_le_bernstein {N : ℕ}
    (X : Fin N → Ω → ℝ) (hind : iIndepFun X μ) (hm : ∀ i, Measurable (X i))
    (hX : ∀ i ω, X i ω ∈ Set.Icc (0 : ℝ) 1)
    (v : Fin N → ℝ) (hv : ∀ i, (∫ ω, X i ω ∂μ) ≤ v i)
    (hV : 0 < ∑ i, v i) {t : ℝ} (ht : 0 < t) :
    μ.real {ω | t ≤ |(∑ i, X i ω) - ∑ i, ∫ a, X i a ∂μ|} ≤
      2 * Real.exp (-t ^ 2 / (2 * ((∑ i, v i) + t / 3))) := by
  let a (i : Fin N) := ∫ ω, X i ω ∂μ
  let Y (i : Fin N) (ω : Ω) := X i ω - a i
  have hLp (i : Fin N) : MemLp (X i) 2 μ := MemLp.of_bound (hm i).aestronglyMeasurable 1
    (Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hX i ω).1]
      exact (hX i ω).2)
  have hIb (i : Fin N) : a i ∈ Set.Icc (0 : ℝ) 1 := by
    refine ⟨integral_nonneg fun ω => (hX i ω).1, ?_⟩
    simpa using integral_mono ((hLp i).integrable (by norm_num))
      (integrable_const (1 : ℝ)) (fun ω => (hX i ω).2)
  have hYm (i : Fin N) : Measurable (Y i) := (hm i).sub measurable_const
  have hYb (i : Fin N) (ω : Ω) : |Y i ω| ≤ 1 := by
    rw [abs_le]
    dsimp [Y]
    exact ⟨by linarith [(hIb i).2, (hX i ω).1], by linarith [(hIb i).1, (hX i ω).2]⟩
  have hMean (i : Fin N) : (∫ ω, Y i ω ∂μ) = 0 := by
    dsimp only [Y]
    rw [integral_sub ((hLp i).integrable (by norm_num)) (integrable_const _)]
    simp [a]
  have hVar (i : Fin N) : (∫ ω, Y i ω ^ 2 ∂μ) ≤ v i := by
    have hYLp : MemLp (Y i) 2 μ := (hLp i).sub (memLp_const _)
    have he := variance_eq_sub hYLp
    simp only [Pi.pow_apply, hMean, zero_pow (by decide : (2 : ℕ) ≠ 0), sub_zero] at he
    rw [← he, variance_sub_const (hm i).aestronglyMeasurable, variance_eq_sub (hLp i)]
    have hb : (∫ ω, X i ω ^ 2 ∂μ) ≤ a i :=
      integral_mono (hLp i).integrable_sq ((hLp i).integrable (by norm_num))
        (fun ω => by simpa only [pow_two] using mul_le_of_le_one_right (hX i ω).1 (hX i ω).2)
    exact (sub_le_self _ (sq_nonneg _)).trans (hb.trans (hv i))
  have hYi : iIndepFun Y μ := hind.comp (fun i z => z - a i) (fun _ => measurable_id.sub_const _)
  have hNi : iIndepFun (fun i ω => -Y i ω) μ :=
    hYi.comp (fun _ z => -z) (fun _ => measurable_neg)
  have hUpper := measureReal_sum_ge_le_bernstein_of_sum_bounds Y hYi hYm hYb hMean hV ht hVar
  have hLower := measureReal_sum_ge_le_bernstein_of_sum_bounds _ hNi (fun i => (hYm i).neg)
    (fun i ω => by simpa only [abs_neg] using hYb i ω)
    (fun i => by rw [integral_neg, hMean, neg_zero]) hV ht
    (fun i => by simpa only [neg_sq] using hVar i)
  have hsum (ω : Ω) : (∑ i, Y i ω) = (∑ i, X i ω) - ∑ i, a i := by
    simp only [Y, sum_sub_distrib]
  calc
    _ ≤ μ.real ({ω | t ≤ ∑ i, Y i ω} ∪ {ω | t ≤ ∑ i, -Y i ω}) := by
      apply measureReal_mono (h₂ := measure_ne_top _ _)
      intro ω hω
      change t ≤ |(∑ i, X i ω) - ∑ i, a i| at hω
      rw [← hsum, le_abs] at hω
      rcases hω with hω | hω
      · exact Or.inl hω
      · right
        simpa only [Set.mem_ofPred_eq, sum_neg_distrib] using hω
    _ ≤ _ + _ := measureReal_union_le _ _
    _ ≤ _ := by linarith only [hUpper, hLower]

private theorem abs_ratio_sub_le {A S N Z t : ℝ} (hA₀ : 0 ≤ A) (hAS : A ≤ S)
    (ht : 0 < t) (hSmall : t ≤ S / 2) (hN : |N - A| ≤ t) (hZ : |Z - S| ≤ t) :
    |N / Z - A / S| ≤ 4 * t / S := by
  have hS : 0 < S := by linarith
  have hZ' : S / 2 ≤ Z := by linarith [(abs_le.mp hZ).1]
  have hZ₀ : 0 < Z := by linarith
  have hA : |A / S| ≤ 1 := by
    rw [abs_of_nonneg (div_nonneg hA₀ hS.le)]
    exact (div_le_one hS).mpr hAS
  have he : N / Z - A / S = ((N - A) - (A / S) * (Z - S)) / Z := by
    field_simp
    ring
  rw [he, abs_div, abs_of_pos hZ₀]
  have hb : |(N - A) - (A / S) * (Z - S)| ≤ 2 * t := by
    refine (abs_sub _ _).trans ?_
    rw [abs_mul]
    have hh := mul_le_mul hA hZ (abs_nonneg _) zero_le_one
    linarith only [hN, hh]
  calc
    _ ≤ (2 * t) / Z := div_le_div_of_nonneg_right hb hZ₀.le
    _ ≤ (2 * t) / (S / 2) := div_le_div_of_nonneg_left (by positivity) (by positivity) hZ'
    _ = _ := by ring

/-- Independent bounded weight-value pairs concentrate around the ratio of
their summed expectations, with total expected weight as the variance proxy. -/
theorem measureReal_attentionRatio_deviation_le {N : ℕ} (W V : Fin N → Ω → ℝ)
    (hind : iIndepFun (fun i ω => (W i ω, V i ω)) μ)
    (hmW : ∀ i, Measurable (W i)) (hmV : ∀ i, Measurable (V i))
    (hW : ∀ i ω, W i ω ∈ Set.Icc (0 : ℝ) 1) (hV : ∀ i ω, V i ω ∈ Set.Icc (0 : ℝ) 1)
    {t : ℝ} (ht : 0 < t) (hSmall : t ≤ (∑ i, ∫ ω, W i ω ∂μ) / 2) :
    let S := ∑ i, ∫ ω, W i ω ∂μ
    let A := ∑ i, ∫ ω, W i ω * V i ω ∂μ
    μ.real {ω | 4 * t / S < |((∑ i, W i ω * V i ω) / ∑ i, W i ω) - A / S|} ≤
      4 * Real.exp (-t ^ 2 / (2 * (S + t / 3))) := by
  dsimp only
  let X (i : Fin N) (ω : Ω) := W i ω * V i ω
  let v (i : Fin N) := ∫ ω, W i ω ∂μ
  let S := ∑ i, v i
  let A := ∑ i, ∫ ω, X i ω ∂μ
  have hS : 0 < S := by linarith
  have hWi : iIndepFun W μ := hind.comp (fun _ z => z.1) (fun _ => measurable_fst)
  have hXi : iIndepFun X μ := hind.comp (fun _ z => z.1 * z.2)
    (fun _ => measurable_fst.mul measurable_snd)
  have hXm (i : Fin N) : Measurable (X i) := (hmW i).mul (hmV i)
  have hXW (i : Fin N) (ω : Ω) : X i ω ≤ W i ω :=
    mul_le_of_le_one_right (hW i ω).1 (hV i ω).2
  have hX (i : Fin N) (ω : Ω) : X i ω ∈ Set.Icc (0 : ℝ) 1 :=
    ⟨mul_nonneg (hW i ω).1 (hV i ω).1, (hXW i ω).trans (hW i ω).2⟩
  have hInt (Y : Ω → ℝ) (hYm : Measurable Y) (hY : ∀ ω, Y ω ∈ Set.Icc (0 : ℝ) 1) :
      Integrable Y μ := (MemLp.of_bound (p := 2) hYm.aestronglyMeasurable 1
        (Eventually.of_forall fun ω => by
          rw [Real.norm_eq_abs, abs_of_nonneg (hY ω).1]
          exact (hY ω).2)).integrable (by norm_num)
  have hAv (i : Fin N) : (∫ ω, X i ω ∂μ) ≤ v i :=
    integral_mono (hInt _ (hXm i) (hX i)) (hInt _ (hmW i) (hW i)) (hXW i)
  have hA₀ : 0 ≤ A := Finset.sum_nonneg fun i _ => integral_nonneg fun ω => (hX i ω).1
  have hAS : A ≤ S := Finset.sum_le_sum fun i _ => hAv i
  let EN := {ω | t ≤ |(∑ i, X i ω) - A|}
  let EZ := {ω | t ≤ |(∑ i, W i ω) - S|}
  have hEN := measureReal_abs_weight_sum_sub_le_bernstein X hXi hXm hX v hAv hS ht
  have hEZ := measureReal_abs_weight_sum_sub_le_bernstein W hWi hmW hW v (fun _ => le_rfl) hS ht
  change μ.real {ω | 4 * t / S < |((∑ i, X i ω) / ∑ i, W i ω) - A / S|} ≤ _
  calc
    _ ≤ μ.real (EN ∪ EZ) := by
      apply measureReal_mono (h₂ := measure_ne_top _ _)
      intro ω hω
      by_contra h
      have hn : ¬ ω ∈ EN := fun hn => h (Or.inl hn)
      have hz : ¬ ω ∈ EZ := fun hz => h (Or.inr hz)
      exact (not_lt_of_ge (abs_ratio_sub_le hA₀ hAS ht hSmall
        (lt_of_not_ge hn).le (lt_of_not_ge hz).le)) hω
    _ ≤ _ + _ := measureReal_union_le _ _
    _ ≤ _ := by
      change μ.real EN ≤ _ at hEN
      change μ.real EZ ≤ _ at hEZ
      linarith only [hEN, hEZ]

end Transformer.Grokking.FiniteRecovery
