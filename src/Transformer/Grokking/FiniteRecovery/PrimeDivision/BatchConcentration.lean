module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BatchGram
public import Mathlib.Probability.Moments.SubGaussian
import Mathlib.MeasureTheory.Measure.Real

/-!
# Concentration of the sampled quotient frequencies

Hoeffding's inequality gives two tails for each indicator of a quotient.
Their union controls the Gram spectrum of a batch sampled with replacement.
-/

public section

open Finset MeasureTheory ProbabilityTheory Set
open scoped NNReal

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩
local notation "Units97" => (ZMod 97)ˣ

/-- Unit quotients carry the discrete measurable space. -/
@[expose, instance_reducible] def unitQuotientMeasurableSpace97 : MeasurableSpace Units97 := ⊤

attribute [local instance] unitQuotientMeasurableSpace97
local instance : MeasurableSingletonClass Units97 := ⟨fun _ => trivial⟩

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private theorem measureReal_batchFrequencyDeviation_le {m : ℕ} (hm : 0 < m)
    (draw : Fin m → Ω → Units97) (hindep : iIndepFun draw μ)
    (hdraw : ∀ i, Measurable (draw i)) (q : Units97) {p δ : ℝ} (hδ : 0 < δ)
    (hp : ∀ i, μ.real {ω | draw i ω = q} = p) :
    μ.real {ω | δ < |96 * (primeDivisionBatchFrequency97 (fun i => draw i ω) q - p)|} ≤
      2 * Real.exp (-2 * (m : ℝ) * (δ / 96) ^ 2) := by
  let V (i : Fin m) (ω : Ω) : ℝ := if draw i ω = q then 1 else 0
  let Y (i : Fin m) (ω : Ω) : ℝ := V i ω - p
  let t := (m : ℝ) * (δ / 96)
  have hmi : 0 < (m : ℝ) := Nat.cast_pos.mpr hm
  have ht : 0 ≤ t := by dsimp [t]; positivity
  have hI (i : Fin m) : MeasurableSet {ω | draw i ω = q} :=
    (measurableSet_singleton q).preimage (hdraw i)
  have hV (i : Fin m) : V i = {ω | draw i ω = q}.indicator (1 : Ω → ℝ) := by
    funext ω
    by_cases h : draw i ω = q <;> simp [V, h]
  have hsub (i : Fin m) : HasSubgaussianMGF (Y i) (1 / 4 : ℝ≥0) μ := by
    have hmean : ∫ ω, V i ω ∂μ = p := by
      rw [hV, integral_indicator_one (hI i), hp]
    have hmeas : Measurable (V i) := by rw [hV]; exact measurable_const.indicator (hI i)
    have h01 : ∀ᵐ ω ∂μ, V i ω ∈ Set.Icc (0 : ℝ) 1 := Filter.Eventually.of_forall fun ω => by
      dsimp [V]
      split <;> norm_num
    have hh := hasSubgaussianMGF_of_mem_Icc hmeas.aemeasurable h01
    rw [hmean] at hh
    norm_num [Y] at hh ⊢
    exact hh
  have hy : iIndepFun Y μ := hindep.comp (fun _ u => (if u = q then (1 : ℝ) else 0) - p)
    (fun _ => measurable_of_countable _)
  have hyn : iIndepFun (fun i => -Y i) μ := hy.comp (fun _ u => -u) (fun _ => measurable_neg)
  have hup := HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun hy
    (s := Finset.univ) (fun i _ => hsub i) ht
  have hlo := HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun hyn
    (s := Finset.univ) (fun i _ => (hsub i).neg) ht
  have hex : Real.exp (-t ^ 2 / (2 * ∑ _i : Fin m, (1 / 4 : ℝ))) =
      Real.exp (-2 * (m : ℝ) * (δ / 96) ^ 2) := by
    congr 1
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    dsimp [t]
    field_simp; ring
  have hsum (ω : Ω) : ∑ i : Fin m, Y i ω =
      (m : ℝ) * (primeDivisionBatchFrequency97 (fun i => draw i ω) q - p) := by
    rw [primeDivisionBatchFrequency97_eq_sum]
    simp only [Y, V, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp
  calc
    _ ≤ μ.real ({ω | t ≤ ∑ i : Fin m, Y i ω} ∪ {ω | t ≤ ∑ i : Fin m, (-Y i) ω}) := by
      apply measureReal_mono (h₂ := measure_ne_top _ _)
      intro ω hω
      change δ < |96 * (primeDivisionBatchFrequency97 (fun i => draw i ω) q - p)| at hω
      rw [← not_le, abs_le, not_and_or, not_le, not_le] at hω
      rcases hω with hω | hω
      · right
        simp only [Set.mem_ofPred_eq, Pi.neg_apply, Finset.sum_neg_distrib, hsum, t]
        have h := mul_lt_mul_of_pos_left (show δ / 96 <
          -(primeDivisionBatchFrequency97 (fun i => draw i ω) q - p) by linarith) hmi
        linarith
      · left
        change t ≤ ∑ i : Fin m, Y i ω
        rw [hsum]
        exact mul_le_mul_of_nonneg_left (by linarith) hmi.le
    _ ≤ μ.real {ω | t ≤ ∑ i : Fin m, Y i ω} + μ.real {ω | t ≤ ∑ i : Fin m, (-Y i) ω} :=
      measureReal_union_le _ _
    _ ≤ _ := by
      push_cast at hup hlo
      rw [hex] at hup hlo
      linarith only [hup, hlo]

/-- For independent draws with the prime quotient distribution, the probability
of a deviation of any scaled class frequency is bounded by the two-sided Hoeffding union bound. -/
theorem measureReal_primeDivisionBatchDeviation_le (b : Units97) (x : ℝ)
    {m : ℕ} (hm : 0 < m) (draw : Fin m → Ω → Units97) (hindep : iIndepFun draw μ)
    (hdraw : ∀ i, Measurable (draw i)) (hLaw : ∀ i q,
      μ.real {ω | draw i ω = q} = primeDivisionFrequency97 b q x) {δ : ℝ} (hδ : 0 < δ) :
    μ.real {ω | ∃ q : Units97, δ < |96 * (primeDivisionBatchFrequency97 (fun i => draw i ω) q -
      primeDivisionFrequency97 b q x)|} ≤ 192 * Real.exp (-2 * (m : ℝ) * (δ / 96) ^ 2) := by
  let S (q : Units97) := {ω | δ < |96 * (primeDivisionBatchFrequency97 (fun i => draw i ω) q -
    primeDivisionFrequency97 b q x)|}
  have he : {ω | ∃ q : Units97, ω ∈ S q} = ⋃ q, S q := by ext; simp
  change μ.real {ω | ∃ q : Units97, ω ∈ S q} ≤ _
  rw [he]
  refine (measureReal_iUnion_fintype_le S).trans ?_
  calc
    _ ≤ ∑ _q : Units97, 2 * Real.exp (-2 * (m : ℝ) * (δ / 96) ^ 2) := by
      exact Finset.sum_le_sum fun q _ =>
        measureReal_batchFrequencyDeviation_le hm draw hindep hdraw q hδ (fun i => hLaw i q)
    _ = _ := by simp only [Finset.sum_const, Finset.card_univ, ZMod.card_units, nsmul_eq_mul]; norm_num; ring

omit [MeasurableSpace Ω] [IsProbabilityMeasure μ] in
private theorem primeDivisionBatchSpectrum_failure_subset_deviation (b : Units97) (x : ℝ)
    {m : ℕ} (draw : Fin m → Ω → Units97) (δ : ℝ) :
    {ω | ∃ z ∈ spectrum ℂ (primeDivisionBatchGram97 (fun i => draw i ω)),
      z.im ≠ 0 ∨ primeDivisionRelativeError97 b x + δ < |z.re - 1|} ⊆
    {ω | ∃ q : Units97, δ < |96 * (primeDivisionBatchFrequency97 (fun i => draw i ω) q -
      primeDivisionFrequency97 b q x)|} := by
  intro ω hω
  by_contra hall
  obtain ⟨z, hz, hf⟩ := hω
  have he (q : Units97) :
      |96 * (primeDivisionBatchFrequency97 (fun i => draw i ω) q - primeDivisionFrequency97 b q x)| ≤ δ :=
    not_lt.mp (fun h => hall ⟨q, h⟩)
  obtain ⟨hz₀, hle⟩ := primeDivisionBatchGram97_spectrum_le_of_deviation b x _ he z hz
  exact hf.elim (fun h => h hz₀) (fun h => h.not_ge hle)

/-- The same bound controls failures of the real spectral interval
`1 ± (ε_X + δ)` for the batch Gram. -/
theorem measureReal_primeDivisionBatchSpectrum_failure_le (b : Units97) (x : ℝ)
    {m : ℕ} (hm : 0 < m) (draw : Fin m → Ω → Units97) (hindep : iIndepFun draw μ)
    (hdraw : ∀ i, Measurable (draw i)) (hLaw : ∀ i q,
      μ.real {ω | draw i ω = q} = primeDivisionFrequency97 b q x) {δ : ℝ} (hδ : 0 < δ) :
    μ.real {ω | ∃ z ∈ spectrum ℂ (primeDivisionBatchGram97 (fun i => draw i ω)),
      z.im ≠ 0 ∨ primeDivisionRelativeError97 b x + δ < |z.re - 1|} ≤
      192 * Real.exp (-2 * (m : ℝ) * (δ / 96) ^ 2) := by
  exact (measureReal_mono (primeDivisionBatchSpectrum_failure_subset_deviation b x draw δ)).trans
    (measureReal_primeDivisionBatchDeviation_le b x hm draw hindep hdraw hLaw hδ)

private theorem exp_batch_tail_le {m : ℕ} {δ η : ℝ} (hδ : 0 < δ) (hη : 0 < η)
    (hm : (96 : ℝ) ^ 2 / (2 * δ ^ 2) * Real.log (192 / η) ≤ m) :
    192 * Real.exp (-2 * (m : ℝ) * (δ / 96) ^ 2) ≤ η := by
  have hs : 0 ≤ 2 * (δ / 96) ^ 2 := by positivity
  have hscale := mul_le_mul_of_nonneg_right hm hs
  have hcancel :
      ((96 : ℝ) ^ 2 / (2 * δ ^ 2) * Real.log (192 / η)) * (2 * (δ / 96) ^ 2) =
        Real.log (192 / η) := by
    field_simp [hδ.ne']
  rw [hcancel] at hscale
  have hlog : -2 * (m : ℝ) * (δ / 96) ^ 2 ≤ Real.log (η / 192) := calc
    _ = -((m : ℝ) * (2 * (δ / 96) ^ 2)) := by ring
    _ ≤ -Real.log (192 / η) := neg_le_neg hscale
    _ = _ := by rw [← Real.log_inv, inv_div]
  calc
    _ ≤ 192 * (η / 192) :=
      mul_le_mul_of_nonneg_left ((Real.le_log_iff_exp_le (by positivity)).mp hlog) (by norm_num)
    _ = η := by ring

/-- A bound on simultaneous class frequency deviations gives a lower bound
on the probability of the corresponding spectral interval. -/
theorem one_sub_le_measureReal_primeDivisionBatchSpectrum_of_deviation_le
    (b : Units97) (x : ℝ) {m : ℕ} (draw : Fin m → Ω → Units97)
    (hdraw : ∀ i, Measurable (draw i)) {δ η : ℝ}
    (h : μ.real {ω | ∃ q : Units97, δ < |96 * (primeDivisionBatchFrequency97 (fun i => draw i ω) q -
      primeDivisionFrequency97 b q x)|} ≤ η) :
    1 - η ≤ μ.real {ω | ∀ z ∈ spectrum ℂ (primeDivisionBatchGram97 (fun i => draw i ω)),
      z.im = 0 ∧ |z.re - 1| ≤ primeDivisionRelativeError97 b x + δ} := by
  let good : Set (Fin m → Units97) := {batch | ∀ z ∈ spectrum ℂ (primeDivisionBatchGram97 batch),
    z.im = 0 ∧ |z.re - 1| ≤ primeDivisionRelativeError97 b x + δ}
  have hg : MeasurableSet good := (Set.to_countable good).measurableSet
  have hmeas : Measurable (fun ω i => draw i ω) := Measurable.of_eval hdraw
  have hbad : μ.real ((fun ω i => draw i ω) ⁻¹' good)ᶜ ≤ η := by
    convert (measureReal_mono (primeDivisionBatchSpectrum_failure_subset_deviation b x draw δ)).trans h using 2
    ext ω
    simp only [good, Set.mem_compl_iff, Set.mem_preimage, Set.mem_ofPred_eq,
      not_forall, not_and_or, not_le, exists_prop]
  have hu : μ.real univ = 1 := by simp [measureReal_def]
  rw [measureReal_compl (hg.preimage hmeas), hu] at hbad
  change 1 - η ≤ μ.real ((fun ω i => draw i ω) ⁻¹' good)
  linarith only [hbad]

/-- The logarithmic sample-size threshold gives the spectral interval
with probability at least `1 - η`. -/
theorem one_sub_le_measureReal_primeDivisionBatchSpectrum (b : Units97) (x : ℝ)
    {m : ℕ} (hm : 0 < m) (draw : Fin m → Ω → Units97) (hindep : iIndepFun draw μ)
    (hdraw : ∀ i, Measurable (draw i)) (hLaw : ∀ i q,
      μ.real {ω | draw i ω = q} = primeDivisionFrequency97 b q x) {δ η : ℝ}
    (hδ : 0 < δ) (hη : 0 < η)
    (hsize : (96 : ℝ) ^ 2 / (2 * δ ^ 2) * Real.log (192 / η) ≤ m) :
    1 - η ≤ μ.real {ω | ∀ z ∈ spectrum ℂ (primeDivisionBatchGram97 (fun i => draw i ω)),
      z.im = 0 ∧ |z.re - 1| ≤ primeDivisionRelativeError97 b x + δ} := by
  exact one_sub_le_measureReal_primeDivisionBatchSpectrum_of_deviation_le b x draw hdraw
    ((measureReal_primeDivisionBatchDeviation_le b x hm draw hindep hdraw hLaw hδ).trans
      (exp_batch_tail_le hδ hη hsize))

end Transformer.Grokking.FiniteRecovery
