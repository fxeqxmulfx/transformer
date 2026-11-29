module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BernsteinBound
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.UniformBatch
import Mathlib.Probability.Moments.Variance

/-!
# Variance-sensitive prime-batch spectrum bound

Each quotient is observed with probability at most (1 + ε) / 96, which also
bounds the variance of its indicator. Bernstein's inequality then has a
sample-size coefficient linear in the number of classes near uniformity.
-/

public section

open Finset MeasureTheory ProbabilityTheory Set

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local instance instPrime97Bernstein : Fact (Nat.Prime 97) := ⟨by decide⟩
attribute [local instance] unitQuotientMeasurableSpace97 primeNumeratorMeasurableSpace97
local instance instMeasurableSingletonClassUnits97Bernstein : MeasurableSingletonClass Units97 := ⟨fun _ => trivial⟩

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private theorem measureReal_frequencyDeviation_le_bernstein (b : Units97) (x : ℝ)
    {m : ℕ} (hm : 0 < m) (draw : Fin m → Ω → Units97) (hindep : iIndepFun draw μ)
    (hdraw : ∀ i, Measurable (draw i)) (q : Units97) {δ : ℝ} (hδ : 0 < δ)
    (hLaw : ∀ i, μ.real {ω | draw i ω = q} = primeDivisionFrequency97 b q x) :
    μ.real {ω | δ < |96 * (primeDivisionBatchFrequency97 (fun i => draw i ω) q -
      primeDivisionFrequency97 b q x)|} ≤
      2 * Real.exp (-(m : ℝ) * δ ^ 2 / (192 * (1 + primeDivisionRelativeError97 b x + δ / 3))) := by
  let p := primeDivisionFrequency97 b q x
  let e := primeDivisionRelativeError97 b x
  let I (i : Fin m) : Ω → ℝ := {ω | draw i ω = q}.indicator 1
  let Y (i : Fin m) (ω : Ω) := I i ω - p
  let v := (1 + e) / 96
  let t := (m : ℝ) * (δ / 96)
  have h₀ := (hLaw ⟨0, hm⟩).symm
  have hp₀ : 0 ≤ p := by dsimp [p, primeDivisionFrequency97]; positivity
  have hp₁ : p ≤ 1 := h₀.trans_le measureReal_le_one
  have he : 0 ≤ e := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le b q x)
  have hv : 0 < v := by dsimp [v]; positivity
  have ht : 0 < t := by dsimp [t]; positivity
  have hmi : 0 < (m : ℝ) := Nat.cast_pos.mpr hm
  have hset (i : Fin m) : MeasurableSet {ω | draw i ω = q} :=
    (measurableSet_singleton q).preimage (hdraw i)
  have hI (i : Fin m) : Measurable (I i) := measurable_const.indicator (hset i)
  have hIeq (i : Fin m) (ω : Ω) : I i ω = if draw i ω = q then 1 else 0 := by
    by_cases h : draw i ω = q <;> simp [I, h]
  have hmeas (i : Fin m) : Measurable (Y i) := (hI i).sub_const _
  have hbound (i : Fin m) (ω : Ω) : |Y i ω| ≤ 1 := by
    dsimp only [Y]
    rw [hIeq, abs_le]
    split <;> constructor <;> linarith
  have hmeanI (i : Fin m) : ∫ ω, I i ω ∂μ = p := by
    dsimp only [I]
    rw [integral_indicator_one (hset i), hLaw]
  have hLp (i : Fin m) : MemLp (I i) 2 μ := by
    refine MemLp.of_bound (hI i).aestronglyMeasurable 1 (Filter.Eventually.of_forall fun ω => ?_)
    rw [hIeq]
    split <;> simp
  have hmean (i : Fin m) : ∫ ω, Y i ω ∂μ = 0 := by
    dsimp only [Y]
    rw [integral_sub ((hLp i).integrable (by norm_num)) (integrable_const _), hmeanI]
    simp
  have hvar (i : Fin m) : (∫ ω, Y i ω ^ 2 ∂μ) ≤ v := by
    have heq : I i ^ 2 = I i := by
      funext ω
      rw [Pi.pow_apply, hIeq]
      split <;> simp
    have h := variance_eq_integral (μ := μ) (hI i).aemeasurable
    rw [variance_eq_sub (hLp i), heq, hmeanI] at h
    dsimp only [Y, v]
    rw [← h]
    have hpe := (abs_le.mp (abs_primeDivisionFrequency97_le b q x)).2
    nlinarith only [hpe, sq_nonneg p]
  have hInd : iIndepFun Y μ := by
    convert hindep.comp (fun _ u => (if u = q then (1 : ℝ) else 0) - p)
      (fun _ => measurable_of_countable _) using 1
    funext i ω
    dsimp only [Y]
    rw [hIeq, Function.comp_apply]
  have hNeg : iIndepFun (fun i ω => -Y i ω) μ :=
    hInd.comp (fun _ z => -z) (fun _ => measurable_neg)
  have hu := measureReal_sum_ge_le_bernstein hm Y hInd hmeas hbound hmean hv ht hvar
  have hl := measureReal_sum_ge_le_bernstein hm _ hNeg (fun i => (hmeas i).neg)
    (fun i ω => by simpa only [abs_neg] using hbound i ω)
    (fun i => by rw [integral_neg, hmean, neg_zero]) hv ht
    (fun i => by simpa only [neg_sq] using hvar i)
  have hsum (ω : Ω) : ∑ i, Y i ω =
      (m : ℝ) * (primeDivisionBatchFrequency97 (fun i => draw i ω) q - p) := by
    rw [primeDivisionBatchFrequency97_eq_sum]
    simp only [Y, hIeq, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hex : -t ^ 2 / (2 * ((m : ℝ) * v + t / 3)) =
      -(m : ℝ) * δ ^ 2 / (192 * (1 + e + δ / 3)) := by
    dsimp [v, t]
    field_simp
    ring
  calc
    _ ≤ μ.real ({ω | t ≤ ∑ i, Y i ω} ∪ {ω | t ≤ ∑ i, -Y i ω}) := by
      apply measureReal_mono (h₂ := measure_ne_top _ _)
      intro ω hω
      change δ < |96 * (primeDivisionBatchFrequency97 (fun i => draw i ω) q - p)| at hω
      rw [← not_le, abs_le, not_and_or, not_le, not_le] at hω
      rcases hω with hω | hω
      · right
        simp only [Set.mem_ofPred_eq, Finset.sum_neg_distrib, hsum, t]
        have h := mul_lt_mul_of_pos_left (show δ / 96 <
          -(primeDivisionBatchFrequency97 (fun i => draw i ω) q - p) by linarith) hmi
        linarith
      · left
        change t ≤ ∑ i, Y i ω
        rw [hsum]
        exact mul_le_mul_of_nonneg_left (by linarith) hmi.le
    _ ≤ _ + _ := measureReal_union_le _ _
    _ ≤ _ := by
      rw [hex] at hu hl
      linarith only [hu, hl]

/-- The variance-sensitive sample threshold places the full Gram spectrum
within the same band as the Hoeffding bound, with probability at least 1 - η. -/
theorem one_sub_le_uniformPrimeBatch97_spectrum_bernstein (b : Units97) {x : ℝ} (hx : 2 ≤ x)
    {m : ℕ} (hm : 0 < m) {δ η : ℝ} (hδ : 0 < δ) (hη : 0 < η)
    (hsize : 192 * (1 + primeDivisionRelativeError97 b x + δ / 3) / δ ^ 2 *
      Real.log (192 / η) ≤ m) :
    1 - η ≤ (primeDivisionBatchMeasure97 m x).real {a |
      ∀ z ∈ spectrum ℂ (primeDivisionBatchGram97 (fun i => primeUnitQuotient97 b (a i))),
        z.im = 0 ∧ |z.re - 1| ≤ primeDivisionRelativeError97 b x + δ} := by
  have : IsProbabilityMeasure (primeDivisionBatchMeasure97 m x) :=
    isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  refine one_sub_le_measureReal_primeDivisionBatchSpectrum_of_deviation_le b x _
    (measurable_primeDivisionBatchQuotient97 b) ?_
  let S (q : Units97) := {a : Fin m → primeUnitNumerators97 x | δ <
    |96 * (primeDivisionBatchFrequency97 (fun i => primeUnitQuotient97 b (a i)) q -
      primeDivisionFrequency97 b q x)|}
  let e := primeDivisionRelativeError97 b x
  let D := 192 * (1 + e + δ / 3)
  let r := δ ^ 2 / D
  let ν := primeDivisionBatchMeasure97 m x
  have he₀ : 0 ≤ e := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le b 1 x)
  have hD : 0 < D := by dsimp [D]; positivity
  have hr : 0 < r := div_pos (sq_pos_of_pos hδ) hD
  have hsize' : Real.log (192 / η) ≤ (m : ℝ) * r := by
    have hh := mul_le_mul_of_nonneg_right hsize hr.le
    have he : (D / δ ^ 2 * Real.log (192 / η)) * (δ ^ 2 / D) = Real.log (192 / η) := by
      field_simp [hD.ne', hδ.ne']
    change (D / δ ^ 2 * Real.log (192 / η)) * (δ ^ 2 / D) ≤ (m : ℝ) * r at hh
    rwa [he] at hh
  have he : {a | ∃ q, a ∈ S q} = ⋃ q, S q := by ext; simp
  change ν.real {a | ∃ q, a ∈ S q} ≤ η
  rw [he]
  calc
    _ ≤ ∑ q, ν.real (S q) := measureReal_iUnion_fintype_le S
    _ ≤ ∑ _q : Units97, 2 * Real.exp (-((m : ℝ) * r)) := by
      refine Finset.sum_le_sum fun q _ => ?_
      have hq := measureReal_frequencyDeviation_le_bernstein b x hm _
        (iIndepFun_primeDivisionBatchQuotient97 hx b) (measurable_primeDivisionBatchQuotient97 b)
        q hδ (fun i => measureReal_primeDivisionBatchQuotient97 hx b q i)
      dsimp [r]
      rw [← neg_mul, ← mul_div_assoc]
      exact hq
    _ = 192 * Real.exp (-((m : ℝ) * r)) := by
      simp only [Finset.sum_const, Finset.card_univ, ZMod.card_units, nsmul_eq_mul]
      norm_num
      ring
    _ ≤ 192 * (η / 192) := by
      apply mul_le_mul_of_nonneg_left _ (by norm_num)
      apply (Real.le_log_iff_exp_le (by positivity)).mp
      rw [show Real.log (η / 192) = -Real.log (192 / η) by rw [← Real.log_inv, inv_div]]
      exact neg_le_neg hsize'
    _ = η := by ring

example :=
  let K : ℝ := 192 * (1 + primeDivisionRelativeError97 1 100 + (1 / 2) / 3) /
    (1 / 2) ^ 2 * Real.log (192 / (1 / 2))
  one_sub_le_uniformPrimeBatch97_spectrum_bernstein 1 (x := 100) (by norm_num)
    (m := ⌈K⌉₊ + 1) (Nat.succ_pos _) (δ := 1 / 2) (η := 1 / 2)
    (by norm_num) (by norm_num) ((Nat.le_ceil K).trans (by push_cast; linarith))

end Transformer.Grokking.FiniteRecovery
