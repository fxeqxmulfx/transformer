module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseCovariance
import Mathlib.Data.Nat.Dist

/-!
# Mean-square error of the averaged readout

Geometrically decaying cross moments make the double sum of correlations
grow at most linearly in the averaging horizon. Division by its square
gives the inverse-time bound.
-/

@[expose] public section

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace Transformer.Grokking.FiniteRecovery

private theorem sum_pow_natDist_le (i T : ℕ) {r : ℝ} (hr₀ : 0 ≤ r) (hr : r < 1) :
    (∑ j ∈ Finset.range T, r ^ Nat.dist i j) ≤ 2 / (1 - r) := by
  let S := (Finset.range T).filter fun j => i ≤ j
  let U := (Finset.range T).filter fun j => ¬ i ≤ j
  have hS : Set.InjOn (fun j : ℕ => j - i) (S : Set ℕ) := by
    intro u hu v hv h
    have hu' := (Finset.mem_filter.mp hu).2
    have hv' := (Finset.mem_filter.mp hv).2
    change u - i = v - i at h
    omega
  have hU : Set.InjOn (fun j : ℕ => i - j) (U : Set ℕ) := by
    intro u hu v hv h
    have hu' := (Finset.mem_filter.mp hu).2
    have hv' := (Finset.mem_filter.mp hv).2
    change i - u = i - v at h
    omega
  rw [← Finset.sum_filter_add_sum_filter_not (Finset.range T) (fun j => i ≤ j)]
  change (∑ j ∈ S, r ^ Nat.dist i j) + (∑ j ∈ U, r ^ Nat.dist i j) ≤ _
  have h₁ : (∑ j ∈ S, r ^ Nat.dist i j) ≤ (1 - r)⁻¹ := by
    calc
      _ = ∑ k ∈ S.image (fun j => j - i), r ^ k := by
        rw [Finset.sum_image hS]
        exact Finset.sum_congr rfl fun j hj => by rw [Nat.dist_eq_sub_of_le (Finset.mem_filter.mp hj).2]
      _ ≤ ∑' k : ℕ, r ^ k := Summable.sum_le_tsum _ (fun _ _ => pow_nonneg hr₀ _)
        (hasSum_geometric_of_lt_one hr₀ hr).summable
      _ = _ := tsum_geometric_of_lt_one hr₀ hr
  have h₂ : (∑ j ∈ U, r ^ Nat.dist i j) ≤ (1 - r)⁻¹ := by
    calc
      _ = ∑ k ∈ U.image (fun j => i - j), r ^ k := by
        rw [Finset.sum_image hU]
        exact Finset.sum_congr rfl fun j hj => by
          rw [Nat.dist_eq_sub_of_le_right (le_of_lt (lt_of_not_ge (Finset.mem_filter.mp hj).2))]
      _ ≤ ∑' k : ℕ, r ^ k := Summable.sum_le_tsum _ (fun _ _ => pow_nonneg hr₀ _)
        (hasSum_geometric_of_lt_one hr₀ hr).summable
      _ = _ := tsum_geometric_of_lt_one hr₀ hr
  rw [div_eq_mul_inv, two_mul]
  exact add_le_add h₁ h₂

/-- The average of the first T coordinate errors has mean square at most
2 B / ((1 - |a|) T) when B bounds their second moments and a is the mean multiplier. -/
theorem integral_sq_average_noisyQuotientError97_le {Ω : Type*} [MeasurableSpace Ω]
    {μ : Measure Ω} [IsProbabilityMeasure μ] (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hmA : ∀ t, Measurable (A t)) (hmZ : ∀ t, Measurable (Z t))
    (hA : ∀ t, MemLp (A t) ⊤ μ) (hZ : ∀ t, MemLp (Z t) 2 μ)
    (hind : iIndepFun (fun t ω => (A t ω, Z t ω)) μ)
    {a B : ℝ} (ha : |a| < 1) (hmeanA : ∀ t, (∫ ω, A t ω ∂μ) = a)
    (hmeanZ : ∀ t, (∫ ω, Z t ω ∂μ) = 0)
    (hB : ∀ t, (∫ ω, noisyQuotientError97 A Z e₀ t ω ^ 2 ∂μ) ≤ B)
    {T : ℕ} (hT : 0 < T) :
    (∫ ω, ((∑ t ∈ Finset.range T, noisyQuotientError97 A Z e₀ t ω) / T) ^ 2 ∂μ) ≤
      2 * B / ((1 - |a|) * T) := by
  let E := noisyQuotientError97 A Z e₀
  have hI (t : ℕ) : MemLp (E t) 2 μ := memLp_noisyQuotientError97 A Z e₀ hA hZ t
  have hB₀ : 0 ≤ B := (integral_nonneg fun _ => sq_nonneg _).trans (hB 0)
  have hCovUp {i j : ℕ} (hij : i ≤ j) :
      (∫ ω, E i ω * E j ω ∂μ) ≤ |a| ^ (j - i) * B := by
    have h := integral_mul_noisyQuotientError97_lag A Z e₀ hmA hmZ hA hZ hind hmeanA hmeanZ i (j - i)
    rw [Nat.add_sub_of_le hij] at h
    change (∫ ω, E i ω * E j ω ∂μ) = a ^ (j - i) * ∫ ω, E i ω ^ 2 ∂μ at h
    rw [h]
    have hpow : a ^ (j - i) ≤ |a| ^ (j - i) := by
      rw [← abs_pow]
      exact le_abs_self _
    exact mul_le_mul hpow (hB i) (integral_nonneg fun _ => sq_nonneg _) (pow_nonneg (abs_nonneg _) _)
  have hCov (i j : ℕ) : (∫ ω, E i ω * E j ω ∂μ) ≤ |a| ^ Nat.dist i j * B := by
    rcases le_total i j with h | h
    · rw [Nat.dist_eq_sub_of_le h]
      exact hCovUp h
    · simp_rw [mul_comm (E i _), Nat.dist_eq_sub_of_le_right h]
      exact hCovUp h
  have hProd (i j : ℕ) : Integrable (fun ω => E i ω * E j ω) μ :=
    memLp_one_iff_integrable.mp ((hI i).fun_mul (hI j))
  have hSum : (∫ ω, (∑ t ∈ Finset.range T, E t ω) ^ 2 ∂μ) ≤ (T : ℝ) * (2 / (1 - |a|) * B) := by
    simp_rw [pow_two (∑ t ∈ Finset.range T, E t _), sum_mul]
    simp_rw [mul_sum]
    rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => hProd i j))]
    simp_rw [integral_finsetSum _ (fun j _ => hProd _ j)]
    calc
      _ ≤ ∑ i ∈ Finset.range T, ∑ j ∈ Finset.range T, |a| ^ Nat.dist i j * B :=
        sum_le_sum fun i _ => sum_le_sum fun j _ => hCov i j
      _ ≤ ∑ _i ∈ Finset.range T, 2 / (1 - |a|) * B := by
        refine sum_le_sum fun i _ => ?_
        rw [← Finset.sum_mul]
        exact mul_le_mul_of_nonneg_right (sum_pow_natDist_le i T (abs_nonneg _) ha) hB₀
      _ = _ := by simp [nsmul_eq_mul]
  have hT₀ : (0 : ℝ) < T := by exact_mod_cast hT
  have hd : 0 < 1 - |a| := sub_pos.mpr ha
  change (∫ ω, ((∑ t ∈ Finset.range T, E t ω) / T) ^ 2 ∂μ) ≤ _
  simp_rw [div_pow, integral_div]
  refine (div_le_div_of_nonneg_right hSum (sq_nonneg _)).trans_eq ?_
  field_simp [hT₀.ne', hd.ne']

example :=
  let ν : Measure ℝ := Measure.dirac 0
  letI : IsProbabilityMeasure ν := by dsimp [ν]; infer_instance
  let μ := Measure.infinitePi fun _ : ℕ => ν
  let A : ℕ → (ℕ → ℝ) → ℝ := fun _ _ => 0
  let hM (t : ℕ) : Measurable (A t) := measurable_const
  let hI : iIndepFun (fun t ω => (A t ω, A t ω)) μ :=
    iIndepFun_infinitePi (P := fun _ : ℕ => ν) (X := fun _ _ => ((0 : ℝ), (0 : ℝ)))
      (fun _ => measurable_const)
  let hA (t : ℕ) : MemLp (A t) ⊤ μ := memLp_const 0
  let hZ (t : ℕ) : MemLp (A t) 2 μ := memLp_const 0
  let hMean (t : ℕ) : (∫ ω, A t ω ∂μ) = 0 := by simp [A]
  let hB (t : ℕ) : (∫ ω, noisyQuotientError97 A A 1 t ω ^ 2 ∂μ) ≤ 1 := by
    cases t <;> simp [noisyQuotientError97, A]
  And.intro (indepFun_noisyQuotientError97_past_pair A A 1 hM hM hI (s := 1) (t := 3) (by decide))
    (And.intro (indepFun_noisyQuotientError97_step A A 1 hM hM hI 3)
      (And.intro (integral_mul_noisyQuotientError97_lag A A 1 hM hM hA hZ hI hMean hMean 1 2)
        (integral_sq_average_noisyQuotientError97_le A A 1 hM hM hA hZ hI
          (by norm_num) hMean hMean hB (T := 10) (by decide))))

end Transformer.Grokking.FiniteRecovery
