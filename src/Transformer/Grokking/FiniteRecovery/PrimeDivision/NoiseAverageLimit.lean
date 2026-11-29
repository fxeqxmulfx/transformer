module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseAverage
import Mathlib.Analysis.Asymptotics.SpecificAsymptotics

/-!
# The exact constant in the mean square of the averaged iterate

The diagonal second moments have a Cesàro limit. Each later cross
moment is a geometric multiple of its diagonal term. The missing
tail at the end of the finite average contributes a bounded error
before division by the number of iterates.
-/

public section

open Filter Finset MeasureTheory ProbabilityTheory Set
open scoped ENNReal Topology

namespace Transformer.Grokking.FiniteRecovery

private theorem sum_symmetric_geometric (s : ℕ → ℝ) (a : ℝ) (ha : a ≠ 1)
    (T : ℕ) (c : ℕ → ℕ → ℝ) (hc : ∀ i j, i ≤ j → c i j = s i * a ^ (j - i))
    (hs : ∀ i j, c i j = c j i) :
    (∑ i ∈ range T, ∑ j ∈ range T, c i j) =
      (1 + a) / (1 - a) * (∑ i ∈ range T, s i) -
        2 / (1 - a) * (∑ i ∈ range T, s i * a ^ (T - i)) := by
  classical
  let up (i j : ℕ) := if i < j then c i j else 0
  let diag (i j : ℕ) := if i = j then s i else 0
  have split (i j : ℕ) : c i j = diag i j + up i j + up j i := by
    rcases lt_trichotomy i j with hij | rfl | hij
    · simp [diag, up, hij, hij.ne, not_lt_of_gt hij]
    · simp [diag, up, hc i i le_rfl]
    · simp [diag, up, hij, hij.ne', not_lt_of_gt hij, hs i j]
  have hsplit :
      (∑ i ∈ range T, ∑ j ∈ range T, c i j) =
        ∑ i ∈ range T, ((∑ j ∈ range T, diag i j) + ∑ j ∈ range T, up i j) +
          ∑ i ∈ range T, ∑ j ∈ range T, up i j := by
    simp_rw [split, sum_add_distrib]
    rw [sum_comm (f := fun i j => up j i)]
  have hdiag (i : ℕ) (hi : i ∈ range T) : (∑ j ∈ range T, diag i j) = s i := by
    simp [diag, hi]
  have hup (i : ℕ) (hi : i ∈ range T) :
      (∑ j ∈ range T, up i j) = s i * ((a - a ^ (T - i)) / (1 - a)) := by
    have hset : (range T).filter (fun j => i < j) = Finset.Ico (i + 1) T := by
      ext j
      simp only [mem_filter, Finset.mem_range, Finset.mem_Ico]
      omega
    dsimp only [up]
    rw [← sum_filter, hset, sum_Ico_eq_sum_range]
    have hc' (j : ℕ) : c i (i + 1 + j) = s i * a ^ (j + 1) := by
      rw [hc i (i + 1 + j) (by omega), show i + 1 + j - i = j + 1 by omega]
    simp_rw [hc', pow_succ' a]
    simp only [← mul_assoc, ← mul_sum]
    rw [geom_sum_eq ha]
    have hT : T - (i + 1) + 1 = T - i := by have := mem_range.mp hi; omega
    rw [← hT, pow_succ]
    have hne : 1 - a ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
    field_simp
    ring
  rw [hsplit, ← sum_add_distrib]
  have he : ∀ i ∈ range T, (((∑ j ∈ range T, diag i j) + ∑ j ∈ range T, up i j) +
      ∑ j ∈ range T, up i j) =
        (1 + a) / (1 - a) * s i - 2 / (1 - a) * (s i * a ^ (T - i)) := by
    intro i hi
    rw [hdiag i hi, hup i hi]
    have hne : 1 - a ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
    field_simp
    ring
  rw [sum_congr rfl he, sum_sub_distrib, ← mul_sum, ← mul_sum]

private theorem abs_sum_reversed_pow_le (s : ℕ → ℝ) {a B : ℝ} (ha : |a| < 1)
    (hB : ∀ i, |s i| ≤ B) (T : ℕ) :
    |∑ i ∈ range T, s i * a ^ (T - i)| ≤ B / (1 - |a|) := by
  have hB₀ : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have hinj : Set.InjOn (fun i : ℕ => T - i) (↑(range T) : Set ℕ) := by
    intro i hi j hj hij
    have hi' : i < T := mem_range.mp hi
    have hj' : j < T := mem_range.mp hj
    change T - i = T - j at hij
    omega
  calc
    _ ≤ ∑ i ∈ range T, |s i * a ^ (T - i)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ range T, B * |a| ^ (T - i) := by
      refine sum_le_sum fun i _ => ?_
      rw [abs_mul, abs_pow]
      exact mul_le_mul_of_nonneg_right (hB i) (pow_nonneg (abs_nonneg _) _)
    _ = B * ∑ j ∈ (range T).image (fun i => T - i), |a| ^ j := by
      rw [mul_sum, sum_image hinj]
    _ ≤ B * ∑' j : ℕ, |a| ^ j :=
      mul_le_mul_of_nonneg_left
        ((hasSum_geometric_of_lt_one (abs_nonneg _) ha).summable.sum_le_tsum _
          (fun _ _ => pow_nonneg (abs_nonneg _) _)) hB₀
    _ = _ := by rw [tsum_geometric_of_lt_one (abs_nonneg _) ha, div_eq_mul_inv]

/-- The sharp scaled mean-square limit of the average of the first T errors. -/
theorem tendsto_scaled_integral_sq_average_noisyQuotientError97
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hmA : ∀ t, Measurable (A t)) (hmZ : ∀ t, Measurable (Z t))
    (hA : ∀ t, MemLp (A t) ⊤ μ) (hZ : ∀ t, MemLp (Z t) 2 μ)
    (hind : iIndepFun (fun t ω => (A t ω, Z t ω)) μ)
    {a B V : ℝ} (ha : |a| < 1) (hmeanA : ∀ t, (∫ ω, A t ω ∂μ) = a)
    (hmeanZ : ∀ t, (∫ ω, Z t ω ∂μ) = 0)
    (hB : ∀ t, (∫ ω, noisyQuotientError97 A Z e₀ t ω ^ 2 ∂μ) ≤ B)
    (hV : Tendsto (fun t => ∫ ω, noisyQuotientError97 A Z e₀ t ω ^ 2 ∂μ)
      atTop (𝓝 V)) :
    let E := noisyQuotientError97 A Z e₀
    Tendsto (fun T : ℕ => (T : ℝ) *
      ∫ ω, ((∑ t ∈ range T, E t ω) / T) ^ 2 ∂μ) atTop
      (𝓝 (V * (1 + a) / (1 - a))) := by
  let E := noisyQuotientError97 A Z e₀
  let s (i : ℕ) : ℝ := ∫ ω, E i ω ^ 2 ∂μ
  let c (i j : ℕ) : ℝ := ∫ ω, E i ω * E j ω ∂μ
  have hc (i j : ℕ) (hij : i ≤ j) : c i j = s i * a ^ (j - i) := by
    have h := integral_mul_noisyQuotientError97_lag A Z e₀ hmA hmZ hA hZ hind
      hmeanA hmeanZ i (j - i)
    rw [Nat.add_sub_of_le hij, mul_comm] at h
    exact h
  have hs (i j : ℕ) : c i j = c j i := by simp only [c, mul_comm (E i _)]
  have hProd (i j : ℕ) : Integrable (fun ω => E i ω * E j ω) μ :=
    memLp_one_iff_integrable.mp
      ((memLp_noisyQuotientError97 A Z e₀ hA hZ i).fun_mul
        (memLp_noisyQuotientError97 A Z e₀ hA hZ j))
  have hsum (T : ℕ) : (∫ ω, (∑ i ∈ range T, E i ω) ^ 2 ∂μ) =
      (1 + a) / (1 - a) * (∑ i ∈ range T, s i) -
        2 / (1 - a) * (∑ i ∈ range T, s i * a ^ (T - i)) := by
    simp_rw [pow_two (∑ i ∈ range T, E i _), sum_mul]
    simp_rw [mul_sum]
    rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => hProd i j))]
    simp_rw [integral_finsetSum _ (fun j _ => hProd _ j)]
    simpa only [mul_sum] using
      sum_symmetric_geometric s a (ne_of_lt ((abs_lt.mp ha).2)) T c hc hs
  have hBound (i : ℕ) : |s i| ≤ B := by
    rw [abs_of_nonneg (integral_nonneg (fun _ => sq_nonneg _))]
    exact hB i
  let r (T : ℕ) := ∑ i ∈ range T, s i * a ^ (T - i)
  have hr : Tendsto (fun T : ℕ => r T / T) atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.mpr
    refine squeeze_zero' (g := fun T : ℕ => (B / (1 - |a|)) / T)
      (Eventually.of_forall fun _ => norm_nonneg _) ?_ ?_
    · exact Eventually.of_forall fun T => by
        rw [Real.norm_eq_abs, abs_div, abs_of_nonneg (show (0 : ℝ) ≤ (T : ℝ) from Nat.cast_nonneg T)]
        exact div_le_div_of_nonneg_right (abs_sum_reversed_pow_le s ha hBound T) (Nat.cast_nonneg T)
    · exact tendsto_const_div_atTop_nhds_zero_nat _
  have hCesaro : Tendsto (fun T : ℕ => (∑ i ∈ range T, s i) / T) atTop (𝓝 V) := by
    simpa only [div_eq_inv_mul] using hV.cesaro
  have h := (hCesaro.const_mul ((1 + a) / (1 - a))).sub (hr.const_mul (2 / (1 - a)))
  rw [mul_zero, sub_zero, mul_comm, ← mul_div_assoc] at h
  apply h.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with T hT
  have hT' : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hT.ne'
  simp_rw [div_pow, integral_div]
  rw [hsum]
  dsimp only [r]
  field_simp

end Transformer.Grokking.FiniteRecovery
