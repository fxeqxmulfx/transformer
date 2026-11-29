module

public import Mathlib.Probability.Moments.Basic
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecificLimits.Normed

/-!
# Bernstein's inequality for bounded independent summands

The exponential series gives the moment-generating bound, and Chernoff's
method gives the tail. This is the bounded-summand estimate of
Bennett (1962), DOI 10.1080/01621459.1962.10482149.
-/

public section

open Finset MeasureTheory ProbabilityTheory

namespace Transformer.Grokking.FiniteRecovery

private theorem exp_le_quadratic_of_abs_le {x t : ℝ} (hx : |x| ≤ t) (ht : t < 3) :
    Real.exp x ≤ 1 + x + x ^ 2 / (2 * (1 - t / 3)) := by
  have ht₀ : 0 ≤ t := (abs_nonneg _).trans hx
  have hfact : ∀ n : ℕ, (2 : ℝ) * 3 ^ n ≤ ((n + 2).factorial : ℝ) := by
    intro n
    induction n with
    | zero => norm_num
    | succ n ih =>
      rw [pow_succ, show n + 1 + 2 = (n + 2).succ by omega, Nat.factorial_succ, Nat.cast_mul]
      push_cast
      nlinarith [mul_le_mul_of_nonneg_left ih (show (0 : ℝ) ≤ 3 by norm_num),
        mul_nonneg (show 0 ≤ (n : ℝ) by positivity)
          (show 0 ≤ ((n + 2).factorial : ℝ) by positivity)]
  have hg := hasSum_geometric_of_lt_one (r := t / 3) (by positivity) (by linarith)
  have hf := Real.summable_pow_div_factorial x
  have htail : Summable (fun n : ℕ => x ^ (n + 2) / ((n + 2).factorial : ℝ)) :=
    (summable_nat_add_iff 2).mpr hf
  have hsum : (∑' n : ℕ, x ^ (n + 2) / ((n + 2).factorial : ℝ)) ≤
      x ^ 2 / 2 * (1 - t / 3)⁻¹ := by
    rw [← hg.tsum_eq, ← tsum_mul_left]
    refine Summable.tsum_le_tsum (fun n => ?_) htail (hg.summable.mul_left _)
    have hp : x ^ n ≤ t ^ n := by
      calc
        _ ≤ |x ^ n| := le_abs_self _
        _ = |x| ^ n := abs_pow _ _
        _ ≤ _ := pow_le_pow_left₀ (abs_nonneg _) hx _
    calc
      _ ≤ t ^ n * x ^ 2 / ((n + 2).factorial : ℝ) := by
        rw [pow_add]
        exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hp (sq_nonneg _))
          (by positivity)
      _ ≤ t ^ n * x ^ 2 / (2 * 3 ^ n) :=
        div_le_div_of_nonneg_left (by positivity) (by positivity) (hfact n)
      _ = _ := by
        rw [div_pow]
        ring
  have he : Real.exp x = 1 + x + ∑' n : ℕ, x ^ (n + 2) / ((n + 2).factorial : ℝ) := by
    rw [Real.exp_eq_exp_ℝ, NormedSpace.exp_eq_tsum_div]
    dsimp only
    rw [← hf.sum_add_tsum_nat_add 2]
    norm_num [Finset.sum_range_succ, add_comm]
  rw [he]
  calc
    _ ≤ 1 + x + x ^ 2 / 2 * (1 - t / 3)⁻¹ := add_le_add_right hsum _
    _ = _ := by simp only [div_eq_mul_inv, mul_inv_rev]; ring

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private theorem integrable_exp_mul_of_abs_le_one {Y : Ω → ℝ} (hY : Measurable Y)
    (hbound : ∀ ω, |Y ω| ≤ 1) {s : ℝ} (hs : 0 ≤ s) :
    Integrable (fun ω => Real.exp (s * Y ω)) μ := by
  refine (MemLp.of_bound (p := 1) (hY.const_mul s).exp.aestronglyMeasurable (Real.exp s)
    (Filter.Eventually.of_forall fun ω => ?_)).integrable le_rfl
  rw [Real.norm_of_nonneg (Real.exp_pos _).le, Real.exp_le_exp]
  simpa only [mul_one] using mul_le_mul_of_nonneg_left ((le_abs_self _).trans (hbound ω)) hs

private theorem mgf_le_bernstein {Y : Ω → ℝ} (hY : Measurable Y)
    (hbound : ∀ ω, |Y ω| ≤ 1) (hmean : ∫ ω, Y ω ∂μ = 0)
    {v s : ℝ} (hvar : (∫ ω, Y ω ^ 2 ∂μ) ≤ v) (hs : 0 ≤ s) (hs₃ : s < 3) :
    mgf Y μ s ≤ Real.exp (v * s ^ 2 / (2 * (1 - s / 3))) := by
  let K := (s ^ 2 / (2 * (1 - s / 3)))
  have hK : 0 ≤ K := by dsimp [K]; exact div_nonneg (sq_nonneg _) (by linarith)
  have h₁ : Integrable Y μ := (MemLp.of_bound (p := 1) hY.aestronglyMeasurable 1
    (Filter.Eventually.of_forall fun ω => by simpa only [Real.norm_eq_abs] using hbound ω)).integrable le_rfl
  have h₂ : Integrable (fun ω => Y ω ^ 2) μ := by
    refine (MemLp.of_bound (p := 1) (hY.pow_const 2).aestronglyMeasurable 1
      (Filter.Eventually.of_forall fun ω => ?_)).integrable le_rfl
    rw [Real.norm_eq_abs, abs_pow]
    exact (pow_le_one₀ (abs_nonneg _) (hbound ω))
  have hx : ∀ ω, Real.exp (s * Y ω) ≤ 1 + s * Y ω + K * Y ω ^ 2 := by
    intro ω
    have h := exp_le_quadratic_of_abs_le (x := s * Y ω) (t := s)
      (by rw [abs_mul, abs_of_nonneg hs]; simpa only [mul_one] using mul_le_mul_of_nonneg_left (hbound ω) hs) hs₃
    refine h.trans_eq ?_
    dsimp [K]
    ring
  change (∫ ω, Real.exp (s * Y ω) ∂μ) ≤ _
  calc
    _ ≤ ∫ ω, 1 + s * Y ω + K * Y ω ^ 2 ∂μ :=
      integral_mono (integrable_exp_mul_of_abs_le_one hY hbound hs)
        (((integrable_const _).add (h₁.const_mul _)).add (h₂.const_mul _)) hx
    _ ≤ 1 + K * v := by
      rw [integral_add (f := fun ω => 1 + s * Y ω)
        ((integrable_const _).add (h₁.const_mul _)) (h₂.const_mul K),
        integral_add (f := fun _ => (1 : ℝ)) (integrable_const _) (h₁.const_mul s), integral_const_mul,
        integral_const_mul, hmean]
      simpa using mul_le_mul_of_nonneg_left hvar hK
    _ ≤ _ := by
      simpa only [K, mul_comm v, div_eq_mul_inv, mul_assoc, mul_left_comm, add_comm] using
        Real.add_one_le_exp (K * v)

/-- Bernstein's upper tail with the sum of individual second-moment bounds. -/
theorem measureReal_sum_ge_le_bernstein_of_sum_bounds {m : ℕ} (Y : Fin m → Ω → ℝ)
    (hindep : iIndepFun Y μ) (hY : ∀ i, Measurable (Y i)) (hbound : ∀ i ω, |Y i ω| ≤ 1)
    (hmean : ∀ i, ∫ ω, Y i ω ∂μ = 0) {v : Fin m → ℝ} {t : ℝ} (hv : 0 < ∑ i, v i) (ht : 0 < t)
    (hvar : ∀ i, (∫ ω, Y i ω ^ 2 ∂μ) ≤ v i) :
    μ.real {ω | t ≤ ∑ i : Fin m, Y i ω} ≤ Real.exp (-t ^ 2 / (2 * (∑ i, v i + t / 3))) := by
  let V := ∑ i, v i
  let s := t / (V + t / 3)
  have hV : 0 < V := hv
  have hden : 0 < V + t / 3 := by linarith
  have hs : 0 ≤ s := div_nonneg ht.le hden.le
  have hs₃ : s < 3 := (div_lt_iff₀ hden).mpr (by linarith)
  let T : Ω → ℝ := ∑ i, Y i
  have h_int := hindep.integrable_exp_mul_sum (t := s) hY (s := Finset.univ)
    (fun i _ => integrable_exp_mul_of_abs_le_one (hY i) (hbound i) hs)
  have hmgf : mgf T μ s ≤ Real.exp (V * s ^ 2 / (2 * (1 - s / 3))) := by
    dsimp only [T]
    rw [hindep.mgf_sum hY]
    calc
      _ ≤ ∏ i : Fin m, Real.exp (v i * s ^ 2 / (2 * (1 - s / 3))) :=
        Finset.prod_le_prod₀ (fun i _ => mgf_nonneg) fun i _ =>
          mgf_le_bernstein (hY i) (hbound i) (hmean i) (hvar i) hs hs₃
      _ = _ := by
        rw [← Real.exp_sum]
        rw [← Finset.sum_div, ← Finset.sum_mul]
  simp only [← Finset.sum_apply]
  calc
    _ ≤ Real.exp (-s * t) * mgf T μ s := measure_ge_le_exp_mul_mgf t hs h_int
    _ ≤ Real.exp (-s * t) * Real.exp (V * s ^ 2 / (2 * (1 - s / 3))) :=
      mul_le_mul_of_nonneg_left hmgf (Real.exp_pos _).le
    _ = _ := by
      rw [← Real.exp_add]
      congr 1
      have heq : 1 - s / 3 = V / (V + t / 3) := by
        dsimp [s]
        field_simp
        ring
      rw [heq]
      change -(t / (V + t / 3)) * t + V * (t / (V + t / 3)) ^ 2 / (2 * (V / (V + t / 3))) = _
      field_simp [hden.ne', hV.ne']
      ring

/-- Bernstein's upper tail with a common upper bound on the second moments. -/
theorem measureReal_sum_ge_le_bernstein {m : ℕ} (hm : 0 < m) (Y : Fin m → Ω → ℝ)
    (hindep : iIndepFun Y μ) (hY : ∀ i, Measurable (Y i)) (hbound : ∀ i ω, |Y i ω| ≤ 1)
    (hmean : ∀ i, ∫ ω, Y i ω ∂μ = 0) {v t : ℝ} (hv : 0 < v) (ht : 0 < t)
    (hvar : ∀ i, (∫ ω, Y i ω ^ 2 ∂μ) ≤ v) :
    μ.real {ω | t ≤ ∑ i : Fin m, Y i ω} ≤ Real.exp (-t ^ 2 / (2 * ((m : ℝ) * v + t / 3))) := by
  have hV : 0 < ∑ _i : Fin m, v := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_pos (Nat.cast_pos.mpr hm) hv
  simpa only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] using
    measureReal_sum_ge_le_bernstein_of_sum_bounds Y hindep hY hbound hmean hV ht hvar

end Transformer.Grokking.FiniteRecovery
