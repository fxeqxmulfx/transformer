module

public import TauCeti.Analysis.Complex.GrowthOrder.Logarithmic
public import TauCeti.Analysis.Complex.JensenFormula
public import TauCeti.NumberTheory.LFunctions.Zeros.Completion.RiemannZeta.Growth
import TauCeti.NumberTheory.LSeries.HurwitzZeta.Growth

/-!
# Dyadic zero counts for the Riesz formula

Jensen's inequality counts the zeros with multiplicity in a disk. The
logarithmic-exponential growth bound for completed L-functions yields the
radius times its logarithm, including for the pole-removed zeta completion.
-/

public section

open Complex Metric Set TauCeti TauCeti.LFunctions
open scoped BigOperators

namespace Transformer.Grokking.FiniteRecovery

/-- The dyadic count used with radius weight `2 * ‖ρ‖`, from Jensen's formula.
See Davenport, *Multiplicative Number Theory*, Chapter 11. -/
theorem exists_dyadic_divisor_count_le {f : ℂ → ℂ} (hf : Differentiable ℂ f)
    (h₀ : f 0 ≠ 0) {C : ℝ} (hC : 0 < C)
    (hg : ∀ z, ‖f z‖ ≤ Real.exp (C * (1 + ‖z‖) * Real.log (2 + ‖z‖))) :
    ∃ D > 0, ∀ k : ℕ,
      (∑' ρ : {ρ : (MeromorphicOn.divisor f univ).support | 2 * ‖(ρ : ℂ)‖ ≤ (2 : ℝ) ^ k},
        (MeromorphicOn.divisor f univ ρ.val : ℝ)) ≤ D * (2 : ℝ) ^ k * ((k : ℝ) + 1) := by
  let d := MeromorphicOn.divisor f univ
  let c := |Real.log ‖f 0‖| / Real.log 2
  have hlog : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hc : 0 ≤ c := by dsimp [c]; positivity
  refine ⟨4 * C + c, by linarith, fun k => ?_⟩
  set R : ℝ := (2 : ℝ) ^ k
  have hR : 1 ≤ R := one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
  have hR₀ : 0 < R := zero_lt_one.trans_le hR
  let m := Real.exp (C * (1 + R) * Real.log (2 + R)) / ‖f 0‖
  have hfnorm : 0 < ‖f 0‖ := norm_pos_iff.mpr h₀
  have hfa : AnalyticOnNhd ℂ f univ := fun z _ => hf.analyticAt z
  have hj := (hfa.mono (subset_univ (closedBall 0 R))).sum_divisor_half_le hR₀ h₀
    (M := m) (fun z hz => by
      have hz' : ‖z‖ = R := by simpa only [mem_sphere_iff_norm, sub_zero] using hz
      dsimp [m]
      rw [div_mul_cancel₀ _ hfnorm.ne', ← hz']
      exact hg z)
  have hsub : ∀ ρ : d.support, ρ ∈ {ρ : d.support | 2 * ‖(ρ : ℂ)‖ ≤ R} →
      ‖(ρ : ℂ)‖ ≤ R / 2 := by
    intro ρ hρ
    change 2 * ‖(ρ : ℂ)‖ ≤ R at hρ
    linarith
  refine (hfa.tsum_divisor_subtype_le_sum_closedBall _ hsub).trans (hj.trans ?_)
  have hk (n : ℕ) : (1 : ℝ) ≤ (n : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) n]
  have hlogR : Real.log (2 + R) ≤ ((k : ℝ) + 2) * Real.log 2 := by
    have hpow : 2 + R ≤ (2 : ℝ) ^ (k + 2) := by
      rw [pow_add]
      change 2 + R ≤ R * 2 ^ (2 : ℕ)
      norm_num
      linarith
    refine (Real.log_le_log (by positivity) hpow).trans_eq ?_
    rw [Real.log_pow, Nat.cast_add]
    norm_num
  have hlogm : Real.log m = C * (1 + R) * Real.log (2 + R) - Real.log ‖f 0‖ := by
    dsimp [m]
    rw [Real.log_div (Real.exp_ne_zero _) hfnorm.ne', Real.log_exp]
  have hmain : C * (1 + R) * Real.log (2 + R) ≤
      (4 * C * R * ((k : ℝ) + 1)) * Real.log 2 := by
    refine (mul_le_mul_of_nonneg_left hlogR (by positivity)).trans ?_
    rw [← mul_assoc]
    apply mul_le_mul_of_nonneg_right _ hlog.le
    calc
      _ ≤ (C * (2 * R)) * (2 * ((k : ℝ) + 1)) := by
        gcongr <;> linarith [hk k]
      _ = _ := by ring
  have hconst : -Real.log ‖f 0‖ ≤ (c * R * ((k : ℝ) + 1)) * Real.log 2 := by
    calc
      _ ≤ |Real.log ‖f 0‖| := neg_le_abs _
      _ = c * Real.log 2 := by dsimp [c]; field_simp
      _ ≤ _ := by
        apply mul_le_mul_of_nonneg_right _ hlog.le
        exact ((le_mul_of_one_le_right hc hR).trans
          (le_mul_of_one_le_right (by positivity) (hk k)))
  rw [div_le_iff₀ hlog, hlogm]
  nlinarith only [hmain, hconst]

/-- A logarithmic-exponential growth estimate for the entire zeta completion.
This is the quantitative version of TauCeti's `orderLE_zetaEntireCompletion`
argument using the even Hurwitz zeta split-Mellin bound at zero. -/
theorem exists_norm_zetaEntireCompletion_le_exp_mul_log :
    ∃ C > 0, ∀ s, ‖zetaEntireCompletion s‖ ≤
      Real.exp (C * (1 + ‖s‖) * Real.log (2 + ‖s‖)) := by
  obtain ⟨C, hC, h⟩ := HurwitzZeta.exists_norm_completedHurwitzZetaEven₀_le_exp_mul_log 0
  simp_rw [HurwitzZeta.completedHurwitzZetaEven₀_zero] at h
  refine ⟨C + 5, by positivity, fun s => ?_⟩
  let W := (1 + ‖s‖) * Real.log (2 + ‖s‖)
  have hW : Real.log 2 ≤ W := by
    have hlog := Real.log_le_log (by norm_num : (0 : ℝ) < 2)
      (le_add_of_nonneg_right (norm_nonneg s))
    exact hlog.trans (le_mul_of_one_le_left (Real.log_nonneg (by linarith [norm_nonneg s])) (by linarith [norm_nonneg s]))
  have hW₀ : 0 ≤ W := (Real.log_nonneg (by norm_num)).trans hW
  have hs : ‖s‖ ≤ Real.exp W := by
    simpa only [sub_zero, norm_zero, mul_zero, add_zero, one_mul, mul_assoc, W] using
      norm_sub_le_exp_mul_log 0 s
  have hs₁ : ‖s - 1‖ ≤ Real.exp (3 * W) := by
    simpa only [norm_one, mul_one, mul_assoc, W, show 1 + 2 = (3 : ℝ) by norm_num] using
      norm_sub_le_exp_mul_log 1 s
  have hprod : ‖s * (s - 1) * completedRiemannZeta₀ s‖ ≤ Real.exp ((C + 4) * W) := by
    rw [norm_mul, norm_mul]
    calc
      _ ≤ Real.exp W * Real.exp (3 * W) * Real.exp (C * W) := by
        gcongr
        simpa only [W, mul_assoc] using h s
      _ = _ := by rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  rw [zetaEntireCompletion_def]
  calc
    _ ≤ Real.exp ((C + 4) * W) + 1 := (norm_add_le _ _).trans
      (add_le_add hprod (by rw [norm_one]))
    _ ≤ Real.exp ((C + 4) * W) * 2 := by
      linarith [Real.one_le_exp (by positivity : 0 ≤ (C + 4) * W)]
    _ ≤ Real.exp ((C + 4) * W) * Real.exp W := by
      apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
      convert Real.exp_le_exp.mpr hW using 1
      rw [Real.exp_log (by norm_num)]
    _ = _ := by rw [← Real.exp_add]; congr 1; dsimp [W]; ring

example : ∃ D > 0, ∀ k : ℕ,
    (∑' ρ : {ρ : (MeromorphicOn.divisor zetaEntireCompletion univ).support |
      2 * ‖(ρ : ℂ)‖ ≤ (2 : ℝ) ^ k},
      (MeromorphicOn.divisor zetaEntireCompletion univ ρ.val : ℝ)) ≤
        D * (2 : ℝ) ^ k * ((k : ℝ) + 1) := by
  obtain ⟨C, hC, hg⟩ := exists_norm_zetaEntireCompletion_le_exp_mul_log
  exact exists_dyadic_divisor_count_le differentiable_zetaEntireCompletion (by simp) hC hg

end Transformer.Grokking.FiniteRecovery
