module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.InverseEstimate
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.ZeroFreeFromSum
import Mathlib.NumberTheory.DirichletCharacter.Bounds
import Transformer.GRH

/-!
# Equivalence of the modulus-97 count estimate and level-97 GRH

The prime count estimates in Lee, arXiv:2301.13457, Corollary 1.1, also
imply the critical-line statement at the same level. The converse uses
partial summation, the finite character expansion, and Mellin continuation.
-/

public section

open ArithmeticFunction Asymptotics Chebyshev Complex Filter Finset Set
open TauCeti.Real (logIntegral)

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

private theorem twistedVonMangoldtSum97_eq_sum_psiAP (χ : DirichletCharacter ℂ 97) (x : ℝ) :
    twistedVonMangoldtSum97 χ x = ∑ r : ZMod 97, χ r * (psiAP 97 r x : ℂ) := by
  classical
  simp only [psiAP_def, Finset.sum_filter, Complex.ofReal_sum, apply_ite Complex.ofReal, ofReal_zero,
    Finset.mul_sum, mul_ite, mul_zero]
  rw [twistedVonMangoldtSum97, Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro n _
  rw [Finset.sum_eq_single (n : ZMod 97)]
  · simp
  · intro r _ hr
    simp [Ne.symm hr]
  · simp

private theorem exists_norm_twistedVonMangoldtError97_le_of_psiAP
    (bound : ∃ C > 0, ∀ r : ZMod 97, r ≠ 0 → ∀ x ≥ 2,
      |psiAP 97 r x - x / 96| ≤ C * (Real.sqrt x * Real.log x ^ 2)) :
    ∃ C > 0, ∀ (χ : DirichletCharacter ℂ 97) (x : ℝ), 2 ≤ x →
      ‖twistedVonMangoldtError97 χ x‖ ≤ C * Real.sqrt x * Real.log x ^ 2 := by
  classical
  obtain ⟨C, hC, hCbound⟩ := bound
  refine ⟨97 * C, by positivity, fun χ x hx => ?_⟩
  have hmain : (∑ r : ZMod 97, χ r * ((x : ℂ) / 96)) = if χ = 1 then (x : ℂ) else 0 := by
    rw [← Finset.sum_mul]
    by_cases hχ : χ = 1
    · subst χ
      rw [MulChar.sum_one_eq_card_units, ZMod.card_units]
      push_cast
      simp only [ite_true]
      ring
    · rw [MulChar.sum_eq_zero_of_ne_one hχ, zero_mul, ite_eq_right hχ]
  rw [twistedVonMangoldtError97, twistedVonMangoldtSum97_eq_sum_psiAP, ← hmain,
    ← Finset.sum_sub_distrib]
  calc
    _ ≤ ∑ r : ZMod 97, C * Real.sqrt x * Real.log x ^ 2 := by
      refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun r _ => ?_)
      by_cases hr : r = 0
      · subst r
        simp only [MulChar.map_zero, zero_mul, sub_self, norm_zero]
        positivity
      · rw [← mul_sub, norm_mul]
        refine (mul_le_of_le_one_left (norm_nonneg _) (χ.norm_le_one r)).trans ?_
        rw [← Complex.ofReal_ofNat, ← Complex.ofReal_div, ← Complex.ofReal_sub,
          Complex.norm_real, Real.norm_eq_abs]
        simpa only [mul_assoc] using hCbound r hr x hx
    _ = _ := by simp [ZMod.card]; ring

private theorem dirichletGRH97_of_twistedVonMangoldt
    (bound : ∃ C > 0, ∀ (χ : DirichletCharacter ℂ 97) (x : ℝ), 2 ≤ x →
      ‖twistedVonMangoldtError97 χ x‖ ≤ C * Real.sqrt x * Real.log x ^ 2)
    (χ : DirichletCharacter ℂ 97) : TauCeti.DirichletGRH χ := by
  classical
  apply dirichletGRH_of_compensatedSummatory
  obtain ⟨C, _, hC⟩ := bound
  apply IsBigO.of_bound C
  filter_upwards [eventually_ge_atTop (2 : ℝ)] with x hx
  have hsum : Finset.Icc 1 ⌊x⌋₊ = Finset.Ioc 0 ⌊x⌋₊ := by
    ext n
    simp only [Finset.mem_Icc, Finset.mem_Ioc, Nat.succ_le_iff]
  have he : compensatedSummatory (fun n => χ n * (vonMangoldt n : ℂ))
      (@ite ℂ (χ = 1) (Classical.propDecidable _) 1 0) x = twistedVonMangoldtError97 χ x := by
    rw [compensatedSummatory, indicator_of_mem (show x ∈ Ioi (1 : ℝ) by exact (by norm_num : (1 : ℝ) < 2).trans_le hx),
      hsum, twistedVonMangoldtError97, twistedVonMangoldtSum97]
    by_cases hχ : χ = 1 <;> simp [hχ]
  change ‖compensatedSummatory (fun n => χ n * (vonMangoldt n : ℂ))
    (@ite ℂ (χ = 1) (Classical.propDecidable _) 1 0) x‖ ≤ _
  rw [he, Real.norm_of_nonneg (by positivity), ← mul_assoc]
  exact hC χ x hx

/-- The modulus-97 specialization of Lee, arXiv:2301.13457, Corollary 1.1,
is equivalent to GRH for every Dirichlet character modulo 97. The count
estimate can use any one fixed nonzero denominator. -/
theorem primeDivisionCount_sqrt_log_bound_iff_dirichletGRH97 (b : ZMod 97) (hb : b ≠ 0) :
    (∃ C > 0, ∀ q : ZMod 97, q ≠ 0 → ∀ x ≥ 2,
      |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| ≤ C * (Real.sqrt x * Real.log x)) ↔
    ∀ χ : DirichletCharacter ℂ 97, TauCeti.DirichletGRH χ := by
  constructor
  · intro h
    have h₁ : ∃ C > 0, ∀ q : ZMod 97, q ≠ 0 → ∀ x ≥ 2,
        |(primeDivisionCount 1 q x : ℝ) - logIntegral x / 96| ≤ C * (Real.sqrt x * Real.log x) := by
      obtain ⟨C, hC, h⟩ := h
      refine ⟨C, hC, fun q hq x hx => ?_⟩
      specialize h (b⁻¹ * q) (mul_ne_zero (inv_ne_zero hb) hq) x hx
      rw [primeDivisionCount_eq_primeCountAP b _ hb, ← mul_assoc, mul_inv_cancel₀ hb, one_mul] at h
      simpa only [primeDivisionCount_eq_primeCountAP 1 q one_ne_zero, one_mul] using h
    exact dirichletGRH97_of_twistedVonMangoldt
      (exists_norm_twistedVonMangoldtError97_le_of_psiAP
        (exists_abs_psiAP_sub_linear_le_of_primeDivisionCount h₁))
  · intro grh
    obtain ⟨C, hC, h⟩ := exists_abs_primeDivisionCount_sub_logIntegral_le_of_psiAP
      (primeDivision_psiAP_bound_of_twistedVonMangoldt
        (exists_norm_twistedVonMangoldtError97_le_of_level_grh grh))
    exact ⟨C, hC, fun q hq => h b q hb hq⟩

example := (primeDivisionCount_sqrt_log_bound_iff_dirichletGRH97 3 (by decide)).mp
  (by
    obtain ⟨C, hC, h⟩ :=
      exists_abs_primeDivisionCount_sub_logIntegral_le_of_grh Transformer.GRH.LFunction_eq_zero_re
    exact ⟨C, hC, fun q hq => h 3 q (by decide) hq⟩)

private theorem exists_uniform_primeDivisionCount_bound (b : ZMod 97) (hb : b ≠ 0)
    (h : ∀ q : ZMod 97, q ≠ 0 →
      (fun x : ℝ => (primeDivisionCount b q x : ℝ) - logIntegral x / 96) =O[atTop]
        (fun x => Real.sqrt x * Real.log x)) :
    ∃ C > 0, ∀ q : ZMod 97, q ≠ 0 → ∀ x ≥ 2,
      |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| ≤ C * (Real.sqrt x * Real.log x) := by
  have hex (q : ZMod 97) : ∃ C > 0, q ≠ 0 → ∀ x ≥ 2,
      |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| ≤ C * (Real.sqrt x * Real.log x) := by
    by_cases hq : q = 0
    · exact ⟨1, zero_lt_one, fun hne => (hne hq).elim⟩
    obtain ⟨C, hC, hbig⟩ := (h q hq).exists_pos
    obtain ⟨Y, hY⟩ := eventually_atTop.mp hbig.bound
    have hcont : ContinuousOn logIntegral (Icc 2 (max 2 Y)) :=
      TauCeti.Real.differentiableOn_logIntegral.continuousOn.mono
        fun _ hx => one_lt_two.trans_le hx.1
    obtain ⟨L, hL⟩ := isCompact_Icc.exists_bound_of_continuousOn hcont
    let M := (primeDivisionCount b q (max 2 Y) : ℝ) + |L| / 96
    let m := Real.sqrt 2 * Real.log 2
    have hm : 0 < m := by dsimp [m]; positivity
    have hM : 0 ≤ M := by dsimp [M]; positivity
    refine ⟨C + M / m, by positivity, fun _ x hx => ?_⟩
    have hs : 0 ≤ Real.sqrt x * Real.log x :=
      mul_nonneg (Real.sqrt_nonneg x) (Real.log_nonneg (one_le_two.trans hx))
    by_cases hxy : Y ≤ x
    · have he := hY x hxy
      simp only [Real.norm_eq_abs, abs_of_nonneg hs] at he
      exact he.trans (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (by positivity)) hs)
    · have hxt : x ≤ max 2 Y := (le_of_not_ge hxy).trans (le_max_right _ _)
      have hP : (primeDivisionCount b q x : ℝ) ≤ primeDivisionCount b q (max 2 Y) := by
        simp only [primeDivisionCount_eq_primeCountAP b q hb]
        exact Nat.cast_le.mpr (primeCountAP_mono 97 (b * q) hxt)
      have hLi : |logIntegral x| ≤ |L| :=
        (show |logIntegral x| ≤ L by simpa only [Real.norm_eq_abs] using hL x ⟨hx, hxt⟩).trans (le_abs_self _)
      have hscale : m ≤ Real.sqrt x * Real.log x :=
        mul_le_mul (Real.sqrt_le_sqrt hx) (Real.log_le_log (by norm_num) hx)
          (Real.log_nonneg (by norm_num)) (Real.sqrt_nonneg x)
      calc
        _ ≤ M := by
          refine (abs_sub _ _).trans ?_
          rw [abs_of_nonneg (Nat.cast_nonneg _), abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 96)]
          exact add_le_add hP (div_le_div_of_nonneg_right hLi (by norm_num))
        _ = (M / m) * m := (div_mul_cancel₀ M hm.ne').symm
        _ ≤ (C + M / m) * (Real.sqrt x * Real.log x) :=
          mul_le_mul (le_add_of_nonneg_left hC.le) hscale hm.le (by positivity)
  choose C hC hbound using hex
  refine ⟨∑ q, C q, Finset.sum_pos (fun q _ => hC q) Finset.univ_nonempty,
    fun q hq x hx => (hbound q hq x hx).trans ?_⟩
  exact mul_le_mul_of_nonneg_right
    (single_le_sum (fun r _ => (hC r).le) (mem_univ q))
    (mul_nonneg (Real.sqrt_nonneg _) (Real.log_nonneg (one_le_two.trans hx)))

/-- The asymptotic prime-division formula for all nonzero quotients with one
fixed nonzero denominator characterizes GRH at level 97. -/
theorem primeDivisionCount_sub_logIntegral_isBigO_iff_dirichletGRH97 (b : ZMod 97) (hb : b ≠ 0) :
    (∀ q : ZMod 97, q ≠ 0 →
      (fun x : ℝ => (primeDivisionCount b q x : ℝ) - logIntegral x / 96) =O[atTop]
        (fun x => Real.sqrt x * Real.log x)) ↔
    ∀ χ : DirichletCharacter ℂ 97, TauCeti.DirichletGRH χ := by
  constructor
  · exact fun h => (primeDivisionCount_sqrt_log_bound_iff_dirichletGRH97 b hb).mp
      (exists_uniform_primeDivisionCount_bound b hb h)
  · intro grh q hq
    exact primeDivisionCount_sub_logIntegral_isBigO_of_twistedVonMangoldt b q hb hq
      (exists_norm_twistedVonMangoldtError97_le_of_level_grh grh)

example := (primeDivisionCount_sub_logIntegral_isBigO_iff_dirichletGRH97 3 (by decide)).mp
  (fun q hq => primeDivisionCount_sub_logIntegral_isBigO 3 q (by decide) hq)

end Transformer.Grokking.FiniteRecovery
