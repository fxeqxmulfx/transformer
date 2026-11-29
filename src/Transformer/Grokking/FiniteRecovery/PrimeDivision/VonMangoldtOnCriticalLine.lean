module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.RieszFormula
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.RieszCorrections
public import Mathlib.NumberTheory.Chebyshev
public import Statements
import TauCeti.NumberTheory.DirichletCharacter.LFunction.GRH
import TauCeti.NumberTheory.LSeries.RiemannZeta.RiemannHypothesis
import TauCeti.NumberTheory.LFunctions.Zeros.Completion.Dirichlet.Growth
import TauCeti.NumberTheory.LFunctions.Zeros.Completion.Dirichlet.Zeros

/-!
# Von Mangoldt sums from critical-line zero bounds

Lee, arXiv:2301.13457, Theorem 4.3, qualitative constant at fixed conductor.
The first Riesz formulas give the prime sums at integer arguments. The
floor extends the estimates to real arguments.
-/

public section

open ArithmeticFunction Complex Set TauCeti TauCeti.LFunctions

namespace Transformer.Grokking.FiniteRecovery

private theorem sqrt_mul_log_sq_le {x y : ℝ} (hx : 2 ≤ x) (hxy : x ≤ y) :
    Real.sqrt x * Real.log x ^ 2 ≤ Real.sqrt y * Real.log y ^ 2 := by
  have hl : 0 ≤ Real.log x := Real.log_nonneg (by linarith)
  gcongr

private theorem exists_norm_rieszDifference_dirichlet_le
    {N : ℕ} [NeZero N] (χ : DirichletCharacter ℂ N) (hp : χ.IsPrimitive) (hχ : χ ≠ 1)
    (hzeros : ∀ z : ℂ, 0 < z.re → z.re < 1 → χ.LFunction z = 0 → z.re = 1 / 2) :
    ∃ B > 0, ∀ x ≥ 2, ‖rieszDifference (χ.rieszZeroSide hp) x‖ ≤
      B * Real.sqrt x * Real.log x ^ 2 := by
  obtain ⟨C, hC, hg⟩ := exists_norm_dirichletData_completed_le_exp_mul_log χ hp hχ
  let F := (dirichletData χ hp).entireCompletion
  have hd : Differentiable ℂ F :=
    (dirichletData_hasMeromorphicContinuation χ hp).differentiable_entireCompletion
  have hF₀ : F 0 ≠ 0 := dirichletData_entireCompletion_ne_zero_of_re_nonpos χ hp (by simp)
  have hFg (z : ℂ) : ‖F z‖ ≤ Real.exp (C * (1 + ‖z‖) * Real.log (2 + ‖z‖)) := by
    dsimp [F]
    rw [dirichletData_entireCompletion_of_ne_one χ hp hχ]
    exact hg z
  have hline (z : ℂ) (hz : F z = 0) : z.re = 1 / 2 := by
    have hz' := re_mem_Ioo_of_dirichletData_entireCompletion_eq_zero χ hp hz
    exact hzeros z hz'.1 hz'.2 ((dirichletData_entireCompletion_eq_zero_iff χ hp hχ hz'.1).1 hz)
  obtain ⟨B, hB, hb⟩ := exists_norm_rieszDifference_zeroSeries_le hd hF₀ hC hFg hline
  have ha : 1 ≤ χ.gammaPoleOffset := by
    rcases χ.even_or_odd with he | ho
    · rw [χ.gammaPoleOffset_of_even he]; norm_num
    · rw [χ.gammaPoleOffset_of_odd ho]
  simpa only [funext (χ.rieszZeroSide_def hp)] using
    exists_norm_rieszDifference_add_corrections_le (rieszZeroSeries F) ha
      (logDerivFinitePart χ.LFunction 0) (meromorphicOrderAt χ.LFunction 0).untop₀ hB hb

/-- GRH bounds the unsmoothed twisted von Mangoldt sum for a primitive
nonprincipal Dirichlet character. See Lee, arXiv:2301.13457, Theorem 4.3. -/
theorem exists_norm_twist_vonMangoldt_le_of_criticalLine
    {N : ℕ} [NeZero N] (χ : DirichletCharacter ℂ N) (hp : χ.IsPrimitive) (hχ : χ ≠ 1)
    (hzeros : ∀ z : ℂ, 0 < z.re → z.re < 1 → χ.LFunction z = 0 → z.re = 1 / 2) :
    ∃ B > 0, ∀ x : ℝ, 2 ≤ x →
      ‖∑ n ∈ Finset.Ioc 0 ⌊x⌋₊, χ n * (vonMangoldt n : ℂ)‖ ≤
        B * Real.sqrt x * Real.log x ^ 2 := by
  obtain ⟨B, hB, hb⟩ := exists_norm_rieszDifference_dirichlet_le χ hp hχ hzeros
  refine ⟨B, hB, fun x hx => ?_⟩
  let n := ⌊x⌋₊
  let a := (fun n : ℕ => χ n) * fun n => (vonMangoldt n : ℂ)
  have hn : 2 ≤ (n : ℝ) := by
    exact_mod_cast (Nat.le_floor_iff' (by decide : (2 : ℕ) ≠ 0)).mpr (by exact_mod_cast hx)
  have hsum : (∑ k ∈ Finset.Ioc 0 n, χ k * (vonMangoldt k : ℂ)) =
      rieszDifference (χ.rieszZeroSide hp) (n : ℝ) := by
    simp only [rieszDifference, ← rieszSum_twist_vonMangoldt_eq_zeroSide χ hp hχ
      (show 1 ≤ (n : ℝ) + 1 by linarith), ← rieszSum_twist_vonMangoldt_eq_zeroSide χ hp hχ
      (show 1 ≤ (n : ℝ) by linarith)]
    have he : (∑ k ∈ Finset.Ioc 0 n, χ k * (vonMangoldt k : ℂ)) = ∑ k ∈ Finset.Ioc 0 n, a k := by
      apply Finset.sum_congr rfl
      intro k _
      dsimp only [a]
      rw [Pi.mul_apply]
    rw [he, sum_eq_rieszSum_difference]
    push_cast
    ring
  rw [hsum]
  exact (hb n hn).trans (by
    rw [mul_assoc, mul_assoc]
    exact mul_le_mul_of_nonneg_left (sqrt_mul_log_sq_le hn (Nat.floor_le (by linarith))) hB.le)

/-- Lee, arXiv:2301.13457, Theorem 4.3 for a primitive nonprincipal character under GRH. -/
theorem exists_norm_twist_vonMangoldt_le_of_grh (grh : DirichletLZerosOnLine)
    {N : ℕ} [NeZero N] (χ : DirichletCharacter ℂ N) (hp : χ.IsPrimitive) (hχ : χ ≠ 1) :
    ∃ B > 0, ∀ x : ℝ, 2 ≤ x →
      ‖∑ n ∈ Finset.Ioc 0 ⌊x⌋₊, χ n * (vonMangoldt n : ℂ)‖ ≤
        B * Real.sqrt x * Real.log x ^ 2 :=
  exists_norm_twist_vonMangoldt_le_of_criticalLine χ hp hχ (grh N χ)

private theorem exists_norm_rieszDifference_zeta_le (rh : RiemannHypothesis) :
    ∃ B > 0, ∀ x ≥ 2, ‖rieszDifference riemannZetaRieszZeroSide x‖ ≤
      B * Real.sqrt x * Real.log x ^ 2 := by
  obtain ⟨C, hC, hg⟩ := exists_norm_zetaEntireCompletion_le_exp_mul_log
  have hline (z : ℂ) (hz : zetaEntireCompletion z = 0) : z.re = 1 / 2 := by
    have hstrip := re_mem_Ioo_of_zetaEntireCompletion_eq_zero hz
    have h₀ : z ≠ 0 := by rintro rfl; simp at hstrip
    have h₁ : z ≠ 1 := by rintro rfl; simp at hstrip
    have hΛ : completedRiemannZeta z = 0 :=
      (mul_eq_zero.mp ((zetaEntireCompletion_eq_mul h₀ h₁).symm.trans hz)).resolve_left
        (mul_ne_zero h₀ (sub_ne_zero.mpr h₁))
    apply riemannHypothesis_iff_mem_Ioo.mp rh z _ hstrip
    rw [riemannZeta_def_of_ne_zero h₀, hΛ, zero_div]
  obtain ⟨B, hB, hb⟩ := exists_norm_rieszDifference_zeroSeries_le
    differentiable_zetaEntireCompletion (by simp) hC hg hline
  simpa only [funext riemannZetaRieszZeroSide_def, zero_mul, add_zero] using
    exists_norm_rieszDifference_add_corrections_le (rieszZeroSeries zetaEntireCompletion)
      (by norm_num : (1 : ℝ) ≤ 2) (Real.log (2 * Real.pi) : ℂ) 0 hB hb

private theorem psi_eq_rieszDifference (n : ℕ) :
    (Chebyshev.psi n : ℂ) = rieszDifference (rieszSum (fun k => (vonMangoldt k : ℂ))) n := by
  rw [Chebyshev.psi_eq_sum_Icc, Nat.floor_natCast, ofReal_sum, rieszDifference,
    ofReal_natCast, ← sum_eq_rieszSum_difference]
  simpa using (Finset.sum_Ioc_add_eq_sum_Icc (f := fun k => (vonMangoldt k : ℂ))
    (Nat.zero_le n)).symm

/-- The principal von Mangoldt estimate from the Riemann hypothesis. See Lee, arXiv:2301.13457, §4. -/
theorem exists_norm_psi_sub_le_of_rh (rh : RiemannHypothesis) :
    ∃ B > 0, ∀ x ≥ 2, ‖(Chebyshev.psi x : ℂ) - (x : ℂ)‖ ≤
      B * Real.sqrt x * Real.log x ^ 2 := by
  obtain ⟨B, hB, hb⟩ := exists_norm_rieszDifference_zeta_le rh
  let A := 1 / Real.log 2 ^ 2 + 1 / Real.log 2
  refine ⟨B + 2 * A, by dsimp [A]; positivity, fun x hx => ?_⟩
  let n := ⌊x⌋₊
  have hn : 2 ≤ (n : ℝ) := by
    exact_mod_cast (Nat.le_floor_iff' (by decide : (2 : ℕ) ≠ 0)).mpr (by exact_mod_cast hx)
  have hnx : (n : ℝ) ≤ x := Nat.floor_le (by linarith)
  have hnx' : x < (n : ℝ) + 1 := Nat.lt_floor_add_one x
  have hψ : Chebyshev.psi x = Chebyshev.psi n := by
    simp only [Chebyshev.psi_eq_sum_Icc, Nat.floor_natCast, n]
  have he : (Chebyshev.psi n : ℂ) - ((n : ℝ) : ℂ) =
      rieszDifference riemannZetaRieszZeroSide n +
        (rieszDifference (fun y => (y : ℂ) * (Real.log y : ℂ)) n - ((n : ℝ) : ℂ)) := by
    rw [psi_eq_rieszDifference]
    simp only [rieszDifference, ← rieszSum_vonMangoldt_eq_zeroSide
      (show 1 ≤ (n : ℝ) + 1 by linarith), ← rieszSum_vonMangoldt_eq_zeroSide
      (show 1 ≤ (n : ℝ) by linarith)]
    push_cast
    ring
  have hfloor : ‖((n : ℝ) : ℂ) - (x : ℂ)‖ ≤ 1 := by
    rw [← ofReal_sub, norm_real, Real.norm_eq_abs, abs_of_nonpos (sub_nonpos.mpr hnx)]
    linarith
  have hmain : ‖(Chebyshev.psi n : ℂ) - ((n : ℝ) : ℂ)‖ ≤
      B * Real.sqrt n * Real.log n ^ 2 + 1 := by
    rw [he]
    exact (norm_add_le _ _).trans (add_le_add (hb _ hn) (norm_rieszDifference_mul_log_sub_le hn))
  rw [hψ, show (Chebyshev.psi n : ℂ) - (x : ℂ) =
    ((Chebyshev.psi n : ℂ) - ((n : ℝ) : ℂ)) + (((n : ℝ) : ℂ) - (x : ℂ)) by ring]
  refine (norm_add_le _ _).trans ((add_le_add hmain hfloor).trans ?_)
  have hm := mul_le_mul_of_nonneg_left (sqrt_mul_log_sq_le hn hnx) hB.le
  have hc : 1 ≤ A * Real.sqrt x * Real.log x ^ 2 :=
    (by linarith [Real.log_nonneg (show 1 ≤ x by linarith)] : 1 ≤ 1 + Real.log x).trans
      (one_add_log_le_sqrt_mul_log_sq hx)
  nlinarith only [hm, hc]

/-- The principal estimate under Dirichlet GRH, using modulus one for zeta. -/
theorem exists_norm_psi_sub_le_of_grh (grh : DirichletLZerosOnLine) :
    ∃ B > 0, ∀ x ≥ 2, ‖(Chebyshev.psi x : ℂ) - (x : ℂ)‖ ≤ B * Real.sqrt x * Real.log x ^ 2 :=
  exists_norm_psi_sub_le_of_rh ((DirichletCharacter.dirichletGRH_modOne_iff 1).mp
    ((DirichletCharacter.dirichletGRH_iff_mem_Ioo (1 : DirichletCharacter ℂ 1)).mpr
      fun s hz hs => grh 1 1 s hs.1 hs.2 hz))

end Transformer.Grokking.FiniteRecovery
