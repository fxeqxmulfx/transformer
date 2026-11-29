module

public import TauCeti.NumberTheory.ArithmeticDirichletSeries.Riesz.Mellin
public import TauCeti.NumberTheory.DirichletCharacter.LFunction.Riesz.ZeroSide
public import TauCeti.NumberTheory.LSeries.RiemannZeta.ExplicitFormula
import TauCeti.Analysis.MellinTransform.Uniqueness
import TauCeti.NumberTheory.LSeries.RiemannZeta.LogDeriv.NearOne

/-!
# First Riesz formulas for Dirichlet L-functions and zeta

The primal and zero sides have the same Mellin transform on a line of absolute
convergence. At integer arguments the ordinary summatory function is recovered
exactly from the affine pieces of the first Riesz sum.
-/

public section

open ArithmeticFunction Complex MeasureTheory Set TauCeti

namespace Transformer.Grokking.FiniteRecovery

private theorem eqOn_of_rieszRemainderMellin {f g : ℝ → ℂ} {L : ℂ → ℂ}
    (hf : ContinuousOn f (Ici 1)) (hg : ContinuousOn g (Ici 1))
    (hfm : ∀ s : ℂ, 1 < s.re →
      IntegrableOn (fun y : ℝ => f y * (y : ℂ) ^ (-s - 1)) (Ioi 1) ∧
        (∫ y : ℝ in Ioi 1, f y * (y : ℂ) ^ (-s - 1)) = rieszRemainderMellin L s)
    (hgm : ∀ s : ℂ, 1 < s.re →
      IntegrableOn (fun y : ℝ => g y * (y : ℂ) ^ (-s - 1)) (Ioi 1) ∧
        (∫ y : ℝ in Ioi 1, g y * (y : ℂ) ^ (-s - 1)) = rieszRemainderMellin L s) :
    EqOn f g (Ici 1) := by
  have h₂ : 1 < (2 : ℂ).re := by norm_num
  refine eqOn_Ici_of_mellin_integral_Ioi_eq_on_verticalLine (c := 2) zero_le_one hf hg
    ?_ ?_ (fun s hs => ?_)
  · simpa only [ofReal_ofNat, smul_eq_mul, mul_comm] using (hfm 2 h₂).1
  · simpa only [ofReal_ofNat, smul_eq_mul, mul_comm] using (hgm 2 h₂).1
  · have hs' : 1 < s.re := by rw [hs]; norm_num
    simpa only [smul_eq_mul, mul_comm] using ((hfm s hs').2.trans (hgm s hs').2.symm)

/-- The first Riesz formula for a primitive nonprincipal Dirichlet character.
The Mellin argument follows TauCeti's Dirichlet `Riesz.ZeroSide` and `Riesz.Mellin`. -/
theorem rieszSum_twist_vonMangoldt_eq_zeroSide {N : ℕ} [NeZero N]
    (χ : DirichletCharacter ℂ N) (hp : χ.IsPrimitive) (hχ : χ ≠ 1) {y : ℝ} (hy : 1 ≤ y) :
    rieszSum ((fun n : ℕ => χ n) * fun n => (vonMangoldt n : ℂ)) y + logDeriv χ.LFunction 1 * y =
      χ.rieszZeroSide hp y := by
  have h₁ := χ.analyticAt_LFunction (s := 1) (.inr hχ)
  have hne₁ := χ.LFunction_ne_zero_of_one_le_re (s := 1) (.inl hχ) (by simp)
  have hord := h₁.meromorphicNFAt.meromorphicOrderAt_eq_zero_iff.mpr hne₁
  have hpart := h₁.logDerivFinitePart_eq_logDeriv hne₁
  apply eqOn_of_rieszRemainderMellin (L := χ.LFunction) _ (χ.continuousOn_rieszZeroSide hp)
    _ (fun _ hs => χ.integrableOn_rieszZeroSide_mul_cpow_and_setIntegral_eq_rieszRemainderMellin
      hp hχ hs) hy
  · exact ((continuous_rieszSum _).add (continuous_const.mul continuous_ofReal)).continuousOn
  · intro s hs
    have hne : s ≠ 1 := by rintro rfl; norm_num at hs
    have hseries : LSeries ((fun n : ℕ => χ n) * fun n => (vonMangoldt n : ℂ)) s = -logDeriv χ.LFunction s := by
      rw [logDeriv_apply, ← neg_div, χ.deriv_LFunction_eq_deriv_LSeries hs, χ.LFunction_eq_LSeries hs]
      exact χ.LSeries_twist_vonMangoldt_eq hs
    simpa [hord, hpart] using
      χ.meromorphic_LFunction.integrableOn_and_integral_rieszSum_add_mul_cpow_eq_rieszRemainderMellin
        hs (χ.LSeriesSummable_twist_vonMangoldt hs) hseries
        (χ.analyticAt_LFunction (.inl hne)) (χ.LFunction_ne_zero_of_one_le_re (.inr hne) hs.le)

/-- The first Riesz formula for the Riemann zeta function, with its pole at `1` subtracted.
The zero side is from TauCeti's Riemann zeta `ExplicitFormula`. -/
theorem rieszSum_vonMangoldt_eq_zeroSide {y : ℝ} (hy : 1 ≤ y) :
    rieszSum (fun n => (vonMangoldt n : ℂ)) y +
        ((Real.eulerMascheroniConstant + 1 : ℂ) * y - (y : ℂ) * Real.log y) =
      riemannZetaRieszZeroSide y := by
  apply eqOn_of_rieszRemainderMellin (L := riemannZeta) _ continuousOn_riemannZetaRieszZeroSide _
    (fun _ hs => ⟨integrableOn_riemannZetaRieszZeroSide_mul_cpow hs,
      integral_riemannZetaRieszZeroSide_mul_cpow hs⟩) hy
  · have hlog : ContinuousOn (fun y : ℝ => (Real.log y : ℂ)) (Ici 1) := by
      exact continuous_ofReal.comp_continuousOn (Real.continuousOn_log.mono fun _ hy =>
        Set.mem_compl_singleton_iff.mpr (zero_lt_one.trans_le hy).ne')
    exact (continuous_rieszSum _).continuousOn.add
      ((continuous_const.mul continuous_ofReal).continuousOn.sub
        (continuous_ofReal.continuousOn.mul hlog))
  · intro s hs
    have hne : s ≠ 1 := by rintro rfl; norm_num at hs
    have hseries : LSeries (fun n => (vonMangoldt n : ℂ)) s = -logDeriv riemannZeta s := by
      simpa only [logDeriv_apply, neg_div] using
        ArithmeticFunction.LSeries_vonMangoldt_eq_deriv_riemannZeta_div hs
    simpa [sub_eq_add_neg] using
      meromorphic_riemannZeta.integrableOn_and_integral_rieszSum_add_mul_cpow_eq_rieszRemainderMellin
        hs (ArithmeticFunction.LSeriesSummable_vonMangoldt hs) hseries
        (analyticOn_riemannZeta s hne) (riemannZeta_ne_zero_of_one_lt_re hs)

/-- Recover the ordinary finite sum from the first Riesz sum at adjacent integers. -/
theorem sum_eq_rieszSum_difference (a : ℕ → ℂ) (n : ℕ) :
    ∑ k ∈ Finset.Ioc 0 n, a k =
      (n : ℂ) * (rieszSum a ((n : ℝ) + 1) - rieszSum a n) - rieszSum a n := by
  have h₀ : (n : ℝ) ∈ Icc (n : ℝ) ((n : ℝ) + 1) := by simp
  have h₁ : (n : ℝ) + 1 ∈ Icc (n : ℝ) ((n : ℝ) + 1) := by simp
  rw [rieszSum_eq_sum_mul_sub_sum_of_mem_Icc a h₁, rieszSum_eq_sum_mul_sub_sum_of_mem_Icc a h₀]
  have hset : Finset.Ioc 0 n = Finset.Icc 1 n := by
    ext k
    simp [Nat.succ_le_iff]
  rw [hset]
  push_cast
  ring

example := sum_eq_rieszSum_difference (fun n => (vonMangoldt n : ℂ)) 5

example : rieszSum (fun n => (vonMangoldt n : ℂ)) 2 +
    ((Real.eulerMascheroniConstant + 1 : ℂ) * 2 - 2 * Real.log 2) =
    riemannZetaRieszZeroSide 2 := rieszSum_vonMangoldt_eq_zeroSide (by norm_num)

end Transformer.Grokking.FiniteRecovery
