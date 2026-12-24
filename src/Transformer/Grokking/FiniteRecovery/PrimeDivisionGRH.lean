module

public import Transformer.Grokking.FiniteRecovery.PrimeDivisionEstimate
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.VonMangoldtOnCriticalLine
public import Mathlib.NumberTheory.LSeries.PrimesInAP
public import TauCeti.NumberTheory.DirichletCharacter.LFunction.GRH
import Mathlib.NumberTheory.DirichletCharacter.Bounds
import TauCeti.NumberTheory.DirichletCharacter.Quadratic
import Transformer.GRH

/-!
# Dirichlet character bounds for prime division modulo 97

Lee, Theorem 4.3 and §5.2. The first Riesz formula bounds the twisted von
Mangoldt sums under GRH. Character orthogonality makes the bound uniform
across the reduced residue classes.
-/

public section

open Asymptotics ArithmeticFunction Filter Finset
open TauCeti.Real (logIntegral)

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The von Mangoldt sum twisted by a Dirichlet character modulo 97. -/
@[expose] noncomputable def twistedVonMangoldtSum97 (χ : DirichletCharacter ℂ 97) (x : ℝ) : ℂ :=
  ∑ n ∈ Finset.Ioc 0 ⌊x⌋₊, χ n * (vonMangoldt n : ℂ)

/-- The twisted von Mangoldt remainder after subtracting `x` for the principal character. -/
@[expose] noncomputable def twistedVonMangoldtError97 (χ : DirichletCharacter ℂ 97) (x : ℝ) : ℂ := by
  classical
  exact twistedVonMangoldtSum97 χ x - (if χ = 1 then (x : ℂ) else 0)

theorem primeDivision_psiAP_bound_of_twistedVonMangoldt
    (bound : ∃ C > 0, ∀ (χ : DirichletCharacter ℂ 97) (x : ℝ), 2 ≤ x →
      ‖twistedVonMangoldtError97 χ x‖ ≤ C * Real.sqrt x * Real.log x ^ 2) :
    ∃ C > 0, ∀ r : ZMod 97, r ≠ 0 → ∀ x ≥ 2,
      |Chebyshev.psiAP 97 r x - x / 96| ≤ C * Real.sqrt x * Real.log x ^ 2 := by
  classical
  obtain ⟨C, hC, bound⟩ := bound
  let m := Fintype.card (DirichletCharacter ℂ 97)
  have hm : 0 < m := Fintype.card_pos_iff.mpr ⟨1⟩
  refine ⟨(96 : ℝ)⁻¹ * m * C, by positivity, fun r hr x hx => ?_⟩
  have hunit : IsUnit r := isUnit_iff_ne_zero.mpr hr
  have hφ : Nat.totient 97 = 96 := by decide
  have hsum : (Chebyshev.psiAP 97 r x : ℂ) = (96 : ℂ)⁻¹ *
      ∑ χ : DirichletCharacter ℂ 97, χ r⁻¹ * twistedVonMangoldtSum97 χ x := by
    rw [Chebyshev.psiAP_eq_sum_residueClass, Complex.ofReal_sum]
    simp_rw [ArithmeticFunction.vonMangoldt.residueClass_apply hunit, hφ, Nat.cast_ofNat,
      ← Finset.mul_sum]
    rw [Finset.sum_comm]
    congr 1
    apply Finset.sum_congr rfl
    intro χ _
    rw [twistedVonMangoldtSum97, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => mul_assoc _ _ _
  let main (χ : DirichletCharacter ℂ 97) : ℂ := if χ = 1 then (x : ℂ) else 0
  have hmain : ∑ χ : DirichletCharacter ℂ 97, χ r⁻¹ * main χ = (x : ℂ) := by
    simp [main, mul_ite, MulChar.one_apply hunit.inv]
  have herr : (Chebyshev.psiAP 97 r x : ℂ) - (x : ℂ) / 96 = (96 : ℂ)⁻¹ *
      ∑ χ : DirichletCharacter ℂ 97, χ r⁻¹ * (twistedVonMangoldtSum97 χ x - main χ) := by
    simp_rw [hsum, mul_sub, Finset.sum_sub_distrib, hmain]
    ring
  rw [← Real.norm_eq_abs, ← Complex.norm_real, Complex.ofReal_sub, Complex.ofReal_div,
    Complex.ofReal_ofNat, herr, norm_mul, norm_inv]
  have hn : ‖(96 : ℂ)‖ = (96 : ℝ) := by
    rw [← Complex.ofReal_ofNat, Complex.norm_real, Real.norm_eq_abs]
    norm_num
  rw [hn]
  have hboundSum : ‖∑ χ : DirichletCharacter ℂ 97,
      χ r⁻¹ * (twistedVonMangoldtSum97 χ x - main χ)‖ ≤
      ∑ χ : DirichletCharacter ℂ 97, C * Real.sqrt x * Real.log x ^ 2 := by
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun χ _ => ?_)
    rw [norm_mul]
    refine (mul_le_of_le_one_left (norm_nonneg _) (χ.norm_le_one _)).trans ?_
    by_cases hχ : χ = 1 <;> simpa [twistedVonMangoldtError97, main, hχ] using bound χ x hx
  calc _ ≤ (96 : ℝ)⁻¹ * ∑ χ : DirichletCharacter ℂ 97, C * Real.sqrt x * Real.log x ^ 2 :=
        mul_le_mul_of_nonneg_left hboundSum (by positivity)
    _ = _ := by simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; ring

/-- The modulus-97 specialization of Lee, arXiv:2301.13457, Corollary 1.1.
The required analytic input is the `√x log² x` bound on twisted von Mangoldt
sums, with the main term `x` for the principal character. -/
theorem primeDivisionCount_sub_logIntegral_isBigO_of_twistedVonMangoldt (b q : ZMod 97)
    (hb : b ≠ 0) (hq : q ≠ 0)
    (bound : ∃ C > 0, ∀ (χ : DirichletCharacter ℂ 97) (x : ℝ), 2 ≤ x →
      ‖twistedVonMangoldtError97 χ x‖ ≤ C * Real.sqrt x * Real.log x ^ 2) :
    (fun x : ℝ => (primeDivisionCount b q x : ℝ) - logIntegral x / 96) =O[atTop]
      (fun x => Real.sqrt x * Real.log x) :=
  primeDivisionCount_sub_logIntegral_isBigO_of_psiAP b q hb hq
    (primeDivision_psiAP_bound_of_twistedVonMangoldt bound)

private theorem twistedVonMangoldtSum97_one (x : ℝ) :
    twistedVonMangoldtSum97 1 x = (Chebyshev.psi x : ℂ) - (Chebyshev.psiAP 97 0 x : ℂ) := by
  have hψ : Chebyshev.psi x = ∑ n ∈ Finset.Ioc 0 ⌊x⌋₊, vonMangoldt n := by
    rw [Chebyshev.psi_eq_sum_Icc]
    simpa using (Finset.sum_Ioc_add_eq_sum_Icc (f := fun n => vonMangoldt n)
      (Nat.zero_le ⌊x⌋₊)).symm
  rw [twistedVonMangoldtSum97, hψ, Chebyshev.psiAP_def, Finset.sum_filter,
    Complex.ofReal_sum, Complex.ofReal_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro n _
  by_cases hn : (n : ZMod 97) = 0
  · simp [hn, MulChar.map_zero]
  · simp [hn, MulChar.one_apply (isUnit_iff_ne_zero.mpr hn)]

private theorem exists_norm_twistedVonMangoldtError97_one_le (rh : RiemannHypothesis) :
    ∃ C > 0, ∀ x ≥ 2, ‖twistedVonMangoldtError97 1 x‖ ≤
      C * Real.sqrt x * Real.log x ^ 2 := by
  classical
  obtain ⟨B, hB, hψ⟩ := exists_norm_psi_sub_le_of_rh rh
  let A := 1 / Real.log 2 ^ 2 + 1 / Real.log 2
  refine ⟨B + A, by dsimp [A]; positivity, fun x hx => ?_⟩
  have hp : Nat.Prime 97 := Fact.out
  have hz : ‖(Chebyshev.psiAP 97 0 x : ℂ)‖ ≤ Real.log x := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (Chebyshev.psiAP_nonneg 97 0 x)]
    exact Chebyshev.psiAP_zero_le_log hp (by linarith)
  rw [twistedVonMangoldtError97, ite_eq_left rfl, twistedVonMangoldtSum97_one,
    sub_right_comm]
  refine (norm_sub_le _ _).trans ((add_le_add (hψ x hx) hz).trans ?_)
  have h := (le_add_of_nonneg_left zero_le_one : Real.log x ≤ 1 + Real.log x).trans
    (one_add_log_le_sqrt_mul_log_sq hx)
  dsimp [A]
  nlinarith only [h]

/-- The fixed-level version of Lee, arXiv:2301.13457, Theorem 4.3.
A single constant works for all the characters modulo `97`. -/
theorem exists_norm_twistedVonMangoldtError97_le_of_level_grh
    (grh : ∀ χ : DirichletCharacter ℂ 97, TauCeti.DirichletGRH χ) :
    ∃ C > 0, ∀ (χ : DirichletCharacter ℂ 97) (x : ℝ), 2 ≤ x →
      ‖twistedVonMangoldtError97 χ x‖ ≤ C * Real.sqrt x * Real.log x ^ 2 := by
  classical
  have hex (χ : DirichletCharacter ℂ 97) :
      ∃ C > 0, ∀ x ≥ 2, ‖twistedVonMangoldtError97 χ x‖ ≤
        C * Real.sqrt x * Real.log x ^ 2 := by
    by_cases he : χ = 1
    · subst χ
      exact exists_norm_twistedVonMangoldtError97_one_le (TauCeti.dirichletGRH_one_iff.mp (grh 1))
    · have hp := DirichletCharacter.isPrimitive_of_ne_one_of_prime (show Nat.Prime 97 from Fact.out) he
      simpa only [twistedVonMangoldtError97, ite_eq_right he, sub_zero, twistedVonMangoldtSum97] using
        exists_norm_twist_vonMangoldt_le_of_criticalLine χ hp he
          (fun z h₀ h₁ hz => (χ.dirichletGRH_iff_mem_Ioo.mp (grh χ)) z hz ⟨h₀, h₁⟩)
  choose C hC hbound using hex
  refine ⟨∑ χ, C χ, Finset.sum_pos (fun χ _ => hC χ) Finset.univ_nonempty, fun χ x hx => (hbound χ x hx).trans ?_⟩
  have hsum : C χ ≤ ∑ η, C η := single_le_sum (fun η _ => (hC η).le) (mem_univ χ)
  gcongr

/-- Global Dirichlet GRH supplies the critical-line hypothesis at level 97. -/
theorem exists_norm_twistedVonMangoldtError97_le_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ (χ : DirichletCharacter ℂ 97) (x : ℝ), 2 ≤ x →
      ‖twistedVonMangoldtError97 χ x‖ ≤ C * Real.sqrt x * Real.log x ^ 2 :=
  exists_norm_twistedVonMangoldtError97_le_of_level_grh fun χ =>
    χ.dirichletGRH_iff_mem_Ioo.mpr fun z hz hs => grh 97 χ z hs.1 hs.2 hz

/-- A single error constant works for all nonzero denominators, nonzero quotients,
and real cutoffs at least two under GRH. See Lee, arXiv:2301.13457, Corollary 1.1. -/
theorem exists_abs_primeDivisionCount_sub_logIntegral_le_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ b q : ZMod 97, b ≠ 0 → q ≠ 0 → ∀ x ≥ 2,
      |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| ≤
        C * (Real.sqrt x * Real.log x) :=
  exists_abs_primeDivisionCount_sub_logIntegral_le_of_psiAP
    (primeDivision_psiAP_bound_of_twistedVonMangoldt
      (exists_norm_twistedVonMangoldtError97_le_of_grh grh))

example := exists_abs_primeDivisionCount_sub_logIntegral_le_of_grh Transformer.GRH.LFunction_eq_zero_re

/-- Under GRH, the prime numerators yielding `a / b = q` modulo `97` have
count `Li(x) / 96 + O(√x log x)` for nonzero `b` and `q`.
This is Lee, arXiv:2301.13457, Corollary 1.1 for the class `b * q`. -/
theorem primeDivisionCount_sub_logIntegral_isBigO_of_grh (grh : DirichletLZerosOnLine)
    (b q : ZMod 97) (hb : b ≠ 0) (hq : q ≠ 0) :
    (fun x : ℝ => (primeDivisionCount b q x : ℝ) - logIntegral x / 96) =O[atTop]
      (fun x => Real.sqrt x * Real.log x) :=
  primeDivisionCount_sub_logIntegral_isBigO_of_twistedVonMangoldt b q hb hq
    (exists_norm_twistedVonMangoldtError97_le_of_grh grh)

/-- The prime-division estimate instantiated with the repository's GRH proof. -/
theorem primeDivisionCount_sub_logIntegral_isBigO (b q : ZMod 97) (hb : b ≠ 0) (hq : q ≠ 0) :
    (fun x : ℝ => (primeDivisionCount b q x : ℝ) - logIntegral x / 96) =O[atTop]
      (fun x => Real.sqrt x * Real.log x) :=
  primeDivisionCount_sub_logIntegral_isBigO_of_grh Transformer.GRH.LFunction_eq_zero_re b q hb hq

example :
    (fun x : ℝ => (primeDivisionCount 3 2 x : ℝ) - logIntegral x / 96) =O[atTop]
      (fun x => Real.sqrt x * Real.log x) :=
  primeDivisionCount_sub_logIntegral_isBigO 3 2 (by decide) (by decide)

example := exists_norm_twistedVonMangoldtError97_le_of_grh Transformer.GRH.LFunction_eq_zero_re

example := exists_norm_psi_sub_le_of_grh Transformer.GRH.LFunction_eq_zero_re

private theorem quadraticCharacter97_ne_one :
    (quadraticChar (ZMod 97)).ringHomComp (Int.castRingHom ℂ) ≠ 1 :=
  (MulChar.ringHomComp_ne_one_iff (RingHom.injective_int _)).2
    (quadraticChar_ne_one (by rw [ZMod.ringChar_zmod_n]; decide))

example := exists_norm_twist_vonMangoldt_le_of_grh Transformer.GRH.LFunction_eq_zero_re _
  (DirichletCharacter.isPrimitive_of_ne_one_of_prime Fact.out quadraticCharacter97_ne_one)
  quadraticCharacter97_ne_one

example := rieszSum_twist_vonMangoldt_eq_zeroSide _
  (DirichletCharacter.isPrimitive_of_ne_one_of_prime Fact.out quadraticCharacter97_ne_one)
  quadraticCharacter97_ne_one (y := 2) (by norm_num)

end Transformer.Grokking.FiniteRecovery
