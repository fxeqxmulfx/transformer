module

public import Transformer.Grokking.FiniteRecovery.PrimeDivisionEstimate
public import Mathlib.NumberTheory.LSeries.PrimesInAP
import Mathlib.NumberTheory.DirichletCharacter.Bounds
import Transformer.GRH

/-!
# Dirichlet character bounds for prime division modulo 97

Lee, Theorem 4.3 and §5.2. The bounds on the twisted
von Mangoldt sums give a uniform bound across the reduced residue classes
by character orthogonality. The quantitative twisted-sum bound is the
analytic input to this deduction.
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

private theorem primeDivision_psiAP_bound_of_twistedVonMangoldt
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

-- The explicit-formula estimate is the remaining premise when using the vendored GRH theorem.
example (explicitFormulaBound : DirichletLZerosOnLine →
    ∃ C > 0, ∀ (χ : DirichletCharacter ℂ 97) (x : ℝ), 2 ≤ x →
      ‖twistedVonMangoldtError97 χ x‖ ≤ C * Real.sqrt x * Real.log x ^ 2) :
    (fun x : ℝ => (primeDivisionCount 3 2 x : ℝ) - logIntegral x / 96) =O[atTop]
      (fun x => Real.sqrt x * Real.log x) :=
  primeDivisionCount_sub_logIntegral_isBigO_of_twistedVonMangoldt 3 2 (by decide) (by decide)
    (explicitFormulaBound Transformer.GRH.LFunction_eq_zero_re)

end Transformer.Grokking.FiniteRecovery
