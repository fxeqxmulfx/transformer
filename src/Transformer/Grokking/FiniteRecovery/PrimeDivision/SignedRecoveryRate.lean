module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDRecoveryExponent
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.PrimeSignedProduct
import Transformer.GRH

/-!
# Recovery rates for signed prime-product quotient laws

The signed product contributes n powers of the unit-prime error.
The single-hit deficit at batch size 96 is quadratic, which doubles
the exponent of that error in the recovery rate.
-/

@[expose] public section

open Filter Finset

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ

/-- The recovery exponent of the n-operand law has a nonnegative correction
bounded by log^(4n)(X)/X^n under GRH. -/
theorem eventually_primeSignedProductRecoveryExponent97_bounds_of_grh
    (grh : DirichletLZerosOnLine) {n : ℕ} (hn : 0 < n) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ s : Fin n → Bool,
      let excess := primeDivisionRecoveryExponent97 (primeSignedProductFrequency97 x n s) -
        (1 - (95 / 96 : ℝ) ^ 95)
      0 ≤ excess ∧ excess ≤ C * (Real.log x ^ (4 * n) / x ^ n) := by
  obtain ⟨C, hC, h⟩ := eventually_sq_primeDivisionRelativeError97_le_of_grh grh
  refine ⟨C ^ n, by positivity, ?_⟩
  filter_upwards [h, eventually_ge_atTop (2 : ℝ),
    eventually_primeDivisionRelativeError97_lt_of_grh grh (show (0 : ℝ) < 1 by norm_num)]
    with x hx h₂ hε s
  let ε := primeDivisionRelativeError97 1 x
  let p := primeSignedProductFrequency97 x n s
  let r := primeDivisionRecoveryExponent97 p
  let r₀ : ℝ := (95 / 96 : ℝ) ^ 95
  have hε₀ : 0 ≤ ε := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le 1 1 x)
  have hε' : ε ^ n < 1 := pow_lt_one₀ hε₀ (hε 1) hn.ne'
  have hrel (q : Units97) : |96 * p q - 1| ≤ ε ^ n :=
    abs_primeSignedProductFrequency97_relative_le h₂ hn s q
  have hdef (q : Units97) : 0 ≤ r₀ - primeDivisionSingleHit97 (p q) ∧
      r₀ - primeDivisionSingleHit97 (p q) ≤ (96 * p q - 1) ^ 2 := by
    obtain ⟨hlo, hhi⟩ := abs_lt.mp ((hrel q).trans_lt hε')
    exact primeDivisionSingleHit97_deficit_bounds ⟨by linarith, by linarith⟩
  have hlo : 1 - primeDivisionSingleHit97 (p 1) ≤ r :=
    Finset.le_sup' (f := fun q => 1 - primeDivisionSingleHit97 (p q)) (Finset.mem_univ 1)
  obtain ⟨q, _, hq⟩ := Finset.exists_mem_eq_sup' (s := (univ : Finset Units97))
    univ_nonempty (fun q => 1 - primeDivisionSingleHit97 (p q))
  change r = _ at hq
  change 0 ≤ r - (1 - r₀) ∧ _
  refine ⟨by linarith only [(hdef 1).1, hlo], ?_⟩
  calc
    r - (1 - r₀) = r₀ - primeDivisionSingleHit97 (p q) := by rw [hq]; ring
    _ ≤ (96 * p q - 1) ^ 2 := (hdef q).2
    _ ≤ (ε ^ n) ^ 2 := by
      rw [← sq_abs]
      exact (sq_le_sq₀ (abs_nonneg _) (pow_nonneg hε₀ _)).mpr (hrel q)
    _ = (ε ^ 2) ^ n := by rw [← pow_mul, ← pow_mul, Nat.mul_comm]
    _ ≤ (C * (Real.log x ^ 4 / x)) ^ n := pow_le_pow_left₀ (sq_nonneg _) (hx 1) _
    _ = _ := by rw [mul_pow, div_pow, ← pow_mul]

example := eventually_primeSignedProductRecoveryExponent97_bounds_of_grh
  Transformer.GRH.LFunction_eq_zero_re (n := 3) (by decide)

end Transformer.Grokking.FiniteRecovery
