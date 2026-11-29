module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.PrimePair
import Transformer.GRH

/-!
# Products of independent prime quotients

The error of each convolution is a bilinear expression in the centered
distributions. Lee's prime-count estimate (arXiv:2301.13457, Corollary 1.1)
therefore contributes two powers of the single-prime error per factor.
-/

@[expose] public section

open Filter Finset

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local instance instPrime97PrimeProduct : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The law of the product of k independent uniform prime quotients. -/
noncomputable def primePairProductFrequency97 (x : ℝ) : ℕ → Units97 → ℝ
  | 0, q => if q = 1 then 1 else 0
  | k + 1, q => ∑ r : Units97, primePairDivisionFrequency97 r x * primePairProductFrequency97 x k (q / r)

private theorem sum_div_right (f : Units97 → ℝ) (r : Units97) :
    ∑ q, f (q / r) = ∑ q, f q :=
  Fintype.sum_equiv (Equiv.mulRight r⁻¹) _ _ (fun q => by simp [div_eq_mul_inv])

private theorem sum_div_left (f : Units97 → ℝ) (q : Units97) :
    ∑ r, f (q / r) = ∑ r, f r :=
  Fintype.sum_equiv ((Equiv.inv Units97).trans (Equiv.mulLeft q)) _ _
    (fun r => by simp [div_eq_mul_inv])

/-- Splitting into the possible ordered sequences gives the finite product law. -/
theorem primePairProductFrequency97_eq_sum (x : ℝ) (k : ℕ) (q : Units97) :
    primePairProductFrequency97 x k q =
      ∑ a : Fin k → Units97, if (∏ i, a i) = q then ∏ i, primePairDivisionFrequency97 (a i) x else 0 := by
  induction k generalizing q with
  | zero =>
    simp [primePairProductFrequency97, eq_comm]
  | succ k ih =>
    rw [Fintype.sum_equiv (Fin.consEquiv (fun _ : Fin (k + 1) => Units97)).symm _
        (fun a => if a.1 * (∏ i : Fin k, a.2 i) = q then
          primePairDivisionFrequency97 a.1 x * ∏ i : Fin k, primePairDivisionFrequency97 (a.2 i) x else 0)]
    · rw [Fintype.sum_prod_type, primePairProductFrequency97]
      apply Finset.sum_congr rfl
      intro r _
      rw [ih, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro a _
      have he : (∏ i, a i) = q / r ↔ r * (∏ i, a i) = q := by
        rw [eq_comm, div_eq_iff_eq_mul]
        exact eq_comm.trans (by rw [mul_comm])
      by_cases h : r * (∏ i, a i) = q <;> simp [h, he]
    · intro a
      simp only [Fin.consEquiv_symm_apply, Fin.prod_univ_succ]; rfl

private theorem sum_primePairDivisionFrequency97 {x : ℝ} (hx : 2 ≤ x) :
    ∑ q : Units97, primePairDivisionFrequency97 q x = 1 := by
  simp_rw [primePairDivisionFrequency97_eq_sum]
  rw [Finset.sum_comm]
  have hshift (r : Units97) : (∑ q : Units97, primeDivisionFrequency97 1 (q * r) x) = 1 :=
    (Fintype.sum_equiv (Equiv.mulRight r) (fun q => primeDivisionFrequency97 1 (q * r) x)
      (fun q => primeDivisionFrequency97 1 q x) (fun _ => rfl)).trans (sum_primeDivisionFrequency97 1 hx)
  simp_rw [← Finset.sum_mul, hshift, one_mul]
  exact sum_primeDivisionFrequency97 1 hx

private theorem sum_primePairProductFrequency97 {x : ℝ} (hx : 2 ≤ x) (k : ℕ) :
    ∑ q : Units97, primePairProductFrequency97 x k q = 1 := by
  induction k with
  | zero => simp [primePairProductFrequency97]
  | succ k ih =>
    simp_rw [primePairProductFrequency97]
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, sum_div_right, ih, mul_one]
    exact sum_primePairDivisionFrequency97 hx

private theorem primePairProductFrequency97_one (q : Units97) (x : ℝ) :
    primePairProductFrequency97 x 1 q = primePairDivisionFrequency97 q x := by
  simp only [primePairProductFrequency97, mul_ite, mul_one, mul_zero, div_eq_one]
  simp

private theorem primePairProductFrequency97_succ_sub_uniform {x : ℝ} (hx : 2 ≤ x)
    (k : ℕ) (q : Units97) :
    primePairProductFrequency97 x (k + 1) q - 1 / 96 =
      ∑ r : Units97, (primePairDivisionFrequency97 r x - 1 / 96) *
        (primePairProductFrequency97 x k (q / r) - 1 / 96) := by
  have hp := sum_primePairDivisionFrequency97 hx
  have hshift : (∑ r : Units97, primePairProductFrequency97 x k (q / r)) = 1 :=
    (sum_div_left _ q).trans (sum_primePairProductFrequency97 hx k)
  rw [primePairProductFrequency97]
  simp_rw [mul_sub, sub_mul, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum,
    hp, hshift]
  simp only [Finset.sum_const, Finset.card_univ, ZMod.card_units, nsmul_eq_mul]
  norm_num

/-- With k positive factors, the worst relative error is at most ε^(2 k). -/
theorem abs_primePairProductFrequency97_sub_uniform_le {x : ℝ} (hx : 2 ≤ x)
    {k : ℕ} (hk : 0 < k) (q : Units97) :
    |primePairProductFrequency97 x k q - 1 / 96| ≤ primeDivisionRelativeError97 1 x ^ (2 * k) / 96 := by
  let ε := primeDivisionRelativeError97 1 x
  have hε : 0 ≤ ε := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le 1 1 x)
  induction k, hk using Nat.le_induction generalizing q with
  | base =>
    rw [primePairProductFrequency97_one]
    exact abs_primePairDivisionFrequency97_sub_uniform_le q hx
  | succ k hk ih =>
    rw [primePairProductFrequency97_succ_sub_uniform hx]
    calc
      _ ≤ ∑ _r : Units97, (ε ^ 2 / 96) * (ε ^ (2 * k) / 96) := by
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun r _ => ?_)
        rw [abs_mul]
        exact mul_le_mul (abs_primePairDivisionFrequency97_sub_uniform_le r hx) (ih (q / r))
          (abs_nonneg _) (by positivity)
      _ = _ := by
        simp only [Finset.sum_const, Finset.card_univ, ZMod.card_units, nsmul_eq_mul]
        norm_num
        rw [show 2 * (k + 1) = 2 * k + 2 by omega, pow_add]
        dsimp [ε]
        ring

/-- GRH gives the fixed-k rate log^(4 k)(x) / x^k, uniformly over the output quotient. -/
theorem eventually_abs_primePairProductFrequency97_error_le_of_grh
    (grh : DirichletLZerosOnLine) {k : ℕ} (hk : 0 < k) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ q : Units97,
      |primePairProductFrequency97 x k q - 1 / 96| ≤ C * (Real.log x ^ (4 * k) / x ^ k) := by
  obtain ⟨A, hA, ha⟩ := eventually_primeDivisionRelativeError97_le_of_grh grh
  refine ⟨A ^ (2 * k) / 96, by positivity, ?_⟩
  filter_upwards [ha, eventually_ge_atTop (2 : ℝ)] with x hx hx₂ q
  have hε := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le 1 1 x)
  calc
    _ ≤ primeDivisionRelativeError97 1 x ^ (2 * k) / 96 :=
      abs_primePairProductFrequency97_sub_uniform_le hx₂ hk q
    _ ≤ (A * (Real.log x ^ 2 / Real.sqrt x)) ^ (2 * k) / 96 :=
      div_le_div_of_nonneg_right (pow_le_pow_left₀ hε (hx 1) _) (by norm_num)
    _ = _ := by
      rw [mul_pow, div_pow, ← pow_mul, pow_mul (Real.sqrt x) 2, Real.sq_sqrt (by linarith)]
      have he : 2 * (2 * k) = 4 * k := by omega
      rw [he]
      ring

example := eventually_abs_primePairProductFrequency97_error_le_of_grh
  Transformer.GRH.LFunction_eq_zero_re (k := 3) (by decide)

end Transformer.Grokking.FiniteRecovery
