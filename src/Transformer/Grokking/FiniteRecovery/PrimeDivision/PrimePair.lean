module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.FrequencyEstimate
import Transformer.GRH

/-!
# Dividing two independently drawn prime residues

The denominator permutes the classes in the second factor of the joint
count. Centering both factors eliminates the linear errors from Lee's
prime-count estimate (arXiv:2301.13457, Corollary 1.1).
-/

public section

open Asymptotics Filter Finset

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The ordered pairs of unit primes at most x with a prescribed quotient. -/
@[expose] noncomputable def primePairDivisionCount97 (q : Units97) (x : ℝ) : ℕ :=
  Nat.card {ab : primeUnitNumerators97 x × primeUnitNumerators97 x //
    primeUnitQuotient97 1 ab.1 / primeUnitQuotient97 1 ab.2 = q}

/-- The probability of the quotient for independent uniform draws from the unit primes. -/
@[expose] noncomputable def primePairDivisionFrequency97 (q : Units97) (x : ℝ) : ℝ :=
  (primePairDivisionCount97 q x : ℝ) / ((primeUnitNumerators97 x).card : ℝ) ^ 2

/-- Splitting the pairs by the denominator's residue gives products of prime counts. -/
theorem primePairDivisionCount97_eq_sum (q : Units97) (x : ℝ) :
    primePairDivisionCount97 q x =
      ∑ r : Units97, primeDivisionCount 1 (q * r : Units97) x * primeDivisionCount 1 r x := by
  classical
  let P := primeUnitNumerators97 x
  let res : P → Units97 := primeUnitQuotient97 1
  let e : {ab : P × P // res ab.1 / res ab.2 = q} ≃
      Σ r : Units97, {a : P // res a = q * r} × {b : P // res b = r} :=
    { toFun := fun ab => ⟨res ab.val.2, ⟨ab.val.1, (div_eq_iff_eq_mul).mp ab.property⟩,
        ⟨ab.val.2, rfl⟩⟩
      invFun := fun rb => ⟨(rb.2.1.val, rb.2.2.val),
        (div_eq_iff_eq_mul).mpr (rb.2.1.property.trans (congrArg (q * ·) rb.2.2.property.symm))⟩
      left_inv := fun ab => by cases ab; rfl
      right_inv := fun rb => by
        obtain ⟨r, ⟨a, ha⟩, ⟨b, hb⟩⟩ := rb
        subst r
        rfl }
  rw [primePairDivisionCount97, Nat.card_congr e, Nat.card_eq_fintype_card, Fintype.card_sigma]
  simp only [Fintype.card_prod, res, P, card_primeUnitQuotient97_fiber, Units.val_one]

/-- The quotient probability is the autocorrelation of the single-prime frequencies. -/
theorem primePairDivisionFrequency97_eq_sum (q : Units97) (x : ℝ) :
    primePairDivisionFrequency97 q x =
      ∑ r : Units97, primeDivisionFrequency97 1 (q * r) x * primeDivisionFrequency97 1 r x := by
  rw [primePairDivisionFrequency97, primePairDivisionCount97_eq_sum, Nat.cast_sum, Finset.sum_div]
  exact Finset.sum_congr rfl fun r _ => by
    rw [Nat.cast_mul, primeDivisionFrequency97, primeDivisionFrequency97, div_mul_div_comm, pow_two]
    rfl

/-- The linear errors cancel because multiplication by the quotient permutes the classes. -/
theorem primePairDivisionFrequency97_sub_uniform (q : Units97) {x : ℝ} (hx : 2 ≤ x) :
    primePairDivisionFrequency97 q x - 1 / 96 =
      ∑ r : Units97, (primeDivisionFrequency97 1 r x - 1 / 96) *
        (primeDivisionFrequency97 1 (q * r) x - 1 / 96) := by
  let p (r : Units97) := primeDivisionFrequency97 1 r x
  have hmass : ∑ r, p r = 1 := sum_primeDivisionFrequency97 1 hx
  have hshift : (∑ r, p (q * r)) = 1 := by
    rw [Fintype.sum_equiv (Equiv.mulLeft q) (fun r => p (q * r)) p (fun _ => rfl), hmass]
  rw [primePairDivisionFrequency97_eq_sum]
  change (∑ r, p (q * r) * p r) - 1 / 96 = ∑ r, (p r - 1 / 96) * (p (q * r) - 1 / 96)
  simp_rw [mul_sub, sub_mul, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum,
    hmass, hshift]
  simp only [Finset.sum_const, Finset.card_univ, ZMod.card_units, nsmul_eq_mul]
  push_cast
  rw [Finset.sum_congr rfl (fun r _ => mul_comm (p r) (p (q * r)))]
  ring

/-- Equality of residues contributes the sum of squared class errors. -/
theorem primePairDivisionFrequency97_one_sub_uniform {x : ℝ} (hx : 2 ≤ x) :
    primePairDivisionFrequency97 1 x - 1 / 96 =
      ∑ r : Units97, (primeDivisionFrequency97 1 r x - 1 / 96) ^ 2 := by
  simpa only [one_mul, pow_two] using primePairDivisionFrequency97_sub_uniform 1 hx

/-- The relative error for two independent unit primes is at most the square
of the worst relative error for one prime. -/
theorem abs_primePairDivisionFrequency97_sub_uniform_le (q : Units97) {x : ℝ} (hx : 2 ≤ x) :
    |primePairDivisionFrequency97 q x - 1 / 96| ≤ primeDivisionRelativeError97 1 x ^ 2 / 96 := by
  have h (r : Units97) : |primeDivisionFrequency97 1 r x - 1 / 96| ≤
      primeDivisionRelativeError97 1 x / 96 := by
    apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 96)).mpr
    rw [mul_comm]
    nth_rw 1 [← abs_of_pos (show (0 : ℝ) < 96 by norm_num)]
    rw [← abs_mul]
    rw [show (96 : ℝ) * (primeDivisionFrequency97 1 r x - 1 / 96) =
      96 * primeDivisionFrequency97 1 r x - 1 by ring]
    exact abs_primeDivisionFrequency97_le 1 r x
  rw [primePairDivisionFrequency97_sub_uniform q hx]
  calc
    _ ≤ ∑ r : Units97, (primeDivisionRelativeError97 1 x / 96) ^ 2 := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun r _ => ?_)
      rw [abs_mul, pow_two]
      exact mul_le_mul (h r) (h (q * r)) (abs_nonneg _) ((abs_nonneg _).trans (h r))
    _ = _ := by
      simp only [Finset.sum_const, Finset.card_univ, ZMod.card_units, nsmul_eq_mul]
      norm_num
      ring

/-- The normalized two-prime count has error O(log⁴ x / x), uniformly in the quotient. -/
theorem eventually_abs_primePairDivisionFrequency97_error_le_of_grh (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ q : Units97,
      |primePairDivisionFrequency97 q x - 1 / 96| ≤ C * (Real.log x ^ 4 / x) := by
  obtain ⟨A, hA, hb⟩ := eventually_primeDivisionRelativeError97_le_of_grh grh
  refine ⟨A ^ 2 / 96, by positivity, ?_⟩
  filter_upwards [hb, eventually_ge_atTop (2 : ℝ)] with x hx hx₂ q
  have he := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le 1 1 x)
  have hxx : 0 ≤ x := by linarith
  calc
    _ ≤ primeDivisionRelativeError97 1 x ^ 2 / 96 :=
      abs_primePairDivisionFrequency97_sub_uniform_le q hx₂
    _ ≤ (A * (Real.log x ^ 2 / Real.sqrt x)) ^ 2 / 96 :=
      div_le_div_of_nonneg_right ((sq_le_sq₀ he (by positivity)).mpr (hx 1)) (by norm_num)
    _ = _ := by rw [mul_pow, div_pow, Real.sq_sqrt hxx]; ring

example := primePairDivisionFrequency97_one_sub_uniform (x := 100) (by norm_num)
example := eventually_abs_primePairDivisionFrequency97_error_le_of_grh
  Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
