module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.FrequencyEstimate
import Transformer.GRH

/-!
# Signed products of independent unit prime residues

An inverse permutes the 96 unit classes. Centering the convolution
annihilates every mixed uniform term. Lee's prime-count estimate,
Corollary 1.1 of arXiv:2301.13457, therefore contributes one frequency
error per independent signed operand.
-/

@[expose] public section

open Filter Finset

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local instance instPrimeSignedProduct97 : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The law of a prime residue or of its inverse. -/
noncomputable def primeSignedFactor97 (x : ℝ) (invert : Bool) (q : Units97) : ℝ :=
  primeDivisionFrequency97 1 (if invert then q⁻¹ else q) x

/-- The product law for independent signed operands, specified in order by `invert`. -/
noncomputable def primeSignedProductFrequency97 (x : ℝ) :
    (n : ℕ) → (Fin n → Bool) → Units97 → ℝ
  | 0, _, q => if q = 1 then 1 else 0
  | n + 1, invert, q =>
    ∑ r : Units97, primeSignedFactor97 x (invert 0) r *
      primeSignedProductFrequency97 x n (fun i => invert i.succ) (q / r)

/-- Expanding the convolution gives the product mass of the independent outputs. -/
theorem primeSignedProductFrequency97_eq_sum (x : ℝ) (n : ℕ) (invert : Fin n → Bool) (q : Units97) :
    primeSignedProductFrequency97 x n invert q =
      ∑ a : Fin n → Units97, if (∏ i, a i) = q then ∏ i, primeSignedFactor97 x (invert i) (a i) else 0 := by
  induction n generalizing q with
  | zero => simp [primeSignedProductFrequency97, eq_comm]
  | succ n ih =>
    rw [Fintype.sum_equiv (Fin.consEquiv (fun _ : Fin (n + 1) => Units97)).symm _ (fun a =>
      if a.1 * (∏ i : Fin n, a.2 i) = q then
        primeSignedFactor97 x (invert 0) a.1 * ∏ i : Fin n, primeSignedFactor97 x (invert i.succ) (a.2 i)
      else 0)]
    · rw [Fintype.sum_prod_type, primeSignedProductFrequency97]
      apply sum_congr rfl
      intro r _
      rw [ih, mul_sum]
      apply sum_congr rfl
      intro a _
      have hEq : (∏ i, a i) = q / r ↔ r * (∏ i, a i) = q := by
        rw [eq_comm, div_eq_iff_eq_mul]
        exact eq_comm.trans (by rw [mul_comm])
      by_cases h : r * (∏ i, a i) = q <;> simp [h, hEq]
    · intro a
      simp only [Fin.consEquiv_symm_apply, Fin.prod_univ_succ]
      rfl

private theorem primeSignedFactor97_sum {x : ℝ} (hx : 2 ≤ x) (s : Bool) :
    ∑ q : Units97, primeSignedFactor97 x s q = 1 := by
  cases s
  · simpa [primeSignedFactor97] using sum_primeDivisionFrequency97 1 hx
  · simp only [primeSignedFactor97, ite_true]
    exact (Fintype.sum_equiv (Equiv.inv Units97) (fun q => primeDivisionFrequency97 1 q⁻¹ x)
      (fun q => primeDivisionFrequency97 1 q x) (fun _ => rfl)).trans (sum_primeDivisionFrequency97 1 hx)

private theorem sum_div_right_signed (f : Units97 → ℝ) (r : Units97) :
    ∑ q, f (q / r) = ∑ q, f q :=
  Fintype.sum_equiv (Equiv.mulRight r⁻¹) _ _ (fun q => by simp [div_eq_mul_inv])

private theorem sum_div_left_signed (f : Units97 → ℝ) (q : Units97) :
    ∑ r, f (q / r) = ∑ r, f r :=
  Fintype.sum_equiv ((Equiv.inv Units97).trans (Equiv.mulLeft q)) _ _
    (fun r => by simp [div_eq_mul_inv])

theorem sum_primeSignedProductFrequency97 {x : ℝ} (hx : 2 ≤ x) (n : ℕ) (s : Fin n → Bool) :
    ∑ q : Units97, primeSignedProductFrequency97 x n s q = 1 := by
  induction n with
  | zero => simp [primeSignedProductFrequency97]
  | succ n ih =>
    simp_rw [primeSignedProductFrequency97]
    rw [sum_comm]
    simp_rw [← mul_sum, sum_div_right_signed, ih, mul_one]
    exact primeSignedFactor97_sum hx _

private theorem primeSignedProduct97_sub_uniform {x : ℝ} (hx : 2 ≤ x) (n : ℕ)
    (s : Fin (n + 1) → Bool) (q : Units97) :
    primeSignedProductFrequency97 x (n + 1) s q - 1 / 96 =
      ∑ r : Units97, (primeSignedFactor97 x (s 0) r - 1 / 96) *
        (primeSignedProductFrequency97 x n (fun i => s i.succ) (q / r) - 1 / 96) := by
  have hshift := (sum_div_left_signed (primeSignedProductFrequency97 x n (fun i => s i.succ)) q).trans
    (sum_primeSignedProductFrequency97 hx _ _)
  rw [primeSignedProductFrequency97]
  simp_rw [mul_sub, sub_mul, sum_sub_distrib, ← sum_mul, ← mul_sum, primeSignedFactor97_sum hx, hshift]
  simp only [sum_const, card_univ, ZMod.card_units, nsmul_eq_mul]
  norm_num

private theorem abs_primeSignedFactor97_sub_uniform_le (x : ℝ) (s : Bool) (q : Units97) :
    |primeSignedFactor97 x s q - 1 / 96| ≤ primeDivisionRelativeError97 1 x / 96 := by
  rw [show primeSignedFactor97 x s q - 1 / 96 = (96 * primeSignedFactor97 x s q - 1) / 96 by ring,
    abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 96)]
  exact div_le_div_of_nonneg_right (abs_primeDivisionFrequency97_le 1 _ x) (by norm_num)

/-- The worst relative error of a signed product is at most the single-prime error to power n. -/
theorem abs_primeSignedProductFrequency97_sub_uniform_le {x : ℝ} (hx : 2 ≤ x)
    {n : ℕ} (hn : 0 < n) (s : Fin n → Bool) (q : Units97) :
    |primeSignedProductFrequency97 x n s q - 1 / 96| ≤ primeDivisionRelativeError97 1 x ^ n / 96 := by
  let ε := primeDivisionRelativeError97 1 x
  have hε : 0 ≤ ε := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le 1 1 x)
  induction n, hn using Nat.le_induction generalizing q with
  | base =>
    have he : primeSignedProductFrequency97 x 1 s q = primeSignedFactor97 x (s 0) q := by
      simp only [primeSignedProductFrequency97, mul_ite, mul_one, mul_zero, div_eq_one]
      simp
    rw [he, pow_one]
    exact abs_primeSignedFactor97_sub_uniform_le x _ q
  | succ n hn ih =>
    rw [primeSignedProduct97_sub_uniform hx]
    calc
      _ ≤ ∑ _r : Units97, (ε / 96) * (ε ^ n / 96) := by
        refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun r _ => ?_)
        rw [abs_mul]
        exact mul_le_mul (abs_primeSignedFactor97_sub_uniform_le x _ r) (ih _ (q / r))
          (abs_nonneg _) (by positivity)
      _ = _ := by
        simp only [sum_const, card_univ, ZMod.card_units, nsmul_eq_mul]
        norm_num
        rw [pow_succ]
        dsimp [ε]
        ring

/-- The signed-product error in the normalization where the uniform mass is one. -/
theorem abs_primeSignedProductFrequency97_relative_le {x : ℝ} (hx : 2 ≤ x)
    {n : ℕ} (hn : 0 < n) (s : Fin n → Bool) (q : Units97) :
    |96 * primeSignedProductFrequency97 x n s q - 1| ≤ primeDivisionRelativeError97 1 x ^ n := by
  rw [show 96 * primeSignedProductFrequency97 x n s q - 1 =
    96 * (primeSignedProductFrequency97 x n s q - 1 / 96) by ring,
    abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 96)]
  have hb := abs_primeSignedProductFrequency97_sub_uniform_le hx hn s q
  linarith only [hb]

/-- Lee's GRH estimate gives the signed n-operand rate log^(2n)(X)/sqrt(X)^n. -/
theorem eventually_abs_primeSignedProductFrequency97_sub_uniform_le_of_grh
    (grh : DirichletLZerosOnLine) {n : ℕ} (hn : 0 < n) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ s : Fin n → Bool, ∀ q : Units97,
      |primeSignedProductFrequency97 x n s q - 1 / 96| ≤
        C * (Real.log x ^ (2 * n) / Real.sqrt x ^ n) := by
  obtain ⟨C, hC, h⟩ := eventually_primeDivisionRelativeError97_le_of_grh grh
  refine ⟨C ^ n / 96, by positivity, ?_⟩
  filter_upwards [h, eventually_ge_atTop (2 : ℝ)] with x hx h₂ s q
  have hε := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le 1 1 x)
  calc
    _ ≤ primeDivisionRelativeError97 1 x ^ n / 96 :=
      abs_primeSignedProductFrequency97_sub_uniform_le h₂ hn s q
    _ ≤ (C * (Real.log x ^ 2 / Real.sqrt x)) ^ n / 96 :=
      div_le_div_of_nonneg_right (pow_le_pow_left₀ hε (hx 1) _) (by norm_num)
    _ = _ := by rw [mul_pow, div_pow, ← pow_mul]; ring

example := eventually_abs_primeSignedProductFrequency97_sub_uniform_le_of_grh
  Transformer.GRH.LFunction_eq_zero_re (n := 3) (by decide)

end Transformer.Grokking.FiniteRecovery
