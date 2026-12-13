module

public import Transformer.Weil.PowWeilRoot
public import Transformer.Weil.RadicalUnit

/-!
# Weil's bound for `χ(P^e Q)` through `deg (P Q)`

For `χ ≠ 1` of order `d` on `𝔽_p` and `f = P^e Q` with `P` monic irreducible, `P ∤ Q` and `e`
prime to `d`: `|∑_{x ∈ 𝔽_p} χ(f(x))| ≤ (deg (P Q) − 1) √p`. `PowWeilRoot` has `deg f − 1` in
place of `deg (P Q) − 1`, which is useless once `e ≥ √p`. The proof is `PowWeilRoot`'s, with the
`L`-function of degree `< deg (P Q)` from `RadicalUnit`.
-/

@[expose] public section

namespace Transformer.Weil

open Polynomial Finset

variable {p : ℕ} [Fact p.Prime]

/-- **Weil's bound through the degree of `P Q`**: for `χ ≠ 1` of order `d` on `𝔽_p` and
`f = P^e Q` with `P` monic irreducible, `P ∤ Q` and `e` prime to `d`,
`|∑_{x ∈ 𝔽_p} χ(f(x))| ≤ (deg (P Q) − 1) √p`. -/
theorem norm_sum_mulChar_eval_le_of_pow_mul_mul {χ : MulChar (ZMod p) ℂ} (hχ : χ ≠ 1)
    {P Q : (ZMod p)[X]} (hPm : P.Monic) (hP : Irreducible P) (hPQ : ¬P ∣ Q) {e : ℕ}
    (he : Nat.Coprime (orderOf χ) e) :
    ‖∑ x : ZMod p, χ ((P ^ e * Q).eval x)‖ ≤ (((P * Q).natDegree : ℝ) - 1) * √p := by
  have h1 := sum_mulChar_norm_aeval (L := ZMod p) χ (P ^ e * Q)
  rw [Module.finrank_self] at h1
  simp only [Algebra.norm_self, MonoidHom.id_apply, coe_aeval_eq_eval] at h1
  rw [h1]
  have hd : 2 ≤ orderOf χ := by
    have h0 := MulChar.orderOf_pos χ
    have h1 : orderOf χ ≠ 1 := fun h => hχ (orderOf_eq_one_iff.mp h)
    omega
  have he0 : e ≠ 0 := by
    rintro rfl
    rw [Nat.coprime_zero_right] at he
    omega
  have hχe : χ ^ e ≠ 1 := fun h =>
    hχ (orderOf_eq_one_iff.mp (he.eq_one_of_dvd (orderOf_dvd_of_pow_eq_one h)))
  have hQ0 : Q ≠ 0 := fun h => hPQ (h ▸ dvd_zero P)
  have hs := hP.natDegree_pos
  have hm : 1 ≤ (P * Q).natDegree := by
    rw [natDegree_mul hP.ne_zero hQ0]
    omega
  have hN : (P ^ e * Q).natDegree < orderOf χ * ((P ^ e * Q).natDegree + 1) :=
    (Nat.lt_succ_self _).trans_le (Nat.le_mul_of_pos_left _ (by omega))
  have hpow (k : ℕ) : k < p ^ k := Nat.lt_pow_self (Fact.out : p.Prime).one_lt
  have hvan (n : ℕ) (hn : (P * Q).natDegree ≤ n) : lCoeff (mulWeight χ (P ^ e * Q)) n = 0 := by
    obtain ⟨u, N, hu, hNu, hχu⟩ := exists_isCoprime_mulChar_resultant hPm hP hPQ hχe
    have hu' : IsCoprime u (P * Q) :=
      (hu.of_mul_right_left.of_isCoprime_of_dvd_right (dvd_pow_self P he0)).mul_right
        hu.of_mul_right_right
    exact lCoeff_mulWeight_pow_mul_eq_zero hP.ne_zero hQ0 hu' hNu hχu hn
  exact norm_lPowerSum_one_le_of_mul (isMonicMul_mulWeight _ _) hm hvan (Real.sqrt_nonneg _)
    hs.ne' (M := 5 * orderOf χ * (orderOf χ * ((P ^ e * Q).natDegree + 1) : ℕ))
    (n₀ := 8 * orderOf χ * (orderOf χ * ((P ^ e * Q).natDegree + 1)) +
      orderOf χ * orderOf χ + 64) fun j hj => by
      have hk := hpow (P.natDegree * j)
      have hj' : j ≤ P.natDegree * j := Nat.le_mul_of_pos_left j hs
      exact norm_lPowerSum_mulChar_le_of_pow_mul hχ hP hPQ he (dvd_mul_right _ _) hN
        (Nat.mul_ne_zero hs.ne' (by omega)) (dvd_mul_right _ _) (by omega) (by omega)
        (by omega)

section Examples

attribute [local instance] fact_prime_71

/-- **A character `χ` of order `5` of `𝔽₇₁` and `f = X⁴ (X + 1)`**: `|∑_x χ(x⁴ (x + 1))| ≤ √71`,
where `PowWeilRoot` gives `4 √71`. -/
example : ∃ χ : MulChar (ZMod 71) ℂ, orderOf χ = 5 ∧
    ‖∑ x : ZMod 71, χ (x ^ 4 * (x + 1))‖ ≤ √71 := by
  obtain ⟨χ, hχ⟩ := exists_mulChar_zmod71_orderOf_eq_five
  have hdeg : (X * (X + C 1) : (ZMod 71)[X]).natDegree = 2 := by
    rw [natDegree_mul X_ne_zero (X_add_C_ne_zero 1), natDegree_X, natDegree_X_add_C]
  refine ⟨χ, hχ, ?_⟩
  have h := norm_sum_mulChar_eval_le_of_pow_mul_mul (p := 71) (χ := χ)
    (by rintro rfl; rw [orderOf_one] at hχ; omega) monic_X irreducible_X
    (Q := X + C 1) (by rw [X_dvd_iff]; simp) (e := 4) (by rw [hχ]; norm_num)
  rw [hdeg] at h
  simp only [eval_mul, eval_pow, eval_add, eval_X, eval_C] at h
  exact h.trans_eq (by norm_num)

end Examples

end Transformer.Weil
