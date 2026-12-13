module

public import Transformer.Grokking.FlatSpectrum.QuadCycleResidual

/-!
# The energy of the nongeneric four-cycles of `a² + a b + b²`

Source: `review/flat_spectrum.md`, XS5 (added). With `Φ(b, d) = h(b) conj h(d)` and the residual
`R = N − 1` of `QuadCycleResidual` on the nongeneric pairs,

  `|∑_{x, y} Φ(x) conj Φ(y) R(x, y)| ≤ 8 p ‖h‖⁴`

for `p ≠ 2, 3`: the pairs with `|R| ≤ 1` give `2p ‖h‖⁴` by AM–GM, and each of the three
exceptional families `y = x`, `y = −x` and `b = d, b' = d'` gives `2p ‖h‖⁴`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycleResidualEnergy : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- `∑_{x, y} n(x) n(y) [y = x] = ∑ n²`. -/
lemma sum_sum_ite_eq_self (n : ZMod p × ZMod p → ℝ) :
    ∑ x, ∑ y, n x * n y * (if y = x then 1 else 0) = ∑ x, n x ^ 2 := by
  simp only [mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ, ↓reduceIte, sq]

example := sum_sum_ite_eq_self (p := 2) fun _ => 1

/-- `∑_{x, y} n(x) n(y) [y = −x] ≤ ∑ n²`, by AM–GM. -/
lemma sum_sum_ite_eq_neg_le (n : ZMod p × ZMod p → ℝ) :
    ∑ x, ∑ y, n x * n y * (if y = -x then 1 else 0) ≤ ∑ x, n x ^ 2 := by
  simp only [mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ, ↓reduceIte]
  have hneg : ∑ x, n (-x) ^ 2 = ∑ x, n x ^ 2 := Equiv.sum_comp (Equiv.neg _) fun x => n x ^ 2
  have h2 : ∑ x, 2 * n x * n (-x) = 2 * ∑ x, n x * n (-x) := by
    rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have := sum_le_sum fun x (_ : x ∈ univ) => two_mul_le_add_sq (n x) (n (-x))
  rw [sum_add_distrib, hneg, h2] at this
  linarith

example := sum_sum_ite_eq_neg_le (p := 2) fun _ => 1

/-- With `n(b, d) = |h(b)| |h(d)|`: `∑ n² = ‖h‖⁴`. -/
lemma sum_norm_mul_norm_sq (h : ZMod p → ℂ) :
    ∑ x : ZMod p × ZMod p, (‖h x.1‖ * ‖h x.2‖) ^ 2 = (∑ b, ‖h b‖ ^ 2) ^ 2 := by
  rw [Fintype.sum_prod_type, sq (∑ b, _), sum_mul_sum]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

example := sum_norm_mul_norm_sq (p := 2) fun _ => 1

/-- The diagonal family `b = d`, `b' = d'` gives `‖h‖⁴`. -/
lemma sum_sum_ite_diag_eq (h : ZMod p → ℂ) :
    ∑ x : ZMod p × ZMod p, ∑ y : ZMod p × ZMod p, ‖h x.1‖ * ‖h x.2‖ * (‖h y.1‖ * ‖h y.2‖) *
      (if x.1 = x.2 ∧ y.1 = y.2 then 1 else 0) = (∑ b, ‖h b‖ ^ 2) ^ 2 := by
  have hd : ∑ x : ZMod p × ZMod p, ‖h x.1‖ * ‖h x.2‖ * (if x.1 = x.2 then 1 else 0) =
      ∑ b, ‖h b‖ ^ 2 := by
    rw [Fintype.sum_prod_type]
    simp only [mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ, ↓reduceIte, sq]
  rw [sq, ← hd, sum_mul_sum]
  refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
  rw [show (if x.1 = x.2 ∧ y.1 = y.2 then (1 : ℝ) else 0) =
      (if x.1 = x.2 then 1 else 0) * (if y.1 = y.2 then 1 else 0) by
    rw [ite_zero_mul_ite_zero, mul_one]]
  ring

example := sum_sum_ite_diag_eq (p := 2) fun _ => 1

/-- **The nongeneric four-cycles**: `|∑_{x, y} Φ(x) conj Φ(y) R(x, y)| ≤ 8 p ‖h‖⁴`. -/
theorem norm_sum_quadCycleResidual_le (hp : p ≠ 2) (hp3 : p ≠ 3) (h : ZMod p → ℂ) :
    ‖∑ x : ZMod p × ZMod p, ∑ y : ZMod p × ZMod p,
      h x.1 * star (h x.2) * star (h y.1 * star (h y.2)) * quadCycleResidual x y‖ ≤
        8 * p * (∑ b, ‖h b‖ ^ 2) ^ 2 := by
  set n : ZMod p × ZMod p → ℝ := fun x => ‖h x.1‖ * ‖h x.2‖ with hn
  have hn0 : ∀ x, 0 ≤ n x := fun x => by positivity
  calc _ ≤ ∑ x, ∑ y, n x * n y * ‖quadCycleResidual x y‖ := by
        refine (norm_sum_le _ _).trans (sum_le_sum fun x _ => (norm_sum_le _ _).trans
          (sum_le_sum fun y _ => le_of_eq ?_))
        simp only [hn, norm_mul, norm_star]
    _ ≤ ∑ x, ∑ y, n x * n y * ((if (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 then 1 else 0) +
          2 * p * ((if y = x then 1 else 0) + (if y = -x then 1 else 0) +
            (if x.1 = x.2 ∧ y.1 = y.2 then 1 else 0))) :=
        sum_le_sum fun x _ => sum_le_sum fun y _ => mul_le_mul_of_nonneg_left
          (norm_quadCycleResidual_le hp hp3 x y) (mul_nonneg (hn0 x) (hn0 y))
    _ = ∑ x, ∑ y, n x * n y * (if (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 then 1 else 0) +
          2 * p * (∑ x, ∑ y, n x * n y * (if y = x then 1 else 0) +
            ∑ x, ∑ y, n x * n y * (if y = -x then 1 else 0) +
            ∑ x, ∑ y, n x * n y * (if x.1 = x.2 ∧ y.1 = y.2 then 1 else 0)) := by
        simp only [mul_sum, ← sum_add_distrib]
        exact sum_congr rfl fun x _ => sum_congr rfl fun y _ => by ring
    _ ≤ 2 * p * ∑ x, n x ^ 2 +
          2 * p * (∑ x, n x ^ 2 + ∑ x, n x ^ 2 + (∑ b, ‖h b‖ ^ 2) ^ 2) :=
        add_le_add (sum_sum_ite_sub_sq_le n) (mul_le_mul_of_nonneg_left
          (add_le_add (add_le_add (sum_sum_ite_eq_self n).le (sum_sum_ite_eq_neg_le n))
            (sum_sum_ite_diag_eq h).le) (by positivity))
    _ = 8 * p * (∑ b, ‖h b‖ ^ 2) ^ 2 := by
        rw [sum_norm_mul_norm_sq h]
        ring

example := norm_sum_quadCycleResidual_le (p := 5) (by decide) (by decide) fun _ => 1

end Transformer.Grokking.FlatSpectrum
