module

public import Transformer.Grokking.FlatSpectrum.QuadCycleEnergy
public import Transformer.Grokking.FlatSpectrum.QuadCycleResidual
public import Transformer.Grokking.FlatSpectrum.TaskFourCycles

/-!
# The every-readout bound for `a² + a b + b²`

Source: `review/flat_spectrum.md`, XS5. `C(f, p)` is the least constant with
`|∑_{a, b} ρ(f(a, b)) g(a) h(b)|² ≤ C ‖ρ‖² ‖g‖² ‖h‖²` for all `ρ`, `g` and centered `h`. XS5
had only `C(a² + a b + b², p) ≤ p − 1`, the value `a b` attains. Here, for `p ≥ 5`,

  `C(a² + a b + b², p) ≤ √(8p + √(7 p³ √p))`,

which is `O(p^{7/8})` and below `p − 1` from `p = 83` on. The proof:
`∑_c |G(c)|² ≤ ‖g‖² (∑_{a, a'} |M(a, a')|²)^{1/2}` (`TaskFourCycles`), and
`∑ |M|² = ∑_{x, y} Φ(x) conj Φ(y) N(x, y)` with `Φ(b, d) = h(b) conj h(d)`. Split
`N = 1 + A + R`: the `1` vanishes because `h` is centered, the generic part `A = η(Δ)` gives
at most `√(7 p³ √p) ‖h‖⁴` (`QuadCycleEnergy`, from the two-variable Weil estimate), and the
nongeneric residual `R` gives at most `8 p ‖h‖⁴` (`QuadCycleResidual`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadReadout : Fact (Nat.Prime 5) := ⟨by decide⟩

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

/-- The four-cycle count splits as `N = 1 + A + R`. -/
lemma quadCycles_eq_one_add (hp : p ≠ 2) (x y : ZMod p × ZMod p) :
    (quadCycles x.1 x.2 y.1 y.2 : ℂ) = 1 + quadCycleGeneric x y + quadCycleResidual x y := by
  unfold quadCycleGeneric quadCycleResidual
  by_cases hng : (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2
  · simp only [hng, ne_eq, not_true_eq_false, ↓reduceIte]
    ring
  · simp only [hng, ne_eq, not_false_eq_true, ↓reduceIte, add_zero]
    rw [MulChar.ringHomComp_apply, eq_intCast]
    exact_mod_cast quadCycles_eq hp hng

example := quadCycles_eq_one_add (p := 3) (by decide) 0 0

/-- The four-cycle energy of `a² + a b + b²` for centered `h`:
`∑_{a, a'} |M(a, a')|² ≤ (8p + √(7 p³ √p)) ‖h‖⁴`. -/
theorem sum_sum_norm_sq_taskCorr_quad_le (hp5 : 5 ≤ p) (h : ZMod p → ℂ) (hh : ∑ b, h b = 0) :
    ∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2 ≤
      (8 * p + √(7 * p ^ 3 * √p)) * (∑ b, ‖h b‖ ^ 2) ^ 2 := by
  have hp : p ≠ 2 := by omega
  have hexp := sum_sum_norm_sq_taskCorr_eq (fun a b => a ^ 2 + a * b + b ^ 2) h
  have hcyc : ∀ x y : ZMod p × ZMod p,
      (taskCycles (fun a b => a ^ 2 + a * b + b ^ 2) x.1 x.2 y.1 y.2 : ℂ) =
        1 + quadCycleGeneric x y + quadCycleResidual x y := quadCycles_eq_one_add hp
  simp only [hcyc, mul_add, sum_add_distrib] at hexp
  have hΦ : ∑ x : ZMod p × ZMod p, h x.1 * star (h x.2) = 0 := by
    rw [Fintype.sum_prod_type]
    simp only [← mul_sum, ← sum_mul, hh, zero_mul]
  have h1 : ∑ x : ZMod p × ZMod p, ∑ y : ZMod p × ZMod p,
      h x.1 * star (h x.2) * star (h y.1 * star (h y.2)) * 1 = 0 := by
    simp only [mul_one, ← mul_sum, ← sum_mul, hΦ, zero_mul]
  have hE := norm_sum_quadCycleGeneric_le hp5 fun x => h x.1 * star (h x.2)
  have hn : ∑ x : ZMod p × ZMod p, ‖h x.1 * star (h x.2)‖ ^ 2 = (∑ b, ‖h b‖ ^ 2) ^ 2 := by
    simp only [norm_mul, norm_star]
    exact sum_norm_mul_norm_sq h
  rw [hn] at hE
  calc ∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2
      = ‖((∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2 : ℝ) : ℂ)‖ :=
        (Complex.norm_of_nonneg (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)).symm
    _ ≤ √(7 * p ^ 3 * √p) * (∑ b, ‖h b‖ ^ 2) ^ 2 + 8 * p * (∑ b, ‖h b‖ ^ 2) ^ 2 := by
        rw [hexp, h1, zero_add]
        exact (norm_add_le _ _).trans (add_le_add hE (norm_sum_quadCycleResidual_le hp
          (by omega) h))
    _ = (8 * p + √(7 * p ^ 3 * √p)) * (∑ b, ‖h b‖ ^ 2) ^ 2 := by ring

example := sum_sum_norm_sq_taskCorr_quad_le (p := 5) (by norm_num) 0 (by simp)

/-- **The every-readout bound for `a² + a b + b²`** (XS5): for `p ≥ 5`, all `ρ`, `g` and every
centered `h`, `|∑_{a, b} ρ(a² + a b + b²) g(a) h(b)|² ≤ √(8p + √(7 p³ √p)) ‖ρ‖² ‖g‖² ‖h‖²`.
So `C(a² + a b + b², p) ≤ √(8p + √7 p^{7/4}) = O(p^{7/8})`, while `C(a b, p) = p − 1`. -/
theorem norm_sum_quad_readout_sq_le (hp5 : 5 ≤ p) (ρ g h : ZMod p → ℂ) (hh : ∑ b, h b = 0) :
    ‖∑ a, ∑ b, ρ (a ^ 2 + a * b + b ^ 2) * g a * h b‖ ^ 2 ≤
      √(8 * p + √(7 * p ^ 3 * √p)) * (∑ c, ‖ρ c‖ ^ 2) * (∑ a, ‖g a‖ ^ 2) *
        (∑ b, ‖h b‖ ^ 2) := by
  have hH : 0 ≤ ∑ b, ‖h b‖ ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hR : 0 ≤ ∑ c, ‖ρ c‖ ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hg : 0 ≤ ∑ a, ‖g a‖ ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hG : 0 ≤ ∑ c, ‖taskFiber (fun a b => a ^ 2 + a * b + b ^ 2) g h c‖ ^ 2 :=
    sum_nonneg fun _ _ => sq_nonneg _
  have hM : √(∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2) ≤
      √(8 * p + √(7 * p ^ 3 * √p)) * ∑ b, ‖h b‖ ^ 2 := by
    calc _ ≤ √((8 * p + √(7 * p ^ 3 * √p)) * (∑ b, ‖h b‖ ^ 2) ^ 2) :=
          Real.sqrt_le_sqrt (sum_sum_norm_sq_taskCorr_quad_le hp5 h hh)
      _ = _ := by rw [Real.sqrt_mul (by positivity), Real.sqrt_sq hH]
  have hCS := norm_sum_star_mul_le univ (fun c => star (ρ c))
    (taskFiber (fun a b => a ^ 2 + a * b + b ^ 2) g h)
  simp only [star_star, norm_star] at hCS
  rw [sum_task_eq_sum_taskFiber (fun a b => a ^ 2 + a * b + b ^ 2)]
  calc _ ≤ (√(∑ c, ‖ρ c‖ ^ 2) *
        √(∑ c, ‖taskFiber (fun a b => a ^ 2 + a * b + b ^ 2) g h c‖ ^ 2)) ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) hCS 2
    _ = (∑ c, ‖ρ c‖ ^ 2) * ∑ c, ‖taskFiber (fun a b => a ^ 2 + a * b + b ^ 2) g h c‖ ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hR, Real.sq_sqrt hG]
    _ ≤ (∑ c, ‖ρ c‖ ^ 2) * ((∑ a, ‖g a‖ ^ 2) *
          (√(8 * p + √(7 * p ^ 3 * √p)) * ∑ b, ‖h b‖ ^ 2)) :=
        mul_le_mul_of_nonneg_left ((sum_norm_sq_taskFiber_le _ g h).trans
          (mul_le_mul_of_nonneg_left hM hg)) hR
    _ = _ := by ring

example := norm_sum_quad_readout_sq_le (p := 5) (by norm_num) 1 1 0 (by simp)

end Transformer.Grokking.FlatSpectrum
