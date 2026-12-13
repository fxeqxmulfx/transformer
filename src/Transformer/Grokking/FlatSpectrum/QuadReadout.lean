module

public import Transformer.Grokking.FlatSpectrum.QuadCycleEnergy
public import Transformer.Grokking.FlatSpectrum.QuadCycleResidualEnergy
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
nongeneric residual `R` gives at most `8 p ‖h‖⁴` (`QuadCycleResidualEnergy`). The `_of` forms
take any bound on the generic part, such as `QuadCycleBlocks`' `(9 √p + 7) p`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadReadout : Fact (Nat.Prime 5) := ⟨by decide⟩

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

/-- The four-cycle energy of `a² + a b + b²` for centered `h`, from any bound `G` on the generic
part: `∑_{a, a'} |M(a, a')|² ≤ (8p + G) ‖h‖⁴`. -/
theorem sum_sum_norm_sq_taskCorr_quad_le_of (hp5 : 5 ≤ p) {G : ℝ}
    (hG : ∀ Φ : ZMod p × ZMod p → ℂ,
      ‖∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGeneric x y‖ ≤ G * ∑ x, ‖Φ x‖ ^ 2)
    (h : ZMod p → ℂ) (hh : ∑ b, h b = 0) :
    ∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2 ≤
      (8 * p + G) * (∑ b, ‖h b‖ ^ 2) ^ 2 := by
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
  have hE := hG fun x => h x.1 * star (h x.2)
  have hn : ∑ x : ZMod p × ZMod p, ‖h x.1 * star (h x.2)‖ ^ 2 = (∑ b, ‖h b‖ ^ 2) ^ 2 := by
    simp only [norm_mul, norm_star]
    exact sum_norm_mul_norm_sq h
  rw [hn] at hE
  calc ∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2
      = ‖((∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2 : ℝ) : ℂ)‖ :=
        (Complex.norm_of_nonneg (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)).symm
    _ ≤ G * (∑ b, ‖h b‖ ^ 2) ^ 2 + 8 * p * (∑ b, ‖h b‖ ^ 2) ^ 2 := by
        rw [hexp, h1, zero_add]
        exact (norm_add_le _ _).trans (add_le_add hE (norm_sum_quadCycleResidual_le hp
          (by omega) h))
    _ = (8 * p + G) * (∑ b, ‖h b‖ ^ 2) ^ 2 := by ring

example := sum_sum_norm_sq_taskCorr_quad_le_of (p := 5) (by norm_num)
  (norm_sum_quadCycleGeneric_le (by norm_num)) 0 (by simp)

/-- The four-cycle energy of `a² + a b + b²` for centered `h`:
`∑_{a, a'} |M(a, a')|² ≤ (8p + √(7 p³ √p)) ‖h‖⁴`. -/
theorem sum_sum_norm_sq_taskCorr_quad_le (hp5 : 5 ≤ p) (h : ZMod p → ℂ) (hh : ∑ b, h b = 0) :
    ∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2 ≤
      (8 * p + √(7 * p ^ 3 * √p)) * (∑ b, ‖h b‖ ^ 2) ^ 2 :=
  sum_sum_norm_sq_taskCorr_quad_le_of hp5 (norm_sum_quadCycleGeneric_le hp5) h hh

example := sum_sum_norm_sq_taskCorr_quad_le (p := 5) (by norm_num) 0 (by simp)

/-- The every-readout bound for `a² + a b + b²` from any bound `G` on the generic part: for
`p ≥ 5`, all `ρ`, `g` and every centered `h`,
`|∑_{a, b} ρ(a² + a b + b²) g(a) h(b)|² ≤ √(8p + G) ‖ρ‖² ‖g‖² ‖h‖²`. -/
theorem norm_sum_quad_readout_sq_le_of (hp5 : 5 ≤ p) {G : ℝ}
    (hG : ∀ Φ : ZMod p × ZMod p → ℂ,
      ‖∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGeneric x y‖ ≤ G * ∑ x, ‖Φ x‖ ^ 2)
    (ρ g h : ZMod p → ℂ) (hh : ∑ b, h b = 0) :
    ‖∑ a, ∑ b, ρ (a ^ 2 + a * b + b ^ 2) * g a * h b‖ ^ 2 ≤
      √(8 * p + G) * (∑ c, ‖ρ c‖ ^ 2) * (∑ a, ‖g a‖ ^ 2) * (∑ b, ‖h b‖ ^ 2) := by
  have hH : 0 ≤ ∑ b, ‖h b‖ ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hR : 0 ≤ ∑ c, ‖ρ c‖ ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hg : 0 ≤ ∑ a, ‖g a‖ ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have hF : 0 ≤ ∑ c, ‖taskFiber (fun a b => a ^ 2 + a * b + b ^ 2) g h c‖ ^ 2 :=
    sum_nonneg fun _ _ => sq_nonneg _
  have hM : √(∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2) ≤
      √(8 * p + G) * ∑ b, ‖h b‖ ^ 2 := by
    calc _ ≤ √((8 * p + G) * (∑ b, ‖h b‖ ^ 2) ^ 2) :=
          Real.sqrt_le_sqrt (sum_sum_norm_sq_taskCorr_quad_le_of hp5 hG h hh)
      _ = _ := by rw [Real.sqrt_mul' _ (by positivity), Real.sqrt_sq hH]
  have hCS := norm_sum_star_mul_le univ (fun c => star (ρ c))
    (taskFiber (fun a b => a ^ 2 + a * b + b ^ 2) g h)
  simp only [star_star, norm_star] at hCS
  rw [sum_task_eq_sum_taskFiber (fun a b => a ^ 2 + a * b + b ^ 2)]
  calc _ ≤ (√(∑ c, ‖ρ c‖ ^ 2) *
        √(∑ c, ‖taskFiber (fun a b => a ^ 2 + a * b + b ^ 2) g h c‖ ^ 2)) ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) hCS 2
    _ = (∑ c, ‖ρ c‖ ^ 2) * ∑ c, ‖taskFiber (fun a b => a ^ 2 + a * b + b ^ 2) g h c‖ ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hR, Real.sq_sqrt hF]
    _ ≤ (∑ c, ‖ρ c‖ ^ 2) * ((∑ a, ‖g a‖ ^ 2) * (√(8 * p + G) * ∑ b, ‖h b‖ ^ 2)) :=
        mul_le_mul_of_nonneg_left ((sum_norm_sq_taskFiber_le _ g h).trans
          (mul_le_mul_of_nonneg_left hM hg)) hR
    _ = _ := by ring

example := norm_sum_quad_readout_sq_le_of (p := 5) (by norm_num)
  (norm_sum_quadCycleGeneric_le (by norm_num)) 1 1 0 (by simp)

/-- **The every-readout bound for `a² + a b + b²`** (XS5): for `p ≥ 5`, all `ρ`, `g` and every
centered `h`, `|∑_{a, b} ρ(a² + a b + b²) g(a) h(b)|² ≤ √(8p + √(7 p³ √p)) ‖ρ‖² ‖g‖² ‖h‖²`.
So `C(a² + a b + b², p) ≤ √(8p + √7 p^{7/4}) = O(p^{7/8})`, while `C(a b, p) = p − 1`. -/
theorem norm_sum_quad_readout_sq_le (hp5 : 5 ≤ p) (ρ g h : ZMod p → ℂ) (hh : ∑ b, h b = 0) :
    ‖∑ a, ∑ b, ρ (a ^ 2 + a * b + b ^ 2) * g a * h b‖ ^ 2 ≤
      √(8 * p + √(7 * p ^ 3 * √p)) * (∑ c, ‖ρ c‖ ^ 2) * (∑ a, ‖g a‖ ^ 2) *
        (∑ b, ‖h b‖ ^ 2) :=
  norm_sum_quad_readout_sq_le_of hp5 (norm_sum_quadCycleGeneric_le hp5) ρ g h hh

example := norm_sum_quad_readout_sq_le (p := 5) (by norm_num) 1 1 0 (by simp)

end Transformer.Grokking.FlatSpectrum
