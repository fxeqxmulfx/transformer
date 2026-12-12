module

public import Transformer.Grokking.FlatSpectrum.QuadCycleDegenerate
public import Transformer.Grokking.FlatSpectrum.QuadTwoVariableAverage

/-!
# The nongeneric four-cycles of `a² + a b + b²`

Source: `review/flat_spectrum.md`, XS5 (added). On the pairs `x = (b, d)`, `y = (b', d')` with
`(b − d)² = (b' − d')²` the four-cycle count `N` is not `1 + η(Δ)`. There `|N − 1| ≤ 1`
except at `y = ± x` and at `b = d`, `b' = d'`, where `N ≤ 2p` (`QuadCycleDegenerate`). With
`Φ(b, d) = h(b) conj h(d)` this gives

  `|∑_{x, y nongeneric} Φ(x) conj Φ(y) (N(x, y) − 1)| ≤ 8 p ‖h‖⁴`.

The pairs with `|N − 1| ≤ 1` give `2p ‖h‖⁴` by AM–GM, because each `x` has at most `2p`
partners `y`. Each of the three exceptional families gives `2p ‖h‖⁴`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycleResidual : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- `N − 1` on the nongeneric pairs `(b − d)² = (b' − d')²`, zero elsewhere. -/
noncomputable def quadCycleResidual (x y : ZMod p × ZMod p) : ℂ :=
  if (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 then (quadCycles x.1 x.2 y.1 y.2 : ℂ) - 1 else 0

/-- `|n − 1| ≤ c` for a natural number `n ≤ c + 1` and `c ≥ 1`. -/
lemma norm_natCast_sub_one_le {n : ℕ} {c : ℝ} (h1 : 1 ≤ c) (hn : (n : ℝ) ≤ c + 1) :
    ‖(n : ℂ) - 1‖ ≤ c := by
  rw [show (n : ℂ) - 1 = ((n - 1 : ℝ) : ℂ) by push_cast; ring, Complex.norm_real,
    Real.norm_eq_abs, abs_le]
  constructor <;> linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]

example := norm_natCast_sub_one_le (n := 0) (c := 1) le_rfl (by norm_num)

/-- The pointwise bound: `|N − 1| ≤ 1` on the nongeneric pairs, plus `2p` at `y = ± x` and at
`b = d`, `b' = d'`. -/
lemma norm_quadCycleResidual_le (hp : p ≠ 2) (hp3 : p ≠ 3) (x y : ZMod p × ZMod p) :
    ‖quadCycleResidual x y‖ ≤ (if (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 then 1 else 0) +
      2 * p * ((if y = x then 1 else 0) + (if y = -x then 1 else 0) +
        (if x.1 = x.2 ∧ y.1 = y.2 then 1 else 0)) := by
  have hp1 : (1 : ℝ) ≤ p := by exact_mod_cast (Fact.out : p.Prime).one_lt.le
  unfold quadCycleResidual
  by_cases hng : (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2
  swap
  · simp only [hng, ↓reduceIte, norm_zero, zero_add]
    split_ifs <;> positivity
  simp only [hng, ↓reduceIte]
  have hN := quadCycles_le x.1 x.2 y.1 y.2
  have hbig : ‖(quadCycles x.1 x.2 y.1 y.2 : ℂ) - 1‖ ≤ 2 * p :=
    norm_natCast_sub_one_le (by linarith) (by exact_mod_cast (by omega :
      quadCycles x.1 x.2 y.1 y.2 ≤ 2 * p + 1))
  split_ifs with h1 <;> try linarith
  rename_i h2 h3
  have hu : x.1 ≠ x.2 := by
    intro hx
    refine h3 ⟨hx, sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 ?_)⟩
    rw [← hng, hx, sub_self]
    ring
  have hN1 : quadCycles x.1 x.2 y.1 y.2 ≤ 1 := by
    rcases sq_eq_sq_iff_eq_or_eq_neg.1 hng.symm with he | he
    · exact quadCycles_le_one hp hp3 hu he fun hb =>
        h1 (Prod.ext hb (by linear_combination hb - he))
    · exact quadCycles_le_one_of_neg hp hp3 hu (by linear_combination he) fun hb =>
        h2 (Prod.ext hb (by show y.2 = -x.2; linear_combination hb - he))
  have := norm_natCast_sub_one_le (n := quadCycles x.1 x.2 y.1 y.2) (c := 1) le_rfl
    (by exact_mod_cast (by omega : quadCycles x.1 x.2 y.1 y.2 ≤ 1 + 1))
  linarith

example := norm_quadCycleResidual_le (p := 5) (by decide) (by decide) 0 0

/-- Each `x` has at most `2p` nongeneric partners. -/
lemma card_sub_sq_eq_le (c : ZMod p) : #{y : ZMod p × ZMod p | c = (y.1 - y.2) ^ 2} ≤ 2 * p := by
  calc #{y : ZMod p × ZMod p | c = (y.1 - y.2) ^ 2}
      = #((univ : Finset (ZMod p)) ×ˢ univ.filter fun t : ZMod p => 1 * t ^ 2 = c) := by
        refine card_nbij' (fun y => (y.1, y.1 - y.2)) (fun z => (z.1, z.1 - z.2)) ?_ ?_ ?_ ?_
        · intro y hy
          simp only [coe_filter, mem_univ, true_and, Set.mem_ofPred_eq, one_mul, coe_product,
            coe_univ, Set.mem_prod, Set.mem_univ] at hy ⊢
          exact hy.symm
        · intro z hz
          simp only [one_mul, coe_product, coe_univ, coe_filter, mem_univ, true_and, Set.mem_prod,
            Set.mem_univ, Set.mem_ofPred_eq, sub_sub_cancel] at hz ⊢
          exact hz.symm
        · intro y _
          simp
        · intro z _
          simp
    _ ≤ p * 2 := by
        rw [card_product, card_univ, ZMod.card]
        exact Nat.mul_le_mul_left _ (card_mul_sq_eq_le one_ne_zero c)
    _ = 2 * p := mul_comm _ _

example := card_sub_sq_eq_le (p := 2) 0

/-- The nongeneric pairs, by AM–GM: `∑_{x, y} n(x) n(y) [ng] ≤ 2p ∑ n²`. -/
lemma sum_sum_ite_sub_sq_le (n : ZMod p × ZMod p → ℝ) :
    ∑ x, ∑ y, n x * n y * (if (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 then 1 else 0) ≤
      2 * p * ∑ x, n x ^ 2 := by
  set T : ZMod p × ZMod p → ZMod p × ZMod p → ℝ :=
    fun x y => if (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 then 1 else 0 with hT
  have hTs : ∀ x y, T x y = T y x := fun x y => by simp only [hT, eq_comm]
  have hT0 : ∀ x y, 0 ≤ T x y := fun x y => by simp only [hT]; split_ifs <;> norm_num
  have hcount : ∀ x, ∑ y, T x y ≤ 2 * p := fun x => by
    simp only [hT, sum_boole]
    exact_mod_cast card_sub_sq_eq_le _
  have hsym : ∑ x, ∑ y, n y ^ 2 * T x y = ∑ x, ∑ y, n x ^ 2 * T x y := by
    rw [sum_comm]
    exact sum_congr rfl fun x _ => sum_congr rfl fun y _ => by rw [hTs]
  calc ∑ x, ∑ y, n x * n y * T x y
      ≤ ∑ x, ∑ y, (n x ^ 2 * T x y + n y ^ 2 * T x y) / 2 :=
        sum_le_sum fun x _ => sum_le_sum fun y _ => by
          nlinarith [two_mul_le_add_sq (n x) (n y), hT0 x y]
    _ = (∑ x, ∑ y, n x ^ 2 * T x y + ∑ x, ∑ y, n y ^ 2 * T x y) / 2 := by
        rw [← sum_add_distrib, sum_div]
        exact sum_congr rfl fun x _ => by rw [← sum_add_distrib, sum_div]
    _ = ∑ x, n x ^ 2 * ∑ y, T x y := by
        rw [hsym, ← two_mul, mul_div_cancel_left₀ _ two_ne_zero]
        exact sum_congr rfl fun x _ => (mul_sum _ _ _).symm
    _ ≤ ∑ x, n x ^ 2 * (2 * p) :=
        sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (hcount x) (sq_nonneg _)
    _ = 2 * p * ∑ x, n x ^ 2 := by
        rw [mul_sum]
        exact sum_congr rfl fun _ _ => by ring

example := sum_sum_ite_sub_sq_le (p := 2) fun _ => 1

end Transformer.Grokking.FlatSpectrum
