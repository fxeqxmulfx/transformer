module

public import Transformer.Grokking.FlatSpectrum.QuadCycleCone
public import Transformer.Grokking.FlatSpectrum.QuadCycleResidual

/-!
# The four-cycle matrices of `a² + a b + b²` are bounded below by `−O(p)`

Source: `review/flat_spectrum.md`, XS5 (added). The cone form (`mul_sum_quadCycleLegendre_eq`)
writes `p ⟨Φ, L Φ⟩` as a sum of squares minus `p²` times the pairs in a fibre of `φ`. The fibres
are `{x, −x}` for `p ≠ 2, 3`, so AM–GM gives

  `Re ∑_{x, y} Φ(x) conj Φ(y) L(x, y) ≥ −2p ∑ |Φ|²`   (`neg_two_mul_le_re_sum_quadCycleLegendre`).

The generic part `A = [u² ≠ u'²] L` differs from `L` on at most `2p` entries of norm `≤ 1` per
row, so `Re ⟨Φ, A Φ⟩ ≥ −4p ∑ |Φ|²` (`neg_four_mul_le_re_sum_quadCycleGeneric`). On the scaling
blocks this gives `≥ −4p` for every block (`neg_le_re_sum_scaleTwist_quadCycleGeneric`), the
lower half of `‖block‖ = O(p)`; the upper half is open.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycleConeBound : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- AM–GM for a symmetric relation with at most `c` partners per point:
`∑_{x ~ y} n(x) n(y) ≤ c ∑ n²`. -/
lemma sum_sum_ite_mul_le {X : Type*} [Fintype X] (r : X → X → Prop) [DecidableRel r]
    (hr : ∀ x y, r x y → r y x) {c : ℝ} (hc : ∀ x, (#{y | r x y} : ℝ) ≤ c) (n : X → ℝ) :
    ∑ x, ∑ y, (if r x y then n x * n y else 0) ≤ c * ∑ x, n x ^ 2 := by
  have hsym : ∑ x, ∑ y, (if r x y then n y ^ 2 else 0) =
      ∑ x, ∑ y, (if r x y then n x ^ 2 else 0) := by
    rw [sum_comm]
    exact sum_congr rfl fun x _ => sum_congr rfl fun y _ => if_congr ⟨hr y x, hr x y⟩ rfl rfl
  have hrow (x : X) : ∑ y, (if r x y then n x ^ 2 else 0) = #{y | r x y} * n x ^ 2 := by
    rw [← sum_filter, sum_const, nsmul_eq_mul]
  calc ∑ x, ∑ y, (if r x y then n x * n y else 0)
      ≤ ∑ x, ∑ y, ((if r x y then n x ^ 2 else 0) + (if r x y then n y ^ 2 else 0)) / 2 :=
        sum_le_sum fun x _ => sum_le_sum fun y _ => by
          split_ifs
          · nlinarith [two_mul_le_add_sq (n x) (n y)]
          · norm_num
    _ = ∑ x, ∑ y, (if r x y then n x ^ 2 else 0) := by
        simp only [← sum_div, sum_add_distrib, hsym]
        ring
    _ ≤ ∑ x, c * n x ^ 2 :=
        sum_le_sum fun x _ => by
          rw [hrow]
          exact mul_le_mul_of_nonneg_right (hc x) (sq_nonneg _)
    _ = c * ∑ x, n x ^ 2 := (mul_sum _ _ _).symm

example := sum_sum_ite_mul_le (X := Unit) (fun _ _ => True) (fun _ _ h => h) (c := 1)
  (fun _ => by simp) fun _ => 1

/-- **The four-cycle Legendre matrix is bounded below**: for `p ≠ 2, 3`,
`Re ∑_{x, y} Φ(x) conj Φ(y) η(Δ(x, y)) ≥ −2p ∑ |Φ|²`. -/
theorem neg_two_mul_le_re_sum_quadCycleLegendre (hp : p ≠ 2) (hp3 : p ≠ 3)
    (Φ : ZMod p × ZMod p → ℂ) :
    -(2 * p * ∑ x, ‖Φ x‖ ^ 2) ≤ (∑ x, ∑ y, Φ x * star (Φ y) * quadCycleLegendre x y).re := by
  set S := ∑ x, ∑ y, Φ x * star (Φ y) * quadCycleLegendre x y
  set R := ∑ x, ∑ y, if quadConeMap x = quadConeMap y then Φ x * star (Φ y) else 0
  set T : ℝ := ∑ ξ with ξ.1 ^ 2 + 4 * ξ.2.1 * ξ.2.2 = 0,
    ‖∑ x, Φ x * ZMod.stdAddChar (-coneDot ξ (quadConeMap x))‖ ^ 2
  have hpos : (0 : ℝ) < p := Nat.cast_pos.2 (Fact.out : p.Prime).pos
  have hT : 0 ≤ T := sum_nonneg fun _ _ => sq_nonneg _
  have hid : ((p : ℝ) : ℂ) * S = (T : ℂ) - (((p : ℝ) ^ 2 : ℝ) : ℂ) * R := by
    rw [Complex.ofReal_natCast, mul_sum_quadCycleLegendre_eq hp Φ, Complex.ofReal_sum]
    push_cast
    rfl
  have hre : (p : ℝ) * S.re = T - (p : ℝ) ^ 2 * R.re := by
    have h := congrArg Complex.re hid
    rwa [Complex.re_ofReal_mul, Complex.sub_re, Complex.ofReal_re, Complex.re_ofReal_mul] at h
  have hR : R.re ≤ 2 * ∑ x, ‖Φ x‖ ^ 2 := by
    calc R.re ≤ ‖R‖ := Complex.re_le_norm R
      _ ≤ ∑ x, ∑ y, if quadConeMap x = quadConeMap y then ‖Φ x‖ * ‖Φ y‖ else 0 :=
        (norm_sum_le _ _).trans (sum_le_sum fun x _ => (norm_sum_le _ _).trans
          (sum_le_sum fun y _ => by split_ifs <;> simp))
      _ ≤ 2 * ∑ x, ‖Φ x‖ ^ 2 :=
        sum_sum_ite_mul_le _ (fun _ _ h => h.symm)
          (fun x => by exact_mod_cast card_quadConeMap_eq_le hp hp3 x) _
  have h : (p : ℝ) * (-(2 * p * ∑ x, ‖Φ x‖ ^ 2)) ≤ p * S.re := by
    rw [hre]
    nlinarith
  exact le_of_mul_le_mul_left h hpos

example := neg_two_mul_le_re_sum_quadCycleLegendre (p := 5) (by decide) (by decide) 0

/-- **The generic four-cycle matrix is bounded below**: for `p ≠ 2, 3`,
`Re ∑_{x, y} Φ(x) conj Φ(y) A(x, y) ≥ −4p ∑ |Φ|²`, so every scaling block of `A` is `≥ −4p`. -/
theorem neg_four_mul_le_re_sum_quadCycleGeneric (hp : p ≠ 2) (hp3 : p ≠ 3)
    (Φ : ZMod p × ZMod p → ℂ) :
    -(4 * p * ∑ x, ‖Φ x‖ ^ 2) ≤ (∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGeneric x y).re := by
  set D := ∑ x, ∑ y, Φ x * star (Φ y) *
    if (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 then quadCycleLegendre x y else 0
  have hsplit : ∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGeneric x y =
      ∑ x, ∑ y, Φ x * star (Φ y) * quadCycleLegendre x y - D := by
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun x _ => ?_
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun y _ => ?_
    unfold quadCycleGeneric
    by_cases h : (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 <;> simp [h, quadCycleLegendre]
  have hD : D.re ≤ 2 * p * ∑ x, ‖Φ x‖ ^ 2 := by
    calc D.re ≤ ‖D‖ := Complex.re_le_norm D
      _ ≤ ∑ x, ∑ y, ‖Φ x‖ * ‖Φ y‖ * if (x.1 - x.2) ^ 2 = (y.1 - y.2) ^ 2 then 1 else 0 :=
        (norm_sum_le _ _).trans (sum_le_sum fun x _ => (norm_sum_le _ _).trans
          (sum_le_sum fun y _ => by
            rw [norm_mul, norm_mul, norm_star]
            split_ifs
            · have hL : ‖quadCycleLegendre x y‖ ≤ 1 := DirichletCharacter.norm_le_one _ _
              have h0 : 0 ≤ ‖Φ x‖ * ‖Φ y‖ := by positivity
              nlinarith
            · simp))
      _ ≤ 2 * p * ∑ x, ‖Φ x‖ ^ 2 := sum_sum_ite_sub_sq_le fun x => ‖Φ x‖
  rw [hsplit, Complex.sub_re]
  have h := neg_two_mul_le_re_sum_quadCycleLegendre hp hp3 Φ
  linarith

example := neg_four_mul_le_re_sum_quadCycleGeneric (p := 5) (by decide) (by decide) 0

end Transformer.Grokking.FlatSpectrum
