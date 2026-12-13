module

public import Transformer.Grokking.FlatSpectrum.QuadCycleTwist

/-!
# Where the twisted entries of the generic matrix can be large

Source: `review/flat_spectrum.md`, XS5 (added). `QuadCycleTwist` bounds `A_χ(x, y)` by
`4 √p + 2` off two sets, counted here:

* `lead(x) = 0` at most `4 p` times for `p` odd: for each `s = b + d`,
  `4 u² (3 s² + u²)` is a quartic in `u = b − d` with leading coefficient `4`;
* for `p ≥ 5` and `lead(x) ≠ 0`, `mid(x, y)² − 4 lead(y) lead(x) = 0` at most `4 p` times: with
  `u' = b' − d'` fixed it is a quartic in `s' = b' + d'` with leading coefficient `9 u⁴ ≠ 0`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset Polynomial

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycleTwistCount : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- A quartic with leading coefficient `c₄ ≠ 0` has at most four roots in `𝔽_p`. -/
lemma card_filter_quartic_le {c₄ c₃ c₂ c₁ c₀ : ZMod p} (h : c₄ ≠ 0) :
    (univ.filter fun s : ZMod p =>
      c₄ * s ^ 4 + c₃ * s ^ 3 + c₂ * s ^ 2 + c₁ * s + c₀ = 0).card ≤ 4 := by
  have hdeg : (C c₄ * X ^ 4 + C c₃ * X ^ 3 + C c₂ * X ^ 2 + C c₁ * X + C c₀ :
      (ZMod p)[X]).natDegree = 4 := by
    compute_degree!
  have hP : (C c₄ * X ^ 4 + C c₃ * X ^ 3 + C c₂ * X ^ 2 + C c₁ * X + C c₀ : (ZMod p)[X]) ≠ 0 :=
    ne_zero_of_natDegree_gt (n := 0) (by rw [hdeg]; norm_num)
  refine (card_le_degree_of_subset_roots fun s hs => ?_).trans hdeg.le
  rw [mem_val, mem_filter] at hs
  rw [mem_roots hP, IsRoot.def]
  simpa using hs.2

example := card_filter_quartic_le (p := 5) (c₄ := 1) (c₃ := 0) (c₂ := 0) (c₁ := 0) (c₀ := 0)
  one_ne_zero

/-- Counting through a bijection `e` of `𝔽_p²`, fiberwise over the first coordinate: if each
fiber of `P` has at most `k` points, `#{x | P (e x)} ≤ k p`. -/
lemma card_filter_comp_le (e : ZMod p × ZMod p ≃ ZMod p × ZMod p) (P : ZMod p → ZMod p → Prop)
    [DecidableRel P] {k : ℕ} (h : ∀ a, (univ.filter fun b => P a b).card ≤ k) :
    (univ.filter fun x => P (e x).1 (e x).2).card ≤ k * p := by
  calc _ = (univ.filter fun w : ZMod p × ZMod p => P w.1 w.2).card := by
        rw [card_filter, card_filter]
        exact Equiv.sum_comp e fun w => if P w.1 w.2 then 1 else 0
    _ = ∑ a, (univ.filter fun b => P a b).card := by
        rw [card_filter, Fintype.sum_prod_type]
        exact sum_congr rfl fun a _ => (card_filter _ _).symm
    _ ≤ ∑ _a : ZMod p, k := sum_le_sum fun a _ => h a
    _ = k * p := by rw [sum_const, card_univ, ZMod.card, smul_eq_mul, mul_comm]

example := card_filter_comp_le (p := 5) (Equiv.refl _) (fun _ _ => False) (k := 0)
  fun _ => by simp

/-- **The lines through `0` with `lead = 0`**: `#{x | lead(x) = 0} ≤ 4 p` for `p` odd. -/
theorem card_filter_quadCycleLead_le (hp : p ≠ 2) :
    (univ.filter fun x : ZMod p × ZMod p => quadCycleLead x = 0).card ≤ 4 * p := by
  have h2 := two_ne_zero_of_ne hp
  have h4 : (4 : ZMod p) ≠ 0 := by
    rw [show (4 : ZMod p) = 2 * 2 by norm_num]
    exact mul_ne_zero h2 h2
  have hfib (s : ZMod p) :
      (univ.filter fun u : ZMod p => 4 * u ^ 2 * (3 * s ^ 2 + u ^ 2) = 0).card ≤ 4 := by
    refine (card_le_card fun u hu => ?_).trans (card_filter_quartic_le (c₄ := 4) (c₃ := 0)
      (c₂ := 12 * s ^ 2) (c₁ := 0) (c₀ := 0) h4)
    simp only [mem_filter, mem_univ, true_and] at hu ⊢
    linear_combination hu
  refine (card_le_card fun x hx => ?_).trans (card_filter_comp_le
    ((subAddEquiv hp).trans (Equiv.prodComm _ _))
    (fun s u => 4 * u ^ 2 * (3 * s ^ 2 + u ^ 2) = 0) hfib)
  simp only [mem_filter, mem_univ, true_and] at hx ⊢
  exact hx

example := card_filter_quadCycleLead_le (p := 5) (by decide)

/-- A fiber of the discriminant: for `3 ≠ 0` and `u ≠ 0`, at most four `s'` make
`(−18 u u' s s' − 3 u² s'² − 3 u'² s² − 8 u² u'²)² − 16 u'² (3 s'² + u'²) K` vanish. -/
lemma card_filter_quadCycleDiscr_fiber_le (h3 : (3 : ZMod p) ≠ 0) {u : ZMod p} (hu : u ≠ 0)
    (s K u' : ZMod p) :
    (univ.filter fun s' : ZMod p =>
      (-(18 * u * u' * s * s') - 3 * u ^ 2 * s' ^ 2 - 3 * u' ^ 2 * s ^ 2 - 8 * u ^ 2 * u' ^ 2) ^ 2 -
        4 * (4 * u' ^ 2 * (3 * s' ^ 2 + u' ^ 2)) * K = 0).card ≤ 4 := by
  have h9 : (-3 * u ^ 2) ^ 2 ≠ 0 :=
    pow_ne_zero 2 (mul_ne_zero (neg_ne_zero.mpr h3) (pow_ne_zero 2 hu))
  refine (card_le_card fun s' hs' => ?_).trans (card_filter_quartic_le
    (c₃ := 2 * (-3 * u ^ 2) * (-18 * u * u' * s))
    (c₂ := (-18 * u * u' * s) ^ 2 + 2 * (-3 * u ^ 2) * (-(u' ^ 2) * (3 * s ^ 2 + 8 * u ^ 2)) -
      48 * K * u' ^ 2)
    (c₁ := 2 * (-18 * u * u' * s) * (-(u' ^ 2) * (3 * s ^ 2 + 8 * u ^ 2)))
    (c₀ := (-(u' ^ 2) * (3 * s ^ 2 + 8 * u ^ 2)) ^ 2 - 16 * K * u' ^ 4) h9)
  simp only [mem_filter, mem_univ, true_and] at hs' ⊢
  linear_combination hs'

example := card_filter_quadCycleDiscr_fiber_le (p := 5) (by decide) one_ne_zero 0 0 0

/-- **The degenerate pairs**: for `p ≥ 5` and `lead(x) ≠ 0`,
`#{y | mid(x, y)² − 4 lead(y) lead(x) = 0} ≤ 4 p`. -/
theorem card_filter_quadCycleDiscr_le (hp5 : 5 ≤ p) {x : ZMod p × ZMod p}
    (hx : quadCycleLead x ≠ 0) :
    (univ.filter fun y => quadCycleDiscr x y = 0).card ≤ 4 * p := by
  have hu : x.1 - x.2 ≠ 0 := fun h => hx (by simp [quadCycleLead, h])
  refine (card_le_card fun y hy => ?_).trans (card_filter_comp_le (subAddEquiv (by omega))
    (fun u' s' => (-(18 * (x.1 - x.2) * u' * (x.1 + x.2) * s') - 3 * (x.1 - x.2) ^ 2 * s' ^ 2 -
      3 * u' ^ 2 * (x.1 + x.2) ^ 2 - 8 * (x.1 - x.2) ^ 2 * u' ^ 2) ^ 2 -
        4 * (4 * u' ^ 2 * (3 * s' ^ 2 + u' ^ 2)) * quadCycleLead x = 0)
    fun u' => card_filter_quadCycleDiscr_fiber_le (three_ne_zero_of_ne (by omega)) hu _ _ u')
  simp only [mem_filter, mem_univ, true_and] at hy ⊢
  exact hy

example := card_filter_quadCycleDiscr_le (p := 5) le_rfl (x := (1, 0)) (by decide)

end Transformer.Grokking.FlatSpectrum
