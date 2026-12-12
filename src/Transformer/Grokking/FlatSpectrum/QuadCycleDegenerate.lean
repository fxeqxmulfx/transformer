module

public import Transformer.Grokking.FlatSpectrum.QuadFourCycle

/-!
# The degenerate four-cycles of `a² + a b + b²`

Source: `review/flat_spectrum.md`, XS5 (added). `quadCycles_eq` counts the four-cycles
`N(b, d, b', d')` of `f(a, b) = a² + a b + b²` when `(b − d)² ≠ (b' − d')²`. On the rest:

- `N(b, d, −b', −d') = N(b, d, b', d')`, as `f(−a', −b') = f(a', b')`;
- if `b' − d' = b − d ≠ 0` and `b' ≠ b`, the line `u (Y − Y') = m` fixes `Y − Y'`, the hyperbola
  then fixes `Y + Y'`, and `N ≤ 1` (for `p ≠ 2, 3`); with the symmetry the same holds for
  `b' − d' = d − b ≠ 0` and `b' ≠ −b`;
- always `N ≤ 2 p`: for each `a` the equation `f(a, b) = f(a', b')` is quadratic in `a'`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycle : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- The four-cycle count is even in `(b', d')`. -/
lemma quadCycles_neg (b d b' d' : ZMod p) : quadCycles b d (-b') (-d') = quadCycles b d b' d' := by
  refine card_nbij' (fun x => (x.1, -x.2)) (fun x => (x.1, -x.2)) ?_ ?_ ?_ ?_
  · intro x hx
    simp only [coe_filter, mem_univ, true_and, Set.mem_ofPred_eq] at hx ⊢
    exact ⟨by linear_combination hx.1, by linear_combination hx.2⟩
  · intro x hx
    simp only [coe_filter, mem_univ, true_and, Set.mem_ofPred_eq] at hx ⊢
    exact ⟨by linear_combination hx.1, by linear_combination hx.2⟩
  · intro x _
    simp
  · intro x _
    simp

example := quadCycles_neg (p := 3) 0 1 2 0

/-- If `b' − d' = b − d ≠ 0` and `b' ≠ b`, a four-cycle has `2 a = s' − s` and `2 a' = s − s'`. -/
lemma quad_cycle_of_sub_eq (hp : p ≠ 2) (hp3 : p ≠ 3) {a a' b d b' d' : ZMod p} (hu : b ≠ d)
    (heq : b' - d' = b - d) (hne : b' ≠ b)
    (h : a ^ 2 + a * b + b ^ 2 = a' ^ 2 + a' * b' + b' ^ 2 ∧
      a ^ 2 + a * d + d ^ 2 = a' ^ 2 + a' * d' + d' ^ 2) :
    2 * a = (b' + d') - (b + d) ∧ 2 * a' = (b + d) - (b' + d') := by
  obtain ⟨hk, hm⟩ := (quad_cycle_iff hp a a' b d b' d').1 h
  have h2 := two_ne_zero_of_ne hp
  have h3 := three_ne_zero_of_ne hp3
  have hd : d' = b' - b + d := by linear_combination -heq
  subst hd
  have h4u : 4 * (b - d) ≠ 0 := mul_ne_zero (by
    have := pow_ne_zero 2 h2
    norm_num at this
    exact this) (sub_ne_zero.2 hu)
  have h1 : a - a' = 2 * (b' - b) :=
    mul_left_cancel₀ h4u (by linear_combination hm)
  have hs : (2 * 2 * 2 * 3) * (b' - b) ≠ 0 :=
    mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero h2 h2) h2) h3) (sub_ne_zero.2 hne)
  have h2' : a + a' = 0 :=
    mul_left_cancel₀ hs (by linear_combination hk -
      4 * (4 * a + (b + d) + (4 * a' + (b' + (b' - b + d)))) * h1)
  constructor
  · linear_combination h1 + h2'
  · linear_combination h2' - h1

example := quad_cycle_of_sub_eq (p := 5) (by decide) (by decide) (a := 1) (a' := 4) (b := 1)
  (d := 0) (b' := 2) (d' := 1) (by decide) (by decide) (by decide) (by decide)

/-- If `b' − d' = b − d ≠ 0` and `b' ≠ b`, there is at most one four-cycle. -/
theorem quadCycles_le_one (hp : p ≠ 2) (hp3 : p ≠ 3) {b d b' d' : ZMod p} (hu : b ≠ d)
    (heq : b' - d' = b - d) (hne : b' ≠ b) : quadCycles b d b' d' ≤ 1 := by
  refine card_le_one.2 fun x hx y hy => ?_
  simp only [mem_filter, mem_univ, true_and] at hx hy
  obtain ⟨hx1, hx2⟩ := quad_cycle_of_sub_eq hp hp3 hu heq hne hx
  obtain ⟨hy1, hy2⟩ := quad_cycle_of_sub_eq hp hp3 hu heq hne hy
  have h2 := two_ne_zero_of_ne hp
  exact Prod.ext (mul_left_cancel₀ h2 (hx1.trans hy1.symm))
    (mul_left_cancel₀ h2 (hx2.trans hy2.symm))

example := quadCycles_le_one (p := 5) (by decide) (by decide) (b := 1) (d := 0) (b' := 2)
  (d' := 1) (by decide) (by decide) (by decide)

/-- If `b' − d' = d − b ≠ 0` and `b' ≠ −b`, there is at most one four-cycle. -/
theorem quadCycles_le_one_of_neg (hp : p ≠ 2) (hp3 : p ≠ 3) {b d b' d' : ZMod p} (hu : b ≠ d)
    (heq : b' - d' = d - b) (hne : b' ≠ -b) : quadCycles b d b' d' ≤ 1 := by
  have h := quadCycles_neg b d (-b') (-d')
  rw [neg_neg, neg_neg] at h
  rw [h]
  exact quadCycles_le_one hp hp3 hu (by linear_combination -heq)
    fun h0 => hne (by linear_combination -h0)

example := quadCycles_le_one_of_neg (p := 5) (by decide) (by decide) (b := 1) (d := 0)
  (b' := 1) (d' := 2) (by decide) (by decide) (by decide)

/-- `c = a'² + a' b' + b'²` has at most two roots `a'`. -/
lemma card_quad_root_le (b' c : ZMod p) : #{a' : ZMod p | c = a' ^ 2 + a' * b' + b' ^ 2} ≤ 2 := by
  rcases (filter (fun a' : ZMod p => c = a' ^ 2 + a' * b' + b' ^ 2) univ).eq_empty_or_nonempty
    with h | ⟨r, hr⟩
  · rw [h, card_empty]
    omega
  refine (card_le_card fun x hx => ?_).trans (card_le_two (a := r) (b := -r - b'))
  simp only [mem_filter, mem_univ, true_and] at hx hr
  have h0 : (x - r) * (x + r + b') = 0 := by linear_combination hr - hx
  rcases mul_eq_zero.1 h0 with h | h
  · exact mem_insert.2 (Or.inl (by linear_combination h))
  · exact mem_insert.2 (Or.inr (mem_singleton.2 (by linear_combination h)))

example := card_quad_root_le (p := 3) 0 1

/-- There are at most `2 p` four-cycles. -/
theorem quadCycles_le (b d b' d' : ZMod p) : quadCycles b d b' d' ≤ 2 * p := by
  calc quadCycles b d b' d'
      ≤ #{x : ZMod p × ZMod p | x.1 ^ 2 + x.1 * b + b ^ 2 = x.2 ^ 2 + x.2 * b' + b' ^ 2} :=
        card_le_card fun x hx => by
          simp only [mem_filter, mem_univ, true_and] at hx ⊢
          exact hx.1
    _ = ∑ a : ZMod p, #{a' : ZMod p | a ^ 2 + a * b + b ^ 2 = a' ^ 2 + a' * b' + b' ^ 2} := by
        rw [card_filter, Fintype.sum_prod_type]
        exact sum_congr rfl fun a _ => (card_filter _ _).symm
    _ ≤ ∑ _a : ZMod p, 2 := sum_le_sum fun a _ => card_quad_root_le b' _
    _ = 2 * p := by rw [sum_const, card_univ, ZMod.card, smul_eq_mul, mul_comm]

example := quadCycles_le (p := 3) 0 1 2 0

end Transformer.Grokking.FlatSpectrum
