module

public import Transformer.Grokking.FlatSpectrum.QuadTwoVariable
public import Mathlib.Algebra.Order.Chebyshev

/-!
# The two-variable estimate for `a² + a b + b²`, averaged

Source: `review/flat_spectrum.md`, XS5 (added). For `p ≥ 5` and weights `w ≥ 0` on `𝔽_p²`,

  `∑_{y, z} w(y) w(z) |W(y, z)| ≤ 7 p³ √p ∑ w²`,

with `W` the correlation of the four-cycle discriminants (`quadCycleCorr`). By
`norm_quadCycleCorr_le` every fiber `u` costs `3 √p`, plus `p` on the at most five exceptional
fibers of `y`, plus `p` when `q_z` is a multiple of `q_y`. With `S = ∑ w` and `N = ∑ w²`:
the first two give `(3 p √p + 5 p) S` against `w(y)`, and the last at most
`p · ∑_{z ∈ T} w(z) ≤ p √(2 p) √N` per fiber by Cauchy–Schwarz over the at most `2 p` points of
`T`. Then `S ≤ p √N` and `5 + √2 √p ≤ 4 √p` for `p ≥ 5` give the constant 7.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset Polynomial

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadAverage : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- `c u² = a` has at most two roots for `c ≠ 0`. -/
lemma card_mul_sq_eq_le {c : ZMod p} (hc : c ≠ 0) (a : ZMod p) :
    #{u : ZMod p | c * u ^ 2 = a} ≤ 2 := by
  rcases (filter (fun u : ZMod p => c * u ^ 2 = a) univ).eq_empty_or_nonempty with h | ⟨r, hr⟩
  · rw [h, card_empty]
    omega
  refine (card_le_card fun x hx => ?_).trans (card_le_two (a := r) (b := -r))
  simp only [mem_filter, mem_univ, true_and] at hx hr
  have h0 : c * ((x - r) * (x + r)) = 0 := by linear_combination hx - hr
  rcases mul_eq_zero.1 ((mul_eq_zero.1 h0).resolve_left hc) with h | h
  · exact mem_insert.2 (Or.inl (by linear_combination h))
  · exact mem_insert.2 (Or.inr (mem_singleton.2 (by linear_combination h)))

example := card_mul_sq_eq_le (p := 3) one_ne_zero 1

/-- At most five fibers are exceptional for `y`. -/
lemma card_quadFiberBad_le (hp5 : 5 ≤ p) (y : ZMod p × ZMod p) :
    #{u : ZMod p | QuadFiberBad u y} ≤ 5 := by
  have h4 : (4 : ZMod p) ≠ 0 := by
    have := pow_ne_zero 2 (two_ne_zero_of_ne (by omega : p ≠ 2))
    norm_num at this
    exact this
  simp only [QuadFiberBad, filter_or]
  have h0 : #{u : ZMod p | u = 0} ≤ 1 := by
    rw [filter_eq' univ 0]
    simp
  have h1 := card_mul_sq_eq_le h4 (y.1 ^ 2)
  have h2 := card_mul_sq_eq_le h4 (3 * y.2 ^ 2 + y.1 ^ 2)
  have := card_union_le (filter (fun u : ZMod p => u = 0) univ)
    (filter (fun u : ZMod p => 4 * u ^ 2 = y.1 ^ 2) univ ∪
      filter (fun u : ZMod p => 4 * u ^ 2 = 3 * y.2 ^ 2 + y.1 ^ 2) univ)
  have := card_union_le (filter (fun u : ZMod p => 4 * u ^ 2 = y.1 ^ 2) univ)
      (filter (fun u : ZMod p => 4 * u ^ 2 = 3 * y.2 ^ 2 + y.1 ^ 2) univ)
  omega

example := card_quadFiberBad_le (p := 5) le_rfl (0, 0)

open scoped Classical in
/-- On a fiber that is not exceptional for `y`, the points `z` with `q_z ∈ 𝔽_p q_y` carry at most
`√(2 p) √N` of the weight. -/
lemma sum_mul_ite_span_le (hp5 : 5 ≤ p) (w : ZMod p × ZMod p → ℝ) (u : ZMod p)
    (y : ZMod p × ZMod p) :
    ∑ z, w z * (if ¬QuadFiberBad u y ∧ ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2
      then (p : ℝ) else 0) ≤ p * (√(2 * p) * √(∑ z, w z ^ 2)) := by
  by_cases hb : QuadFiberBad u y
  · simp only [hb, not_true_eq_false, false_and, ite_false, mul_zero, sum_const_zero]
    positivity
  have hu0 : u ≠ 0 := fun h => hb (Or.inl h)
  have h3 : 4 * u ^ 2 ≠ y.1 ^ 2 := fun h => hb (Or.inr (Or.inl h))
  have hT := card_quadCyclePoly_mem_span_le (by omega) (by omega) hu0 h3 (s' := y.2)
  set T := filter (fun z : ZMod p × ZMod p =>
    ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2) univ
  have hsum : ∑ z, w z * (if ¬QuadFiberBad u y ∧
      ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2 then (p : ℝ) else 0) =
      p * ∑ z ∈ T, w z := by
    rw [mul_sum, sum_filter]
    refine sum_congr rfl fun z _ => ?_
    simp [hb, mul_comm]
  rw [hsum]
  refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
  calc ∑ z ∈ T, w z = ∑ z ∈ T, 1 * w z := by simp
    _ ≤ √(∑ z ∈ T, (1 : ℝ) ^ 2) * √(∑ z ∈ T, w z ^ 2) := Real.sum_mul_le_sqrt_mul_sqrt _ _ _
    _ ≤ √(2 * p) * √(∑ z, w z ^ 2) := by
        refine mul_le_mul (Real.sqrt_le_sqrt ?_) (Real.sqrt_le_sqrt
          (sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => sq_nonneg _))
          (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
        simp only [one_pow, sum_const, nsmul_eq_mul, mul_one]
        exact_mod_cast hT

example := sum_mul_ite_span_le (p := 5) le_rfl (fun _ => 1) 0 (0, 0)

open scoped Classical in
/-- Against one `y`, the weights `w(z)` see at most `(3 p √p + 5 p) S + p² √(2 p) √N` of
`|W(y, z)|`, with `S = ∑ w` and `N = ∑ w²`. -/
lemma sum_mul_norm_quadCycleCorr_le (hp5 : 5 ≤ p) {w : ZMod p × ZMod p → ℝ}
    (hw : ∀ y, 0 ≤ w y) (y : ZMod p × ZMod p) :
    ∑ z, w z * ‖quadCycleCorr y z‖ ≤
      (3 * p * √p + 5 * p) * ∑ z, w z + p ^ 2 * (√(2 * p) * √(∑ z, w z ^ 2)) := by
  set S := ∑ z, w z
  set R := √(2 * (p : ℝ)) * √(∑ z, w z ^ 2)
  have hS : 0 ≤ S := sum_nonneg fun z _ => hw z
  have hfib (u : ZMod p) : ∑ z, w z * (3 * √p + (if QuadFiberBad u y then (p : ℝ) else 0) +
      (if ¬QuadFiberBad u y ∧ ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2
        then (p : ℝ) else 0)) ≤ S * (3 * √p + if QuadFiberBad u y then (p : ℝ) else 0) + p * R := by
    simp only [mul_add, sum_add_distrib, ← sum_mul]
    have := sum_mul_ite_span_le hp5 w u y
    linarith
  have hbad : ∑ u : ZMod p, (if QuadFiberBad u y then (p : ℝ) else 0) ≤ 5 * p := by
    rw [← sum_filter, sum_const, nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast card_quadFiberBad_le hp5 y)
      (Nat.cast_nonneg _)
  calc ∑ z, w z * ‖quadCycleCorr y z‖
      ≤ ∑ z, w z * ∑ u : ZMod p, (3 * √p + (if QuadFiberBad u y then (p : ℝ) else 0) +
          (if ¬QuadFiberBad u y ∧ ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2
            then (p : ℝ) else 0)) :=
        sum_le_sum fun z _ => mul_le_mul_of_nonneg_left (norm_quadCycleCorr_le hp5 y z) (hw z)
    _ = ∑ u : ZMod p, ∑ z, w z * (3 * √p + (if QuadFiberBad u y then (p : ℝ) else 0) +
          (if ¬QuadFiberBad u y ∧ ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u y.1 y.2
            then (p : ℝ) else 0)) := by
        simp only [mul_sum]
        exact sum_comm
    _ ≤ ∑ u : ZMod p, (S * (3 * √p + if QuadFiberBad u y then (p : ℝ) else 0) + p * R) :=
        sum_le_sum fun u _ => hfib u
    _ = S * (p * (3 * √p) + ∑ u : ZMod p, (if QuadFiberBad u y then (p : ℝ) else 0)) +
          p * (p * R) := by
        rw [sum_add_distrib, ← mul_sum, sum_add_distrib, sum_const, sum_const, card_univ,
          ZMod.card, nsmul_eq_mul, nsmul_eq_mul]
    _ ≤ S * (p * (3 * √p) + 5 * p) + p * (p * R) := by gcongr
    _ = (3 * p * √p + 5 * p) * S + p ^ 2 * R := by ring

example := sum_mul_norm_quadCycleCorr_le (p := 5) le_rfl (w := fun _ => 1) (fun _ => zero_le_one)
  (0, 0)

/-- **The two-variable estimate for the four-cycles of `a² + a b + b²`**
(`review/flat_spectrum.md`, XS5): for `p ≥ 5` and weights `w ≥ 0` on `𝔽_p²`,
`∑_{y, z} w(y) w(z) |W(y, z)| ≤ 7 p³ √p ∑ w²`. -/
theorem sum_sum_mul_norm_quadCycleCorr_le (hp5 : 5 ≤ p) {w : ZMod p × ZMod p → ℝ}
    (hw : ∀ y, 0 ≤ w y) :
    ∑ y, ∑ z, w y * w z * ‖quadCycleCorr y z‖ ≤ 7 * p ^ 3 * √p * ∑ y, w y ^ 2 := by
  set S := ∑ z, w z
  set N := ∑ z, w z ^ 2
  have hS : 0 ≤ S := sum_nonneg fun z _ => hw z
  have hN : 0 ≤ N := sum_nonneg fun z _ => sq_nonneg _
  have hp : (5 : ℝ) ≤ p := by exact_mod_cast hp5
  have hSN : S ≤ p * √N := by
    have h := sq_sum_le_card_mul_sum_sq (s := (univ : Finset (ZMod p × ZMod p))) (f := w)
    rw [card_univ, Fintype.card_prod, ZMod.card] at h
    rw [← Real.sqrt_sq hS, ← Real.sqrt_sq (Nat.cast_nonneg p), ← Real.sqrt_mul (sq_nonneg _)]
    refine Real.sqrt_le_sqrt ?_
    push_cast at h
    nlinarith
  have hr : 2 ≤ √(p : ℝ) := by
    rw [show (2 : ℝ) = √(2 ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by linarith)
  have h2 : √(2 : ℝ) ≤ 3 / 2 := by
    rw [show (3 / 2 : ℝ) = √((3 / 2) ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by norm_num)
  have hpp : √(p : ℝ) * √p = p := Real.mul_self_sqrt (Nat.cast_nonneg p)
  have hNN : √N * √N = N := Real.mul_self_sqrt hN
  have hsqrt : √(2 * (p : ℝ)) = √2 * √p := Real.sqrt_mul (by norm_num) _
  have hS2 : S * S ≤ p ^ 2 * N := by nlinarith [Real.sqrt_nonneg N]
  have hSn : S * √N ≤ p * N := by nlinarith [Real.sqrt_nonneg N]
  calc ∑ y, ∑ z, w y * w z * ‖quadCycleCorr y z‖
      = ∑ y, w y * ∑ z, w z * ‖quadCycleCorr y z‖ := by simp only [mul_sum, mul_assoc]
    _ ≤ ∑ y, w y * ((3 * p * √p + 5 * p) * S + p ^ 2 * (√(2 * p) * √N)) :=
        sum_le_sum fun y _ => mul_le_mul_of_nonneg_left (sum_mul_norm_quadCycleCorr_le hp5 hw y)
          (hw y)
    _ = (3 * p * √p + 5 * p) * (S * S) + p ^ 2 * √2 * √p * (S * √N) := by
        rw [← sum_mul, hsqrt]
        ring
    _ ≤ (3 * p * √p + 5 * p) * (p ^ 2 * N) + p ^ 2 * √2 * √p * (p * N) := by
        gcongr
    _ ≤ 7 * p ^ 3 * √p * N := by
        have hkey : 5 + √2 * √(p : ℝ) ≤ 4 * √p := by nlinarith [Real.sqrt_nonneg (2 : ℝ)]
        have hp3N : 0 ≤ (p : ℝ) ^ 3 * N := by positivity
        nlinarith [mul_le_mul_of_nonneg_left hkey hp3N]

example := sum_sum_mul_norm_quadCycleCorr_le (p := 5) le_rfl (w := fun _ => 1)
  fun _ => zero_le_one

end Transformer.Grokking.FlatSpectrum
