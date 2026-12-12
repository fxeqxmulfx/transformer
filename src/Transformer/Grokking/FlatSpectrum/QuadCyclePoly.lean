module

public import Transformer.Grokking.FlatSpectrum.QuadFourCycle
public import Mathlib.FieldTheory.Separable
public import Mathlib.Algebra.Polynomial.Degree.SmallDegree

/-!
# The four-cycle discriminant as a quadratic in `s`

Source: `review/flat_spectrum.md`, XS5 (added). For fixed `u` and `y = (u', s')` the discriminant
`Δ(u, s; u', s')` of `quadCycles_eq` is the quadratic `q_y(s) = α s² + β s + γ` with
`α = 12 u² − 3 u'²`, `β = −18 u u' s'` and discriminant `β² − 4 α γ = 48 (u² − u'²)² (F' − 4 u²)`,
`F' = 3 s'² + u'²`. When that discriminant is not zero, `q_y` is squarefree, and
then `q_y q_z` is a constant times a square only if `q_z` is a multiple of `q_y`. For `u ≠ 0` and
`α ≠ 0` at most `2 p` points `z = (u'', s'')` have `q_z ∈ 𝔽_p q_y`: the ratio of the first two
coefficients fixes `s''` once `u'' ≠ 0`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset Polynomial

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCyclePoly : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- A quadratic with nonzero discriminant is squarefree:
`4 a q − q'² = 4 a c − b²`. -/
lemma squarefree_quadratic {K : Type*} [Field K] {a b c : K} (hD : b ^ 2 - 4 * a * c ≠ 0) :
    Squarefree (C a * X ^ 2 + C b * X + C c) := by
  refine Separable.squarefree ⟨C (-4 * a / (b ^ 2 - 4 * a * c)),
    C (1 / (b ^ 2 - 4 * a * c)) * (C (2 * a) * X + C b), ?_⟩
  have hder : derivative (C a * X ^ 2 + C b * X + C c) = C (2 * a) * X + C b := by
    simp only [derivative_add, derivative_C_mul_X_pow, derivative_C_mul_X, derivative_C, add_zero]
    rw [show (a * ((2 : ℕ) : K)) = 2 * a by push_cast; ring]
    norm_num
  have key : C (-4 * a) * (C a * X ^ 2 + C b * X + C c) + (C (2 * a) * X + C b) ^ 2 =
      C (b ^ 2 - 4 * a * c) := by
    simp only [map_mul, map_neg, map_sub, map_pow, map_ofNat]
    ring
  rw [hder]
  calc C (-4 * a / (b ^ 2 - 4 * a * c)) * (C a * X ^ 2 + C b * X + C c) +
        C (1 / (b ^ 2 - 4 * a * c)) * (C (2 * a) * X + C b) * (C (2 * a) * X + C b)
      = C (1 / (b ^ 2 - 4 * a * c)) * (C (-4 * a) * (C a * X ^ 2 + C b * X + C c) +
          (C (2 * a) * X + C b) ^ 2) := by
        rw [div_eq_mul_one_div (-4 * a), map_mul]
        ring
    _ = 1 := by rw [key, ← map_mul, one_div_mul_cancel hD, map_one]

example := squarefree_quadratic (K := ℚ) (a := 1) (b := 0) (c := -1) (by norm_num)

/-- If a squarefree `q` of degree 2 times `r` of degree at most 2 is a constant times a square,
then `r` is a multiple of `q`. -/
lemma exists_eq_C_mul_of_mul_eq {K : Type*} [Field K] {q r g : K[X]} {c : K}
    (hq : Squarefree q) (hq2 : q.natDegree = 2) (hr : r.natDegree ≤ 2)
    (h : q * r = C c * g ^ 2) : ∃ l : K, r = C l * q := by
  have hq0 : q ≠ 0 := fun h0 => by simp [h0] at hq2
  by_cases hc : c = 0
  · have h0 : q * r = 0 := by rw [h, hc, map_zero, zero_mul]
    exact ⟨0, by rw [(mul_eq_zero.1 h0).resolve_left hq0, map_zero, zero_mul]⟩
  obtain ⟨k, hk⟩ := (hq.dvd_pow_iff_dvd two_ne_zero).1
    ((isUnit_C.2 (isUnit_iff_ne_zero.2 hc)).dvd_mul_left.1 ⟨r, h.symm⟩)
  have hr' : r = C c * k ^ 2 * q := mul_left_cancel₀ hq0 (by rw [h, hk]; ring)
  by_cases hk0 : k = 0
  · exact ⟨0, by rw [hr', hk0]; simp⟩
  have hck : C c * k ^ 2 ≠ 0 := mul_ne_zero (by simpa using hc) (pow_ne_zero 2 hk0)
  have hdeg := natDegree_mul hck hq0
  rw [← hr', hq2] at hdeg
  have h0 : (C c * k ^ 2).natDegree = 0 := by omega
  exact ⟨(C c * k ^ 2).coeff 0, by rw [hr', ← eq_C_of_natDegree_eq_zero h0]⟩

example := exists_eq_C_mul_of_mul_eq (K := ℚ) (q := X ^ 2 - 1) (r := X ^ 2 - 1) (g := X ^ 2 - 1)
  (c := 1) (by
    have := squarefree_quadratic (K := ℚ) (a := 1) (b := 0) (c := -1) (by norm_num)
    simpa [sub_eq_add_neg] using this)
  (by compute_degree!) (by compute_degree!) (by rw [map_one]; ring)

/-- The four-cycle discriminant as a quadratic in `s`: `q_y(s) = α s² + β s + γ` for
`y = (u', s')`. -/
noncomputable def quadCyclePoly (u u' s' : ZMod p) : (ZMod p)[X] :=
  C (12 * u ^ 2 - 3 * u' ^ 2) * X ^ 2 + C (-(18 * u * u' * s')) * X +
    C (4 * u ^ 4 - u ^ 2 * (3 * s' ^ 2 + u' ^ 2) + 4 * u' ^ 2 * (3 * s' ^ 2 + u' ^ 2) -
      7 * u ^ 2 * u' ^ 2)

lemma eval_quadCyclePoly (u s u' s' : ZMod p) :
    (quadCyclePoly u u' s').eval s = quadCycleDisc u s u' s' := by
  simp only [quadCyclePoly, quadCycleDisc, eval_add, eval_mul, eval_C, eval_pow, eval_X]
  ring

example := eval_quadCyclePoly (p := 3) 0 1 2 0

/-- For `p ≠ 2, 3`, `u² ≠ u'²` and `4 u² ≠ 3 s'² + u'²`, `q_y` is squarefree: its discriminant is
`48 (u² − u'²)² (3 s'² + u'² − 4 u²)`. -/
lemma squarefree_quadCyclePoly (hp : p ≠ 2) (hp3 : p ≠ 3) {u u' s' : ZMod p}
    (h1 : u ^ 2 ≠ u' ^ 2) (h2 : 4 * u ^ 2 ≠ 3 * s' ^ 2 + u' ^ 2) :
    Squarefree (quadCyclePoly u u' s') := by
  refine squarefree_quadratic ?_
  have h48 : (48 : ZMod p) ≠ 0 := by
    have := mul_ne_zero (pow_ne_zero 4 (two_ne_zero_of_ne hp)) (three_ne_zero_of_ne hp3)
    norm_num at this
    exact this
  have hD : (-(18 * u * u' * s')) ^ 2 - 4 * (12 * u ^ 2 - 3 * u' ^ 2) *
      (4 * u ^ 4 - u ^ 2 * (3 * s' ^ 2 + u' ^ 2) + 4 * u' ^ 2 * (3 * s' ^ 2 + u' ^ 2) -
        7 * u ^ 2 * u' ^ 2) = 48 * (u ^ 2 - u' ^ 2) ^ 2 * (3 * s' ^ 2 + u' ^ 2 - 4 * u ^ 2) := by
    ring
  rw [hD]
  exact mul_ne_zero (mul_ne_zero h48 (pow_ne_zero 2 (sub_ne_zero.2 h1)))
    (sub_ne_zero.2 (Ne.symm h2))

example := squarefree_quadCyclePoly (p := 5) (by decide) (by decide) (u := 1) (u' := 0) (s' := 0)
  (by decide) (by decide)

/-- Off the exceptional fibers `4 u² = u'²`, `u² = u'²` and `4 u² = 3 s'² + u'²`, the product
`q_y q_z` is a constant times a square only if `q_z` is a multiple of `q_y`. -/
lemma exists_quadCyclePoly_eq_C_mul (hp : p ≠ 2) (hp3 : p ≠ 3) {u u' s' u'' s'' c : ZMod p}
    {g : (ZMod p)[X]} (h1 : u ^ 2 ≠ u' ^ 2) (h2 : 4 * u ^ 2 ≠ 3 * s' ^ 2 + u' ^ 2)
    (h3 : 4 * u ^ 2 ≠ u' ^ 2) (h : quadCyclePoly u u' s' * quadCyclePoly u u'' s'' = C c * g ^ 2) :
    ∃ l, quadCyclePoly u u'' s'' = C l * quadCyclePoly u u' s' := by
  have hα : 12 * u ^ 2 - 3 * u' ^ 2 ≠ 0 := by
    rw [show 12 * u ^ 2 - 3 * u' ^ 2 = 3 * (4 * u ^ 2 - u' ^ 2) by ring]
    exact mul_ne_zero (three_ne_zero_of_ne hp3) (sub_ne_zero.2 h3)
  exact exists_eq_C_mul_of_mul_eq (squarefree_quadCyclePoly hp hp3 h1 h2)
    (natDegree_quadratic hα) natDegree_quadratic_le h

example := exists_quadCyclePoly_eq_C_mul (p := 5) (by decide) (by decide) (u := 1) (u' := 0)
  (s' := 0) (u'' := 0) (s'' := 0) (c := 1) (g := quadCyclePoly 1 0 0) (by decide) (by decide)
  (by decide) (by rw [map_one, one_mul, sq])

/-- For `u ≠ 0` and `4 u² ≠ u'²`, at most `2 p` points `z` have `q_z ∈ 𝔽_p q_y`: comparing the
coefficients of `s²` and `s` fixes `s''` once `u'' ≠ 0`. -/
lemma card_quadCyclePoly_mem_span_le (hp : p ≠ 2) (hp3 : p ≠ 3) {u u' s' : ZMod p} (hu : u ≠ 0)
    (h3 : 4 * u ^ 2 ≠ u' ^ 2) :
    #{z : ZMod p × ZMod p | ∃ l, quadCyclePoly u z.1 z.2 = C l * quadCyclePoly u u' s'} ≤
      2 * p := by
  set α := 12 * u ^ 2 - 3 * u' ^ 2
  set β := -(18 * u * u' * s')
  have hα : α ≠ 0 := by
    rw [show α = 3 * (4 * u ^ 2 - u' ^ 2) by ring]
    exact mul_ne_zero (three_ne_zero_of_ne hp3) (sub_ne_zero.2 h3)
  have h18 : (18 : ZMod p) ≠ 0 := by
    have := mul_ne_zero (two_ne_zero_of_ne hp) (pow_ne_zero 2 (three_ne_zero_of_ne hp3))
    norm_num at this
    exact this
  let σ : ZMod p → ZMod p := fun v => (12 * u ^ 2 - 3 * v ^ 2) * β / (-(18 * u * v) * α)
  calc _ ≤ #((univ.image fun t : ZMod p => ((0 : ZMod p), t)) ∪
        univ.image fun v : ZMod p => (v, σ v)) := by
        refine card_le_card fun z hz => ?_
        obtain ⟨l, hl⟩ := (mem_filter.1 hz).2
        have hc2 := congrArg (fun q => q.coeff 2) hl
        have hc1 := congrArg (fun q => q.coeff 1) hl
        simp only [quadCyclePoly, coeff_add, coeff_C_mul, coeff_X_pow, coeff_X, coeff_C] at hc2 hc1
        norm_num at hc2 hc1
        rcases eq_or_ne z.1 0 with h0 | h0
        · exact mem_union_left _ (mem_image.2 ⟨z.2, mem_univ _, Prod.ext h0.symm rfl⟩)
        · refine mem_union_right _ (mem_image.2 ⟨z.1, mem_univ _, Prod.ext rfl ?_⟩)
          have hden : -(18 * u * z.1) * α ≠ 0 :=
            mul_ne_zero (neg_ne_zero.2 (mul_ne_zero (mul_ne_zero h18 hu) h0)) hα
          simp only [σ]
          rw [div_eq_iff hden]
          linear_combination α * hc1 - (18 * u * u' * s') * hc2
    _ ≤ p + p := (card_union_le _ _).trans (add_le_add (card_image_le.trans (by simp))
        (card_image_le.trans (by simp)))
    _ = 2 * p := by ring

example := card_quadCyclePoly_mem_span_le (p := 5) (by decide) (by decide) (u := 1) (u' := 0)
  (s' := 0) (by decide) (by decide)

end Transformer.Grokking.FlatSpectrum
