module

public import Mathlib.NumberTheory.LegendreSymbol.QuadraticChar.Basic

/-!
# The four-cycles of `a² + a b + b²`: `N = 1 + η(Δ)`

Source: `review/flat_spectrum.md`, XS5 (added). The readout-free bound for
`f(a, b) = a² + a b + b²` weighs each `(b, d, b', d')` by the number of four-cycles

  `N = #{(a, a') | f(a, b) = f(a', b'), f(a, d) = f(a', d')}`.

In the coordinates `u = b − d`, `s = b + d`, `u' = b' − d'`, `s' = b' + d'` and with
`Y = 4 a + s`, `Y' = 4 a' + s'`, the two equations are the hyperbola `Y² − Y'² = k` and the line
`u Y − u' Y' = m`, where `k = 3 s'² + 4 u'² − 3 s² − 4 u²` and `m = 3 (u' s' − u s)`. For
`u² ≠ u'²` their common points are in bijection with the roots of `w² = Δ`,
`w = (u + u') (Y − Y') − m`, `Δ = m² − k (u² − u'²)`, so `N = 1 + η(Δ)` with `η` the Legendre
symbol. For `u' = ±u ≠ 0` and `(b', d') ≠ ±(b, d)` the line meets the hyperbola at most once,
and always `N ≤ 2 p`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

/-- The four-cycle count of `a² + a b + b²`:
`#{(a, a') | f(a, b) = f(a', b'), f(a, d) = f(a', d')}`. -/
def quadCycles (b d b' d' : ZMod p) : ℕ :=
  #{x : ZMod p × ZMod p | x.1 ^ 2 + x.1 * b + b ^ 2 = x.2 ^ 2 + x.2 * b' + b' ^ 2 ∧
    x.1 ^ 2 + x.1 * d + d ^ 2 = x.2 ^ 2 + x.2 * d' + d' ^ 2}

/-- The four-cycle discriminant `Δ = m² − k (u² − u'²)` with `m = 3 (u' s' − u s)` and
`k = 3 s'² + 4 u'² − 3 s² − 4 u²`. -/
def quadCycleDisc (u s u' s' : ZMod p) : ZMod p :=
  (3 * (u' * s' - u * s)) ^ 2 -
    (3 * s' ^ 2 + 4 * u' ^ 2 - 3 * s ^ 2 - 4 * u ^ 2) * (u ^ 2 - u' ^ 2)

lemma two_ne_zero_of_ne (hp : p ≠ 2) : (2 : ZMod p) ≠ 0 :=
  Ring.two_ne_zero (by rwa [ZMod.ringChar_zmod_n])

example := two_ne_zero_of_ne (p := 3) (by decide)

lemma three_ne_zero_of_ne (hp3 : p ≠ 3) : (3 : ZMod p) ≠ 0 := by
  intro h0
  have h : ((3 : ℕ) : ZMod p) = 0 := by exact_mod_cast h0
  rw [ZMod.natCast_eq_zero_iff] at h
  exact hp3 ((Nat.prime_dvd_prime_iff_eq Fact.out Nat.prime_three).1 h)

example := three_ne_zero_of_ne (p := 2) (by decide)

/-- The four-cycle equations are the hyperbola `Y² − Y'² = k` and the line `u Y − u' Y' = m`. -/
lemma quad_cycle_iff (hp : p ≠ 2) (a a' b d b' d' : ZMod p) :
    (a ^ 2 + a * b + b ^ 2 = a' ^ 2 + a' * b' + b' ^ 2 ∧
      a ^ 2 + a * d + d ^ 2 = a' ^ 2 + a' * d' + d' ^ 2) ↔
    ((4 * a + (b + d)) ^ 2 - (4 * a' + (b' + d')) ^ 2 =
        3 * (b' + d') ^ 2 + 4 * (b' - d') ^ 2 - 3 * (b + d) ^ 2 - 4 * (b - d) ^ 2 ∧
      (b - d) * (4 * a + (b + d)) - (b' - d') * (4 * a' + (b' + d')) =
        3 * ((b' - d') * (b' + d') - (b - d) * (b + d))) := by
  have h16 : (16 : ZMod p) ≠ 0 := by
    have := pow_ne_zero 4 (two_ne_zero_of_ne hp)
    norm_num at this
    exact this
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨by linear_combination 8 * h1 + 8 * h2, by linear_combination 4 * h1 - 4 * h2⟩
  · rintro ⟨hk, hm⟩
    exact ⟨mul_left_cancel₀ h16 (by linear_combination hk + 2 * hm),
      mul_left_cancel₀ h16 (by linear_combination hk - 2 * hm)⟩

example := quad_cycle_iff (p := 3) (by decide) 0 0 0 0 0 0

/-- For `u² ≠ u'²` the hyperbola `Y² − Y'² = k` meets the line `u Y − u' Y' = m`, with
`Y = 4 a + s` and `Y' = 4 a' + s'`, in as many points as `w² = m² − k (u² − u'²)` has roots:
`w = (u + u') (Y − Y') − m`. -/
lemma card_hyperbola_line (hp : p ≠ 2) {u u' : ZMod p} (h : u ^ 2 ≠ u' ^ 2) (s s' k m : ZMod p) :
    #{x : ZMod p × ZMod p | (4 * x.1 + s) ^ 2 - (4 * x.2 + s') ^ 2 = k ∧
        u * (4 * x.1 + s) - u' * (4 * x.2 + s') = m} =
      #{w : ZMod p | w ^ 2 = m ^ 2 - k * (u ^ 2 - u' ^ 2)} := by
  have hplus : u + u' ≠ 0 := fun h0 => h (by linear_combination (u - u') * h0)
  have hminus : u - u' ≠ 0 := fun h0 => h (by linear_combination (u + u') * h0)
  have h2 := two_ne_zero_of_ne hp
  have h8 : (8 : ZMod p) ≠ 0 := by
    have := pow_ne_zero 3 h2
    norm_num at this
    exact this
  refine card_nbij' (fun x => (u + u') * (4 * x.1 - 4 * x.2 + s - s') - m)
    (fun w => (((m - w) / (u - u') + (w + m) / (u + u') - 2 * s) / 8,
      ((m - w) / (u - u') - (w + m) / (u + u') - 2 * s') / 8)) ?_ ?_ ?_ ?_
  · intro x hx
    simp only [coe_filter, mem_univ, true_and, Set.mem_ofPred_eq] at hx ⊢
    obtain ⟨hk, hm⟩ := hx
    linear_combination (-(u ^ 2 - u' ^ 2)) * hk +
      (2 * (u + u') * (4 * x.1 + s - (4 * x.2 + s'))) * hm
  · intro w hw
    simp only [coe_filter, mem_univ, true_and, Set.mem_ofPred_eq] at hw ⊢
    have hY (x y : ZMod p) : 4 * ((x + y - 2 * s) / 8) + s = (x + y) / 2 := by
      field_simp
      ring
    have hY' (x y : ZMod p) : 4 * ((x - y - 2 * s') / 8) + s' = (x - y) / 2 := by
      field_simp
      ring
    rw [hY, hY']
    have hS : (u - u') * ((m - w) / (u - u')) = m - w := mul_div_cancel₀ _ hminus
    have ht : (u + u') * ((w + m) / (u + u')) = w + m := mul_div_cancel₀ _ hplus
    generalize (m - w) / (u - u') = S at hS ⊢
    generalize (w + m) / (u + u') = t at ht ⊢
    have hSt : S * t = k := mul_left_cancel₀ (sub_ne_zero.2 h)
      (by linear_combination (-1) * hw + (u + u') * t * hS + (m - w) * ht)
    constructor
    · rw [← hSt]
      field_simp
      ring
    · field_simp
      linear_combination hS + ht
  · intro x hx
    simp only [coe_filter, mem_univ, true_and, Set.mem_ofPred_eq] at hx
    obtain ⟨-, hm⟩ := hx
    have ht : ((u + u') * (4 * x.1 - 4 * x.2 + s - s') - m + m) / (u + u') =
        4 * x.1 - 4 * x.2 + s - s' := by
      rw [div_eq_iff hplus]
      ring
    have hS : (m - ((u + u') * (4 * x.1 - 4 * x.2 + s - s') - m)) / (u - u') =
        4 * x.1 + s + (4 * x.2 + s') := by
      rw [div_eq_iff hminus]
      linear_combination (-2) * hm
    simp only [ht, hS]
    ext <;> field_simp <;> ring
  · intro w _
    simp only
    field_simp
    ring

example := card_hyperbola_line (p := 3) (by decide) (u := 1) (u' := 0) (by decide) 0 0 0 0

/-- **The four-cycles of `a² + a b + b²`** (`review/flat_spectrum.md`, XS5): for `p` odd and
`(b − d)² ≠ (b' − d')²`, `N = 1 + η(Δ)` with `Δ = quadCycleDisc (b − d) (b + d) (b' − d') (b' + d')`
and `η` the Legendre symbol. -/
theorem quadCycles_eq (hp : p ≠ 2) {b d b' d' : ZMod p} (h : (b - d) ^ 2 ≠ (b' - d') ^ 2) :
    (quadCycles b d b' d' : ℤ) =
      1 + quadraticChar (ZMod p) (quadCycleDisc (b - d) (b + d) (b' - d') (b' + d')) := by
  rw [add_comm, ← quadraticChar_card_sqrts (by rwa [ZMod.ringChar_zmod_n]), Set.toFinset_ofPred,
    quadCycles, filter_congr fun x _ => quad_cycle_iff hp x.1 x.2 b d b' d',
    card_hyperbola_line hp h]
  rfl

example := quadCycles_eq (p := 3) (by decide) (b := 1) (d := 0) (b' := 0) (d' := 0) (by decide)

end Transformer.Grokking.FlatSpectrum
