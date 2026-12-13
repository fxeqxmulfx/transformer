module

public import Transformer.Grokking.FlatSpectrum.ConeFourier
public import Transformer.Grokking.FlatSpectrum.QuadCycleEnergy

/-!
# The four-cycle discriminant of `a² + a b + b²` through the cone

Source: `review/flat_spectrum.md`, XS5 (added). With `u = b − d`, `s = b + d` and
`φ(b, d) = (3 u s, 3 s² + 4 u², u²)`, the four-cycle discriminant is a quadratic form of a
difference, `Δ(x, y) = Q(φ(y) − φ(x))` with `Q(w) = w₁² + w₂ w₃` (`quadCycleDisc_eq_cone`). The
Fourier transform of the cone `ξ₁² + 4 ξ₂ ξ₃ = 0` (`sum_cone_stdAddChar`) then writes the form of
the Legendre matrix `L(x, y) = η(Δ(x, y))` as a sum of squares minus the fibres of `φ`
(`mul_sum_quadCycleLegendre_eq`):

  `p ∑_{x, y} Φ(x) conj Φ(y) L(x, y) = ∑_{ξ₁² + 4 ξ₂ ξ₃ = 0} |∑_x Φ(x) ψ(−ξ · φ(x))|²
     − p² ∑_{φ(x) = φ(y)} Φ(x) conj Φ(y)`.

For `p ≠ 2, 3` the fibres of `φ` are `{x, −x}` (`eq_or_eq_neg_of_quadConeMap_eq`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycleCone : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- `φ(b, d) = (3 u s, 3 s² + 4 u², u²)` with `u = b − d`, `s = b + d`. -/
def quadConeMap (x : ZMod p × ZMod p) : ZMod p × ZMod p × ZMod p :=
  (3 * (x.1 - x.2) * (x.1 + x.2), 3 * (x.1 + x.2) ^ 2 + 4 * (x.1 - x.2) ^ 2, (x.1 - x.2) ^ 2)

/-- The four-cycle Legendre matrix `L(x, y) = η(Δ(x, y))`, generic or not. -/
noncomputable def quadCycleLegendre (x y : ZMod p × ZMod p) : ℂ :=
  (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
    (quadCycleDisc (x.1 - x.2) (x.1 + x.2) (y.1 - y.2) (y.1 + y.2))

/-- `Δ(x, y) = Q(φ(y) − φ(x))` with `Q(w) = w₁² + w₂ w₃`. -/
lemma quadCycleDisc_eq_cone (x y : ZMod p × ZMod p) :
    quadCycleDisc (x.1 - x.2) (x.1 + x.2) (y.1 - y.2) (y.1 + y.2) =
      (quadConeMap y - quadConeMap x).1 ^ 2 +
        (quadConeMap y - quadConeMap x).2.1 * (quadConeMap y - quadConeMap x).2.2 := by
  simp only [quadCycleDisc, quadConeMap, Prod.fst_sub, Prod.snd_sub]
  ring

example := quadCycleDisc_eq_cone (p := 2) 0 0

/-- `ξ · (a − b) = ξ · a − ξ · b`. -/
lemma coneDot_sub (ξ a b : ZMod p × ZMod p × ZMod p) :
    coneDot ξ (a - b) = coneDot ξ a - coneDot ξ b := by
  simp only [coneDot, Prod.fst_sub, Prod.snd_sub]
  ring

example := coneDot_sub (p := 2) 0 0 0

/-- `u'² = u²`, `s'² = s²` and `u' s' = u s` force `(u', s') = ±(u, s)` when `2 ≠ 0`. -/
lemma eq_and_eq_or_of_sq_eq (h2 : (2 : ZMod p) ≠ 0) {u s u' s' : ZMod p} (hu : u ^ 2 = u' ^ 2)
    (hs : s ^ 2 = s' ^ 2) (hus : u * s = u' * s') : (u' = u ∧ s' = s) ∨ (u' = -u ∧ s' = -s) := by
  have hzero {a b : ZMod p} (h : a * b = -(a * b)) : a = 0 ∨ b = 0 := by
    have : 2 * (a * b) = 0 := by linear_combination h
    exact mul_eq_zero.1 ((mul_eq_zero.1 this).resolve_left h2)
  rcases sq_eq_sq_iff_eq_or_eq_neg.1 hu with h1 | h1 <;>
    rcases sq_eq_sq_iff_eq_or_eq_neg.1 hs with h3 | h3
  · exact Or.inl ⟨h1.symm, h3.symm⟩
  · rcases hzero (a := u') (b := s') (by linear_combination -hus + u * h3 - s' * h1) with h | h
    · exact Or.inr ⟨by linear_combination 2 * h + h1, by linear_combination h3⟩
    · exact Or.inl ⟨by linear_combination -h1, by linear_combination 2 * h - h3⟩
  · rcases hzero (a := u') (b := s') (by linear_combination -hus + s * h1 - u' * h3) with h | h
    · exact Or.inl ⟨by linear_combination 2 * h - h1, by linear_combination -h3⟩
    · exact Or.inr ⟨by linear_combination h1, by linear_combination 2 * h + h3⟩
  · exact Or.inr ⟨by linear_combination h1, by linear_combination h3⟩

example := eq_and_eq_or_of_sq_eq (p := 3) (by decide) (u := 0) (s := 0) (u' := 0) (s' := 0) rfl
  rfl rfl

/-- **The fibres of `φ`** are `{x, −x}` for `p ≠ 2, 3`. -/
lemma eq_or_eq_neg_of_quadConeMap_eq (hp : p ≠ 2) (hp3 : p ≠ 3) {x y : ZMod p × ZMod p}
    (h : quadConeMap x = quadConeMap y) : y = x ∨ y = -x := by
  have h2 := two_ne_zero_of_ne hp
  have h3 := three_ne_zero_of_ne hp3
  simp only [quadConeMap, Prod.mk.injEq] at h
  obtain ⟨h1, hk, hu⟩ := h
  have hs : (x.1 + x.2) ^ 2 = (y.1 + y.2) ^ 2 := by
    have : 3 * ((x.1 + x.2) ^ 2 - (y.1 + y.2) ^ 2) = 0 := by linear_combination hk - 4 * hu
    exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_left h3)
  have hus : (x.1 - x.2) * (x.1 + x.2) = (y.1 - y.2) * (y.1 + y.2) := by
    have : 3 * ((x.1 - x.2) * (x.1 + x.2) - (y.1 - y.2) * (y.1 + y.2)) = 0 := by
      linear_combination h1
    exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_left h3)
  rcases eq_and_eq_or_of_sq_eq h2 hu hs hus with ⟨ha, hb⟩ | ⟨ha, hb⟩
  · refine Or.inl (Prod.ext (mul_left_cancel₀ h2 ?_) (mul_left_cancel₀ h2 ?_))
    · linear_combination ha + hb
    · linear_combination hb - ha
  · refine Or.inr (Prod.ext (mul_left_cancel₀ h2 ?_) (mul_left_cancel₀ h2 ?_))
    · simp only [Prod.fst_neg]
      linear_combination ha + hb
    · simp only [Prod.snd_neg]
      linear_combination hb - ha

example := eq_or_eq_neg_of_quadConeMap_eq (p := 5) (by decide) (by decide) (x := 0) (y := 0) rfl

/-- Each `x` shares its value of `φ` with at most two points. -/
lemma card_quadConeMap_eq_le (hp : p ≠ 2) (hp3 : p ≠ 3) (x : ZMod p × ZMod p) :
    #{y | quadConeMap x = quadConeMap y} ≤ 2 :=
  (card_le_card fun y hy => by
    simp only [mem_filter, mem_univ, true_and] at hy
    simpa using eq_or_eq_neg_of_quadConeMap_eq hp hp3 hy).trans card_le_two

example := card_quadConeMap_eq_le (p := 5) (by decide) (by decide) 0

/-- `|∑_x Φ(x) ψ(−ξ · φ(x))|² = ∑_{x, y} Φ(x) conj Φ(y) ψ(ξ · φ(y) − ξ · φ(x))`. -/
lemma norm_sq_sum_stdAddChar_coneDot (Φ : ZMod p × ZMod p → ℂ) (ξ : ZMod p × ZMod p × ZMod p) :
    ((‖∑ x, Φ x * ZMod.stdAddChar (-coneDot ξ (quadConeMap x))‖ ^ 2 : ℝ) : ℂ) =
      ∑ x, ∑ y, Φ x * star (Φ y) *
        ZMod.stdAddChar (coneDot ξ (quadConeMap y) - coneDot ξ (quadConeMap x)) := by
  rw [Complex.ofReal_pow, ← Complex.mul_conj', map_sum, sum_mul_sum]
  refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
  rw [map_mul, ← AddChar.map_neg_eq_conj, neg_neg, ← Complex.star_def, sub_eq_add_neg,
    AddChar.map_add_eq_mul]
  ring

example := norm_sq_sum_stdAddChar_coneDot (p := 2) 0 0

/-- **The cone form** of the four-cycle Legendre matrix: for `p` odd,
`p ∑_{x, y} Φ(x) conj Φ(y) L(x, y) = ∑_{ξ₁² + 4 ξ₂ ξ₃ = 0} |∑_x Φ(x) ψ(−ξ · φ(x))|²
− p² ∑_{φ(x) = φ(y)} Φ(x) conj Φ(y)`. -/
theorem mul_sum_quadCycleLegendre_eq (hp : p ≠ 2) (Φ : ZMod p × ZMod p → ℂ) :
    (p : ℂ) * ∑ x, ∑ y, Φ x * star (Φ y) * quadCycleLegendre x y =
      ∑ ξ with ξ.1 ^ 2 + 4 * ξ.2.1 * ξ.2.2 = 0,
          ((‖∑ x, Φ x * ZMod.stdAddChar (-coneDot ξ (quadConeMap x))‖ ^ 2 : ℝ) : ℂ) -
        (p : ℂ) ^ 2 *
          ∑ x, ∑ y, if quadConeMap x = quadConeMap y then Φ x * star (Φ y) else 0 := by
  set C := (univ : Finset (ZMod p × ZMod p × ZMod p)).filter
    fun ξ => ξ.1 ^ 2 + 4 * ξ.2.1 * ξ.2.2 = 0
  have hentry (x y : ZMod p × ZMod p) : (p : ℂ) * quadCycleLegendre x y =
      ∑ ξ ∈ C, ZMod.stdAddChar (coneDot ξ (quadConeMap y) - coneDot ξ (quadConeMap x)) -
        if quadConeMap x = quadConeMap y then (p : ℂ) ^ 2 else 0 := by
    have hw : quadConeMap y - quadConeMap x = 0 ↔ quadConeMap x = quadConeMap y := by
      rw [sub_eq_zero, eq_comm]
    have h := sum_cone_stdAddChar hp (quadConeMap y - quadConeMap x)
    simp only [coneDot_sub] at h
    rw [if_congr hw rfl rfl] at h
    rw [quadCycleLegendre, quadCycleDisc_eq_cone, h]
    ring
  calc (p : ℂ) * ∑ x, ∑ y, Φ x * star (Φ y) * quadCycleLegendre x y
      = ∑ x, ∑ y, (∑ ξ ∈ C, Φ x * star (Φ y) *
          ZMod.stdAddChar (coneDot ξ (quadConeMap y) - coneDot ξ (quadConeMap x)) -
          (p : ℂ) ^ 2 * if quadConeMap x = quadConeMap y then Φ x * star (Φ y) else 0) := by
        rw [mul_sum]
        refine sum_congr rfl fun x _ => ?_
        rw [mul_sum]
        refine sum_congr rfl fun y _ => ?_
        rw [mul_left_comm, hentry, mul_sub, mul_sum]
        split_ifs <;> ring
    _ = _ := by
        simp only [sum_sub_distrib, mul_sum]
        congr 1
        symm
        simp_rw [norm_sq_sum_stdAddChar_coneDot]
        rw [sum_comm]
        exact sum_congr rfl fun x _ => sum_comm

example := mul_sum_quadCycleLegendre_eq (p := 3) (by decide) 0

end Transformer.Grokking.FlatSpectrum
