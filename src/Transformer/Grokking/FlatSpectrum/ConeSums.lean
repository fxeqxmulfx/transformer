module

public import Transformer.Grokking.FlatSpectrum.GaussSums

/-!
# Quadratic Gauss sums over the cone `ξ₁² + 4 ξ₂ ξ₃ = 0`

Source: `review/flat_spectrum.md`, XS5 (added). For `p` odd, `ψ` the standard additive character
of `𝔽_p`, `η` the Legendre symbol and `G = g(η, ψ)`:

* `∑_x ψ(t x²) = η(t) G` for `t ≠ 0` (`sum_stdAddChar_mul_sq`);
* `∑_x ψ(t x² + b x) = ψ(−b² / 4t) η(t) G` for `t ≠ 0` (`sum_stdAddChar_quadratic`);
* `∑_{y, z} ψ(c y z + a y + b z) = p ψ(−a b / c)` for `c ≠ 0` (`sum_stdAddChar_hyperbolic`).

Detecting the cone by `[Q(ξ) = 0] = p⁻¹ ∑_t ψ(t Q(ξ))` and using `G² = η(−1) p` gives the
Fourier transform of the cone (`sum_cone_stdAddChar`):

  `∑_{ξ₁² + 4 ξ₂ ξ₃ = 0} ψ(ξ · w) = p η(w₁² + w₂ w₃) + p² [w = 0]`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveConeSums : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- `η(t)² = 1` for `t ≠ 0`, with `η` the Legendre symbol in `ℂ`. -/
lemma legendre_mul_self {t : ZMod p} (ht : t ≠ 0) :
    (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) t *
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) t = 1 := by
  rw [← map_mul, MulChar.ringHomComp_apply, ← pow_two, quadraticChar_sq_one' ht]
  simp

example := legendre_mul_self (p := 5) one_ne_zero

/-- `g(η, ψ_r) = η(r) G` for every `r`, `p` odd. -/
lemma gaussSum_legendre_mulShift (hp : p ≠ 2) (r : ZMod p) :
    gaussSum ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ))
        (ZMod.stdAddChar.mulShift r) =
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) r *
        gaussSum ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)) ZMod.stdAddChar := by
  set η := (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
  by_cases hr : r = 0
  · rw [hr, gaussSum_mulShift_zero (quadraticChar_ringHomComp_ne_one hp), MulChar.map_zero,
      zero_mul]
  · rw [← gaussSum_mulShift η ZMod.stdAddChar (Units.mk0 r hr), Units.val_mk0, ← mul_assoc,
      legendre_mul_self hr, one_mul]

example := gaussSum_legendre_mulShift (p := 3) (by decide) 1

/-- `∑_x ψ(t x²) = η(t) G` for `t ≠ 0`: the square roots of `y` number `1 + η(y)`. -/
lemma sum_stdAddChar_mul_sq (hp : p ≠ 2) {t : ZMod p} (ht : t ≠ 0) :
    ∑ x : ZMod p, ZMod.stdAddChar (t * x ^ 2) =
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) t *
        gaussSum ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)) ZMod.stdAddChar := by
  have hc : ringChar (ZMod p) ≠ 2 := by rwa [ZMod.ringChar_zmod_n]
  have hroots (y : ZMod p) : ((#{x : ZMod p | x ^ 2 = y} : ℕ) : ℂ) =
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) y + 1 := by
    have h := quadraticChar_card_sqrts hc y
    rw [Set.toFinset_ofPred] at h
    rw [MulChar.ringHomComp_apply, eq_intCast, ← Int.cast_natCast, h]
    push_cast
    ring
  have hzero : ∑ y : ZMod p, ZMod.stdAddChar (t * y) = (0 : ℂ) := by
    simp_rw [mul_comm t]
    rw [AddChar.sum_mulShift _ (ZMod.isPrimitive_stdAddChar p)]
    simp [ht]
  calc ∑ x : ZMod p, ZMod.stdAddChar (t * x ^ 2)
      = ∑ y : ZMod p, ((#{x : ZMod p | x ^ 2 = y} : ℕ) : ℂ) * ZMod.stdAddChar (t * y) := by
        simp_rw [natCast_card_filter, sum_mul, ite_mul, one_mul, zero_mul]
        rw [sum_comm]
        exact sum_congr rfl fun x _ => by rw [sum_ite_eq, ite_eq_left (mem_univ _)]
    _ = gaussSum ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ))
          (ZMod.stdAddChar.mulShift t) := by
        simp_rw [hroots, add_mul, one_mul, sum_add_distrib, hzero, add_zero]
        exact sum_congr rfl fun y _ => by rw [AddChar.mulShift_apply]
    _ = _ := gaussSum_legendre_mulShift hp t

example := sum_stdAddChar_mul_sq (p := 3) (by decide) one_ne_zero

/-- Completing the square: `∑_x ψ(t x² + b x) = ψ(−b² / 4t) η(t) G` for `t ≠ 0`. -/
lemma sum_stdAddChar_quadratic (hp : p ≠ 2) {t : ZMod p} (ht : t ≠ 0) (b : ZMod p) :
    ∑ x : ZMod p, ZMod.stdAddChar (t * x ^ 2 + b * x) =
      ZMod.stdAddChar (-(b ^ 2 / (4 * t))) *
        ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) t *
          gaussSum ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ))
            ZMod.stdAddChar) := by
  have h2 : (2 : ZMod p) ≠ 0 := Ring.two_ne_zero (by rwa [ZMod.ringChar_zmod_n])
  have h4 : (4 : ZMod p) ≠ 0 := by
    rw [show (4 : ZMod p) = 2 * 2 by norm_num]
    exact mul_ne_zero h2 h2
  rw [← sum_stdAddChar_mul_sq hp ht, mul_sum,
    ← (Equiv.subRight (b / (2 * t))).sum_comp]
  refine sum_congr rfl fun z _ => ?_
  rw [Equiv.subRight_apply, ← AddChar.map_add_eq_mul]
  congr 1
  field_simp
  ring

example := sum_stdAddChar_quadratic (p := 3) (by decide) one_ne_zero 0

/-- `∑_{y, z} ψ(c y z + a y + b z) = p ψ(−a b / c)` for `c ≠ 0`. -/
lemma sum_stdAddChar_hyperbolic {c : ZMod p} (hc : c ≠ 0) (a b : ZMod p) :
    ∑ y : ZMod p, ∑ z : ZMod p, ZMod.stdAddChar (c * y * z + a * y + b * z) =
      (p : ℂ) * ZMod.stdAddChar (-(a * b / c)) := by
  have hz (y : ZMod p) : ∑ z : ZMod p, ZMod.stdAddChar (c * y * z + a * y + b * z) =
      ZMod.stdAddChar (a * y) * if c * y + b = 0 then (p : ℂ) else 0 := by
    have h := AddChar.sum_mulShift (c * y + b) (ZMod.isPrimitive_stdAddChar p)
    rw [ZMod.card, Nat.cast_ite, Nat.cast_zero] at h
    rw [← h, mul_sum]
    refine sum_congr rfl fun z _ => ?_
    rw [← AddChar.map_add_eq_mul]
    congr 1
    ring
  have hy (y : ZMod p) : c * y + b = 0 ↔ -(b / c) = y := by
    constructor <;> intro h
    · field_simp
      linear_combination -h
    · rw [← h]
      field_simp
      ring
  simp_rw [hz, mul_ite, mul_zero, hy, sum_ite_eq, ite_eq_left (mem_univ _), mul_comm (p : ℂ)]
  congr 2
  ring

example := sum_stdAddChar_hyperbolic (p := 3) one_ne_zero 0 0

end Transformer.Grokking.FlatSpectrum
