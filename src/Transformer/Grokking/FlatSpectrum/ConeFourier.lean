module

public import Transformer.Grokking.FlatSpectrum.ConeSums

/-!
# The Fourier transform of the cone `ξ₁² + 4 ξ₂ ξ₃ = 0`

Source: `review/flat_spectrum.md`, XS5 (added). For `p` odd, `ψ` the standard additive character
of `𝔽_p` and `η` the Legendre symbol,

  `∑_{ξ₁² + 4 ξ₂ ξ₃ = 0} ψ(ξ · w) = p η(w₁² + w₂ w₃) + p² [w = 0]`   (`sum_cone_stdAddChar`).

Proof: `p [Q(ξ) = 0] = ∑_t ψ(t Q(ξ))`. The slice `t = 0` is `∑_ξ ψ(ξ · w) = p³ [w = 0]`. For
`t ≠ 0` the sum over `ξ₁` is a quadratic Gauss sum `ψ(−w₁² / 4t) η(t) G` and the sum over
`ξ₂, ξ₃` is `p ψ(−w₂ w₃ / 4t)`; the substitution `s = (4t)⁻¹` turns `∑_t η(t) ψ(−q / 4t)` into
`g(η, ψ_{−q}) = η(−q) G`, and `G² = η(−1) p`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

/-- The pairing `ξ · w = ξ₁ w₁ + ξ₂ w₂ + ξ₃ w₃` of `𝔽_p³`. -/
def coneDot (ξ w : ZMod p × ZMod p × ZMod p) : ZMod p :=
  ξ.1 * w.1 + ξ.2.1 * w.2.1 + ξ.2.2 * w.2.2

/-- `∑_ξ ψ(ξ · w) = p³ [w = 0]`. -/
lemma sum_stdAddChar_coneDot (w : ZMod p × ZMod p × ZMod p) :
    ∑ ξ, ZMod.stdAddChar (coneDot ξ w) = if w = 0 then (p : ℂ) ^ 3 else 0 := by
  have h1 (c : ZMod p) :
      ∑ x : ZMod p, ZMod.stdAddChar (x * c) = if c = 0 then (p : ℂ) else 0 := by
    rw [AddChar.sum_mulShift _ (ZMod.isPrimitive_stdAddChar p), ZMod.card, Nat.cast_ite,
      Nat.cast_zero]
  calc ∑ ξ, ZMod.stdAddChar (coneDot ξ w)
      = ∑ a : ZMod p, ∑ b : ZMod p, ∑ c : ZMod p, ZMod.stdAddChar (a * w.1) *
          (ZMod.stdAddChar (b * w.2.1) * ZMod.stdAddChar (c * w.2.2)) := by
        simp only [Fintype.sum_prod_type, coneDot, AddChar.map_add_eq_mul, mul_assoc]
    _ = (∑ a : ZMod p, ZMod.stdAddChar (a * w.1)) *
          ((∑ b : ZMod p, ZMod.stdAddChar (b * w.2.1)) *
            ∑ c : ZMod p, ZMod.stdAddChar (c * w.2.2)) := by
        rw [sum_mul_sum, sum_mul_sum]
        simp only [mul_sum]
    _ = _ := by
        rw [h1, h1, h1]
        by_cases ha : w.1 = 0 <;> by_cases hb : w.2.1 = 0 <;> by_cases hc : w.2.2 = 0 <;>
          simp [ha, hb, hc, Prod.ext_iff, pow_three]

example := sum_stdAddChar_coneDot (p := 2) 0

/-- `η(s ((2 s)⁻¹)²) = η(s)`, the form in which `η((4s)⁻¹) = η(s)` is used. -/
lemma legendre_inv_four_mul (hp : p ≠ 2) (s : ZMod p) :
    (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (4⁻¹ * s⁻¹) =
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) s := by
  have h2 : (2 : ZMod p) ≠ 0 := Ring.two_ne_zero (by rwa [ZMod.ringChar_zmod_n])
  have h4 : (4 : ZMod p) ≠ 0 := by
    rw [show (4 : ZMod p) = 2 * 2 by norm_num]
    exact mul_ne_zero h2 h2
  by_cases hs : s = 0
  · simp [hs]
  · have h : (4⁻¹ * s⁻¹ : ZMod p) = s * (2⁻¹ * s⁻¹) ^ 2 := by
      field_simp
      ring
    rw [h, map_mul, MulChar.ringHomComp_apply _ _ ((2⁻¹ * s⁻¹) ^ 2),
      quadraticChar_sq_one' (mul_ne_zero (inv_ne_zero h2) (inv_ne_zero hs))]
    simp

example := legendre_inv_four_mul (p := 3) (by decide) 1

/-- The slice `t ≠ 0`: `∑_ξ ψ(t Q(ξ) + ξ · w) = p G η(t) ψ(−(w₁² + w₂ w₃) / 4t)`. -/
lemma sum_stdAddChar_cone_slice (hp : p ≠ 2) {t : ZMod p} (ht : t ≠ 0)
    (w : ZMod p × ZMod p × ZMod p) :
    ∑ ξ : ZMod p × ZMod p × ZMod p,
        ZMod.stdAddChar (t * (ξ.1 ^ 2 + 4 * ξ.2.1 * ξ.2.2) + coneDot ξ w) =
      p * gaussSum ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)) ZMod.stdAddChar *
        ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) t *
          ZMod.stdAddChar (-((w.1 ^ 2 + w.2.1 * w.2.2) / (4 * t)))) := by
  have h2 : (2 : ZMod p) ≠ 0 := Ring.two_ne_zero (by rwa [ZMod.ringChar_zmod_n])
  have h4t : 4 * t ≠ 0 := by
    refine mul_ne_zero ?_ ht
    rw [show (4 : ZMod p) = 2 * 2 by norm_num]
    exact mul_ne_zero h2 h2
  calc _ = (∑ a : ZMod p, ZMod.stdAddChar (t * a ^ 2 + w.1 * a)) *
        ∑ b : ZMod p, ∑ c : ZMod p, ZMod.stdAddChar (4 * t * b * c + w.2.1 * b + w.2.2 * c) := by
        rw [Fintype.sum_prod_type, sum_mul]
        refine sum_congr rfl fun a _ => ?_
        rw [Fintype.sum_prod_type, mul_sum]
        refine sum_congr rfl fun b _ => ?_
        rw [mul_sum]
        refine sum_congr rfl fun c _ => ?_
        rw [← AddChar.map_add_eq_mul, coneDot]
        congr 1
        ring
    _ = _ := by
        rw [sum_stdAddChar_quadratic hp ht, sum_stdAddChar_hyperbolic h4t,
          show -((w.1 ^ 2 + w.2.1 * w.2.2) / (4 * t)) =
            -(w.1 ^ 2 / (4 * t)) + -(w.2.1 * w.2.2 / (4 * t)) by ring,
          AddChar.map_add_eq_mul]
        ring

example := sum_stdAddChar_cone_slice (p := 3) (by decide) one_ne_zero 0

/-- `∑_t η(t) ψ(−q / 4t) = η(−q) G`, by `s = (4t)⁻¹`. -/
lemma sum_legendre_mul_stdAddChar_div (hp : p ≠ 2) (q : ZMod p) :
    ∑ t : ZMod p, (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) t *
        ZMod.stdAddChar (-(q / (4 * t))) =
      (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (-q) *
        gaussSum ((quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)) ZMod.stdAddChar := by
  have h2 : (2 : ZMod p) ≠ 0 := Ring.two_ne_zero (by rwa [ZMod.ringChar_zmod_n])
  have h4 : (4 : ZMod p) ≠ 0 := by
    rw [show (4 : ZMod p) = 2 * 2 by norm_num]
    exact mul_ne_zero h2 h2
  rw [← gaussSum_legendre_mulShift hp, gaussSum,
    ← ((Equiv.inv (ZMod p)).trans (Equiv.mulLeft₀ 4⁻¹ (inv_ne_zero h4))).sum_comp]
  refine sum_congr rfl fun s _ => ?_
  simp only [Equiv.trans_apply, Equiv.inv_apply, Equiv.mulLeft₀_apply, AddChar.mulShift_apply]
  rw [legendre_inv_four_mul hp]
  congr 2
  by_cases hs : s = 0
  · simp [hs]
  · field_simp

example := sum_legendre_mul_stdAddChar_div (p := 3) (by decide) 0

/-- **The Fourier transform of the cone**: for `p` odd,
`∑_{ξ₁² + 4 ξ₂ ξ₃ = 0} ψ(ξ · w) = p η(w₁² + w₂ w₃) + p² [w = 0]`. -/
theorem sum_cone_stdAddChar (hp : p ≠ 2) (w : ZMod p × ZMod p × ZMod p) :
    ∑ ξ with ξ.1 ^ 2 + 4 * ξ.2.1 * ξ.2.2 = 0, ZMod.stdAddChar (coneDot ξ w) =
      p * (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ) (w.1 ^ 2 + w.2.1 * w.2.2) +
        if w = 0 then (p : ℂ) ^ 2 else 0 := by
  set η := (quadraticChar (ZMod p)).ringHomComp (Int.castRingHom ℂ)
  set G := gaussSum η ZMod.stdAddChar with hG
  set q := w.1 ^ 2 + w.2.1 * w.2.2
  have hp0 : (p : ℂ) ≠ 0 := Nat.cast_ne_zero.2 (Fact.out : p.Prime).ne_zero
  have hGG : G * G = η (-1) * p := by
    rw [← pow_two, hG, gaussSum_sq (quadraticChar_ringHomComp_ne_one hp)
      ((quadraticChar_isQuadratic _).comp _) (ZMod.isPrimitive_stdAddChar p), ZMod.card]
  have hηq : η (-q) * η (-1) = η q := by rw [← map_mul, neg_mul_neg, mul_one]
  have hslice (t : ZMod p) : ∑ ξ : ZMod p × ZMod p × ZMod p,
      ZMod.stdAddChar (t * (ξ.1 ^ 2 + 4 * ξ.2.1 * ξ.2.2) + coneDot ξ w) =
        (if t = 0 then ∑ ξ, ZMod.stdAddChar (coneDot ξ w) else 0) +
          p * G * (η t * ZMod.stdAddChar (-(q / (4 * t)))) := by
    by_cases ht : t = 0
    · simp [ht, MulChar.map_zero η]
    · rw [ite_eq_right ht, zero_add, sum_stdAddChar_cone_slice hp ht]
  have hmain : (p : ℂ) * ∑ ξ with ξ.1 ^ 2 + 4 * ξ.2.1 * ξ.2.2 = 0,
      ZMod.stdAddChar (coneDot ξ w) =
        (if w = 0 then (p : ℂ) ^ 3 else 0) + p * G * (η (-q) * G) := by
    calc _ = ∑ ξ : ZMod p × ZMod p × ZMod p, ∑ t : ZMod p,
          ZMod.stdAddChar (t * (ξ.1 ^ 2 + 4 * ξ.2.1 * ξ.2.2) + coneDot ξ w) := by
          rw [sum_filter, mul_sum]
          refine sum_congr rfl fun ξ _ => ?_
          have h := AddChar.sum_mulShift (ξ.1 ^ 2 + 4 * ξ.2.1 * ξ.2.2)
            (ZMod.isPrimitive_stdAddChar p)
          rw [ZMod.card, Nat.cast_ite, Nat.cast_zero] at h
          simp_rw [AddChar.map_add_eq_mul]
          rw [← sum_mul, h]
          split_ifs <;> simp
      _ = ∑ t : ZMod p, ((if t = 0 then ∑ ξ, ZMod.stdAddChar (coneDot ξ w) else 0) +
          p * G * (η t * ZMod.stdAddChar (-(q / (4 * t))))) := by
          rw [sum_comm]
          exact sum_congr rfl fun t _ => hslice t
      _ = _ := by
          rw [sum_add_distrib, sum_ite_eq', ite_eq_left (mem_univ _), ← mul_sum,
            sum_legendre_mul_stdAddChar_div hp, sum_stdAddChar_coneDot]
  refine mul_left_cancel₀ hp0 ?_
  rw [hmain]
  split_ifs <;> linear_combination (p * η (-q)) * hGG + (p : ℂ) ^ 2 * hηq

example := sum_cone_stdAddChar (p := 3) (by decide) 0

end Transformer.Grokking.FlatSpectrum
