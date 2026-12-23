module

public import Mathlib.Analysis.Complex.Norm
public import Mathlib.Tactic

/-!
# Roots of a real cubic outside the unit disk

Source: the criterion of Schur and Cohn. A pair of complex roots outside the disk makes the product
of `1 - zⱼ zₖ` over the pairs of roots of a real cubic nonpositive (`cubic_pair_nonpos`). For the
cubic of one coordinate of AdamW,

`(z - ρ) (z - β₁) (z - β₂) + z (a (z - β₂) - b (z - β₁))`

with `0 ≤ ρ ≤ 1`, `0 ≤ β₁ ≤ β₂ < 1` and `0 ≤ b ≤ a`, that product is at least
`(1 - ρ β₁) (1 - ρ β₂) (1 - β₁ β₂) > 0`. So its roots outside the disk are real
(`im_eq_zero_of_root`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

/-- A complex root outside the disk of a real cubic makes `∏ (1 - zⱼ zₖ)` nonpositive. -/
lemma cubic_pair_nonpos {square linear constant : ℝ} {root : ℂ} (outside : 1 ≤ ‖root‖)
    (imaginary : root.im ≠ 0)
    (vanishes : root ^ 3 + square * root ^ 2 + linear * root + constant = 0) :
    1 - linear + constant * square - constant ^ 2 ≤ 0 := by
  have real_part := congrArg Complex.re vanishes
  have imaginary_part := congrArg Complex.im vanishes
  simp only [pow_succ, pow_zero, one_mul, Complex.add_re, Complex.add_im, Complex.mul_re,
    Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.zero_re, Complex.zero_im]
    at real_part imaginary_part
  have size : 1 ≤ root.re ^ 2 + root.im ^ 2 := by
    have := one_le_pow₀ outside (n := 2)
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply] at this
    linarith
  set across := root.re
  set along := root.im
  have linear_eq : linear = along ^ 2 - 3 * across ^ 2 - 2 * square * across := by
    refine mul_left_cancel₀ imaginary ?_
    linear_combination imaginary_part
  have constant_eq : constant = (square + 2 * across) * (across ^ 2 + along ^ 2) := by
    rw [linear_eq] at real_part
    linear_combination real_part
  have factored : 1 - linear + constant * square - constant ^ 2 =
      (1 - (across ^ 2 + along ^ 2)) * ((1 + (square + 2 * across) * across) ^ 2 +
        ((square + 2 * across) * along) ^ 2) := by
    rw [constant_eq, linear_eq]
    ring
  rw [factored]
  exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)

variable {shrink beta1 beta2 fast slow : ℝ}

/-- The cubic of one coordinate has no root outside the disk that is not real. -/
lemma im_eq_zero_of_root (shrink_nonneg : 0 ≤ shrink) (shrink_le : shrink ≤ 1)
    (beta1_nonneg : 0 ≤ beta1) (order : beta1 ≤ beta2) (beta2_lt : beta2 < 1)
    (slow_nonneg : 0 ≤ slow) (slow_le : slow ≤ fast) {factor : ℂ} (outside : 1 ≤ ‖factor‖)
    (root : (factor - shrink) * (factor - beta1) * (factor - beta2) +
      factor * (fast * (factor - beta2) - slow * (factor - beta1)) = 0) : factor.im = 0 := by
  by_contra imaginary
  have bound := cubic_pair_nonpos (square := -(shrink + beta1 + beta2) + fast - slow)
    (linear := shrink * beta1 + shrink * beta2 + beta1 * beta2 - fast * beta2 + slow * beta1)
    (constant := -(shrink * beta1 * beta2)) outside imaginary (by
      push_cast
      linear_combination root)
  have beta2_nonneg := beta1_nonneg.trans order
  have first : 0 < 1 - shrink * beta1 := by nlinarith
  have second : 0 < 1 - shrink * beta2 := by nlinarith
  have third : 0 < 1 - beta1 * beta2 := by nlinarith
  have moments : slow * beta1 * (1 - shrink * beta2) ≤ fast * beta2 * (1 - shrink * beta1) := by
    have left : slow * beta1 ≤ fast * beta2 := by
      gcongr
      exact slow_nonneg.trans slow_le
    have right : 1 - shrink * beta2 ≤ 1 - shrink * beta1 := by nlinarith
    exact mul_le_mul left right second.le (mul_nonneg (slow_nonneg.trans slow_le) beta2_nonneg)
  have product := mul_pos (mul_pos first second) third
  nlinarith

/-! The witnesses: the cubic `z³ + 4 z` with the roots `0` and `±2 i`, and the root `1` of
`(z - 1) z²`. -/

example := cubic_pair_nonpos (square := 0) (linear := 4) (constant := 0) (root := 2 * Complex.I)
  (by simp) (by simp) (by
    push_cast
    linear_combination (8 * Complex.I) * Complex.I_sq)

example := im_eq_zero_of_root (shrink := 1) (beta1 := 0) (beta2 := 0) (fast := 0) (slow := 0)
  (factor := 1) zero_le_one le_rfl le_rfl le_rfl one_pos le_rfl le_rfl (by simp) (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
