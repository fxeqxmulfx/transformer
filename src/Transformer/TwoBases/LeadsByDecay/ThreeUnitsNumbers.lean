module

public import Mathlib.Tactic

/-!
# An inequality between a cube and a square, for the three real units of a wave

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*; the networks of the
runs have real weights. This file is the arithmetic of `ThreeUnits`, which says that real units write a wave
as a function of `q - x - c` at no less than the price of three equal ones.

The two loudest units have the volumes `a³ ≥ 1` and `1`, and all others together the volume `τ`. For their
prices `a²`, `1` and `T` one has `τ ≤ T` and `τ² ≤ T³`. What the two loudest write together is at most `M`.
`three_mul_sq_le_cube` is the claim `3 (M + τ)² ≤ (a² + 1 + T)³`. It is an equality at `a = T = τ = 1` and
`M = 2`.

The cube is bounded from below by its tangents, `27 s (n - s)² ≤ 4 n³`, at a point `s` that is near `n / 3`.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

/-- The tangents of the power `3/2`. -/
lemma mul_sq_le_cube {point total : ℝ} (nonneg : 0 ≤ point) (le : point ≤ total) :
    27 * (point * (total - point) ^ 2) ≤ 4 * total ^ 3 := by
  nlinarith [mul_nonneg (sq_nonneg (total - 3 * point)) (show 0 ≤ 4 * total - 3 * point by linarith)]

/-- What has to be shown at the point `slope²` of the tangent. -/
lemma three_mul_sq_le_of_tangent {sum slope total : ℝ} (sum_nonneg : 0 ≤ sum)
    (le : slope ^ 2 ≤ total) (below : sum ≤ 3 / 2 * slope * (total - slope ^ 2)) :
    3 * sum ^ 2 ≤ total ^ 3 := by
  have square := pow_le_pow_left₀ sum_nonneg below 2
  linarith [mul_sq_le_cube (sq_nonneg slope) le]

variable {a tail rest top : ℝ}

/-- The bound on the two loudest units without the square root. -/
lemma top_le_of_sq_le (loud : 1 ≤ a ^ 3) {gap : ℝ}
    (bound : top ^ 2 ≤ (a ^ 3 + 1) ^ 2 - 3 * gap ^ 2 / a ^ 3) :
    top ≤ a ^ 3 + 1 - 3 * gap ^ 2 / (2 * a ^ 3 * (a ^ 3 + 1)) := by
  set cube := a ^ 3
  set less := 3 * gap ^ 2 / (2 * cube * (cube + 1)) with less_def
  have same : 3 * gap ^ 2 / cube = 2 * (cube + 1) * less := by
    rw [less_def]
    field_simp
  have small : less ≤ cube + 1 := by
    rw [same] at bound
    nlinarith [sq_nonneg top]
  refine le_of_sq_le_sq ?_ (sub_nonneg.mpr small)
  rw [same] at bound
  nlinarith [sq_nonneg less]

/-- How far three cubes are above the tangent, against the distances of the cubes. -/
lemma spread_le {e f : ℝ} (e_nonneg : 0 ≤ e) (e_le : e ≤ 1) (f_nonneg : 0 ≤ f) (f_le : f ≤ 1) :
    e ^ 2 + e * f + f ^ 2 + 5 / 9 * e ^ 3 - 5 / 9 * f ^ 3 + 1 / 3 * e ^ 2 * f - 1 / 3 * e * f ^ 2 ≤
      3 / 4 * ((1 + e) ^ 3 - (1 - f) ^ 3) ^ 2 := by
  have first : 3 * e ≤ (1 + e) ^ 3 - 1 := by nlinarith only [pow_nonneg e_nonneg 3, sq_nonneg e]
  have inner : 1 ≤ 3 - 3 * f + f ^ 2 := by nlinarith only [sq_nonneg (f - 1), f_le]
  have second : f ≤ f * (3 - 3 * f + f ^ 2) := le_mul_of_one_le_right f_nonneg inner
  have steep : 1 - 5 / 9 * f ≤ 3 / 4 * (3 - 3 * f + f ^ 2) ^ 2 := by
    nlinarith only [sq_nonneg (3 - 3 * f + f ^ 2 - 1), sq_nonneg (f - 13 / 10)]
  have lower : f ^ 2 - 5 / 9 * f ^ 3 ≤ 3 / 4 * (f * (3 - 3 * f + f ^ 2)) ^ 2 := by
    linarith only [mul_le_mul_of_nonneg_left steep (sq_nonneg f)]
  have mixed := mul_le_mul first second f_nonneg (by linarith)
  have squares := pow_le_pow_left₀ (by linarith) first 2
  have expand : ((1 + e) ^ 3 - (1 - f) ^ 3) ^ 2 = ((1 + e) ^ 3 - 1) ^ 2 +
      2 * (((1 + e) ^ 3 - 1) * (f * (3 - 3 * f + f ^ 2))) + (f * (3 - 3 * f + f ^ 2)) ^ 2 := by ring
  have product : 0 ≤ e * f := mul_nonneg e_nonneg f_nonneg
  have third : 0 ≤ e ^ 2 * (1 - e) := mul_nonneg (sq_nonneg e) (sub_nonneg.mpr e_le)
  have fourth : 0 ≤ e * f * (1 - e) := mul_nonneg product (sub_nonneg.mpr e_le)
  have fifth : 0 ≤ e * f * f := mul_nonneg product f_nonneg
  rw [expand]
  linarith only [lower, mixed, squares, product, third, fourth, fifth, sq_nonneg e]

/-- What the two loudest units lose, when the others pay less than the second. -/
lemma le_loss_of_small {c : ℝ} (first : 1 ≤ a) (c_nonneg : 0 ≤ c) (c_le : c ≤ 1)
    (closes : a ^ 3 ≤ 1 + c ^ 3) (tail_nonneg : 0 ≤ tail) (tail_le : tail ≤ c ^ 3) :
    3 / 4 * (a ^ 3 - c ^ 3) ^ 2 ≤
      3 * (a ^ 6 + 1 - a ^ 3 - tail ^ 2) ^ 2 / (2 * a ^ 3 * (a ^ 3 + 1)) := by
  have loud : 1 ≤ a ^ 3 := one_le_pow₀ first
  have cube_nonneg : 0 ≤ c ^ 3 := pow_nonneg c_nonneg 3
  have cube_le : c ^ 3 ≤ 1 := pow_le_one₀ c_nonneg c_le
  rw [show a ^ 6 = (a ^ 3) ^ 2 by ring]
  generalize a ^ 3 = large at *
  generalize c ^ 3 = small at *
  have wide : large * (large - small) ≤ large ^ 2 + 1 - large - tail ^ 2 := by
    have square := pow_le_pow_left₀ tail_nonneg tail_le 2
    nlinarith only [square, mul_nonneg (sub_nonneg.mpr cube_le) (sub_nonneg.mpr closes)]
  rw [le_div_iff₀ (by positivity)]
  have square := pow_le_pow_left₀ (mul_nonneg (by linarith) (by linarith)) wide 2
  nlinarith only [square, mul_nonneg (mul_nonneg (sq_nonneg (large - small))
    (show 0 ≤ large by linarith)) (sub_nonneg.mpr loud)]

/-- The case in which the other units pay less than the second. -/
lemma three_mul_sq_le_cube_of_small {c : ℝ} (first : 1 ≤ a) (c_nonneg : 0 ≤ c) (c_le : c ≤ 1)
    (closes : a ^ 3 ≤ 1 + c ^ 3) (top_nonneg : 0 ≤ top) (tail_nonneg : 0 ≤ tail) (tail_le : tail ≤ c ^ 3)
    (bound : top ^ 2 ≤ (a ^ 3 + 1) ^ 2 - 3 * (a ^ 6 + 1 - a ^ 3 - tail ^ 2) ^ 2 / a ^ 3) :
    3 * (top + tail) ^ 2 ≤ (a ^ 2 + 1 + c ^ 2) ^ 3 := by
  have top_le := top_le_of_sq_le (one_le_pow₀ first) bound
  have less := le_loss_of_small first c_nonneg c_le closes tail_nonneg tail_le
  have cube_le : c ^ 3 ≤ 1 := pow_le_one₀ c_nonneg c_le
  have a_le : a ≤ 2 := le_of_pow_le_pow_left₀ three_ne_zero (by norm_num) (by linarith)
  have spread := spread_le (e := a - 1) (f := 1 - c) (by linarith) (by linarith) (by linarith) (by linarith)
  rw [add_sub_cancel, sub_sub_cancel] at spread
  refine three_mul_sq_le_of_tangent (slope := (a + 1 + c) / 3) (by linarith) ?_ ?_
  · nlinarith only [sq_nonneg (a - 1), sq_nonneg (1 - c), sq_nonneg (a - c), sq_nonneg a, sq_nonneg c]
  · linarith only [top_le, less, tail_le, spread]

end Transformer.TwoBases.LeadsByDecay
