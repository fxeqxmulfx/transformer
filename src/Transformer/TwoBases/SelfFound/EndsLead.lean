module

public import Transformer.Grokking.FlatSpectrum.GaussSums
public import Transformer.TwoBases.SelfFound.EndsSquares

/-!
# The lead of the right answer with the waves of the squares, and the size of the weight decay

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`).

* `norm_sum_squares_le`: away from `0` the `48` waves of the squares nearly cancel each other. Their
  sum is half of a Gauss sum less `1 / 2`.
* `lead_of_squares`: so with these waves the right answer leads by more than `1 / 3`, where the
  labels ask for `1`.
* `exists_root`, `pressure_le`, `cube_of_product`, `five_lt_cube`: the sizes and the bound on the
  weight decay in `exists_sharedNetwork_minimum`, in numbers.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- The waves of the squares are half of all waves and half of the Legendre symbols. -/
lemma sum_squares_eq (x : ZMod 97) : ∑ r : squares, waveAt r x =
    2⁻¹ * (gaussSum (1 : MulChar (ZMod 97) ℂ) (ZMod.stdAddChar.mulShift x) +
      gaussSum legendre (ZMod.stdAddChar.mulShift x)) := by
  have units (character : MulChar (ZMod 97) ℂ) :
      gaussSum character (ZMod.stdAddChar.mulShift x) =
        ∑ r : (ZMod 97)ˣ, character (r : ZMod 97) * waveAt r x := by
    have zero : ∀ y ∉ Set.range ((↑) : (ZMod 97)ˣ → ZMod 97),
        character y * ZMod.stdAddChar.mulShift x y = 0 := fun y outside => by
      rw [MulChar.map_nonunit character fun unit => outside ⟨unit.unit, unit.unit_spec⟩, zero_mul]
    rw [gaussSum]
    refine (Fintype.sum_of_injective _ Units.val_injective _ _ zero fun r => ?_).symm
    rw [waveAt_apply, AddChar.mulShift_apply, mul_comm x]
  have half (r : (ZMod 97)ˣ) : (if r ∈ squares then waveAt r x else 0) =
      2⁻¹ * ((1 : MulChar (ZMod 97) ℂ) (r : ZMod 97) * waveAt r x +
        legendre (r : ZMod 97) * waveAt r x) := by
    rw [MulChar.one_apply_coe]
    by_cases member : r ∈ squares
    · rw [ite_eq_left member, legendre_of_mem member]
      ring
    · rw [ite_eq_right member, (legendre_eq r).resolve_left fun one =>
        member ((mem_squares r).mpr one)]
      ring
  rw [units, units, ← sum_add_distrib, mul_sum, ← sum_congr rfl fun r _ => half r,
    sum_ite_mem, univ_inter]
  exact sum_coe_sort squares fun r => waveAt r x

/-- **The waves of the squares nearly cancel away from `0`.** -/
lemma norm_sum_squares_le {x : ZMod 97} (x_ne : x ≠ 0) :
    ‖∑ r : squares, waveAt r x‖ ≤ 11 / 2 := by
  have root : √((97 : ℕ) : ℝ) ≤ 10 := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
  have h := norm_add_le (gaussSum (1 : MulChar (ZMod 97) ℂ) (ZMod.stdAddChar.mulShift x))
    (gaussSum legendre (ZMod.stdAddChar.mulShift x))
  rw [norm_gaussSum_mulShift legendre_ne x_ne, gaussSum_one_mulShift x_ne, norm_neg,
    norm_one] at h
  rw [sum_squares_eq, gaussSum_one_mulShift x_ne, norm_mul, norm_inv, Complex.norm_ofNat]
  linarith

/-- **The right answer leads by more than a third** of what the labels ask for. -/
lemma lead_of_squares {size : ℝ} (large : 5 / 6 < size) {x : ZMod 97} (x_ne : x ≠ 0) :
    (((size / 97 : ℝ) : ℂ) * ∑ r : squares, waveAt r x).re + 1 / 3 <
      (((size / 97 : ℝ) : ℂ) * ∑ r : squares, waveAt r 0).re := by
  have other := (Complex.re_le_norm _).trans (norm_sum_squares_le x_ne)
  have own : (∑ r : squares, waveAt r 0).re = 48 := by
    simp only [AddChar.map_zero_eq_one, sum_const, card_univ, Fintype.card_coe, card_squares]
    norm_num
  rw [Complex.re_ofReal_mul, Complex.re_ofReal_mul, own]
  have := mul_le_mul_of_nonneg_left other (by linarith : 0 ≤ size / 97)
  linarith

/-- The sixth root of `97` times the number of waves. -/
lemma exists_root {count : ℝ} (count_pos : 0 < count) : ∃ root > 0, root ^ 6 = 97 * count :=
  ⟨(97 * count) ^ (1 / 6 : ℝ), by positivity, by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]; norm_num⟩

/-- The weight decay that the waves cost at their full size, from above. -/
lemma pressure_le {count root most : ℝ} (count_pos : 0 < count) (root_eq : root ^ 6 = 97 * count)
    (most_pos : 0 < most) (enough : 864 ^ 3 * 97 * count ^ 4 ≤ most ^ 6) :
    √(864 * count) * root ≤ most := by
  refine le_of_not_gt fun more =>
    absurd (pow_lt_pow_left₀ more most_pos.le (by norm_num : 6 ≠ 0)) ?_
  rw [mul_pow, root_eq, show √(864 * count) ^ 6 = (√(864 * count) ^ 2) ^ 3 by ring,
    Real.sq_sqrt (by positivity)]
  linarith

/-- What the sizes at rest say of the third powers. -/
lemma cube_of_product {count root depth first second : ℝ} (root_pos : 0 < root)
    (root_eq : root ^ 6 = 97 * count) (product : first * second = root * depth) :
    (first * second) ^ 3 = depth ^ 3 * √(97 * count) := by
  have root_cube : √(97 * count) = root ^ 3 := by
    rw [← root_eq, show root ^ 6 = (root ^ 3) ^ 2 by ring, Real.sqrt_sq (by positivity)]
  rw [product, root_cube]
  ring

lemma five_lt_cube {depth : ℝ} (deep : 942 / 1000 ≤ depth) : 5 < 6 * depth ^ 3 := by
  have := pow_le_pow_left₀ (by norm_num) deep 3
  norm_num at this
  linarith

/-- The waves at their full size, at the distance `1` from the right answer. -/
example := lead_of_squares (size := 1) (by norm_num) (one_ne_zero (α := ZMod 97))

end Transformer.TwoBases.SelfFound
