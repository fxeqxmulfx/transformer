module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# A polynomial below the change of a logarithm

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The square
of a place, with `seed` added, changes at an update by the factor `1 + change`. `leastRise` is a
polynomial of the fourth degree in the draw of the noise that is below
`log (1 + change) + 9 * near * (1 - 1 / (1 + change))`, however large the draw is.

* `leastRise_le_of_small`: when the draw takes at most a quarter from the square, by a parabola.
* `leastRise_le_of_large`: when it takes more, its fourth power pays.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

/-- The logarithm has at least this parabola below it from `-1 / 4` on. -/
lemma sub_sq_le_log {change : ℝ} (small : -(1 / 4) ≤ change) :
    change - 2 / 3 * change ^ 2 ≤ Real.log (1 + change) := by
  rcases le_total 0 change with positive | negative
  · refine le_trans ?_ (Real.le_log_one_add_of_nonneg positive)
    rw [le_div_iff₀ (by linarith)]
    nlinarith [mul_nonneg positive (sq_nonneg change), sq_nonneg change]
  · have size : |-change| < 1 := by rw [abs_of_nonneg (by linarith)]; linarith
    have series := (abs_le.1 (Real.abs_log_sub_add_sum_range_le size 3)).1
    rw [abs_of_nonneg (by linarith : 0 ≤ -change)] at series
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, sub_neg_eq_add] at series
    have last : (-change) ^ (3 + 1) / (1 + change) ≤ change ^ 2 * (1 / 6 + change / 3) := by
      rw [div_le_iff₀ (by linarith)]
      nlinarith [mul_nonneg (sq_nonneg change) (mul_nonneg (by linarith : 0 ≤ 1 / 4 + change)
        (by linarith : 0 ≤ 1 - change))]
    norm_num at series
    nlinarith

section Core

variable {near first second moved cross draw : ℝ}

/-- The polynomial that an update adds to the potential at least, in the shares of the new square:
`cross` is the part of first degree in the draw, `first` the growth, and `second * draw ^ 2` the
square of the kick. `near` is the share of `seed` in the old square. -/
noncomputable def leastRise (near first second moved cross draw : ℝ) : ℝ :=
  (1 + 9 * near) * first - 2 / 3 * (1 + 18 * near) * (22 * first ^ 2) + (1 + 9 * near) * cross +
    ((1 + 9 * near) * second - 2 / 3 * (1 + 18 * near) * (22 / 5 * moved)) * draw ^ 2 -
      (2 / 3 * (1 + 18 * near) * (22 * second ^ 2) +
        4096 * ((1 - near) * (1 / near + 9)) * moved ^ 2) * draw ^ 4

/-- A draw that takes at most a quarter of the square. -/
lemma leastRise_le_of_small (near_pos : 0 < near) (near_le : near ≤ 1)
    (cross_sq : cross ^ 2 = 4 * moved * draw ^ 2)
    (small : -(1 / 4) ≤ cross + (first + second * draw ^ 2)) :
    leastRise near first second moved cross draw ≤
      Real.log (1 + (cross + (first + second * draw ^ 2))) +
        9 * near * (1 - 1 / (1 + (cross + (first + second * draw ^ 2)))) := by
  have rest_sq : (first + second * draw ^ 2) ^ 2 ≤ 2 * first ^ 2 + 2 * second ^ 2 * draw ^ 4 := by
    nlinarith [sq_nonneg (first - second * draw ^ 2)]
  have squares : (cross + (first + second * draw ^ 2)) ^ 2 ≤
      11 / 10 * cross ^ 2 + 11 * (first + second * draw ^ 2) ^ 2 := by
    nlinarith [sq_nonneg (cross - 10 * (first + second * draw ^ 2))]
  have logarithm := sub_sq_le_log small
  have rest_eq : (1 + 9 * near) * (cross + (first + second * draw ^ 2)) = (1 + 9 * near) * first +
      (1 + 9 * near) * cross + (1 + 9 * near) * second * draw ^ 2 := by ring
  generalize cross + (first + second * draw ^ 2) = change at *
  have share : change - 4 / 3 * change ^ 2 ≤ 1 - 1 / (1 + change) := by
    have positive : 0 < 1 + change := by linarith
    rw [← sub_nonneg]
    have form : 1 - 1 / (1 + change) - (change - 4 / 3 * change ^ 2) =
        change ^ 2 * (1 + 4 * change) / (3 * (1 + change)) := by
      field_simp
      ring
    rw [form]
    exact div_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) (by linarith)
  have weighted := mul_le_mul_of_nonneg_left share (by positivity : 0 ≤ 9 * near)
  have total : change ^ 2 ≤ 22 / 5 * moved * draw ^ 2 + 22 * first ^ 2 +
      22 * second ^ 2 * draw ^ 4 := by
    rw [cross_sq] at squares
    linarith
  have scaled := mul_le_mul_of_nonneg_left total (by positivity : 0 ≤ 2 / 3 * (1 + 18 * near))
  have rare : 0 ≤ 4096 * ((1 - near) * (1 / near + 9)) * moved ^ 2 * draw ^ 4 :=
    mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) (mul_nonneg (by linarith) (by positivity)))
      (sq_nonneg _)) (by positivity)
  rw [leastRise]
  linarith

/-- A draw that takes more than a quarter. Then its fourth power pays for the loss. -/
lemma leastRise_le_of_large (near_pos : 0 < near) (first_nonneg : 0 ≤ first)
    (second_nonneg : 0 ≤ second) (moved_nonneg : 0 ≤ moved)
    (cross_sq : cross ^ 2 = 4 * moved * draw ^ 2)
    (least : near ≤ 1 + (cross + (first + second * draw ^ 2)))
    (large : cross + (first + second * draw ^ 2) < -(1 / 4)) :
    leastRise near first second moved cross draw ≤
      Real.log (1 + (cross + (first + second * draw ^ 2))) +
        9 * near * (1 - 1 / (1 + (cross + (first + second * draw ^ 2)))) := by
  have below : cross < -(1 / 4) := by
    have := mul_nonneg second_nonneg (sq_nonneg draw)
    linarith
  have fourth : 1 ≤ 4096 * moved ^ 2 * draw ^ 4 := by
    have square : 1 / 16 ≤ 4 * moved * draw ^ 2 := by
      rw [← cross_sq]
      nlinarith
    calc (1 : ℝ) = 256 * (1 / 16) ^ 2 := by norm_num
      _ ≤ 256 * (4 * moved * draw ^ 2) ^ 2 := by gcongr
      _ = _ := by ring
  have rest_eq : (1 + 9 * near) * (cross + (first + second * draw ^ 2)) = (1 + 9 * near) * first +
      (1 + 9 * near) * cross + (1 + 9 * near) * second * draw ^ 2 := by ring
  generalize cross + (first + second * draw ^ 2) = change at *
  have inverse : 1 / (1 + change) ≤ 1 / near := one_div_le_one_div_of_le near_pos least
  have logarithm := Real.one_sub_inv_le_log_of_pos (near_pos.trans_le least)
  rw [← one_div] at logarithm
  have weighted := mul_le_mul_of_nonneg_left inverse (by positivity : 0 ≤ 9 * near)
  have cancel : 9 * near * (1 / near) = 9 := by field_simp
  have loss_form : (1 - near) * (1 / near + 9) = 1 / near + 8 - 9 * near := by
    field_simp
    ring
  have taken := mul_le_mul_of_nonneg_left fourth
    (mul_nonneg (by linarith) (by positivity) : 0 ≤ (1 - near) * (1 / near + 9))
  have parabola : 0 ≤ 2 / 3 * (1 + 18 * near) * (22 * first ^ 2 + 22 / 5 * moved * draw ^ 2 +
      22 * second ^ 2 * draw ^ 4) := by positivity
  have drop : (1 + 9 * near) * change ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
  rw [leastRise]
  linarith

end Core

end Transformer.TwoBases.AdaptiveStandstill
