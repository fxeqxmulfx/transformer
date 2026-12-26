module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamRecordedRows

/-!
# Rows of a large energy at the decay `0.01`

Source: the `ε = 10⁻⁸` of `experiments/capri_milli_v2/capri_milli_v2.cu` and the decay `0.01` of the
README of `experiments/capri_milli_v3`; the task `(a / b + c) mod 97`, whose table has `97` columns.
The statements are not there.

The second case of `RowsFit` at a ratio `ε / decay` of at least `9 / 20`: a row of an energy
`middle ≥ 2` with `31` vectors in the kernel of `V`. The row is left as it is. With `root² = middle`

* it sends at most `root³ / 8` to the kernel (`escape_le_cube`), and what this costs is at most
  `root³` times a polynomial of the third degree (`escape_mul_cost_le`);
* its reading `r` is above `ratio · middle`, because `r ≥ ratio · middle + r² / 97`, by a factor that
  grows to `2` where the energy ends (`reading_sq_ge`).

What remains is an inequality in `root` between `√2` and `7.35`, proved on three pieces.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Transformer.Grokking.Protocol.AdamConvergence

/-- `194` times the polynomial of `escape_mul_cost_le` is below the reading's side for roots up to
`4`. -/
lemma polynomial_le_low {root : ℝ} (lower : 1414 / 1000 ≤ root) (upper : root ≤ 4) :
    194 * (4 / 27 * root ^ 3 + 16 / 27 * root ^ 2 + 31 / 16 * root + 3131 / 400) ≤
      9 / 20 * root * (3844 - 9 / 2 * root ^ 2) * (1 + 9 / 970 * root ^ 2) := by
  have ends : 0 ≤ (root - 1414 / 1000) * (4 - root) :=
    mul_nonneg (by linarith) (by linarith)
  have cube : root ^ 3 ≤ 24 * root - 31 := by
    nlinarith [mul_nonneg ends (by linarith : 0 ≤ root + 5414 / 1000)]
  have square : root ^ 2 ≤ 5414 / 1000 * root - 5656 / 1000 := by nlinarith
  have fifth : root ^ 5 ≤ 16 * root ^ 3 := by
    nlinarith [mul_nonneg (pow_nonneg (by linarith : 0 ≤ root) 3)
      (by nlinarith : 0 ≤ 16 - root ^ 2)]
  nlinarith

/-- The same for roots between `4` and `5.9`. -/
lemma polynomial_le_middle {root : ℝ} (lower : 4 ≤ root) (upper : root ≤ 59 / 10) :
    194 * (4 / 27 * root ^ 3 + 16 / 27 * root ^ 2 + 31 / 16 * root + 3131 / 400) ≤
      9 / 20 * root * (3844 - 9 / 2 * root ^ 2) *
        (1 + 9 / 970 * root ^ 2 + 5 * (9 / 1940 * root ^ 2) ^ 2) := by
  obtain ⟨shift, rfl⟩ : ∃ shift, root = 5 + shift := ⟨root - 5, by ring⟩
  have ends : 0 ≤ (shift + 1) * (9 / 10 - shift) := mul_nonneg (by linarith) (by linarith)
  have square : shift ^ 2 ≤ 9 / 10 - shift / 10 := by linarith
  have square_le : shift ^ 2 ≤ 1 := by nlinarith
  have third : -shift ^ 2 ≤ shift ^ 3 := by
    nlinarith [mul_nonneg (sq_nonneg shift) (by linarith : 0 ≤ shift + 1)]
  have fourth := pow_nonneg (sq_nonneg shift) 2
  have fourth_le : (shift ^ 2) ^ 2 ≤ 1 := pow_le_one₀ (sq_nonneg shift) square_le
  have fifth : -1 ≤ shift ^ 5 := by nlinarith
  have sixth : shift ^ 6 ≤ 1 := by
    calc shift ^ 6 = (shift ^ 2) ^ 3 := by ring
      _ ≤ 1 := pow_le_one₀ (sq_nonneg shift) square_le
  have seventh : shift ^ 7 ≤ 1 := by nlinarith [pow_nonneg (sq_nonneg shift) 3]
  rw [← pow_mul] at fourth
  ring_nf at fourth ⊢
  linarith

/-- The same for roots between `5.9` and `7.35`, with the reading bounded by a tangent. -/
lemma polynomial_le_high {root : ℝ} (lower : 59 / 10 ≤ root) (upper : root ≤ 147 / 20) :
    194 * root ^ 3 * (4 / 27 * root ^ 3 + 16 / 27 * root ^ 2 + 31 / 16 * root + 3131 / 400) ≤
      9 / 20 * (3844 - 9 / 2 * root ^ 2) * (2 * root ^ 2 - 485 / 18) ^ 2 := by
  obtain ⟨shift, rfl⟩ : ∃ shift, root = 59 / 10 + shift := ⟨root - 59 / 10, by ring⟩
  have shift_nonneg : 0 ≤ shift := by linarith
  have shift_le : shift ≤ 29 / 20 := by linarith
  have third : shift ^ 3 ≤ 29 / 20 * shift ^ 2 := by
    nlinarith [mul_le_mul_of_nonneg_left shift_le (sq_nonneg shift)]
  have fourth : shift ^ 4 ≤ 29 / 20 * shift ^ 3 := by
    nlinarith [mul_le_mul_of_nonneg_left shift_le (pow_nonneg shift_nonneg 3)]
  have fifth : shift ^ 5 ≤ 29 / 20 * shift ^ 4 := by
    nlinarith [mul_le_mul_of_nonneg_left shift_le (pow_nonneg shift_nonneg 4)]
  have sixth : shift ^ 6 ≤ 29 / 20 * shift ^ 5 := by
    nlinarith [mul_le_mul_of_nonneg_left shift_le (pow_nonneg shift_nonneg 5)]
  have second := sq_nonneg shift
  ring_nf
  linarith

/-- What a row of the energy `root²` sends to the kernel is at most `root³ / 8`. -/
lemma escape_le_cube {root peak high escape : ℝ} (root_pos : 0 < root) (peak_nonneg : 0 ≤ peak)
    (escape_nonneg : 0 ≤ escape) (above : root ^ 2 + peak ^ 2 ≤ high)
    (quarter : escape * high ≤ (root ^ 2) ^ 2 * peak / 4) : escape ≤ root ^ 3 / 8 := by
  have cube_pos := pow_pos root_pos 3
  have square_pos := pow_pos root_pos 2
  rcases peak_nonneg.eq_or_lt with zero | positive
  · rw [← zero] at above quarter
    have : escape * root ^ 2 ≤ 0 := by nlinarith [mul_le_mul_of_nonneg_left above escape_nonneg]
    have : escape ≤ 0 := nonpos_of_mul_nonpos_left this square_pos
    linarith
  · refine le_of_mul_le_mul_right ?_ (mul_pos root_pos positive)
    have twice : 2 * (root * peak) ≤ high := by nlinarith [sq_nonneg (root - peak)]
    nlinarith [mul_le_mul_of_nonneg_left twice escape_nonneg]

/-- What a row sends to the kernel, times the cost of the frame at `share = 4 / root`. -/
lemma escape_mul_cost_le {root peak high escape : ℝ} (root_pos : 0 < root) (peak_nonneg : 0 ≤ peak)
    (escape_nonneg : 0 ≤ escape) (above : root ^ 2 + peak ^ 2 ≤ high)
    (quarter : escape * high ≤ (root ^ 2) ^ 2 * peak / 4)
    (cubic : escape * high ≤ 4 / 27 * (root ^ 2) ^ 3) :
    root * (escape * costLevel 31 (4 / root) high) ≤
      root ^ 4 * (4 / 27 * root ^ 3 + 16 / 27 * root ^ 2 + 31 / 16 * root + 3131 / 400) := by
  have value : root * (escape * costLevel 31 (4 / root) high) =
      (root + 4) * (escape * high) + (3131 / 50 * root + 31 / 2 * root ^ 2) * escape := by
    unfold costLevel
    field_simp
    ring
  rw [value]
  have first := mul_le_mul_of_nonneg_left cubic (by linarith : 0 ≤ root + 4)
  have second := mul_le_mul_of_nonneg_left
    (escape_le_cube root_pos peak_nonneg escape_nonneg above quarter)
    (by positivity : 0 ≤ 3131 / 50 * root + 31 / 2 * root ^ 2)
  refine (add_le_add first second).trans_eq ?_
  ring

/-- The cost of the frame at `share = 4 / root` is at most `90 root²`. -/
lemma cost_le_mul_sq {root high : ℝ} (lower : 1414 / 1000 ≤ root) (upper : root ≤ 147 / 20)
    (below : high ≤ (root ^ 2) ^ 2 + 2 * root ^ 2) :
    costLevel 31 (4 / root) high ≤ 90 * root ^ 2 := by
  have root_pos : 0 < root := by linarith
  refine le_of_mul_le_mul_left ?_ root_pos
  have value : root * costLevel 31 (4 / root) high =
      (root + 4) * high + (3131 / 50 * root + 31 / 2 * root ^ 2) := by
    unfold costLevel
    field_simp
    ring
  rw [value]
  have ends : 0 ≤ (root - 1414 / 1000) * (147 / 20 - root) :=
    mul_nonneg (by linarith) (by linarith)
  have quartic : root ^ 4 + 4 * root ^ 3 - 88 * root ^ 2 + 47 / 2 * root + 3131 / 50 ≤ 0 := by
    nlinarith [mul_nonneg ends (by positivity : 0 ≤ root ^ 2 + 12 * root + 7)]
  nlinarith [mul_le_mul_of_nonneg_left below (by linarith : 0 ≤ root + 4),
    mul_nonneg root_pos.le (neg_nonneg.2 quartic)]

/-- **The reading of a row grows faster than its energy**, because `r ≥ ratio · middle + r² / 97`:
three lower bounds, the last one the tangent where `r` is a quarter of `97`. -/
lemma reading_sq_ge {ratio reading errors middle : ℝ} (ratio_ge : 9 / 20 ≤ ratio)
    (middle_nonneg : 0 ≤ middle)
    (split : ratio * middle + errors ≤ reading) (cauchy : reading ^ 2 ≤ 97 * errors) :
    ratio ^ 2 * (middle ^ 2 * (1 + 9 / 970 * middle)) ≤ reading ^ 2 ∧
      ratio ^ 2 * (middle ^ 2 * (1 + 9 / 970 * middle + 5 * (9 / 1940 * middle) ^ 2)) ≤
        reading ^ 2 ∧
      (485 / 18 ≤ 2 * middle → ratio ^ 2 * (2 * middle - 485 / 18) ^ 2 ≤ reading ^ 2) := by
  have ratio_pos : 0 < ratio := by linarith
  set energy := ratio * middle with energy_def
  have energy_nonneg : 0 ≤ energy := by positivity
  set part := 9 / 1940 * middle with part_def
  have part_nonneg : 0 ≤ part := by positivity
  have part_le : part ≤ energy / 97 := by
    rw [part_def, energy_def]
    nlinarith
  have above : energy + reading ^ 2 / 97 ≤ reading := by linarith
  have start : energy ≤ reading := by linarith [sq_nonneg reading]
  have once : energy * (1 + part) ≤ reading := by
    have : energy ^ 2 ≤ reading ^ 2 := pow_le_pow_left₀ energy_nonneg start 2
    nlinarith [mul_le_mul_of_nonneg_left part_le energy_nonneg]
  have twice : energy * (1 + part * (1 + part) ^ 2) ≤ reading := by
    have square : (energy * (1 + part)) ^ 2 ≤ reading ^ 2 :=
      pow_le_pow_left₀ (by positivity) once 2
    nlinarith [mul_le_mul_of_nonneg_left part_le
      (by positivity : 0 ≤ energy * (1 + part) ^ 2)]
  have first : ratio ^ 2 * (middle ^ 2 * (1 + 9 / 970 * middle)) ≤ (energy * (1 + part)) ^ 2 := by
    have value : (energy * (1 + part)) ^ 2 - ratio ^ 2 * (middle ^ 2 * (1 + 9 / 970 * middle)) =
        (energy * part) ^ 2 := by
      rw [energy_def, part_def]
      ring
    linarith [sq_nonneg (energy * part)]
  have second : ratio ^ 2 * (middle ^ 2 * (1 + 9 / 970 * middle + 5 * part ^ 2)) ≤
      (energy * (1 + part * (1 + part) ^ 2)) ^ 2 := by
    have value : (energy * (1 + part * (1 + part) ^ 2)) ^ 2 -
        ratio ^ 2 * (middle ^ 2 * (1 + 9 / 970 * middle + 5 * part ^ 2)) =
          energy ^ 2 * (part ^ 3 * (6 + 6 * part + 4 * part ^ 2 + part ^ 3)) := by
      rw [energy_def, part_def]
      ring
    have : 0 ≤ energy ^ 2 * (part ^ 3 * (6 + 6 * part + 4 * part ^ 2 + part ^ 3)) := by positivity
    linarith
  refine ⟨first.trans (pow_le_pow_left₀ (by positivity) once 2),
    second.trans (pow_le_pow_left₀ (by positivity) twice 2), fun far => ?_⟩
  rw [← mul_pow]
  refine pow_le_pow_left₀ (mul_nonneg ratio_pos.le (by linarith)) ?_ 2
  nlinarith [sq_nonneg (reading - 97 / 4)]

/-- The energy `4` of a row, with the largest single energy `1` and the reading `3`. -/
example := escape_mul_cost_le (root := 2) (peak := 1) (high := 5) (escape := 1 / 2) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := cost_le_mul_sq (root := 2) (high := 5) (by norm_num) (by norm_num) (by norm_num)

example := reading_sq_ge (ratio := 1 / 2) (reading := 3) (errors := 1) (middle := 4) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum
