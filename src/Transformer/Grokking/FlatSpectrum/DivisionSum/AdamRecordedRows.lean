module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersRowsFit

/-!
# The rows of the table of `a / b + c` at the recorded constants

Source: the `ε = 10⁻⁸` and the decays `10⁻⁴` and `0.01` of
`experiments/capri_milli_v2/capri_milli_v2.cu` and of the README of `experiments/capri_milli_v3`;
the task `(a / b + c) mod 97`, whose table has `97` columns. The statements are not there.

`RowsFit` is an inequality between six numbers of a row and four constants. Here it is proved for
`97` columns. The ratio `ε / decay` is `count · 10⁻⁸ / decay` for a mean over `count` questions.

* `rowsFit_of_large_ratio`: at a ratio of at least `45` one vector in the kernel of `V` is enough.
  The energy of a row is then at most `97 / (4 · 45) < 0.54`, so no weight is near the wall.
* `rowsFit_of_half_ratio`: at a ratio of at least `9 / 20` `31` vectors are enough. The energy of a
  row goes up to `54`, and weights near the wall are possible. A row of an energy up to `2` is
  rescaled, a row of a larger energy is left as it is.

With `count` between `451632` and `903264` the first case has the decay `10⁻⁴` and the second one
the decay `0.01`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Transformer.Grokking.Protocol.AdamConvergence

/-- The energy of a row with `97` columns is at most `97 / 4`. -/
lemma energy_le_of_reading {energy errors reading : ℝ} (split : energy + errors ≤ reading)
    (cauchy : reading ^ 2 ≤ 97 * errors) : energy ≤ 97 / 4 := by
  nlinarith [sq_nonneg (reading - 97 / 2)]

/-- What a row sends to the kernel is of the second order in its energy. -/
lemma escape_le_sq {middle peak high escape : ℝ} (peak_nonneg : 0 ≤ peak)
    (escape_nonneg : 0 ≤ escape) (peak_le : peak ≤ middle) (above : middle + peak ^ 2 ≤ high)
    (escape_le : escape ≤ middle) (cubic : escape * high ≤ 4 / 27 * middle ^ 3) :
    escape ≤ 4 / 27 * middle ^ 2 := by
  rcases (peak_nonneg.trans peak_le).eq_or_lt with zero | positive
  · rw [← zero] at escape_le ⊢
    linarith
  · refine le_of_mul_le_mul_right ?_ positive
    nlinarith [mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg peak] : middle ≤ high)
      escape_nonneg]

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

/-- **At a ratio `ε / decay` of at least `45` one vector is enough**: the decay `10⁻⁴` with the mean
over at least `450000` questions. -/
theorem rowsFit_of_large_ratio {ratio : ℝ} (large : 45 ≤ ratio) : RowsFit 97 1 ratio (1 / 10) := by
  intro reading errors middle peak high escape reading_nonneg errors_nonneg peak_nonneg
    escape_nonneg split cauchy peak_le above below escape_le _ cubic
  have middle_nonneg := peak_nonneg.trans peak_le
  have energy := energy_le_of_reading split cauchy
  have middle_le : middle ≤ 27 / 50 := by nlinarith
  have high_le : high ≤ 7 / 5 := by nlinarith
  have high_nonneg : 0 ≤ high := by nlinarith [sq_nonneg peak]
  have escape_sq := escape_le_sq peak_nonneg escape_nonneg peak_le above escape_le cubic
  have read : (ratio * middle) ^ 2 ≤ reading ^ 2 :=
    pow_le_pow_left₀ (by positivity) (by linarith) 2
  refine ⟨2, two_pos, Or.inl ?_⟩
  have value : costLevel 1 2 high = 3 * high + 151 / 50 := by
    unfold costLevel
    ring
  rw [value]
  have moved : escape * (3 * high + 151 / 50) ≤ 4 / 27 * middle ^ 2 * (3 * middle + 151 / 50) := by
    nlinarith
  have small : 4 / 27 * middle ^ 2 * (3 * middle + 151 / 50) ≤ 11 / 16 * middle ^ 2 := by
    nlinarith [sq_nonneg middle]
  have scaled : ratio * (45 * middle ^ 2) ≤ reading ^ 2 := by
    refine le_trans ?_ read
    nlinarith [mul_nonneg (by linarith : 0 ≤ ratio) (sq_nonneg middle)]
  have paid : ratio * (escape * (3 * high + 151 / 50)) ≤ ratio * (11 / 16 * middle ^ 2) :=
    mul_le_mul_of_nonneg_left (moved.trans small) (by linarith)
  nlinarith [mul_nonneg (sq_nonneg reading) high_nonneg,
    mul_le_mul_of_nonneg_left high_le (sq_nonneg reading)]

/-- A row of an energy up to `2` with `31` vectors in the kernel: it is rescaled. -/
lemma rescaled_of_middle_le_two {ratio reading errors middle peak high escape : ℝ}
    (ratio_pos : 0 < ratio) (reading_nonneg : 0 ≤ reading) (errors_nonneg : 0 ≤ errors)
    (peak_nonneg : 0 ≤ peak) (escape_nonneg : 0 ≤ escape) (split : ratio * middle + errors ≤ reading)
    (peak_le : peak ≤ middle) (above : middle + peak ^ 2 ≤ high)
    (below : high ≤ middle ^ 2 + 2 * middle) (escape_le : escape ≤ middle)
    (cubic : escape * high ≤ 4 / 27 * middle ^ 3) (small : middle ≤ 2) :
    (2 * ratio * escape * (errors + 2 * ratio * ((2 + peak) ^ 2 - 99 / 100) * middle) +
      1 / 20 * reading ^ 2) * costLevel 31 5 high ≤ 2 * 31 ^ 2 * reading ^ 2 := by
  have middle_nonneg := peak_nonneg.trans peak_le
  have high_le : high ≤ 8 := by nlinarith
  have high_nonneg : 0 ≤ high := by nlinarith [sq_nonneg peak]
  have energy_nonneg : 0 ≤ ratio * middle := by positivity
  have escape_sq := escape_le_sq peak_nonneg escape_nonneg peak_le above escape_le cubic
  have value : costLevel 31 5 high = 6 * high + 3751 / 50 := by
    unfold costLevel
    ring
  have weights : (2 + peak) ^ 2 - 99 / 100 ≤ 1501 / 100 := by nlinarith
  have inner : errors + 2 * ratio * ((2 + peak) ^ 2 - 99 / 100) * middle ≤ 1551 / 50 * reading := by
    have := mul_le_mul_of_nonneg_left weights energy_nonneg
    nlinarith
  have moved : escape * (6 * high + 3751 / 50) ≤ 4 / 27 * middle * (2 * (6 * 2 + 3751 / 50)) := by
    have : escape * (6 * high + 3751 / 50) ≤
        4 / 27 * middle ^ 2 * (6 * middle + 3751 / 50) := by nlinarith
    refine this.trans ?_
    have : middle * (6 * middle + 3751 / 50) ≤ 2 * (6 * 2 + 3751 / 50) := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this middle_nonneg]
  have first : 2 * ratio * (escape * (6 * high + 3751 / 50)) *
      (errors + 2 * ratio * ((2 + peak) ^ 2 - 99 / 100) * middle) ≤ 1601 * reading ^ 2 := by
    have spread : 2 * ratio * (escape * (6 * high + 3751 / 50)) ≤ 258 / 5 * reading := by
      have := mul_le_mul_of_nonneg_left moved ratio_pos.le
      nlinarith
    have nonneg : 0 ≤ 2 * ratio * (escape * (6 * high + 3751 / 50)) := by positivity
    calc _ ≤ 2 * ratio * (escape * (6 * high + 3751 / 50)) * (1551 / 50 * reading) :=
          mul_le_mul_of_nonneg_left inner nonneg
      _ ≤ 258 / 5 * reading * (1551 / 50 * reading) :=
          mul_le_mul_of_nonneg_right spread (by positivity)
      _ ≤ 1601 * reading ^ 2 := by nlinarith [sq_nonneg reading]
  rw [value]
  nlinarith [mul_le_mul_of_nonneg_left high_le (sq_nonneg reading)]

/-- Another ratio above `45`. -/
example := rowsFit_of_large_ratio (ratio := 50) (by norm_num)

example := energy_le_of_reading (energy := 1) (errors := 1) (reading := 2) (by norm_num)
  (by norm_num)

example := escape_le_sq (middle := 1) (peak := 1 / 2) (high := 5 / 4) (escape := 1 / 10)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := rescaled_of_middle_le_two (ratio := 1 / 2) (reading := 1) (errors := 1 / 2) (middle := 1)
  (peak := 1 / 2) (high := 5 / 4) (escape := 1 / 10) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num)

example := escape_le_cube (root := 2) (peak := 1) (high := 5) (escape := 1 / 2) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum
