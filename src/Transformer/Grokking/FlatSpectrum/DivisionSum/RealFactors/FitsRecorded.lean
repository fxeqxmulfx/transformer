module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Fits

/-!
# The rows of a larger energy, and the inequality for all rows

Source: as in `Fits`. A row with an energy above `2` in the units of the penalty is taken as it is
(`plain_row_fits`), with one share of the cost up to the energy `10` and another above it. Together
with `corrected_row_fits` this proves `RealRowsFit` for `9312` pairs, `31` vectors of the kernel and
every ratio of at least `85` (`realRowsFit_of_ratio`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Transformer.Grokking.Protocol.AdamConvergence

/-- **A row of a larger energy is taken as it is.** Here `size` is the reading over the ratio. -/
lemma plain_row_fits {size middle high escape : ℝ} (middle_ge : 2 ≤ middle)
    (room : size ^ 2 ≤ 9312 / 85 * (size - middle))
    (tight : ∀ width : ℝ, 0 < width → 16 * width * escape ≤ middle * (middle + width ^ 2))
    (below : high ≤ middle ^ 2 + 2 * middle) (cubic : escape * high ≤ 4 / 27 * middle ^ 3) :
    (9312 / 85 * escape + 1 / 100 * size ^ 2) * (4 * high + 12493 / 150) ≤ 961 * size ^ 2 ∨
      (9312 / 85 * escape + 1 / 100 * size ^ 2) * (3 * high + 4681 / 50) ≤ 961 * size ^ 2 := by
  have middle_nonneg : 0 ≤ middle := by linarith
  have grown := sq_mul_le_of_room middle_nonneg room
  have middle_le : middle ≤ 137 / 5 := by nlinarith [sq_nonneg (size - 9312 / 170)]
  have size_sq : middle ^ 2 ≤ size ^ 2 := by
    nlinarith [pow_nonneg middle_nonneg 3, pow_nonneg middle_nonneg 4]
  rcases le_or_gt middle (7 / 2) with low | upper
  · left
    have escaped := tight (33 / 20) (by norm_num)
    have high_le : high ≤ 77 / 4 := by nlinarith
    have last : 1 / 100 * size ^ 2 * (4 * high + 12493 / 150) ≤ 161 / 100 * size ^ 2 := by
      nlinarith [mul_le_mul_of_nonneg_left high_le (sq_nonneg size)]
    have main : 9312 / 85 * escape * (4 * high + 12493 / 150) ≤ 959 * middle ^ 2 := by
      have : 9312 / 85 * escape * (4 * high + 12493 / 150) ≤ 9312 / 85 * (16 / 27 * middle ^ 3 +
          12493 / 150 * (middle * (middle + (33 / 20) ^ 2) / (132 / 5))) := by nlinarith
      refine this.trans ?_
      have quadratic : 9312 / 85 * (16 / 27 * middle ^ 2 + 12493 / 150 *
          ((middle + (33 / 20) ^ 2) / (132 / 5))) ≤ 959 * middle := by
        nlinarith [mul_nonneg (sub_nonneg.2 middle_ge) (sub_nonneg.2 low)]
      nlinarith [mul_le_mul_of_nonneg_left quadratic middle_nonneg]
    nlinarith
  rcases le_or_gt middle 10 with low | upper'
  · left
    have escaped := tight (12 / 5) (by norm_num)
    have high_le : high ≤ 120 := by nlinarith
    have last : 1 / 100 * size ^ 2 * (4 * high + 12493 / 150) ≤ 564 / 100 * size ^ 2 := by
      nlinarith [mul_le_mul_of_nonneg_left high_le (sq_nonneg size)]
    have main : 9312 / 85 * escape * (4 * high + 12493 / 150) ≤
        955 * (middle ^ 2 * (1 + 2 * (85 / 9312 * middle))) := by
      have : 9312 / 85 * escape * (4 * high + 12493 / 150) ≤ 9312 / 85 * (16 / 27 * middle ^ 3 +
          12493 / 150 * (middle * (middle + (12 / 5) ^ 2) / (192 / 5))) := by nlinarith
      refine this.trans ?_
      have quadratic : 9312 / 85 * (16 / 27 * middle ^ 2 + 12493 / 150 *
          ((middle + (12 / 5) ^ 2) / (192 / 5))) ≤
            955 * (middle * (1 + 2 * (85 / 9312 * middle))) := by
        nlinarith [mul_nonneg (sub_nonneg.2 upper.le) (sub_nonneg.2 low)]
      nlinarith [mul_le_mul_of_nonneg_left quadratic middle_nonneg]
    have : middle ^ 2 * (1 + 2 * (85 / 9312 * middle)) ≤ size ^ 2 := by
      nlinarith [sq_nonneg (middle * (85 / 9312 * middle))]
    nlinarith
  · right
    have escaped := tight 4 (by norm_num)
    have high_le : high ≤ 806 := by nlinarith
    have last : 1 / 100 * size ^ 2 * (3 * high + 4681 / 50) ≤ 2512 / 100 * size ^ 2 := by
      nlinarith [mul_le_mul_of_nonneg_left high_le (sq_nonneg size)]
    have main : 9312 / 85 * escape * (3 * high + 4681 / 50) ≤ 935 * (middle ^ 2 *
        (1 + 2 * (85 / 9312 * middle) + 5 * (85 / 9312 * middle) ^ 2)) := by
      have : 9312 / 85 * escape * (3 * high + 4681 / 50) ≤ 9312 / 85 * (4 / 9 * middle ^ 3 +
          4681 / 50 * (middle * (middle + 4 ^ 2) / 64)) := by nlinarith
      refine this.trans ?_
      have quadratic : 9312 / 85 * (4 / 9 * middle ^ 2 + 4681 / 50 * ((middle + 4 ^ 2) / 64)) ≤
          935 * (middle * (1 + 2 * (85 / 9312 * middle) + 5 * (85 / 9312 * middle) ^ 2)) := by
        nlinarith [mul_nonneg (sub_nonneg.2 upper'.le) (sub_nonneg.2 middle_le),
          mul_nonneg (mul_nonneg (sub_nonneg.2 upper'.le) (sub_nonneg.2 middle_le)) middle_nonneg]
      nlinarith [mul_le_mul_of_nonneg_left quadratic middle_nonneg]
    nlinarith

/-- **Every row that a limit allows loses**, for `9312` pairs, `31` vectors of the kernel, a ratio
`count · ε / decay` of at least `85` and the gain `1 / 100`.

Not promised: a ratio below `85`, or fewer than `31` vectors. -/
theorem realRowsFit_of_ratio {ratio : ℝ} (ratio_ge : 85 ≤ ratio) :
    RealRowsFit 9312 31 ratio (1 / 100) := by
  intro reading errors middle peak high escape reading_nonneg errors_nonneg peak_nonneg
    escape_nonneg energy_le reading_le peak_le above below escape_le quarter cubic
  have ratio_pos : 0 < ratio := by linarith
  have middle_nonneg : 0 ≤ middle := peak_nonneg.trans peak_le
  have high_nonneg : 0 ≤ high := by nlinarith
  obtain ⟨size, size_eq⟩ : ∃ size, reading = ratio * size :=
    ⟨reading / ratio, by field_simp⟩
  have size_nonneg : 0 ≤ size := by
    refine nonneg_of_mul_nonneg_right (a := ratio) ?_ ratio_pos
    rwa [← size_eq]
  have errors_le : errors ≤ ratio * (size - middle) := by linarith
  have size_ge : middle ≤ size := by
    have : 0 ≤ ratio * (size - middle) := errors_nonneg.trans errors_le
    linarith [nonneg_of_mul_nonneg_right this ratio_pos]
  have room : size ^ 2 ≤ 9312 / 85 * (size - middle) := by
    have : ratio * (ratio * size ^ 2) ≤ ratio * (9312 * (size - middle)) := by
      have := reading_le.trans (mul_le_mul_of_nonneg_left errors_le (by norm_num))
      rw [size_eq] at this
      linarith
    have := le_of_mul_le_mul_left this ratio_pos
    nlinarith [mul_le_mul_of_nonneg_right ratio_ge (sq_nonneg size)]
  have scale : 0 < ratio ^ 2 := by positivity
  rcases le_or_gt middle 2 with small | large
  · refine ⟨4, by norm_num, Or.inr ?_⟩
    have fits := corrected_row_fits middle_nonneg small size_ge peak_nonneg peak_le escape_nonneg
      escape_le above below cubic
    have level : costLevel 31 4 high = 5 * high + 1953 / 25 := by
      unfold costLevel
      ring
    have level_nonneg : 0 ≤ 5 * high + 1953 / 25 := by positivity
    have total : errors ≤ ratio * size := by nlinarith
    have most := mul_le_mul_of_nonneg_left total (mul_nonneg ratio_pos.le escape_nonneg)
    rw [level, size_eq]
    calc _ ≤ (ratio ^ 2 * (escape * (size + 2 * ((2 + peak) ^ 2 - 99 / 100) * middle) +
          1 / 100 * size ^ 2)) * (5 * high + 1953 / 25) :=
          mul_le_mul_of_nonneg_right (by linarith) level_nonneg
      _ ≤ ratio ^ 2 * (961 / 2 * size ^ 2) := by
          rw [mul_assoc]
          exact mul_le_mul_of_nonneg_left fits scale.le
      _ = _ := by ring
  · have tight (width : ℝ) (width_pos : 0 < width) := sixteen_mul_le width_pos middle_nonneg
      peak_nonneg escape_nonneg escape_le above quarter
    have weaker : 9312 * ratio * escape ≤ ratio ^ 2 * (9312 / 85 * escape) := by
      nlinarith [mul_nonneg (mul_nonneg ratio_pos.le escape_nonneg) (sub_nonneg.2 ratio_ge)]
    rcases plain_row_fits large.le room tight below cubic with fits | fits
    · refine ⟨3, by norm_num, Or.inl ?_⟩
      have level : costLevel 31 3 high = 4 * high + 12493 / 150 := by
        unfold costLevel
        ring
      rw [level, size_eq]
      calc _ ≤ (ratio ^ 2 * (9312 / 85 * escape + 1 / 100 * size ^ 2)) *
            (4 * high + 12493 / 150) := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
        _ ≤ ratio ^ 2 * (961 * size ^ 2) := by
            rw [mul_assoc]
            exact mul_le_mul_of_nonneg_left fits scale.le
        _ = _ := by ring
    · refine ⟨2, by norm_num, Or.inl ?_⟩
      have level : costLevel 31 2 high = 3 * high + 4681 / 50 := by
        unfold costLevel
        ring
      rw [level, size_eq]
      calc _ ≤ (ratio ^ 2 * (9312 / 85 * escape + 1 / 100 * size ^ 2)) *
            (3 * high + 4681 / 50) := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
        _ ≤ ratio ^ 2 * (961 * size ^ 2) := by
            rw [mul_assoc]
            exact mul_le_mul_of_nonneg_left fits scale.le
        _ = _ := by ring

/-- The numbers of a row with one gradient, of the ratio `2` and so of the energy `4 / 3`, and the
same as a row of a larger energy, with the ratio `3`. -/
example := plain_row_fits (size := 5 / 2) (middle := 9 / 4) (high := 9) (escape := 0) (by norm_num)
  (by norm_num) (fun width width_pos => by simpa using by positivity) (by norm_num) (by norm_num)

example := realRowsFit_of_ratio (ratio := 85) le_rfl

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
