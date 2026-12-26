module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.RowsFit

/-!
# The inequality of a row at the number of the pairs and a recorded decay

Source: the `9312` pairs `(a, b)` of the task `(a / b + c) mod 97` and the constants of
`experiments/capri_milli_v2/capri_milli_v2.cu`, `ε = 10⁻⁸` and the decay `10⁻⁴`; `AdamRecordedFits`
for complex factors. The statements are not there.

`RealRowsFit` is proved for `9312` pairs, `31` vectors and every ratio `count · ε / decay` of at least
`85` (`realRowsFit_of_ratio`). At the recorded `ε` and the decay `10⁻⁴` that is a mean over at least
`850000` questions. A row with an energy of at most `2` in the units of the penalty is corrected
(`corrected_row_fits`), and one with a larger energy is taken as it is (`plain_row_fits`). In a
numerical search over the six numbers the left side of the inequality came to `0.87` of the right one
at the ratio `85` and to all of it near the ratio `73`, so this proof does not go much further down.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Transformer.Grokking.Protocol.AdamConvergence

/-- What the bounds of a limit say of `escape` alone: `escape ≤ middle (middle + width²) / (16 width)`
for every `width > 0`. The best `width` is the root of `middle`. -/
lemma sixteen_mul_le {middle peak high escape width : ℝ} (width_pos : 0 < width)
    (middle_nonneg : 0 ≤ middle) (peak_nonneg : 0 ≤ peak) (escape_nonneg : 0 ≤ escape)
    (escape_le : escape ≤ middle) (above : middle + peak ^ 2 ≤ high)
    (quarter : escape * high ≤ middle ^ 2 * peak / 4) :
    16 * width * escape ≤ middle * (middle + width ^ 2) := by
  have lower : escape * (middle + peak ^ 2) ≤ middle ^ 2 * peak / 4 :=
    (mul_le_mul_of_nonneg_left above escape_nonneg).trans quarter
  rcases middle_nonneg.eq_or_lt with zero | middle_pos
  · subst zero
    nlinarith
  rcases peak_nonneg.eq_or_lt with zero | peak_pos
  · subst zero
    have : escape * middle ≤ 0 := by nlinarith
    have : escape ≤ 0 := by
      by_contra! positive
      nlinarith [mul_pos positive middle_pos]
    nlinarith [mul_pos middle_pos middle_pos, mul_pos middle_pos (pow_pos width_pos 2)]
  refine le_of_mul_le_mul_right ?_ (mul_pos middle_pos peak_pos)
  have square : 4 * middle * width * peak ≤ (middle + peak ^ 2) * (middle + width ^ 2) := by
    nlinarith [sq_nonneg (middle - width * peak), mul_nonneg middle_nonneg (sq_nonneg (width - peak))]
  nlinarith [mul_le_mul_of_nonneg_left square escape_nonneg,
    mul_le_mul_of_nonneg_right lower (by positivity : 0 ≤ middle + width ^ 2)]

/-- **A row of a small energy is corrected.** Here `size` is the reading over the ratio. -/
lemma corrected_row_fits {size middle peak high escape : ℝ} (middle_nonneg : 0 ≤ middle)
    (middle_le : middle ≤ 2) (size_ge : middle ≤ size) (peak_nonneg : 0 ≤ peak)
    (peak_le : peak ≤ middle) (escape_nonneg : 0 ≤ escape) (escape_le : escape ≤ middle)
    (above : middle + peak ^ 2 ≤ high) (below : high ≤ middle ^ 2 + 2 * middle)
    (cubic : escape * high ≤ 4 / 27 * middle ^ 3) :
    (escape * (size + 2 * ((2 + peak) ^ 2 - 99 / 100) * middle) + 1 / 100 * size ^ 2) *
      (5 * high + 1953 / 25) ≤ 961 / 2 * size ^ 2 := by
  have size_nonneg : 0 ≤ size := middle_nonneg.trans size_ge
  have lower : escape * (middle + peak ^ 2) ≤ 4 / 27 * middle ^ 3 :=
    (mul_le_mul_of_nonneg_left above escape_nonneg).trans cubic
  have high_nonneg : 0 ≤ high := by nlinarith
  have high_le : high ≤ 8 := by nlinarith
  have peak_sq : peak ^ 2 ≤ 4 := by nlinarith
  rcases middle_nonneg.eq_or_lt with zero | middle_pos
  · subst zero
    have : escape = 0 := le_antisymm escape_le escape_nonneg
    subst this
    nlinarith [mul_le_mul_of_nonneg_right high_le (sq_nonneg size), sq_nonneg size]
  obtain ⟨weight, weight_eq⟩ : ∃ weight, weight = (2 + peak) ^ 2 - 99 / 100 := ⟨_, rfl⟩
  rw [← weight_eq]
  have weight_nonneg : 0 ≤ weight := by nlinarith
  have weight_le : weight ≤ 151 / 10 := by nlinarith
  have weight_le' : weight ≤ 581 / 100 + 243 / 100 * peak ^ 2 := by
    nlinarith [sq_nonneg (10 * peak - 14)]
  have alone : escape ≤ 4 / 27 * middle ^ 2 := by
    refine le_of_mul_le_mul_right ?_ middle_pos
    nlinarith [mul_nonneg escape_nonneg (sq_nonneg peak)]
  have spread : weight * escape ≤ 7 / 8 * middle ^ 2 := by
    refine (mul_le_mul_of_nonneg_right weight_le' escape_nonneg).trans ?_
    refine le_of_mul_le_mul_right ?_ middle_pos
    have := mul_nonneg (mul_nonneg escape_nonneg (sq_nonneg peak)) (sub_nonneg.2 middle_le)
    nlinarith
  have first : weight * (escape * high) ≤ 151 / 10 * (4 / 27 * middle ^ 3) :=
    mul_le_mul weight_le cubic (by positivity) (by norm_num)
  have square_le : middle ^ 2 ≤ 2 * middle := by nlinarith
  have cube_le : middle ^ 3 ≤ 4 * middle := by nlinarith
  have size_sq : middle ^ 2 ≤ size ^ 2 := pow_le_pow_left₀ middle_nonneg size_ge 2
  have second : escape * size * (5 * high + 1953 / 25) ≤ 27 * size ^ 2 := by
    have : escape * (5 * high + 1953 / 25) ≤ 27 * middle := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this size_nonneg,
      mul_le_mul_of_nonneg_left size_ge size_nonneg]
  have third : escape * (2 * weight * middle) * (5 * high + 1953 / 25) ≤ 365 * size ^ 2 := by
    have : weight * escape * (5 * high + 1953 / 25) ≤ 182 * middle := by nlinarith
    have := mul_le_mul_of_nonneg_left this middle_nonneg
    nlinarith
  have fourth : 1 / 100 * size ^ 2 * (5 * high + 1953 / 25) ≤ 2 * size ^ 2 := by
    nlinarith [mul_le_mul_of_nonneg_left high_le (sq_nonneg size)]
  calc _ = escape * size * (5 * high + 1953 / 25) +
        escape * (2 * weight * middle) * (5 * high + 1953 / 25) +
          1 / 100 * size ^ 2 * (5 * high + 1953 / 25) := by ring
    _ ≤ _ := by nlinarith [sq_nonneg size]

/-- The errors of a row cost it a part of its reading, so the reading is larger than the energy. -/
lemma sq_mul_le_of_room {size middle : ℝ} (middle_nonneg : 0 ≤ middle)
    (room : size ^ 2 ≤ 9312 / 85 * (size - middle)) :
    middle ^ 2 * (1 + 2 * (85 / 9312 * middle) + 5 * (85 / 9312 * middle) ^ 2) ≤ size ^ 2 := by
  obtain ⟨share, share_eq⟩ : ∃ share, share = 85 / 9312 * middle := ⟨_, rfl⟩
  have share_nonneg : 0 ≤ share := by rw [share_eq]; positivity
  rw [← share_eq]
  have first : middle ≤ size := by nlinarith [sq_nonneg size]
  have second : middle * (1 + share) ≤ size := by
    have := pow_le_pow_left₀ middle_nonneg first 2
    rw [share_eq]
    nlinarith
  have third : middle * (1 + share * (1 + share) ^ 2) ≤ size := by
    have := pow_le_pow_left₀ (by positivity) second 2
    have value : middle * (1 + share * (1 + share) ^ 2) =
        middle + 85 / 9312 * (middle * (1 + share)) ^ 2 := by
      rw [share_eq]
      ring
    rw [value]
    linarith
  have square := pow_le_pow_left₀ (by positivity) third 2
  have expand : (middle * (1 + share * (1 + share) ^ 2)) ^ 2 = middle ^ 2 *
      (1 + 2 * share + 5 * share ^ 2) + middle ^ 2 *
        (6 * share ^ 3 + 6 * share ^ 4 + 4 * share ^ 5 + share ^ 6) := by ring
  nlinarith [mul_nonneg (sq_nonneg middle)
    (by positivity : 0 ≤ 6 * share ^ 3 + 6 * share ^ 4 + 4 * share ^ 5 + share ^ 6)]

/-- Two examples of numbers that the lemmas allow. -/
example := sixteen_mul_le (middle := 1) (peak := 1 / 2) (high := 2) (escape := 1 / 16) (width := 1)
  one_pos zero_le_one (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := corrected_row_fits (size := 1) (middle := 1) (peak := 1 / 2) (high := 2)
  (escape := 1 / 16) zero_le_one one_le_two le_rfl (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := sq_mul_le_of_room (size := 2) (middle := 1) zero_le_one (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
