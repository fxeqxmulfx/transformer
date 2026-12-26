module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamRecordedLarge

/-!
# `31` vectors in the kernel are enough at the decay `0.01`

Source: the `ε = 10⁻⁸` of `experiments/capri_milli_v2/capri_milli_v2.cu` and the decay `0.01` of the
README of `experiments/capri_milli_v3`; the task `(a / b + c) mod 97`, whose table has `97` columns.
The statements are not there.

`rowsFit_of_half_ratio` is the second case of `AdamRecordedRows`: `RowsFit` for `97` columns, `31`
vectors and a ratio `ε / decay` of at least `9 / 20`. The mean over `count` questions at `ε = 10⁻⁸`
and decay `0.01` has the ratio `count / 10⁶`, which is `0.4516…` for the `451632` questions of a half
split. The width `128 = 97 + 31` has `31` such vectors, and that is the width of the programs.

With `20` vectors or fewer the same inequality is false at the ratio of the half split
(`not_rowsFit_of_le_twenty`), so this argument does not come below the width `118` there. Between `21`
and `30` vectors nothing is said.

`largest_lt_of_large_ratio` and `largest_lt_of_half_ratio` read the last inequality of
`exists_errors_le` at these constants: the errors on the seen questions are below `sin (π / 97)`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Transformer.Grokking.Protocol.AdamConvergence

/-- From a lower bound `ratio² · floor` of the squared reading to the first case of `RowsFit`. -/
lemma plain_of_floor {ratio reading root escape level floor : ℝ} (ratio_ge : 9 / 20 ≤ ratio)
    (root_pos : 0 < root) (upper : root ≤ 147 / 20) (level_le : level ≤ 90 * root ^ 2)
    (moved : root * (escape * level) ≤
      root ^ 4 * (4 / 27 * root ^ 3 + 16 / 27 * root ^ 2 + 31 / 16 * root + 3131 / 400))
    (floor_nonneg : 0 ≤ floor) (read : ratio ^ 2 * floor ≤ reading ^ 2)
    (polynomial : 194 * root ^ 3 *
        (4 / 27 * root ^ 3 + 16 / 27 * root ^ 2 + 31 / 16 * root + 3131 / 400) ≤
      9 / 20 * (3844 - 9 / 2 * root ^ 2) * floor) :
    (2 * 97 * ratio * escape + 1 / 20 * reading ^ 2) * level ≤ 4 * 31 ^ 2 * reading ^ 2 := by
  have ratio_pos : 0 < ratio := by linarith
  have room : 0 ≤ 3844 - 9 / 2 * root ^ 2 := by nlinarith
  refine le_of_mul_le_mul_left ?_ root_pos
  have first : 194 * ratio * (root * (escape * level)) ≤
      root * (3844 - 9 / 2 * root ^ 2) * reading ^ 2 := by
    calc 194 * ratio * (root * (escape * level))
        ≤ 194 * ratio * (root ^ 4 *
          (4 / 27 * root ^ 3 + 16 / 27 * root ^ 2 + 31 / 16 * root + 3131 / 400)) :=
          mul_le_mul_of_nonneg_left moved (by positivity)
      _ = ratio * root * (194 * root ^ 3 *
          (4 / 27 * root ^ 3 + 16 / 27 * root ^ 2 + 31 / 16 * root + 3131 / 400)) := by ring
      _ ≤ ratio * root * (9 / 20 * (3844 - 9 / 2 * root ^ 2) * floor) :=
          mul_le_mul_of_nonneg_left polynomial (by positivity)
      _ ≤ ratio * root * (ratio * (3844 - 9 / 2 * root ^ 2) * floor) := by gcongr
      _ = root * (3844 - 9 / 2 * root ^ 2) * (ratio ^ 2 * floor) := by ring
      _ ≤ root * (3844 - 9 / 2 * root ^ 2) * reading ^ 2 :=
          mul_le_mul_of_nonneg_left read (mul_nonneg root_pos.le room)
  have second := mul_le_mul_of_nonneg_left level_le
    (by positivity : 0 ≤ 1 / 20 * reading ^ 2 * root)
  linarith

/-- A row of an energy of at least `2` with `31` vectors in the kernel is left as it is. -/
lemma plain_of_two_le_middle {ratio reading errors middle peak high escape : ℝ}
    (ratio_ge : 9 / 20 ≤ ratio) (peak_nonneg : 0 ≤ peak) (escape_nonneg : 0 ≤ escape)
    (split : ratio * middle + errors ≤ reading) (cauchy : reading ^ 2 ≤ 97 * errors)
    (above : middle + peak ^ 2 ≤ high) (below : high ≤ middle ^ 2 + 2 * middle)
    (quarter : escape * high ≤ middle ^ 2 * peak / 4)
    (cubic : escape * high ≤ 4 / 27 * middle ^ 3) (large : 2 ≤ middle) :
    ∃ share > 0, (2 * 97 * ratio * escape + 1 / 20 * reading ^ 2) * costLevel 31 share high ≤
      4 * 31 ^ 2 * reading ^ 2 := by
  obtain ⟨root, root_pos, rfl⟩ : ∃ root : ℝ, 0 < root ∧ root ^ 2 = middle :=
    ⟨√middle, Real.sqrt_pos.2 (by linarith), Real.sq_sqrt (by linarith)⟩
  have energy := energy_le_of_reading split cauchy
  have lower : 1414 / 1000 ≤ root := by nlinarith
  have upper : root ≤ 147 / 20 := by nlinarith
  have moved := escape_mul_cost_le root_pos peak_nonneg escape_nonneg above quarter cubic
  have level_le := cost_le_mul_sq lower upper below
  obtain ⟨near, between, far⟩ := reading_sq_ge ratio_ge (sq_nonneg root) split cauchy
  have cube_nonneg : 0 ≤ root ^ 3 := by positivity
  refine ⟨4 / root, by positivity, ?_⟩
  rcases le_total root 4 with first | rest
  · refine plain_of_floor ratio_ge root_pos upper level_le moved (by positivity) near ?_
    nlinarith [mul_le_mul_of_nonneg_left (polynomial_le_low lower first) cube_nonneg]
  · rcases le_total root (59 / 10) with second | third
    · refine plain_of_floor ratio_ge root_pos upper level_le moved (by positivity) between ?_
      nlinarith [mul_le_mul_of_nonneg_left (polynomial_le_middle rest second) cube_nonneg]
    · exact plain_of_floor ratio_ge root_pos upper level_le moved (sq_nonneg _)
        (far (by nlinarith)) (polynomial_le_high third upper)

/-- **At a ratio `ε / decay` of at least `9 / 20` `31` vectors are enough**: the decay `0.01` with the
mean over at least `450000` questions, at the width `128 = 97 + 31`. -/
theorem rowsFit_of_half_ratio {ratio : ℝ} (ratio_ge : 9 / 20 ≤ ratio) :
    RowsFit 97 31 ratio (1 / 20) := by
  intro reading errors middle peak high escape reading_nonneg errors_nonneg peak_nonneg
    escape_nonneg split cauchy peak_le above below escape_le quarter cubic
  rcases le_total middle 2 with small | large
  · exact ⟨5, by norm_num, Or.inr (rescaled_of_middle_le_two (by linarith) reading_nonneg
      errors_nonneg peak_nonneg escape_nonneg split peak_le above below escape_le cubic small)⟩
  · obtain ⟨share, share_pos, fits⟩ := plain_of_two_le_middle ratio_ge peak_nonneg escape_nonneg
      split cauchy above below quarter cubic large
    exact ⟨share, share_pos, Or.inl fits⟩

/-- **With `20` vectors or fewer the argument fails at the decay `0.01`**: at the ratio
`0.451632` of the half split `RowsFit` is false for every `count ≤ 20` and every `gain ≥ 0`. A row with
the energy `3.5` and the largest single energy `2` breaks both cases.

This is about `RowsFit`, and so about this way to widths up to `117`. It does not say that a limit of
such a width answers a seen question wrongly: no factors with such a row are given. -/
theorem not_rowsFit_of_le_twenty {count gain : ℝ} (count_pos : 0 < count) (count_le : count ≤ 20)
    (gain_nonneg : 0 ≤ gain) : ¬ RowsFit 97 count (451632 / 10 ^ 6) gain := by
  intro fits
  obtain ⟨share, share_pos, either⟩ := fits (16078 / 10000) (2667 / 100000) (7 / 2) 2 (15 / 2) (4 / 5)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have level_ge : 372 / 100 * count ≤ costLevel count share (15 / 2) := by
    have cross : 17 / 10 * count ≤ 15 / 2 * share + 2 * count / share := by
      have value : 15 / 2 * share + 2 * count / share - 17 / 10 * count =
          (15 / 2 * share ^ 2 - 17 / 10 * count * share + 2 * count) / share := by
        field_simp
        ring
      have : 0 ≤ (15 / 2 * share ^ 2 - 17 / 10 * count * share + 2 * count) / share :=
        div_nonneg (by nlinarith [sq_nonneg (share - 17 / 150 * count)]) share_pos.le
      linarith
    have expand : costLevel count share (15 / 2) =
        15 / 2 + 202 / 100 * count + (15 / 2 * share + 2 * count / share) := by
      unfold costLevel
      ring
    rw [expand]
    linarith
  have level_pos : 0 < costLevel count share (15 / 2) := by linarith
  have extra : 0 ≤ gain * (16078 / 10000) ^ 2 * costLevel count share (15 / 2) := by positivity
  have square : count ^ 2 ≤ 20 * count := by nlinarith
  rcases either with first | second
  · norm_num at first extra
    nlinarith
  · norm_num at second extra
    nlinarith

/-- The last inequality of `exists_errors_le` with one vector, for a ratio of at least `45`. -/
lemma largest_lt_of_large_ratio {unit decay largest : ℝ} (unit_pos : 0 < unit)
    (decay_pos : 0 < decay) (ratio : 45 * decay ≤ unit) (decay_le : decay ≤ 1 / 50)
    (strength_le : unit * decay ≤ 1 / 400)
    (closed : 4 * largest ≤ 7 * (8 * 97 * decay / (27 * (1 / 10) * unit) + 1) *
      (4 * 9312 * decay ^ 4 * largest + (2 + 201 / 50) * (unit * decay) ^ 2)) :
    largest < (3237 / 100000) ^ 2 := by
  by_contra! large
  have quotient : 8 * 97 * decay / (27 * (1 / 10) * unit) ≤ 6388 / 1000 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  have strength : (unit * decay) ^ 2 ≤ (1 / 400) ^ 2 :=
    pow_le_pow_left₀ (by positivity) strength_le 2
  have fourth : decay ^ 4 ≤ (1 / 50) ^ 4 := pow_le_pow_left₀ decay_pos.le decay_le 4
  have largest_nonneg : 0 ≤ largest := (by positivity : (0 : ℝ) ≤ (3237 / 100000) ^ 2).trans large
  have inner : 4 * 9312 * decay ^ 4 * largest + (2 + 201 / 50) * (unit * decay) ^ 2 ≤
      4 * 9312 * (1 / 50) ^ 4 * largest + (2 + 201 / 50) * (1 / 400) ^ 2 := by gcongr
  have bounded := closed.trans (mul_le_mul (mul_le_mul_of_nonneg_left (add_le_add_left quotient 1)
    (by norm_num)) inner (by positivity) (by norm_num))
  norm_num at bounded large
  linarith

/-- The same with `31` vectors at the decay `0.01` and the mean over `10⁶ · share` questions. -/
lemma largest_lt_of_half_ratio {share largest : ℝ} (lower : 451632 / 10 ^ 6 ≤ share)
    (upper : share ≤ 903264 / 10 ^ 6)
    (closed : 4 * 31 ^ 2 * largest ≤
      3953 * (8 * 97 * (1 / 100) / (27 * (1 / 20) * (share / 100)) + 1) *
        (4 * 9312 * (1 / 100) ^ 4 * largest +
          (2 + 201 / 50 * 31) * (share / 100 * (1 / 100)) ^ 2)) :
    largest < (3237 / 100000) ^ 2 := by
  have share_pos : 0 < share := by linarith
  by_contra! large
  have cleared := mul_le_mul_of_nonneg_left closed share_pos.le
  have value : share * (3953 * (8 * 97 * (1 / 100) / (27 * (1 / 20) * (share / 100)) + 1) *
      (4 * 9312 * (1 / 100) ^ 4 * largest +
        (2 + 201 / 50 * 31) * (share / 100 * (1 / 100)) ^ 2)) =
      3953 * (15520 / 27 + share) * (4 * 9312 * (1 / 100) ^ 4 * largest +
        (2 + 201 / 50 * 31) * (share / 10 ^ 4) ^ 2) := by
    field_simp
    ring
  rw [value] at cleared
  have factor : 3953 * (15520 / 27 + share) ≤ 2276000 := by linarith
  have largest_nonneg : 0 ≤ largest := (by positivity : (0 : ℝ) ≤ (3237 / 100000) ^ 2).trans large
  have bounded := cleared.trans (mul_le_mul_of_nonneg_right factor (by positivity))
  have ends : 0 ≤ (share - 451632 / 10 ^ 6) * (903264 / 10 ^ 6 - share) :=
    mul_nonneg (by linarith) (by linarith)
  have grown : (3237 / 100000) ^ 2 * (3844 * share - 848) ≤ largest * (3844 * share - 848) :=
    mul_le_mul_of_nonneg_right large (by linarith)
  norm_num at bounded grown ends
  nlinarith

/-- The ratio of the mean over the `451632` questions of a half split at `ε = 10⁻⁸` and decay
`0.01`. -/
example := rowsFit_of_half_ratio (ratio := 451632 * (1 / 10 ^ 8) / (1 / 100)) (by norm_num)

/-- One vector, as at the width `98`. -/
example := not_rowsFit_of_le_twenty (count := 1) (gain := 1 / 20) one_pos (by norm_num) (by norm_num)

/-- The same mean at the decay `10⁻⁴`. -/
example := rowsFit_of_large_ratio (ratio := 451632 * (1 / 10 ^ 8) / (1 / 10 ^ 4)) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum
