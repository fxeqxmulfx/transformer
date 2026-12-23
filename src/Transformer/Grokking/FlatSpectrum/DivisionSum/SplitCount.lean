module

public import Mathlib.Data.Nat.Choose.Bounds
public import Mathlib.Tactic.GCongr
public import Mathlib.Tactic.NormNum

/-!
# The number of heavy blocks in the table of the questions

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`. Its questions form a
table of `9312` rows, the pairs `(a, b)`, and `97` columns, the summands `c`. A block of `width`
columns is heavy when it has at least `96 (97 - width)` rows; `enoughRows width` is the smallest
such number, or `1` when `width = 97`. A half split misses a block with share at most
`2 ^ (-area)`, so the numbers of blocks are compared with `2 ^ area` (`enoughRows_count`).

* `97` columns: one row is enough, and there are `9312` such blocks, of area `97`.
* `width < 97` columns: `96 (97 - width)` rows. With `short` the smaller and `long` the larger of
  `width` and `97 - width`, there are at most `9312 ^ (96 short) · 97 ^ short` blocks, the rows
  being counted through their complement when `width` is the smaller. This is at most
  `2 ^ (1351 short)`, from `9312 ≤ 2 ^ 14` and `97 ≤ 2 ^ 7`. Each block has area
  `96 · short · long ≥ 4704 · short`, because `long ≥ 49`, so the number of blocks is at most
  `2 ^ (area - 3353 short) ≤ 2 ^ (area - 97)` (`choose_mul_choose_le`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

/-- Blocks with a side of `short` out of `97` and an area of `96 · short · long` cells are few
against `2 ^ area`. -/
lemma pow_mul_pow_le {short long : ℕ} (positive : 0 < short) (large : 49 ≤ long) :
    2 ^ 97 * (9312 ^ (96 * short) * 97 ^ short) ≤ 2 ^ (96 * (short * long)) := by
  have area : short * 49 ≤ short * long := Nat.mul_le_mul_left _ large
  calc 2 ^ 97 * (9312 ^ (96 * short) * 97 ^ short)
      ≤ 2 ^ 97 * ((2 ^ 14) ^ (96 * short) * (2 ^ 7) ^ short) := by gcongr <;> norm_num
    _ = 2 ^ (97 + (14 * (96 * short) + 7 * short)) := by rw [← pow_mul, ← pow_mul, ← pow_add,
        ← pow_add]
    _ ≤ 2 ^ (96 * (short * long)) := Nat.pow_le_pow_right two_pos (by omega)

example := pow_mul_pow_le (short := 1) (long := 49) one_pos le_rfl

/-- **The number of the blocks with `width < 97` columns** and `96 (97 - width)` rows is at most
`2 ^ (area - 97)`. -/
lemma choose_mul_choose_le {width : ℕ} (positive : 0 < width) (small : width < 97) :
    2 ^ 97 * (Nat.choose 9312 (96 * (97 - width)) * Nat.choose 97 width) ≤
      2 ^ (96 * (97 - width) * width) := by
  rcases le_or_gt width 48 with narrow | wide
  · have rows : Nat.choose 9312 (96 * (97 - width)) ≤ 9312 ^ (96 * width) := by
      rw [← Nat.choose_symm (by omega : 96 * (97 - width) ≤ 9312),
        show 9312 - 96 * (97 - width) = 96 * width by omega]
      exact Nat.choose_le_pow _ _
    calc 2 ^ 97 * (Nat.choose 9312 (96 * (97 - width)) * Nat.choose 97 width)
        ≤ 2 ^ 97 * (9312 ^ (96 * width) * 97 ^ width) :=
          Nat.mul_le_mul_left _ (Nat.mul_le_mul rows (Nat.choose_le_pow _ _))
      _ ≤ 2 ^ (96 * (width * (97 - width))) := pow_mul_pow_le positive (by omega)
      _ = 2 ^ (96 * (97 - width) * width) := by rw [mul_comm width, mul_assoc]
  · have columns : Nat.choose 97 width ≤ 97 ^ (97 - width) := by
      rw [← Nat.choose_symm small.le]
      exact Nat.choose_le_pow _ _
    calc 2 ^ 97 * (Nat.choose 9312 (96 * (97 - width)) * Nat.choose 97 width)
        ≤ 2 ^ 97 * (9312 ^ (96 * (97 - width)) * 97 ^ (97 - width)) :=
          Nat.mul_le_mul_left _ (Nat.mul_le_mul (Nat.choose_le_pow _ _) columns)
      _ ≤ 2 ^ (96 * ((97 - width) * width)) := pow_mul_pow_le (by omega) (by omega)
      _ = 2 ^ (96 * (97 - width) * width) := by rw [mul_assoc]

example := choose_mul_choose_le (width := 96) (by norm_num) (by norm_num)

/-- The number of rows that is enough for a heavy block with `width` columns. -/
def enoughRows (width : ℕ) : ℕ := max 1 (96 * (97 - width))

/-- The heavy blocks with `width` columns, in the units of `2 ^ (-97)`. -/
lemma enoughRows_count {width : ℕ} (positive : 0 < width) (small : width ≤ 97) :
    2 ^ 97 * (Nat.choose 9312 (enoughRows width) * Nat.choose 97 width) ≤
      (if width = 97 then 9312 else 1) * 2 ^ (enoughRows width * width) := by
  rcases small.eq_or_lt with rfl | small
  · simp [enoughRows, mul_comm]
  · rw [ite_eq_right small.ne, one_mul, enoughRows, max_eq_right (by omega)]
    exact choose_mul_choose_le positive small

example := enoughRows_count (width := 97) (by norm_num) le_rfl

end Transformer.Grokking.FlatSpectrum.DivisionSum
