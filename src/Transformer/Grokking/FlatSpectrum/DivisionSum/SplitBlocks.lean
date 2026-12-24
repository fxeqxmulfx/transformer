module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
public import Transformer.Grokking.FlatSpectrum.DivisionSum.SplitCount
public import Transformer.Grokking.FlatSpectrum.DivisionSum.SplitShare

/-!
# Few half splits of the questions leave a heavy block unseen

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, where half of the
`903264` questions are seen. A nonempty set `R` of pairs and a nonempty set `J` of summands with
`96 (97 - |J|) ≤ |R|` and no seen question in `R × J` leave no transport plan between the uniform
masses with connected cells: the `97 |R|` units of mass of the pairs in `R` have only the
`9312 (97 - |J|) ≤ 97 |R|` units of the other summands to go to. This file counts the splits with
such a block (`Blocked`); that every other split is learnable is not proved here.

**The count** (`card_blocked_le`). The share of the half splits that leave such a block unseen is at
most `9408 / 2 ^ 97 < 6 / 10 ^ 26`. It is enough to look at the blocks with the smallest number
`enoughRows |J|` of pairs. For a fixed `|J| < 97` their number times `2 ^ (-area)` is at most
`2 ^ (-97)`, and for `|J| = 97` it is `9312 / 2 ^ 97` (`enoughRows_count`), so the first-moment
bound `two_pow_mul_card_missing_block_le` adds up to `(96 + 9312) / 2 ^ 97` over the `97` sizes of
`J` (`two_pow_mul_card_blocked_le`).

A property of splits that fails only when a heavy block is unseen therefore fails for a share of at
most `10 ^ (-20)` of the half splits (`card_not_le_of_blocked`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Finset

/-- In a table of `9312` rows and `97` columns the seen cells `Ω` leave a heavy block unseen:
nonempty sets of rows and of columns with `96 (97 - |columns|) ≤ |rows|` and no seen cell between
them. For the questions the rows are the pairs `(a, b)` and the columns are the summands. -/
def Blocked {Row Column : Type*} (Ω : Set (Row × Column)) : Prop :=
  ∃ (rows : Finset Row) (columns : Finset Column), rows.Nonempty ∧ columns.Nonempty ∧
    96 * (97 - #columns) ≤ #rows ∧ ∀ row ∈ rows, ∀ column ∈ columns, (row, column) ∉ Ω

section Table

variable {Row Column : Type*} [Fintype Row] [Fintype Column] {half : ℕ}

open scoped Classical in
/-- **At most `9408 / 2 ^ 97` of the half splits of a `9312 × 97` table leave a heavy block
unseen.** -/
theorem two_pow_mul_card_blocked_le (rows_card : Fintype.card Row = 9312)
    (columns_card : Fintype.card Column = 97) (size : Fintype.card (Row × Column) = 2 * half) :
    2 ^ 97 * ((powersetCard half (univ : Finset (Row × Column))).filter
        fun Ω : Finset (Row × Column) => Blocked (↑Ω : Set (Row × Column))).card ≤
      9408 * (powersetCard half (univ : Finset (Row × Column))).card := by
  have positive : 0 < half := by
    rw [Fintype.card_prod, rows_card, columns_card] at size
    omega
  let missing : ℕ → Finset (Finset (Row × Column)) := fun width =>
    {Ω ∈ powersetCard half (univ : Finset (Row × Column)) |
      ∃ rows ∈ powersetCard (enoughRows width) (univ : Finset Row),
        ∃ columns ∈ powersetCard width (univ : Finset Column), Disjoint Ω (rows ×ˢ columns)}
  have cover : ((powersetCard half (univ : Finset (Row × Column))).filter
        fun Ω : Finset (Row × Column) => Blocked (↑Ω : Set (Row × Column))) ⊆
      (Icc 1 97).biUnion missing := by
    intro Ω member
    obtain ⟨drawn, rows, columns, rows_nonempty, columns_nonempty, heavy, unseen⟩ :=
      mem_filter.1 member
    have width_le : #columns ≤ 97 := (card_le_univ columns).trans_eq columns_card
    have enough : enoughRows #columns ≤ #rows := max_le rows_nonempty.card_pos heavy
    obtain ⟨fewer, fewer_subset, fewer_card⟩ := exists_subset_card_eq enough
    refine mem_biUnion.2 ⟨#columns, mem_Icc.2 ⟨columns_nonempty.card_pos, width_le⟩,
      mem_filter.2 ⟨drawn, fewer, mem_powersetCard.2 ⟨subset_univ _, fewer_card⟩, columns,
        mem_powersetCard.2 ⟨subset_univ _, rfl⟩, disjoint_left.2 fun cell seen inside => ?_⟩⟩
    obtain ⟨row_mem, column_mem⟩ := mem_product.1 inside
    exact unseen _ (fewer_subset row_mem) _ column_mem seen
  have shape : ∀ width ∈ Icc 1 97, 2 ^ 97 * #(missing width) ≤
      (if width = 97 then 9312 else 1) * #(powersetCard half (univ : Finset (Row × Column))) := by
    intro width range
    have moment := two_pow_mul_card_missing_block_le positive size (enoughRows width) width
    rw [rows_card, columns_card] at moment
    refine Nat.le_of_mul_le_mul_left ?_ (Nat.two_pow_pos (enoughRows width * width))
    calc 2 ^ (enoughRows width * width) * (2 ^ 97 * #(missing width))
        = 2 ^ 97 * (2 ^ (enoughRows width * width) * #(missing width)) := by ring
      _ ≤ 2 ^ 97 * (Nat.choose 9312 (enoughRows width) * Nat.choose 97 width *
            #(powersetCard half (univ : Finset (Row × Column)))) := Nat.mul_le_mul_left _ moment
      _ = 2 ^ 97 * (Nat.choose 9312 (enoughRows width) * Nat.choose 97 width) *
            #(powersetCard half (univ : Finset (Row × Column))) := by ring
      _ ≤ (if width = 97 then 9312 else 1) * 2 ^ (enoughRows width * width) *
            #(powersetCard half (univ : Finset (Row × Column))) :=
          Nat.mul_le_mul_right _ (enoughRows_count (mem_Icc.1 range).1 (mem_Icc.1 range).2)
      _ = _ := by ring
  refine (Nat.mul_le_mul_left _ ((card_le_card cover).trans card_biUnion_le)).trans ?_
  rw [mul_sum]
  refine (sum_le_sum shape).trans_eq ?_
  rw [← sum_mul, sum_Icc_succ_top (by norm_num), ite_eq_left rfl,
    sum_congr rfl fun width range => ite_eq_right (by have := (mem_Icc.1 range).2; omega)]
  simp

example := two_pow_mul_card_blocked_le (Row := Fin 9312) (Column := Fin 97) (half := 451632)
  (Fintype.card_fin _) (Fintype.card_fin _) (by simp)

open scoped Classical in
/-- The share of `two_pow_mul_card_blocked_le` in decimals, `9408 / 2 ^ 97 ≤ 6 / 10 ^ 26`. -/
theorem card_blocked_table_le (rows_card : Fintype.card Row = 9312)
    (columns_card : Fintype.card Column = 97) (size : Fintype.card (Row × Column) = 2 * half) :
    (((powersetCard half (univ : Finset (Row × Column))).filter
        fun Ω : Finset (Row × Column) => Blocked (↑Ω : Set (Row × Column))).card : ℝ) ≤
      6 * 10 ^ (-26 : ℤ) * (powersetCard half (univ : Finset (Row × Column))).card := by
  have count := Nat.cast_le (α := ℝ).2 (two_pow_mul_card_blocked_le rows_card columns_card size)
  have constant : (9408 : ℝ) ≤ 2 ^ 97 * (6 * 10 ^ (-26 : ℤ)) := by norm_num
  rw [Nat.cast_mul, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat, Nat.cast_ofNat] at count
  refine le_of_mul_le_mul_left (count.trans ?_) (by positivity : (0 : ℝ) < 2 ^ 97)
  rw [← mul_assoc]
  exact mul_le_mul_of_nonneg_right constant (Nat.cast_nonneg _)

example := card_blocked_table_le (Row := Fin 9312) (Column := Fin 97) (half := 451632)
  (Fintype.card_fin _) (Fintype.card_fin _) (by simp)

open scoped Classical in
/-- **A property that fails only when a heavy block is unseen** fails for a share of at most
`10 ^ (-20)` of the half splits of a `9312 × 97` table. -/
theorem card_not_le_of_blocked {Property : Set (Row × Column) → Prop}
    (blocked : ∀ Ω, ¬ Property Ω → Blocked Ω) (rows_card : Fintype.card Row = 9312)
    (columns_card : Fintype.card Column = 97) (size : Fintype.card (Row × Column) = 2 * half) :
    (((powersetCard half (univ : Finset (Row × Column))).filter
        fun Ω : Finset (Row × Column) => ¬ Property (↑Ω : Set (Row × Column))).card : ℝ) ≤
      10 ^ (-20 : ℤ) * (powersetCard half (univ : Finset (Row × Column))).card := by
  have cover : ((powersetCard half (univ : Finset (Row × Column))).filter
        fun Ω : Finset (Row × Column) => ¬ Property (↑Ω : Set (Row × Column))) ⊆
      (powersetCard half (univ : Finset (Row × Column))).filter
        fun Ω : Finset (Row × Column) => Blocked (↑Ω : Set (Row × Column)) := fun Ω member =>
    mem_filter.2 ⟨(mem_filter.1 member).1, blocked _ (mem_filter.1 member).2⟩
  refine ((Nat.cast_le (α := ℝ)).2 (card_le_card cover)).trans ?_
  refine (card_blocked_table_le rows_card columns_card size).trans ?_
  exact mul_le_mul_of_nonneg_right (by norm_num) (Nat.cast_nonneg _)

example := card_not_le_of_blocked (Row := Fin 9312) (Column := Fin 97) (half := 451632)
  (Property := fun Ω => ¬ Blocked Ω) (fun _ => not_not.1) (Fintype.card_fin _)
  (Fintype.card_fin _) (by simp)

end Table

open scoped Classical in
/-- **The counting half of the claim about half splits**: the share of the half splits of the
`903264` questions that leave a heavy block unseen is at most `10 ^ (-20)`. -/
theorem card_blocked_le :
    ((((univ : Finset Question).powersetCard 451632).filter
      fun Ω : Finset Question => Blocked (↑Ω : Set Question)).card : ℝ) ≤
      10 ^ (-20 : ℤ) * ((univ : Finset Question).powersetCard 451632).card :=
  (card_blocked_table_le card_pair (ZMod.card 97) card_question).trans
    (mul_le_mul_of_nonneg_right (by norm_num) (Nat.cast_nonneg _))

end Transformer.Grokking.FlatSpectrum.DivisionSum
