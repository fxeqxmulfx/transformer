module

public import Transformer.Grokking.FlatSpectrum.TablePart.RandomCount

/-!
# The half splits of a table that miss a block

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, where half of the
questions are seen; the counts are those of `review/flat_spectrum.md`, *What a part of the table
determines*, PT5.

Draw `drawn` of `total` cells. Counting the pairs of disjoint sets, one of `drawn` and one of
`missed` cells, in either order gives
`C(total, drawn) C(total - drawn, missed) = C(total, missed) C(total - missed, drawn)`
(`choose_mul_choose_sub_comm`). So the share of the draws that miss `missed` given cells is
`C(total - drawn, missed) / C(total, missed) ≤ ((total - drawn) / total) ^ missed`
(`choose_sub_mul_pow_le`), which is `2 ^ (-missed)` when half of the cells is drawn
(`two_pow_mul_choose_sub_le`). PT5 gives `exp (-missed / 2)` there, which is too weak here.

In a table, the first-moment bound over all blocks of `height` rows and `width` columns follows
(`two_pow_mul_card_missing_block_le`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Finset

/-- Two disjoint sets of cells, one of `drawn` and one of `missed`, counted in either order. -/
lemma choose_mul_choose_sub_comm (total drawn missed : ℕ) :
    total.choose drawn * (total - drawn).choose missed =
      total.choose missed * (total - missed).choose drawn := by
  have first := Nat.choose_mul (n := total) (Nat.le_add_right drawn missed)
  have second := Nat.choose_mul (n := total) (Nat.le_add_left missed drawn)
  rw [Nat.add_sub_cancel_left] at first
  rw [Nat.add_sub_cancel] at second
  rw [← first, ← second, Nat.choose_symm_add]

/-- **The share of the draws that miss given cells**: `C(total - missed, drawn) / C(total, drawn)`
is at most `((total - drawn) / total) ^ missed`. -/
lemma choose_sub_mul_pow_le (total drawn missed : ℕ) :
    (total - missed).choose drawn * total ^ missed ≤
      (total - drawn) ^ missed * total.choose drawn := by
  rcases le_or_gt missed total with small | large
  · refine Nat.le_of_mul_le_mul_right ?_ (Nat.choose_pos small)
    calc (total - missed).choose drawn * total ^ missed * total.choose missed
        = total.choose missed * (total - missed).choose drawn * total ^ missed := by ring
      _ = total.choose drawn * ((total - drawn).choose missed * total ^ missed) := by
        rw [← choose_mul_choose_sub_comm]; ring
      _ ≤ total.choose drawn * ((total - drawn) ^ missed * total.choose missed) :=
        Nat.mul_le_mul_left _ (TablePart.choose_mul_pow_le (Nat.sub_le _ _) missed)
      _ = (total - drawn) ^ missed * total.choose drawn * total.choose missed := by ring
  · rw [Nat.sub_eq_zero_of_le large.le]
    cases drawn with
    | zero => simp
    | succ drawn => simp

/-- **A half split misses `missed` given cells with share at most `2 ^ (-missed)`.** -/
lemma two_pow_mul_choose_sub_le {half : ℕ} (positive : 0 < half) (missed : ℕ) :
    2 ^ missed * (2 * half - missed).choose half ≤ (2 * half).choose half := by
  have bound := choose_sub_mul_pow_le (2 * half) half missed
  rw [show 2 * half - half = half by omega, mul_pow] at bound
  refine Nat.le_of_mul_le_mul_left ?_ (pow_pos positive missed)
  calc half ^ missed * (2 ^ missed * (2 * half - missed).choose half)
      = (2 * half - missed).choose half * (2 ^ missed * half ^ missed) := by ring
    _ ≤ half ^ missed * (2 * half).choose half := bound

example : 2 ^ 1 * (2 * 2 - 1).choose 2 ≤ (2 * 2).choose 2 :=
  two_pow_mul_choose_sub_le (by norm_num) 1

/-- The half splits of a finite set that miss the given cells. -/
lemma two_pow_mul_card_missing_le {Cell : Type*} [Fintype Cell] [DecidableEq Cell] {half : ℕ}
    (positive : 0 < half) (size : Fintype.card Cell = 2 * half) (cells : Finset Cell) :
    2 ^ #cells * #{Ω ∈ powersetCard half (univ : Finset Cell) | Disjoint Ω cells} ≤
      #(powersetCard half (univ : Finset Cell)) := by
  rw [TablePart.card_disjoint_powersetCard, card_powersetCard, card_univ, size]
  exact two_pow_mul_choose_sub_le positive _

example := two_pow_mul_card_missing_le (Cell := Fin 2) (half := 1) one_pos (Fintype.card_fin 2) {0}

/-- **The first-moment bound over the blocks of one shape.** Of the half splits of a table, those
that miss some block of `height` rows and `width` columns have share at most
`C(rows, height) C(columns, width) 2 ^ (-height * width)`. -/
lemma two_pow_mul_card_missing_block_le {Row Column : Type*} [Fintype Row] [Fintype Column]
    [DecidableEq Row] [DecidableEq Column] {half : ℕ} (positive : 0 < half)
    (size : Fintype.card (Row × Column) = 2 * half) (height width : ℕ) :
    2 ^ (height * width) * #{Ω ∈ powersetCard half (univ : Finset (Row × Column)) |
        ∃ rows ∈ powersetCard height (univ : Finset Row),
          ∃ columns ∈ powersetCard width (univ : Finset Column), Disjoint Ω (rows ×ˢ columns)} ≤
      (Fintype.card Row).choose height * (Fintype.card Column).choose width *
        #(powersetCard half (univ : Finset (Row × Column))) := by
  have cover : {Ω ∈ powersetCard half (univ : Finset (Row × Column)) |
        ∃ rows ∈ powersetCard height (univ : Finset Row),
          ∃ columns ∈ powersetCard width (univ : Finset Column), Disjoint Ω (rows ×ˢ columns)} ⊆
      (powersetCard height (univ : Finset Row) ×ˢ powersetCard width (univ : Finset Column)).biUnion
        fun block => {Ω ∈ powersetCard half (univ : Finset (Row × Column)) |
          Disjoint Ω (block.1 ×ˢ block.2)} := by
    intro Ω member
    obtain ⟨drawn, rows, rows_mem, columns, columns_mem, disjoint⟩ := mem_filter.1 member
    exact mem_biUnion.2 ⟨(rows, columns), mem_product.2 ⟨rows_mem, columns_mem⟩,
      mem_filter.2 ⟨drawn, disjoint⟩⟩
  refine (Nat.mul_le_mul_left _ ((card_le_card cover).trans card_biUnion_le)).trans ?_
  rw [mul_sum]
  refine (sum_le_card_nsmul _ _ (#(powersetCard half (univ : Finset (Row × Column))))
    fun block member => ?_).trans_eq ?_
  · obtain ⟨rows_mem, columns_mem⟩ := mem_product.1 member
    have area : #(block.1 ×ˢ block.2) = height * width := by
      rw [card_product, (mem_powersetCard.1 rows_mem).2, (mem_powersetCard.1 columns_mem).2]
    rw [← area]
    exact two_pow_mul_card_missing_le positive size _
  · rw [card_product, card_powersetCard, card_powersetCard, card_univ, card_univ, smul_eq_mul]

example := two_pow_mul_card_missing_block_le (Row := Fin 2) (Column := Fin 1) (half := 1) one_pos
  rfl 1 1

end Transformer.Grokking.FlatSpectrum.DivisionSum
