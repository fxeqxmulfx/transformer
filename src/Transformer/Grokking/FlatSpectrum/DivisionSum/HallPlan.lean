module

public import Transformer.Grokking.FlatSpectrum.Gale

/-!
# Slack in Hall's condition gives a plan positive on every cell

Source: `review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Theorem F, item 3: the
supply–demand theorem (Gale, 1957), here `exists_isTransportPlan_iff`. Its plan is carried by
some cells of `Ω`; this file gives a plan with mass on every cell (`exists_isTransportPlan_ge`).

Let every nonempty set of rows `R` that misses a column have
`∑_R α + share · #ι · #κ ≤ ∑_{N(R)} β`. Take `share` off the row mass and the column mass once for
every cell of `Ω`. The rows `R` only lose, and the columns `N(R)` lose at most `share` for each of
at most `#ι · #κ` cells, so Hall's condition survives. A set `R` that meets every column needs no
slack, because the masses that are left still have equal totals. The supply–demand theorem gives a
plan for them, and `share` goes back on every cell of `Ω`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Finset

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- **Slack in Hall's condition pays for every cell** (from the supply–demand theorem,
`review/flat_spectrum.md`, Theorem F, item 3). Let the totals agree, let every row and every
column have mass for `share` on each of its cells, and let every nonempty set of rows that misses
a column have slack at least `share · #ι · #κ`. Then `Ω` carries a transport plan that is at least
`share` on every cell of `Ω`. -/
theorem exists_isTransportPlan_ge {Ω : Set (ι × κ)} {rowMass : ι → ℝ} {columnMass : κ → ℝ}
    {share : ℝ} (share_nonneg : 0 ≤ share)
    (row_large : ∀ row, share * Fintype.card κ ≤ rowMass row)
    (column_large : ∀ column, share * Fintype.card ι ≤ columnMass column)
    (total : ∑ row, rowMass row = ∑ column, columnMass column)
    (slack : ∀ rows : Finset ι, rows.Nonempty → nbhd Ω rows ≠ univ →
      ∑ row ∈ rows, rowMass row + share * (Fintype.card ι * Fintype.card κ) ≤
        ∑ column ∈ nbhd Ω rows, columnMass column) :
    ∃ plan, IsTransportPlan Ω rowMass columnMass plan ∧
      ∀ row column, (row, column) ∈ Ω → share ≤ plan row column := by
  classical
  let cell : ι → κ → ℝ := fun row column => if (row, column) ∈ Ω then share else 0
  have cell_nonneg (row : ι) (column : κ) : 0 ≤ cell row column := by
    dsimp only [cell]
    split_ifs
    exacts [share_nonneg, le_rfl]
  have cell_le (row : ι) (column : κ) : cell row column ≤ share := by
    dsimp only [cell]
    split_ifs
    exacts [le_rfl, share_nonneg]
  have row_sum_le (row : ι) : ∑ column, cell row column ≤ share * Fintype.card κ :=
    (sum_le_sum fun column _ => cell_le row column).trans_eq (by
      rw [sum_const, card_univ, nsmul_eq_mul, mul_comm])
  have column_sum_le (column : κ) : ∑ row, cell row column ≤ share * Fintype.card ι :=
    (sum_le_sum fun row _ => cell_le row column).trans_eq (by
      rw [sum_const, card_univ, nsmul_eq_mul, mul_comm])
  have row_left (row : ι) : 0 ≤ rowMass row - ∑ column, cell row column := by
    linarith [row_sum_le row, row_large row]
  have column_left (column : κ) : 0 ≤ columnMass column - ∑ row, cell row column := by
    linarith [column_sum_le column, column_large column]
  have total_left : ∑ row, (rowMass row - ∑ column, cell row column) =
      ∑ column, (columnMass column - ∑ row, cell row column) := by
    rw [sum_sub_distrib, sum_sub_distrib, total, sum_comm]
  obtain ⟨plan, plan_nonneg, plan_off, plan_row, plan_column⟩ :=
    (exists_isTransportPlan_iff (Ω := Ω) row_left column_left).2 ⟨total_left, fun rows => by
      rcases rows.eq_empty_or_nonempty with rfl | nonempty
      · rw [sum_empty]
        exact sum_nonneg fun column _ => column_left column
      by_cases full : nbhd Ω rows = univ
      · rw [full, ← total_left]
        exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun row _ _ => row_left row
      · have removed : ∑ column ∈ nbhd Ω rows, ∑ row, cell row column ≤
            share * (Fintype.card ι * Fintype.card κ) :=
          calc ∑ column ∈ nbhd Ω rows, ∑ row, cell row column
              ≤ ∑ column, ∑ row, cell row column :=
                sum_le_sum_of_subset_of_nonneg (subset_univ _) fun column _ _ =>
                  sum_nonneg fun row _ => cell_nonneg row column
            _ ≤ ∑ _column : κ, share * Fintype.card ι :=
                sum_le_sum fun column _ => column_sum_le column
            _ = share * (Fintype.card ι * Fintype.card κ) := by
                rw [sum_const, card_univ, nsmul_eq_mul, mul_left_comm,
                  mul_comm (Fintype.card κ : ℝ)]
        have kept : 0 ≤ ∑ row ∈ rows, ∑ column, cell row column :=
          sum_nonneg fun row _ => sum_nonneg fun column _ => cell_nonneg row column
        rw [sum_sub_distrib, sum_sub_distrib]
        linarith [slack rows nonempty full]⟩
  refine ⟨fun row column => plan row column + cell row column,
    ⟨fun row column => add_nonneg (plan_nonneg row column) (cell_nonneg row column),
      fun row column outside => ?_, fun row => ?_, fun column => ?_⟩, fun row column inside => ?_⟩
  · dsimp only [cell]
    rw [plan_off row column outside, ite_eq_right outside, add_zero]
  · rw [sum_add_distrib, plan_row, sub_add_cancel]
  · rw [sum_add_distrib, plan_column, sub_add_cancel]
  · dsimp only [cell]
    rw [ite_eq_left inside]
    linarith [plan_nonneg row column]

/-- The full `2 × 2` pattern with unit masses carries a plan that is at least `1 / 2` on every
cell. -/
example := exists_isTransportPlan_ge (Ω := (Set.univ : Set (Fin 2 × Fin 2)))
  (rowMass := fun _ => 1) (columnMass := fun _ => 1) (share := 1 / 2) (by norm_num)
  (fun _ => by norm_num) (fun _ => by norm_num) rfl fun rows ⟨row, member⟩ missing =>
    (missing (eq_univ_iff_forall.mpr fun _ => mem_nbhd.mpr ⟨row, member, Set.mem_univ _⟩)).elim

end Transformer.Grokking.FlatSpectrum.DivisionSum
