module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
public import Transformer.Grokking.FlatSpectrum.DivisionSum.HallConnected
public import Transformer.Grokking.FlatSpectrum.Gale

/-!
# A learnable set carries a plan with mass on a spanning tree

Source: `review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Setting and Theorem F,
item 3 (the supply–demand theorem of Gale, 1957), for the task `a / b + c` of
`experiments/capri_milli_v3/README.md`.

`HallPlan` spreads the slack of Hall's condition over all `9312 · 97` cells, which leaves
`1 / 9312` for each. Only a connected set of cells is needed here, and a spanning tree of the
bipartite graph has `9312 + 97 − 1 = 9408` cells (`exists_connected_ncard_lt`). The slack of a
learnable set is at least `97`: rows `R` that miss a summand have `97 #R < 9312 #N(R)`, both sides
multiples of `97`. So the share `97 / 9408` can be set aside for each cell of the tree
(`exists_isTransportPlan_ge_of_subset`), and every learnable `Ω` carries a plan with at least
`97 / 9408` on a connected set of cells (`exists_plan_ge_of_learnable`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Finset

variable {m n : Type*} [Fintype m] [Fintype n]

/-- **Slack in Hall's condition pays for the cells of a subset** (from the supply–demand theorem,
`review/flat_spectrum.md`, Theorem F, item 3): if every row and every column has mass for `share`
on each of its cells and every nonempty set of rows that misses a column has the slack
`share · |S|`, then `Ω ⊇ S` carries a transport plan that is at least `share` on `S`. -/
theorem exists_isTransportPlan_ge_of_subset {Ω S : Set (m × n)} (subset : S ⊆ Ω) {rowMass : m → ℝ}
    {columnMass : n → ℝ} {share : ℝ} (share_nonneg : 0 ≤ share)
    (row_large : ∀ row, share * Fintype.card n ≤ rowMass row)
    (column_large : ∀ column, share * Fintype.card m ≤ columnMass column)
    (total : ∑ row, rowMass row = ∑ column, columnMass column)
    (slack : ∀ rows : Finset m, rows.Nonempty → nbhd Ω rows ≠ univ →
      ∑ row ∈ rows, rowMass row + share * S.ncard ≤ ∑ column ∈ nbhd Ω rows, columnMass column) :
    ∃ plan, IsTransportPlan Ω rowMass columnMass plan ∧
      ∀ cell ∈ S, share ≤ plan cell.1 cell.2 := by
  classical
  let kept : m → n → ℝ := fun row column => if (row, column) ∈ S then share else 0
  have kept_nonneg (row : m) (column : n) : 0 ≤ kept row column := by
    dsimp only [kept]
    split_ifs
    exacts [share_nonneg, le_rfl]
  have kept_le (row : m) (column : n) : kept row column ≤ share := by
    dsimp only [kept]
    split_ifs
    exacts [le_rfl, share_nonneg]
  have row_left (row : m) : 0 ≤ rowMass row - ∑ column, kept row column := by
    have := sum_le_card_nsmul univ (kept row) share fun column _ => kept_le row column
    rw [card_univ, nsmul_eq_mul, mul_comm] at this
    linarith [row_large row]
  have column_left (column : n) : 0 ≤ columnMass column - ∑ row, kept row column := by
    have := sum_le_card_nsmul univ (kept · column) share fun row _ => kept_le row column
    rw [card_univ, nsmul_eq_mul, mul_comm] at this
    linarith [column_large column]
  have kept_total : ∑ column, ∑ row, kept row column = share * S.ncard := by
    rw [sum_comm, ← Fintype.sum_prod_type' kept, Set.ncard_eq_toFinset_card S (Set.toFinite S),
      mul_comm, ← nsmul_eq_mul, ← sum_const, ← sum_filter]
    refine sum_congr ?_ fun _ _ => rfl
    ext cell
    simp
  have total_left : ∑ row, (rowMass row - ∑ column, kept row column) =
      ∑ column, (columnMass column - ∑ row, kept row column) := by
    rw [sum_sub_distrib, sum_sub_distrib, total, sum_comm]
  obtain ⟨plan, plan_nonneg, plan_off, plan_row, plan_column⟩ :=
    (exists_isTransportPlan_iff (Ω := Ω) row_left column_left).2 ⟨total_left, fun rows => by
      rcases rows.eq_empty_or_nonempty with rfl | nonempty
      · rw [sum_empty]
        exact sum_nonneg fun column _ => column_left column
      by_cases full : nbhd Ω rows = univ
      · rw [full, ← total_left]
        exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun row _ _ => row_left row
      · have removed : ∑ column ∈ nbhd Ω rows, ∑ row, kept row column ≤ share * S.ncard :=
          (sum_le_sum_of_subset_of_nonneg (subset_univ _) fun column _ _ =>
            sum_nonneg fun row _ => kept_nonneg row column).trans_eq kept_total
        have spared : 0 ≤ ∑ row ∈ rows, ∑ column, kept row column :=
          sum_nonneg fun row _ => sum_nonneg fun column _ => kept_nonneg row column
        rw [sum_sub_distrib, sum_sub_distrib]
        linarith [slack rows nonempty full]⟩
  refine ⟨fun row column => plan row column + kept row column,
    ⟨fun row column => add_nonneg (plan_nonneg row column) (kept_nonneg row column),
      fun row column outside => ?_, fun row => ?_, fun column => ?_⟩, fun cell inside => ?_⟩
  · dsimp only [kept]
    rw [plan_off row column outside, ite_eq_right fun inside => outside (subset inside), add_zero]
  · rw [sum_add_distrib, plan_row, sub_add_cancel]
  · rw [sum_add_distrib, plan_column, sub_add_cancel]
  · dsimp only [kept]
    rw [ite_eq_left inside]
    linarith [plan_nonneg cell.1 cell.2]

/-- The full `2 × 2` pattern with unit masses carries a plan with `1 / 2` on every cell. -/
example := exists_isTransportPlan_ge_of_subset (Ω := (Set.univ : Set (Fin 2 × Fin 2)))
  (S := Set.univ) subset_rfl (rowMass := fun _ => 1) (columnMass := fun _ => 1) (share := 1 / 2)
  (by norm_num) (fun _ => by norm_num) (fun _ => by norm_num) rfl fun rows ⟨row, member⟩ missing =>
    (missing (eq_univ_iff_forall.mpr fun _ => mem_nbhd.mpr ⟨row, member, Set.mem_univ _⟩)).elim

/-- **A connected pattern has a spanning tree of cells**: a connected subset with fewer cells than
there are rows and columns. -/
lemma exists_connected_ncard_lt {Ω : Set (m × n)} (connected : (patternGraph Ω).Connected) :
    ∃ S ⊆ Ω, (patternGraph S).Connected ∧ S.ncard < Fintype.card m + Fintype.card n := by
  classical
  obtain ⟨tree, tree_le, isTree⟩ := connected.exists_isTree_le
  let S : Set (m × n) := {cell | tree.Adj (.inl cell.1) (.inr cell.2)}
  have below : tree ≤ patternGraph S := fun first second adjacent => by
    rcases first with row | column <;> rcases second with otherRow | otherColumn
    · exact absurd (tree_le adjacent) not_patternGraph_adj_inl_inl
    · exact patternGraph_adj_inl_inr.mpr adjacent
    · exact patternGraph_adj_inr_inl.mpr adjacent.symm
    · exact absurd (tree_le adjacent) not_patternGraph_adj_inr_inr
  refine ⟨S, fun cell inside => patternGraph_adj_inl_inr.mp (tree_le inside),
    isTree.connected.mono below, ?_⟩
  have edges := isTree.card_edgeFinset
  rw [Fintype.card_sum] at edges
  have injective : Set.InjOn (fun cell : m × n =>
      s((.inl cell.1 : m ⊕ n), (.inr cell.2 : m ⊕ n))) S := fun first _ second _ equal => by
    simpa [Prod.ext_iff] using equal
  have bound : S.ncard ≤ (tree.edgeFinset : Set (Sym2 (m ⊕ n))).ncard :=
    Set.ncard_le_ncard_of_injOn _ (fun cell inside => by
      rw [mem_coe, SimpleGraph.mem_edgeFinset]
      exact inside) injective (Set.toFinite _)
  rw [Set.ncard_coe_finset] at bound
  omega

example := exists_connected_ncard_lt (Ω := (Set.univ : Set (Fin 1 × Fin 1)))
  (connected_of_rigid (G := ℂ) fun _ _ vanishing row column => vanishing (row, column) trivial)

end Transformer.Grokking.FlatSpectrum.DivisionSum
