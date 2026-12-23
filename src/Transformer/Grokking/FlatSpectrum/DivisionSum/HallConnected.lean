module

public import Transformer.Grokking.FlatSpectrum.PatternGraph
public import Transformer.Grokking.FlatSpectrum.Transport

/-!
# The strict Hall condition is connectivity

Source: `review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Setting (rigidity is
connectivity of the bipartite graph of `Ω`) and Theorem F, item 3 (Hall's weighted condition).
The strict condition is `∑_R α < ∑_{N(R)} β` for every nonempty set of rows `R` that misses a
column (`StrictHall`). Here the totals of `α` and `β` agree.

* `StrictHall.connected`: it connects all rows and columns. Let `R` and `C` be the rows and the
  columns of one component. Then `N(R) ⊆ C` and `N(Rᶜ) ⊆ Cᶜ`, and the two strict inequalities add
  up to `∑ α < ∑ β`, against the equal totals.
* `strictHall_of_connected`: conversely, if the positive cells of a transport plan connect all
  rows and columns, the condition is strict. Equality for `R` would leave no mass between `Rᶜ` and
  `N(R)`, and `R ∪ N(R)` would be cut off from the columns that `R` misses.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Finset SimpleGraph

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- **The strict Hall condition**: every nonempty set of rows `R` that misses some column has
`∑_R α < ∑_{N(R)} β`, where `N(R)` are the columns it meets in `Ω`. -/
def StrictHall (Ω : Set (ι × κ)) (rowMass : ι → ℝ) (columnMass : κ → ℝ) : Prop :=
  ∀ rows : Finset ι, rows.Nonempty → nbhd Ω rows ≠ univ →
    ∑ row ∈ rows, rowMass row < ∑ column ∈ nbhd Ω rows, columnMass column

/-- **The strict Hall condition connects the pattern** (`review/flat_spectrum.md`, Setting and
Theorem F, item 3): for nonnegative masses with equal totals, all rows and all columns lie in one
component of the bipartite graph of `Ω`. -/
theorem StrictHall.connected [Nonempty ι] [Nonempty κ] {Ω : Set (ι × κ)} {rowMass : ι → ℝ}
    {columnMass : κ → ℝ} (strict : StrictHall Ω rowMass columnMass)
    (rowMass_nonneg : ∀ row, 0 ≤ rowMass row) (columnMass_nonneg : ∀ column, 0 ≤ columnMass column)
    (total : ∑ row, rowMass row = ∑ column, columnMass column) :
    (patternGraph Ω).Connected := by
  classical
  obtain ⟨root⟩ := ‹Nonempty ι›
  let rows : Finset ι := univ.filter fun row => (patternGraph Ω).Reachable (.inl root) (.inl row)
  let columns : Finset κ :=
    univ.filter fun column => (patternGraph Ω).Reachable (.inl root) (.inr column)
  have mem_rows (row : ι) : row ∈ rows ↔ (patternGraph Ω).Reachable (.inl root) (.inl row) := by
    simp [rows]
  have mem_columns (column : κ) :
      column ∈ columns ↔ (patternGraph Ω).Reachable (.inl root) (.inr column) := by
    simp [columns]
  have root_mem : root ∈ rows := (mem_rows root).mpr (Reachable.refl _)
  -- A row without cells would have negative mass.
  have row_meets (row : ι) : ∃ column, (row, column) ∈ Ω := by
    by_contra! isolated
    have empty : nbhd Ω {row} = ∅ := eq_empty_iff_forall_notMem.mpr fun column member => by
      obtain ⟨other, other_mem, cell⟩ := mem_nbhd.mp member
      exact isolated column (mem_singleton.mp other_mem ▸ cell)
    have negative := strict {row} (singleton_nonempty row)
      (by rw [empty]; exact univ_nonempty.ne_empty.symm)
    rw [empty, sum_empty, sum_singleton] at negative
    exact negative.not_ge (rowMass_nonneg row)
  have inside : nbhd Ω rows ⊆ columns := fun column member => by
    obtain ⟨row, row_mem, cell⟩ := mem_nbhd.mp member
    exact (mem_columns column).mpr
      (((mem_rows row).mp row_mem).trans (patternGraph_adj_inl_inr.mpr cell).reachable)
  have outside : nbhd Ω rowsᶜ ⊆ columnsᶜ := fun column member => by
    obtain ⟨row, row_mem, cell⟩ := mem_nbhd.mp member
    refine mem_compl.mpr fun column_mem => mem_compl.mp row_mem ((mem_rows row).mpr ?_)
    exact ((mem_columns column).mp column_mem).trans (patternGraph_adj_inr_inl.mpr cell).reachable
  have mass_mono {small large : Finset κ} (subset : small ⊆ large) :
      ∑ column ∈ small, columnMass column ≤ ∑ column ∈ large, columnMass column :=
    sum_le_sum_of_subset_of_nonneg subset fun column _ _ => columnMass_nonneg column
  have columns_full : columns = univ := by
    by_contra partly
    have first := (strict rows ⟨root, root_mem⟩
      fun full => partly (univ_subset_iff.mp (full ▸ inside))).trans_le (mass_mono inside)
    rcases rowsᶜ.eq_empty_or_nonempty with none | nonempty
    · rw [(compl_eq_empty_iff rows).mp none, total] at first
      exact first.not_ge (mass_mono (subset_univ _))
    · obtain ⟨column, cell⟩ := row_meets root
      have column_mem : column ∈ columns := inside (mem_nbhd.mpr ⟨root, root_mem, cell⟩)
      have second := (strict rowsᶜ nonempty fun full =>
        mem_compl.mp (outside (full ▸ mem_univ column)) column_mem).trans_le (mass_mono outside)
      linarith [sum_add_sum_compl rows rowMass, sum_add_sum_compl columns columnMass]
  have rows_full (row : ι) : row ∈ rows := by
    by_contra missing
    obtain ⟨column, cell⟩ := row_meets row
    have := outside (mem_nbhd.mpr ⟨row, mem_compl.mpr missing, cell⟩)
    rw [columns_full] at this
    exact mem_compl.mp this (mem_univ column)
  have reach : ∀ vertex, (patternGraph Ω).Reachable (.inl root) vertex
    | .inl row => (mem_rows row).mp (rows_full row)
    | .inr column => (mem_columns column).mp (columns_full ▸ mem_univ column)
  exact (connected_iff _).mpr
    ⟨fun first second => (reach first).symm.trans (reach second), ⟨.inl root⟩⟩

/-- **A connected plan makes the condition strict** (`review/flat_spectrum.md`, Setting and
Theorem F, item 3): if the positive cells of a transport plan on `Ω` connect all rows and columns,
every nonempty set of rows that misses a column has less mass than the columns it meets. -/
theorem strictHall_of_connected {Ω : Set (ι × κ)} {rowMass : ι → ℝ} {columnMass : κ → ℝ}
    {plan : ι → κ → ℝ} (isPlan : IsTransportPlan Ω rowMass columnMass plan)
    (connected : (patternGraph {cell : ι × κ | 0 < plan cell.1 cell.2}).Connected) :
    StrictHall Ω rowMass columnMass := by
  classical
  intro rows ⟨root, root_mem⟩ missing
  by_contra! tight
  obtain ⟨plan_nonneg, plan_off, plan_row, plan_column⟩ := isPlan
  obtain ⟨column, column_notMem⟩ : ∃ column, column ∉ nbhd Ω rows := by
    by_contra! full
    exact missing (eq_univ_iff_forall.mpr full)
  have row_mass : ∑ row ∈ rows, rowMass row =
      ∑ column ∈ nbhd Ω rows, ∑ row ∈ rows, plan row column := by
    rw [sum_comm]
    refine sum_congr rfl fun row row_mem => ?_
    rw [← plan_row row]
    exact (sum_subset (subset_univ _) fun column _ column_out =>
      plan_off row column fun cell => column_out (mem_nbhd.mpr ⟨row, row_mem, cell⟩)).symm
  have column_mass : ∑ column ∈ nbhd Ω rows, columnMass column =
      ∑ row ∈ rows, rowMass row + ∑ column ∈ nbhd Ω rows, ∑ row ∈ rowsᶜ, plan row column := by
    rw [row_mass, ← sum_add_distrib]
    exact sum_congr rfl fun column _ => by rw [sum_add_sum_compl, plan_column]
  have leak_nonneg (column : κ) : 0 ≤ ∑ row ∈ rowsᶜ, plan row column :=
    sum_nonneg fun row _ => plan_nonneg row column
  have leak_zero : ∑ column ∈ nbhd Ω rows, ∑ row ∈ rowsᶜ, plan row column = 0 :=
    le_antisymm (by linarith) (sum_nonneg fun column _ => leak_nonneg column)
  -- The potential `1` on `R` and `−1` on `N(R)` vanishes on every positive cell.
  have cancel := rigid_of_preconnected (G := ℤ) connected.preconnected
    (fun row => if row ∈ rows then 1 else 0) (fun column => if column ∈ nbhd Ω rows then -1 else 0)
    (fun cell (positive : 0 < plan cell.1 cell.2) => by
      have cell_mem : cell ∈ Ω := by
        by_contra out
        exact positive.ne' (plan_off cell.1 cell.2 out)
      by_cases row_mem : cell.1 ∈ rows
      · rw [ite_eq_left row_mem, ite_eq_left (mem_nbhd.mpr ⟨cell.1, row_mem, cell_mem⟩)]
        rfl
      · have column_out : cell.2 ∉ nbhd Ω rows := fun column_mem => by
          have column_zero := (sum_eq_zero_iff_of_nonneg fun column _ => leak_nonneg column).mp
            leak_zero cell.2 column_mem
          have cell_zero := (sum_eq_zero_iff_of_nonneg fun row _ => plan_nonneg row cell.2).mp
            column_zero cell.1 (mem_compl.mpr row_mem)
          exact positive.ne' cell_zero
        rw [ite_eq_right row_mem, ite_eq_right column_out, add_zero])
    root column
  rw [ite_eq_left root_mem, ite_eq_right column_notMem] at cancel
  exact absurd cancel (by decide)

/-- The full `2 × 2` pattern has no nonempty set of rows that misses a column. -/
example : (patternGraph (Set.univ : Set (Fin 2 × Fin 2))).Connected :=
  StrictHall.connected (rowMass := fun _ => 1) (columnMass := fun _ => 1)
    (fun _ ⟨row, member⟩ missing => (missing (eq_univ_iff_forall.mpr fun _ =>
      mem_nbhd.mpr ⟨row, member, Set.mem_univ _⟩)).elim)
    (fun _ => zero_le_one) (fun _ => zero_le_one) rfl

/-- The plan `1 / 2` on the full `2 × 2` pattern is positive on every cell. -/
example : StrictHall (Set.univ : Set (Fin 2 × Fin 2)) (fun _ => 1) fun _ => 1 :=
  strictHall_of_connected (isTransportPlan_univ (fun _ => zero_le_one) (fun _ => zero_le_one) rfl
    (by simp)) (by
      refine connected_of_rigid (G := ℤ) fun row column zero first second => ?_
      exact zero (first, second) (by simp))

end Transformer.Grokking.FlatSpectrum.DivisionSum
