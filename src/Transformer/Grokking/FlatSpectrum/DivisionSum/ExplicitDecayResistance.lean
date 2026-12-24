module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayAlignment
public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayWalk

/-!
# The resistance of a transport plan

Source: `review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Setting ("rigid" and
"connected"), for the task `a / b + c` of `experiments/capri_milli_v3/README.md`.

A number `ρ` is a resistance of the plan `T` when every cell, seen or not, has

    ‖x_i − y_j‖² ≤ ρ ∑ T_kl ‖x_k − y_l‖²    for all factors `x`, `y`

(`IsResistance`), as if `T` were the conductances of an electrical network. It is what rigidity of
the pattern becomes for factors that are aligned only approximately.

* A Poincaré constant `P`, with the sum over all cells on the left, is a resistance
  (`isResistance_of_poincare`).
* The plan `1` of the full table has the resistance `1` (`isResistance_one`).
* A plan with `T ≥ δ > 0` on a connected set of cells has the resistance `2 N / δ`, `N` the
  number of columns (`isResistance_of_connected`): a path has at most `2 N` edges, and
  `‖x_i − y_j‖²` is at most their number times the sum of the squared changes along it.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset

variable {m n : Type*} [Fintype m] [Fintype n]

/-- `ρ` bounds `‖x_i − y_j‖²` in every cell by `ρ ∑ T_kl ‖x_k − y_l‖²`, for all factors. -/
def IsResistance (plan : m → n → ℝ) (resistance : ℝ) : Prop :=
  ∀ (width : ℕ) (rowFactor : Matrix m (Fin width) ℂ) (columnFactor : Matrix n (Fin width) ℂ)
    (row : m) (column : n),
    ∑ index, ‖rowFactor row index - columnFactor column index‖ ^ 2 ≤
      resistance * misalignment plan rowFactor columnFactor

/-- A resistance of a plan is positive: the factors `x = 1` and `y = 0` differ. -/
lemma IsResistance.pos [Nonempty m] [Nonempty n] {plan : m → n → ℝ} {resistance : ℝ}
    (plan_nonneg : ∀ row column, 0 ≤ plan row column) (bound : IsResistance plan resistance) :
    0 < resistance := by
  by_contra negative
  have row := Classical.arbitrary m
  have column := Classical.arbitrary n
  have unit := bound 1 (of fun _ _ => 1) 0 row column
  have aligned := misalignment_nonneg plan_nonneg (of fun _ (_ : Fin 1) => (1 : ℂ)) 0
  have := mul_nonpos_of_nonpos_of_nonneg (not_lt.mp negative) aligned
  norm_num at unit
  linarith

/-- **A Poincaré constant is a resistance**: a bound on the sum over all cells bounds each. -/
lemma isResistance_of_poincare {plan : m → n → ℝ} {poincare : ℝ}
    (bound : ∀ (width : ℕ) (rowFactor : Matrix m (Fin width) ℂ)
      (columnFactor : Matrix n (Fin width) ℂ),
      ∑ row, ∑ column, ∑ index, ‖rowFactor row index - columnFactor column index‖ ^ 2 ≤
        poincare * misalignment plan rowFactor columnFactor) : IsResistance plan poincare := by
  intro width rowFactor columnFactor row column
  refine le_trans ?_ (bound width rowFactor columnFactor)
  have inner := single_le_sum (f := fun other =>
    ∑ index, ‖rowFactor row index - columnFactor other index‖ ^ 2)
    (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ column)
  exact inner.trans (single_le_sum (f := fun other => ∑ column,
    ∑ index, ‖rowFactor other index - columnFactor column index‖ ^ 2)
    (fun _ _ => sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ row))

/-- The plan `1` of the full table has the resistance `1`. -/
lemma isResistance_one : IsResistance (fun (_ : m) (_ : n) => 1) 1 :=
  isResistance_of_poincare fun width rowFactor columnFactor => by simp [misalignment]

/-- The bound on the sum over all cells, for the plan `1`. -/
example := isResistance_of_poincare (m := Fin 1) (n := Fin 1) (plan := fun _ _ => 1) (poincare := 1)
  fun width rowFactor columnFactor => by simp [misalignment]

example := isResistance_one (m := Fin 2) (n := Fin 2) |>.pos fun _ _ => zero_le_one

/-- The changes across the edges of a path, all in cells of `S`, are changes in distinct cells of
`S`. -/
lemma sum_edgeChange_le_of_isPath {S : Set (m × n)} (potential : m ⊕ n → ℂ)
    {start finish : m ⊕ n} {walk : (patternGraph S).Walk start finish} (path : walk.IsPath) :
    (walk.edges.map (edgeChange potential)).sum ≤ ∑ cell ∈ (Set.toFinite S).toFinset,
      ‖potential (.inl cell.1) - potential (.inr cell.2)‖ ^ 2 := by
  classical
  rw [← List.sum_toFinset _ (SimpleGraph.Walk.edges_nodup_of_support_nodup path.support_nodup)]
  have injective : Function.Injective fun cell : m × n =>
      s((.inl cell.1 : m ⊕ n), (.inr cell.2 : m ⊕ n)) := fun first second equal => by
    simpa [Prod.ext_iff] using equal
  have image : ∑ edge ∈ (Set.toFinite S).toFinset.image (fun cell : m × n =>
      s((.inl cell.1 : m ⊕ n), (.inr cell.2 : m ⊕ n))), edgeChange potential edge =
      ∑ cell ∈ (Set.toFinite S).toFinset,
        ‖potential (.inl cell.1) - potential (.inr cell.2)‖ ^ 2 := by
    rw [sum_image injective.injOn]
    exact sum_congr rfl fun _ _ => edgeChange_mk _ _ _
  rw [← image]
  refine sum_le_sum_of_subset_of_nonneg (fun edge member => ?_)
    fun edge _ _ => edgeChange_nonneg _ _
  have adjacent := walk.edges_subset_edgeSet (List.mem_toFinset.mp member)
  rw [mem_image]
  induction edge using Sym2.ind with
  | mk first second =>
    rw [SimpleGraph.mem_edgeSet] at adjacent
    rcases first with row | column <;> rcases second with otherRow | otherColumn
    · exact absurd adjacent not_patternGraph_adj_inl_inl
    · exact ⟨(row, otherColumn),
        (Set.toFinite S).mem_toFinset.mpr (patternGraph_adj_inl_inr.mp adjacent), rfl⟩
    · exact ⟨(otherRow, column),
        (Set.toFinite S).mem_toFinset.mpr (patternGraph_adj_inr_inl.mp adjacent), Sym2.eq_swap⟩
    · exact absurd adjacent not_patternGraph_adj_inr_inr

example := sum_edgeChange_le_of_isPath (S := (Set.univ : Set (Fin 1 × Fin 1))) (fun _ => 1)
  (walk := .nil (u := .inl 0)) .nil

/-- **The resistance of a plan bounded below on a connected set**: if the cells `S` connect the
rows and the columns and carry at least `δ > 0` each, `2 N / δ` is a resistance of the plan. -/
theorem isResistance_of_connected {plan : m → n → ℝ} {S : Set (m × n)} {lower : ℝ}
    (lower_pos : 0 < lower) (plan_nonneg : ∀ row column, 0 ≤ plan row column)
    (connected : (patternGraph S).Connected)
    (bounded : ∀ cell ∈ S, lower ≤ plan cell.1 cell.2) :
    IsResistance plan (2 * Fintype.card n / lower) := by
  intro width rowFactor columnFactor row column
  obtain ⟨walk, path⟩ := connected.preconnected.exists_isPath (.inl row) (.inr column)
  have length_le : (walk.length : ℝ) ≤ 2 * Fintype.card n := by
    exact_mod_cast length_le_two_mul_card_of_isPath path
  have coordinate (index : Fin width) :
      ‖rowFactor row index - columnFactor column index‖ ^ 2 ≤ 2 * Fintype.card n *
        ∑ cell ∈ (Set.toFinite S).toFinset,
          ‖rowFactor cell.1 index - columnFactor cell.2 index‖ ^ 2 := by
    have change := (norm_sq_sub_le_length_mul_sum
      (Sum.elim (rowFactor · index) (columnFactor · index)) walk).trans
      (mul_le_mul_of_nonneg_left (sum_edgeChange_le_of_isPath _ path) walk.length.cast_nonneg)
    simp only [Sum.elim_inl, Sum.elim_inr] at change
    exact change.trans (mul_le_mul_of_nonneg_right length_le
      (sum_nonneg fun _ _ => sq_nonneg _))
  have seen : lower * ∑ cell ∈ (Set.toFinite S).toFinset,
      ∑ index, ‖rowFactor cell.1 index - columnFactor cell.2 index‖ ^ 2 ≤
      misalignment plan rowFactor columnFactor := by
    rw [misalignment, ← Fintype.sum_prod_type' fun row column => plan row column *
      ∑ index, ‖rowFactor row index - columnFactor column index‖ ^ 2, mul_sum]
    refine (sum_le_sum fun cell member => ?_).trans
      (sum_le_sum_of_subset_of_nonneg (subset_univ _) fun cell _ _ =>
        mul_nonneg (plan_nonneg _ _) (sum_nonneg fun _ _ => sq_nonneg _))
    exact mul_le_mul_of_nonneg_right (bounded cell ((Set.toFinite S).mem_toFinset.mp member))
      (sum_nonneg fun _ _ => sq_nonneg _)
  calc ∑ index, ‖rowFactor row index - columnFactor column index‖ ^ 2
      ≤ ∑ index, 2 * Fintype.card n * ∑ cell ∈ (Set.toFinite S).toFinset,
          ‖rowFactor cell.1 index - columnFactor cell.2 index‖ ^ 2 :=
        sum_le_sum fun index _ => coordinate index
    _ = 2 * Fintype.card n / lower * (lower * ∑ cell ∈ (Set.toFinite S).toFinset,
          ∑ index, ‖rowFactor cell.1 index - columnFactor cell.2 index‖ ^ 2) := by
        rw [← mul_sum, sum_comm]
        field_simp
    _ ≤ 2 * Fintype.card n / lower * misalignment plan rowFactor columnFactor :=
        mul_le_mul_of_nonneg_left seen (by positivity)

/-- The `1 × 1` table with the plan `1`. -/
example := isResistance_of_connected (m := Fin 1) (n := Fin 1) (plan := fun _ _ => 1)
  (S := Set.univ) one_pos (fun _ _ => zero_le_one)
  (connected_of_rigid (G := ℂ) fun _ _ vanishing row column => vanishing (row, column) trivial)
  fun _ _ => le_rfl

end Transformer.Grokking.FlatSpectrum.DivisionSum
