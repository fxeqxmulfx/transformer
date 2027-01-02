module

public import Transformer.Rotate90.CapriNanoVersionTwo.SplitDiscrepancy
public import Mathlib.Combinatorics.Hall.Basic
public import Mathlib.Tactic.FinCases

/-!
# Hall's condition after up to fifteen missing observations

Source: `experiments/capri_nano/split_robustness.md`, “Can a perfect
matching disappear?”. All degree tests refer to the original mask.
Large rectangles can be checked simultaneously by (2). The argument
below uses only counts, independently of how those tests were made.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

variable {Token : Type*} [Fintype Token] [DecidableEq Token]
  {observed removed : Finset (Token × Token)}

/-- The two degree bounds and the large rectangle conclusion of (2).
The number of observations is unrestricted. -/
def coversAdditionRectangles (observed : Finset (Token × Token)) : Prop :=
  (∀ row, 16 ≤ (univ.filter fun column => (row, column) ∈ observed).card) ∧
  (∀ column, 16 ≤ (univ.filter fun row => (row, column) ∈ observed).card) ∧
  ∀ rows columns : Finset Token, 1296 ≤ rows.card * columns.card →
    16 ≤ ((rows ×ˢ columns) ∩ observed).card

/-- The numerical test in (2) supplies the large rectangle count
simultaneously for all subsets, without enumerating the rectangles. -/
theorem coverageOfSmallCorrelations (size : Fintype.card Token ≤ 97)
    (leftDegree : ∀ row, 16 ≤ (univ.filter fun column => (row, column) ∈ observed).card)
    (rightDegree : ∀ column, 16 ≤ (univ.filter fun row => (row, column) ∈ observed).card)
    (energy : squaredCorrelations observed ≤ 1100 ^ 2) : coversAdditionRectangles observed := by
  refine ⟨leftDegree, rightDegree, ?_⟩
  intro rows columns area
  apply observedCountExceedsBudget (budget := 15) (by norm_num) energy
  have dimension : (Fintype.card Token : ℝ) ≤ 97 := by exact_mod_cast size
  have rectangle : (1296 : ℝ) ≤ rows.card * columns.card := by exact_mod_cast area
  norm_num
  linarith

-- A 36 by 36 example reaches area 1296. Omit the lower-right
-- quadrant. Each row has zero dot product with the opposite half.
private abbrev ExampleIndex := Fin 2 × Fin 18

private def threeQuadrants : Finset (ExampleIndex × ExampleIndex) :=
  univ.filter fun pair => pair.1.1 = 0 ∨ pair.2.1 = 0

example : coversAdditionRectangles threeQuadrants := by
  apply coverageOfSmallCorrelations (by norm_num [ExampleIndex])
  · rintro ⟨half, index⟩
    rw [card_filter, Fintype.sum_prod_type]
    fin_cases half <;> norm_num [Fin.sum_univ_two, threeQuadrants]
  · rintro ⟨half, index⟩
    rw [card_filter, Fintype.sum_prod_type]
    fin_cases half <;> norm_num [Fin.sum_univ_two, threeQuadrants]
  unfold squaredCorrelations
  calc
    _ ≤ ∑ pair : ExampleIndex × ExampleIndex,
        if pair.1.1 = pair.2.1 then (36 : ℝ) ^ 2 else 0 := by
      apply sum_le_sum
      rintro ⟨⟨first, row⟩, ⟨second, other⟩⟩ _
      fin_cases first <;> fin_cases second <;> by_cases same : row = other <;>
        norm_num [rowCorrelation, observationSign, threeQuadrants, ExampleIndex, same,
          Fintype.sum_prod_type, Fin.sum_univ_two]
    _ ≤ _ := by norm_num [Fintype.sum_prod_type, Fin.sum_univ_two]

/-- The full table satisfies the counting hypotheses. This example is
used below with a nonempty set of erasures. -/
theorem fullAdditionRectangles : coversAdditionRectangles (univ : Finset (Fin 97 × Fin 97)) := by
  refine ⟨by simp, by simp, ?_⟩
  intro rows columns area
  rw [inter_univ, card_product]
  omega

/-- A row or column of degree at least 16 has at most the size
of the omitted side available outside the selected rectangle. -/
theorem observedRectangleCapacity (covered : coversAdditionRectangles observed)
    (rows columns : Finset Token) :
    rows.card * 16 ≤ ((rows ×ˢ columns) ∩ observed).card + rows.card * columnsᶜ.card ∧
    columns.card * 16 ≤ ((rows ×ˢ columns) ∩ observed).card + columns.card * rowsᶜ.card := by
  have restrict (axis : Finset Token) (present : Token → Prop) [DecidablePred present]
      (degree : 16 ≤ (univ.filter present).card) :
      16 ≤ (axis.filter present).card + axisᶜ.card := by
    refine degree.trans (le_trans (card_le_card ?_) (card_union_le _ _))
    intro index contained
    by_cases selected : index ∈ axis
    · exact mem_union_left _ (mem_filter.mpr ⟨selected, (mem_filter.mp contained).2⟩)
    · exact mem_union_right _ (mem_compl.mpr selected)
  have entries : ((rows ×ˢ columns) ∩ observed).card =
      ∑ row ∈ rows, ∑ column ∈ columns, if (row, column) ∈ observed then 1 else 0 := by
    rw [← filter_mem_eq_inter, card_filter, sum_product]
  rw [entries]
  constructor
  · have summed := sum_le_sum (s := rows) fun row _ => restrict columns _ (covered.1 row)
    simpa only [card_filter, sum_add_distrib, sum_const, smul_eq_mul] using summed
  · have summed := sum_le_sum (s := columns) fun column _ => restrict rows _ (covered.2.1 column)
    rw [sum_comm]
    simpa only [card_filter, sum_add_distrib, sum_const, smul_eq_mul] using summed

example := observedRectangleCapacity fullAdditionRectangles {0, 1} {22, 90}

/-- The small-side estimate in the Hall argument. The large-side
estimate follows by multiplying the two nonnegative excesses. -/
theorem fewObservationsLimitSides {rows columns edges : ℕ}
    (rowBound : rows ≤ 97) (columnBound : columns ≤ 97)
    (first : rows * 16 ≤ edges + rows * (97 - columns))
    (second : columns * 16 ≤ edges + columns * (97 - rows))
    (few : edges ≤ 15) (area : rows * columns < 1296) : rows + columns ≤ 97 := by
  by_contra! excess
  by_cases small : rows ≤ 16
  · have positive : 1 ≤ rows := by omega
    have outside : 97 - columns + 1 ≤ rows := by omega
    nlinarith [Nat.mul_le_mul_left rows outside]
  by_cases narrow : columns ≤ 16
  · have positive : 1 ≤ columns := by omega
    have outside : 97 - rows + 1 ≤ columns := by omega
    nlinarith [Nat.mul_le_mul_left columns outside]
  nlinarith

example : 1 + 96 ≤ 97 :=
  fewObservationsLimitSides (edges := 15) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide)

/-- A rectangle that loses all its edges has side lengths adding
up to at most 97. This includes rectangles with an empty side. -/
theorem erasedRectangleSides (size : Fintype.card Token = 97)
    (covered : coversAdditionRectangles observed) (few : removed.card ≤ 15)
    {rows columns : Finset Token} (erased : (rows ×ˢ columns) ∩ observed ⊆ removed) :
    rows.card + columns.card ≤ 97 := by
  have atMost := (card_le_card erased).trans few
  obtain ⟨first, second⟩ := observedRectangleCapacity covered rows columns
  rw [card_compl, size] at first second
  have small : rows.card * columns.card < 1296 := by
    by_contra! large
    have enough := covered.2.2 rows columns large
    omega
  exact fewObservationsLimitSides ((card_le_univ rows).trans_eq size)
    ((card_le_univ columns).trans_eq size) first second atMost small

example : ({0} : Finset (Fin 97)).card + ({1} : Finset (Fin 97)).card ≤ 97 :=
  erasedRectangleSides (Fintype.card_fin 97) fullAdditionRectangles
    (removed := {(0, 1)}) (by simp) (by simp)

/-- A perfect matching exists even after any fifteen erasures, by
Hall's condition for the remaining neighbors of each set of rows. -/
theorem permutationAfterErasures (size : Fintype.card Token = 97)
    (covered : coversAdditionRectangles observed) (few : removed.card ≤ 15) :
    ∃ matching : Equiv.Perm Token, ∀ row, (row, matching row) ∈ observed \ removed := by
  let neighbors := fun row => univ.filter fun column => (row, column) ∈ observed \ removed
  have hall (rows : Finset Token) : rows.card ≤ (rows.biUnion neighbors).card := by
    have erased : (rows ×ˢ (rows.biUnion neighbors)ᶜ) ∩ observed ⊆ removed := by
      intro pair inside
      obtain ⟨rectangle, present⟩ := mem_inter.mp inside
      obtain ⟨rowInside, outside⟩ := mem_product.mp rectangle
      by_contra remaining
      apply mem_compl.mp outside
      apply mem_biUnion.mpr
      exact ⟨pair.1, rowInside, mem_filter.mpr
        ⟨mem_univ _, mem_sdiff.mpr ⟨present, remaining⟩⟩⟩
    have sides := erasedRectangleSides size covered few erased
    rw [card_compl, size] at sides
    omega
  obtain ⟨assignment, injective, valid⟩ :=
    (all_card_le_biUnion_card_iff_exists_injective neighbors).mp hall
  refine ⟨Equiv.ofBijective assignment ⟨injective, Finite.injective_iff_surjective.mp injective⟩, ?_⟩
  exact fun row => (mem_filter.mp (valid row)).2

example := permutationAfterErasures (Fintype.card_fin 97) fullAdditionRectangles
  (removed := {(0, 1), (1, 0)}) (by decide)

end Transformer.Rotate90.CapriNanoVersionTwo
