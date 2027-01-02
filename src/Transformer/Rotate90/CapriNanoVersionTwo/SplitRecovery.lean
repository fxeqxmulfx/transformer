module

public import Transformer.Grokking.FlatSpectrum.ConnectedRecovery
public import Transformer.Rotate90.CapriNanoVersionTwo.ObservationCounts

/-!
# Connectivity and matching after erasing observations

Source: `experiments/capri_nano/split_robustness.md`, “Can a connected
component split off?”. Apply the bound on empty rectangles to both
crossings of a cut to force equal numbers of rows and columns. In a
small component, both directions cost edges and these costs add.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset Transformer.Grokking.FlatSpectrum

variable {Token : Type*} [Fintype Token] [DecidableEq Token]
  {observed removed : Finset (Token × Token)}

/-- Each side of a nontrivial balanced cut with at most fifteen erased
crossing edges must have at least sixteen rows, by the two degree counts. -/
theorem smallCutImpossible {side first second : ℕ} (positive : 0 < side)
    (fromRows : side * 16 ≤ first + side * side)
    (fromColumns : side * 16 ≤ second + side * side) (few : first + second ≤ 15) :
    16 ≤ side := by
  by_contra! small
  have lower : 1 ≤ side := positive
  have upper : side ≤ 15 := by omega
  nlinarith

example : 16 ≤ (17 : ℕ) :=
  smallCutImpossible (first := 8) (second := 7) (by decide) (by decide) (by decide) (by decide)

/-- A cut with no remaining crossing edge cannot have a row inside
and a column outside. The bound applies to any cut, even a union of
components chosen after removal. -/
theorem noSeparatedRectangle (size : Fintype.card Token = 97)
    (covered : coversAdditionRectangles observed) (few : removed.card ≤ 15)
    {rows columns : Finset Token}
    (forward : (rows ×ˢ columnsᶜ) ∩ observed ⊆ removed)
    (backward : (rowsᶜ ×ˢ columns) ∩ observed ⊆ removed) :
    rows.card = 0 ∨ columnsᶜ.card = 0 := by
  have firstSides := erasedRectangleSides size covered few forward
  have secondSides := erasedRectangleSides size covered few backward
  have rowSize := (card_le_univ rows).trans_eq size
  have columnSize := (card_le_univ columns).trans_eq size
  rw [card_compl, size] at firstSides secondSides
  have balance : columns.card = rows.card := by omega
  have otherBalance : rowsᶜ.card = columnsᶜ.card := by
    rw [card_compl, card_compl, balance]
  have disjoint : Disjoint ((rows ×ˢ columnsᶜ) ∩ observed) ((rowsᶜ ×ˢ columns) ∩ observed) := by
    apply disjoint_left.mpr
    intro pair inside outside
    have selected := (mem_product.mp (mem_inter.mp inside).1).1
    exact mem_compl.mp (mem_product.mp (mem_inter.mp outside).1).1 selected
  have total := (card_le_card (union_subset forward backward)).trans few
  rw [card_union_of_disjoint disjoint] at total
  obtain ⟨fromRows, fromOutsideColumns⟩ := observedRectangleCapacity covered rows columnsᶜ
  obtain ⟨fromOutsideRows, fromColumns⟩ := observedRectangleCapacity covered rowsᶜ columns
  rw [compl_compl, balance] at fromRows fromColumns
  rw [otherBalance] at fromOutsideRows fromOutsideColumns
  by_contra! separated
  have insideSize : 16 ≤ rows.card :=
    smallCutImpossible (by omega) fromRows fromColumns total
  have outsideSize : 16 ≤ columnsᶜ.card :=
    smallCutImpossible (by omega) fromOutsideColumns fromOutsideRows total
  have combined : rows.card + columnsᶜ.card = 97 := by
    rw [card_compl, size]
    omega
  have area : 1296 ≤ rows.card * columnsᶜ.card := by nlinarith
  have enough := covered.2.2 rows columnsᶜ area
  omega

example := noSeparatedRectangle (Fintype.card_fin 97) fullAdditionRectangles
  (removed := {(0, 1)}) (by simp) (rows := univ) (columns := univ) (by simp) (by simp)

/-- The graph stays connected. For the rigidity test fix a row value.
All rows with that value and columns with its opposite form a cut with
no remaining crossings. The previous result forces all columns inside. -/
theorem connectedAfterErasures [Nonempty Token] (size : Fintype.card Token = 97)
    (covered : coversAdditionRectangles observed) (few : removed.card ≤ 15) :
    (patternGraph (↑(observed \ removed) : Set (Token × Token))).Connected := by
  classical
  apply (rigid_iff_connected _).mp
  intro leftValue rightValue agree row column
  let rows := univ.filter fun index => leftValue index = leftValue row
  let columns := univ.filter fun index => leftValue row + rightValue index = 0
  have link (pair : Token × Token) (present : pair ∈ observed \ removed) :
      pair.1 ∈ rows ↔ pair.2 ∈ columns := by
    have zero := agree pair (mem_coe.mpr present)
    simp only [rows, columns, mem_filter, mem_univ, true_and]
    constructor
    · intro same
      rw [← same, zero]
    · intro other
      exact add_right_cancel (zero.trans other.symm)
  have forward : (rows ×ˢ columnsᶜ) ∩ observed ⊆ removed := by
    intro pair inside
    obtain ⟨rectangle, present⟩ := mem_inter.mp inside
    obtain ⟨selected, outside⟩ := mem_product.mp rectangle
    by_contra remaining
    exact mem_compl.mp outside ((link pair (mem_sdiff.mpr ⟨present, remaining⟩)).mp selected)
  have backward : (rowsᶜ ×ˢ columns) ∩ observed ⊆ removed := by
    intro pair inside
    obtain ⟨rectangle, present⟩ := mem_inter.mp inside
    obtain ⟨outside, selected⟩ := mem_product.mp rectangle
    by_contra remaining
    exact mem_compl.mp outside ((link pair (mem_sdiff.mpr ⟨present, remaining⟩)).mpr selected)
  have nonempty : 0 < rows.card :=
    card_pos.mpr ⟨row, mem_filter.mpr ⟨mem_univ _, rfl⟩⟩
  by_contra different
  have excluded : 0 < columnsᶜ.card := by
    refine card_pos.mpr ⟨column, mem_compl.mpr ?_⟩
    exact fun selected => different (mem_filter.mp selected).2
  have empty := noSeparatedRectangle size covered few forward backward
  omega

example := connectedAfterErasures (Fintype.card_fin 97) fullAdditionRectangles
  (removed := {(0, 1), (1, 0)}) (by decide)

/-- The two hypotheses of the connected rank-one recovery criterion
in the final paragraph of “Can a connected component split off?”.
The observed pattern and the set of missing pairs are arbitrary. -/
theorem rankOneRecoveryConditions [Nonempty Token] (size : Fintype.card Token = 97)
    (covered : coversAdditionRectangles observed) (few : removed.card ≤ 15) :
    (patternGraph (↑(observed \ removed) : Set (Token × Token))).Connected ∧
      ∃ matching : Equiv.Perm Token, ∀ row,
        (row, matching row) ∈ (↑(observed \ removed) : Set (Token × Token)) :=
  ⟨connectedAfterErasures size covered few, permutationAfterErasures size covered few⟩

example := rankOneRecoveryConditions (Fintype.card_fin 97) fullAdditionRectangles
  (removed := {(0, 1), (1, 0), (35, 42)}) (by decide)

open Matrix

/-- Unique recovery of every outer product of unit phases, by Theorem E
in the final paragraph of “Can a connected component split off?”.
For addition a character factors with the same phase on each side. -/
theorem phaseRecoveryAfterErasures [Nonempty Token] (size : Fintype.card Token = 97)
    (covered : coversAdditionRectangles observed) (few : removed.card ≤ 15)
    {left right : Token → ℂ} (leftUnit : ∀ row, ‖left row‖ = 1)
    (rightUnit : ∀ column, ‖right column‖ = 1) :
    ∀ candidate ∈ {matrix : Matrix Token Token ℂ | ∀ pair ∈ observed \ removed,
        matrix pair.1 pair.2 = vecMulVec left right pair.1 pair.2},
      (IsMinOn nuclearNorm {matrix | ∀ pair ∈ observed \ removed,
        matrix pair.1 pair.2 = vecMulVec left right pair.1 pair.2} candidate ↔
          candidate = vecMulVec left right) :=
  (forall_isMinOn_vecMulVec_iff_connected leftUnit rightUnit
    (Ω := (↑(observed \ removed) : Set (Token × Token)))).mpr
      (rankOneRecoveryConditions size covered few)

example := phaseRecoveryAfterErasures (Fintype.card_fin 97) fullAdditionRectangles
  (removed := {(0, 1), (1, 0), (35, 42)}) (by decide)
  (left := fun _ => 1) (right := fun _ => -1) (by simp) (by simp)

end Transformer.Rotate90.CapriNanoVersionTwo
