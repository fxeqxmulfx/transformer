module

public import Transformer.Rotate90.CapriNanoVersionTwo.WinnerRectangles
public import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# Rectangles with exactly one error

Source: `experiments/capri_nano/winner_rectangles.md`, (5). A cell in
a 97 by 97 array belongs to 96 squared rectangles. For each second error
discard the rectangles containing it. Even if several of the discarded
sets overlap, their union costs at most 96 rectangles per other error.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

variable {Token : Type*} [Fintype Token] [DecidableEq Token]
  {errors : Finset (Token × Token)} {corner opposite : Token × Token}

/-- Potential opposite corners of nondegenerate rectangles. -/
def oppositeCorners (corner : Token × Token) : Finset (Token × Token) :=
  univ.erase corner.1 ×ˢ univ.erase corner.2

/-- When the two marked cells share an axis, the other axis is fixed.
Otherwise the second cell is itself the only possible opposite corner. -/
def blockedCorners (corner other : Token × Token) : Finset (Token × Token) :=
  if other.1 = corner.1 then univ.erase corner.1 ×ˢ {other.2}
  else if other.2 = corner.2 then {other.1} ×ˢ univ.erase corner.2
  else {other}

/-- Opposite corners left after excluding every other error. -/
def isolatedCorners (errors : Finset (Token × Token)) (corner : Token × Token) :
    Finset (Token × Token) :=
  oppositeCorners corner \ (errors.erase corner).biUnion (blockedCorners corner)

/-- The incidence factor in the upper bound in (5). -/
theorem oppositeCornerCount (size : Fintype.card Token = 97) (corner : Token × Token) :
    (oppositeCorners corner).card = 9216 := by
  rw [oppositeCorners, card_product, card_erase_of_mem (mem_univ _),
    card_erase_of_mem (mem_univ _), card_univ, size]

example := oppositeCornerCount (Fintype.card_fin 97) (23, 32)

/-- Reversing the role of the two opposite corners preserves
incidence. The two inequalities are needed even for an empty error set. -/
theorem oppositeCornersSymmetric (corner opposite : Token × Token) :
    opposite ∈ oppositeCorners corner ↔ corner ∈ oppositeCorners opposite := by
  simp only [oppositeCorners, mem_product, mem_erase, mem_univ]
  exact ⟨fun different => ⟨⟨different.1.1.symm, different.1.2⟩,
    ⟨different.2.1.symm, different.2.2⟩⟩,
    fun different => ⟨⟨different.1.1.symm, different.1.2⟩,
      ⟨different.2.1.symm, different.2.2⟩⟩⟩

/-- Each isolated opposite corner belongs to the original rectangle
set before the exclusions in (5). -/
theorem isolatedCornersSubset (errors : Finset (Token × Token)) (corner : Token × Token) :
    isolatedCorners errors corner ⊆ oppositeCorners corner :=
  sdiff_subset

/-- The collision cost per additional wrong cell in (5). -/
theorem blockedCornerCount (size : Fintype.card Token = 97) (corner other : Token × Token) :
    (blockedCorners corner other).card ≤ 96 := by
  unfold blockedCorners
  split
  · rw [card_product, card_erase_of_mem (mem_univ _), card_univ, size, card_singleton]
  split
  · rw [card_product, card_erase_of_mem (mem_univ _), card_univ, size, card_singleton]
  · rw [card_singleton]
    decide

example := blockedCornerCount (Fintype.card_fin 97) (19, 36) (33, 36)

/-- The lower estimate in (5) for one fixed wrong cell.
When there are more than 97 errors the right lower bound is zero. -/
theorem isolatedCornerCount (size : Fintype.card Token = 97) (wrong : corner ∈ errors) :
    96 * (97 - errors.card) ≤ (isolatedCorners errors corner).card := by
  have blocked : ((errors.erase corner).biUnion (blockedCorners corner)).card ≤
      (errors.card - 1) * 96 := by
    refine card_biUnion_le.trans ?_
    have bound := sum_le_card_nsmul (errors.erase corner)
      (fun other => (blockedCorners corner other).card) 96
      (fun other _ => blockedCornerCount size corner other)
    rwa [card_erase_of_mem wrong, smul_eq_mul] at bound
  have positive := card_pos.mpr (show errors.Nonempty from ⟨corner, wrong⟩)
  have estimate := card_le_card_sdiff_add_card (s := oppositeCorners corner)
    (t := (errors.erase corner).biUnion (blockedCorners corner))
  rw [oppositeCornerCount size] at estimate
  unfold isolatedCorners
  omega

example := isolatedCornerCount (Fintype.card_fin 97)
  (corner := (19, 36)) (errors := {(19, 36), (23, 32), (33, 36)}) (by decide)

/-- Excluding the three other errors from a rectangle is enough for
the single-cell contribution in (5). The first cell is fixed separately. -/
theorem isolatedCornerClean (isolated : opposite ∈ isolatedCorners errors corner) :
    opposite ∉ errors ∧ (corner.1, opposite.2) ∉ errors ∧ (opposite.1, corner.2) ∉ errors := by
  obtain ⟨rectangle, excluded⟩ := mem_sdiff.mp isolated
  obtain ⟨differentRow, differentColumn⟩ := mem_product.mp rectangle
  have rows : opposite.1 ≠ corner.1 := (mem_erase.mp differentRow).1
  have columns : opposite.2 ≠ corner.2 := (mem_erase.mp differentColumn).1
  constructor
  · intro wrong
    apply excluded
    have different : opposite ≠ corner := fun same => rows (congrArg Prod.fst same)
    refine mem_biUnion.mpr ⟨opposite, mem_erase.mpr ⟨different, wrong⟩, ?_⟩
    simp [blockedCorners, rows, columns]
  constructor
  · intro wrong
    apply excluded
    have different : (corner.1, opposite.2) ≠ corner :=
      fun same => columns (Prod.ext_iff.mp same).2
    refine mem_biUnion.mpr ⟨(corner.1, opposite.2), mem_erase.mpr ⟨different, wrong⟩, ?_⟩
    rw [blockedCorners, ite_eq_left rfl]
    exact mem_product.mpr ⟨differentRow, mem_singleton.mpr rfl⟩
  · intro wrong
    apply excluded
    have different : (opposite.1, corner.2) ≠ corner :=
      fun same => rows (Prod.ext_iff.mp same).1
    refine mem_biUnion.mpr ⟨(opposite.1, corner.2), mem_erase.mpr ⟨different, wrong⟩, ?_⟩
    rw [blockedCorners, ite_eq_right rows, ite_eq_left rfl]
    exact mem_product.mpr ⟨mem_singleton.mpr rfl, differentColumn⟩

example := isolatedCornerClean (Token := Fin 3) (corner := (1, 0)) (opposite := (0, 1))
  (errors := {(1, 0), (1, 2)}) (by decide)

/-- The sum of available opposite-corner counts over all marked cells.
It uses the intersection-free part of the argument for (5). -/
theorem sumOppositeCornerCounts (size : Fintype.card Token = 97) (errors : Finset (Token × Token)) :
    ∑ corner ∈ errors, (oppositeCorners corner).card = errors.card * 9216 := by
  simp only [oppositeCornerCount size, sum_const, smul_eq_mul]

example := sumOppositeCornerCounts (Fintype.card_fin 97) {(19, 36), (23, 32), (33, 36)}

/-- The total number of rectangles certified by unique wrong cells
before multiplying by four for the four choices of ordering, (5). -/
theorem sumIsolatedCornerCounts (size : Fintype.card Token = 97) (errors : Finset (Token × Token)) :
    errors.card * (96 * (97 - errors.card)) ≤
      ∑ corner ∈ errors, (isolatedCorners errors corner).card := by
  have bound := sum_le_sum (s := errors) fun corner wrong =>
    isolatedCornerCount size (corner := corner) wrong
  rwa [sum_const, smul_eq_mul] at bound

example := sumIsolatedCornerCounts (Fintype.card_fin 97)
  {(19, 36), (23, 32), (33, 36)}

end Transformer.Rotate90.CapriNanoVersionTwo
