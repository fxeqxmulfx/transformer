module

public import Mathlib.Data.Nat.Log
public import Init.Data.List.Perm

/-!
# The spatial order of the Capri-Centi stream

Source: the native experiment README, “Hilbert traversal and overlapping tiles”.
Rank real coordinates on the smallest enclosing power-of-two square. Clipping
the square to a rectangle preserves the relative order of the surviving points.
-/

@[expose] public section

namespace Transformer.CapriCenti.Hilbert

/-- Hilbert distance at a given subdivision depth; arguments are row and column. -/
def rank : ℕ → ℕ → ℕ → ℕ
  | 0, _, _ => 0
  | depth + 1, y, x =>
    let h := 2 ^ depth
    let area := h * h
    if x < h then
      if y < h then rank depth x y else area + rank depth (y - h) x
    else if y < h then
      3 * area + rank depth (h - 1 - (x - h)) (h - 1 - y)
    else 2 * area + rank depth (y - h) (x - h)

/-- Stable radix sort, from the least significant Hilbert index bit to the most significant. -/
def sortBits {α : Type} (key : α → ℕ) : ℕ → List α → List α
  | 0, xs => xs
  | n + 1, xs =>
    let sorted := sortBits key n xs
    let low := fun a => !(key a).testBit n
    sorted.filter low ++ sorted.filter (fun a => !low a)

/-- Each stable bit partition preserves all sites. -/
theorem sortBits_perm {α : Type} (key : α → ℕ) (bits : ℕ) (xs : List α) :
    (sortBits key bits xs).Perm xs := by
  induction bits with
  | zero => exact .refl xs
  | succ n ih => exact (List.filter_append_perm _ _).trans ih

/-- Visit the coordinates of a rectangle in Hilbert order. Channels at one coordinate stay together. -/
def order (rows cols : ℕ) : List (ℕ × ℕ) :=
  let extent := max rows cols
  let depth := if extent ≤ 1 then 0 else (extent - 1).log2 + 1
  let points := (List.range rows).flatMap fun y => (List.range cols).map fun x => (y, x)
  sortBits (fun a => rank depth a.1 a.2) (2 * depth) points

/-- Native stream geometry. Hilbert sorting visits each real coordinate with its original multiplicity. -/
theorem order_perm (rows cols : ℕ) :
    (order rows cols).Perm ((List.range rows).flatMap fun y => (List.range cols).map fun x => (y, x)) :=
  sortBits_perm _ _ _

example : order 2 3 = [(0, 0), (0, 1), (1, 1), (1, 0), (1, 2), (0, 2)] := by decide

end Transformer.CapriCenti.Hilbert
