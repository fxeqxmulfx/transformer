module

public import Transformer.CapriCenti.Checkerboard
public import Mathlib.Data.Nat.Dist

/-!
# Local paths through overlapping Capri-Centi windows

Source: the native experiment README, “Checkerboard scheduling and overlapping tiles”.
All distances are Manhattan distances between physical pixel offsets.
-/

@[expose] public section

namespace Transformer.CapriCenti.Raster

abbrev Pixel := ℕ × ℕ

def distance (a b : Pixel) : ℕ := Nat.dist a.1 b.1 + Nat.dist a.2 b.2

/-- Reflect a row snake horizontally or visit its rows from bottom to top. -/
def snake (rows cols : ℕ) (up mirror : Bool := false) : List Pixel :=
  (List.range rows).flatMap fun row =>
    let y := if up then rows - 1 - row else row
    (List.range cols).map fun i => (y, if (y % 2 == 0) != mirror then i else cols - 1 - i)

/-- One clockwise ring of the actual window, including each corner once. -/
def ring (layer rows cols : ℕ) : List (ℕ × ℕ) :=
  let (height, width) := (rows - 2 * layer, cols - 2 * layer)
  let (bottom, right) := (layer + height - 1, layer + width - 1)
  if height == 0 || width == 0 then [] else
    ((List.range width).map fun i => (layer, layer + i)) ++
      ((List.range (height - 1)).map fun i => (layer + 1 + i, right)) ++
      (if height > 1 then (List.range (width - 1)).map fun i => (bottom, right - 1 - i) else []) ++
      (if width > 1 then (List.range (height - 2)).map fun i => (bottom - 1 - i, layer) else [])

/-- The first minimum retains the canonical traversal when two starts are equally close. -/
def firstMinimum {α : Type} (cost : α → ℕ) (first : α) (rest : List α) : α :=
  rest.foldl (fun best next => if cost next < cost best then next else best) first

/-- Read ring fragments from the outside in. Join a full ring at its nearest vertex or
an open fragment at its nearer end. A shared arc across the top-left corner stays together. -/
def borderPath (rows cols : ℕ) (shared : Pixel → Bool) : List Pixel := Id.run do
  let ys := List.range rows
  let xs := List.range cols
  let rowHasFresh := (ys.map fun y => xs.any fun x => !shared (y, x)).toArray
  let colHasFresh := (xs.map fun x => ys.any fun y => !shared (y, x)).toArray
  let mut path : Array Pixel := #[]
  let mut top := 0
  let mut left := 0
  let mut stopY := rows
  let mut stopX := cols
  -- Each peel removes at least one row or column.
  for _ in List.range (rows + cols) do
    if top ≥ stopY || left ≥ stopX then break
    let lap := (ring 0 (stopY - top) (stopX - left)).map fun (y, x) => (top + y, left + x)
    let closed := top + 1 < stopY && left + 1 < stopX
    let north := lap.all fun p => p.1 != top || shared p
    let east := lap.all fun p => p.2 + 1 != stopX || shared p
    let south := lap.all fun p => p.1 + 1 != stopY || shared p
    let west := lap.all fun p => p.2 != left || shared p
    let hasSide := north || east || south || west
    let onSide := fun (p : Pixel) =>
      (north && p.1 == top) || (east && p.2 + 1 == stopX) ||
      (south && p.1 + 1 == stopY) || (west && p.2 == left)
    let mixed := hasSide && lap.any fun p =>
      !onSide p && rowHasFresh[p.1]! && colHasFresh[p.2]! && shared p
    let peelRing := !hasSide || mixed
    let take := fun p => if peelRing then shared p else onSide p
    let whole := lap.all take
    let mut arc := lap.filter take
    if closed && !whole && lap.head?.any take && lap.getLast?.any take then
      let tail := lap.reverse.takeWhile take
      arc := tail.reverse ++ (lap.take (lap.length - tail.length)).filter take
    top := top + (north || peelRing).toNat
    left := left + (west || peelRing).toNat
    stopY := stopY - (south || peelRing).toNat
    stopX := stopX - (east || peelRing).toNat
    if let a :: rest := arc then
      if closed && whole then
        if let some p := path.back? then
          arc := arc.rotateLeft (arc.idxOf (firstMinimum (distance p) a rest))
      else
        let entry := fun q => (path.back?.map (fun p => distance p q)).getD 0
        let touchesNext := fun (p : Pixel) =>
          let q := (min (stopY - 1) (max top p.1), min (stopX - 1) (max left p.2))
          top < stopY && left < stopX && distance p q == 1 && shared q
        let b := arc.getLast?.getD a
        if entry b < entry a || (mixed && entry b == entry a && touchesNext a && !touchesNext b) then
          arc := arc.reverse
    path := path ++ arc.toArray
  return path.toList

/-- Take the closest first fresh pixel among the four row snakes. Without a border,
the canonical snake starts at the top left. -/
def freshPath (rows cols : ℕ) (shared : Pixel → Bool) (last : Option Pixel) : List Pixel :=
  let scan := fun up mirror => (snake rows cols up mirror).filter fun p => !shared p
  let base := scan false false
  match last with
  | none => base
  | some p => firstMinimum (fun path : List Pixel => distance p (path.head?.getD p)) base
      [scan false true, scan true false, scan true true]

example : borderPath 3 3 (fun p => p.1 == 0 || p.2 == 0) =
    [(2, 0), (1, 0), (0, 0), (0, 1), (0, 2)] := by decide

/-- A full top row and two supplied pixels below it, as in the last even window of a
5 by 7 image on a 3 by 3 grid. The open arc ends beside the remaining supplied pixel. -/
example : borderPath 3 4 (fun p => p.1 == 0 || (p.1 == 1 && p.2 < 2)) =
    [(0, 3), (0, 2), (0, 1), (0, 0), (1, 0), (1, 1)] := by decide +kernel

example : snake 2 3 = [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0)] := by decide

/-- Every step of a two-pixel top and right border shares a side with its predecessor. -/
example :
    let path := borderPath 6 7 (fun p => p.1 < 2 || 5 ≤ p.2)
    (path.zip path.tail).all (fun (a, b) => distance a b == 1) := by decide +kernel

/-- The same L-shaped frame meets the first fresh pixel directly below its left endpoint. -/
example :
    let shared := fun p : Pixel => p.1 < 2 || 5 ≤ p.2
    let border := borderPath 6 7 shared
    (border.getLast?, (freshPath 6 7 shared border.getLast?).head?) =
      (some (1, 0), some (2, 0)) := by decide +kernel

end Transformer.CapriCenti.Raster
