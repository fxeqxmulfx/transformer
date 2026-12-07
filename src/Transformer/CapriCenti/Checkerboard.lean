module

public import Init.Data.List.Perm

/-!
# Checkerboard scheduling for the Capri-Centi stream

Source: the native experiment README, “Checkerboard scheduling and overlapping tiles”.
The origin is even. Each color follows row-major order on the rectangular grid.
-/

@[expose] public section

namespace Transformer.CapriCenti.Checkerboard

def evenSquare (p : Nat × Nat) : Bool := (p.1 + p.2) % 2 == 0

/-- Traverse all even squares, then all odd squares, at either spatial level. -/
def order (rows cols : Nat) : List (Nat × Nat) :=
  let points := (List.range rows).flatMap fun y => (List.range cols).map fun x => (y, x)
  points.filter evenSquare ++ points.filter (fun p => !evenSquare p)

/-- Checkerboard scheduling visits each rectangular grid coordinate exactly as often as row-major order. -/
theorem order_perm (rows cols : Nat) :
    (order rows cols).Perm ((List.range rows).flatMap fun y => (List.range cols).map fun x => (y, x)) :=
  List.filter_append_perm _ _

example : order 2 3 = [(0, 0), (0, 2), (1, 1), (0, 1), (1, 0), (1, 2)] := by decide

end Transformer.CapriCenti.Checkerboard
