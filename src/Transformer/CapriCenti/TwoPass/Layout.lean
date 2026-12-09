module

public import Transformer.CapriCenti.Stream
public import Transformer.CapriCenti.TwoPass.Tiles

/-!
# Two-pass Capri-Centi: the main stream and its positions

Source: the capri_centi notes, `model_en.md` §2, §4 and §9, and `Layout` in
`experiments/capri_centi_image_recognize/two_pass_model.cpp`. The main stream holds one row per
token and one row per tile, `T + 5` rows for `T` tiles. Recognition reads IMAGE, the tiles,
END_IMAGE, TEXT, the digit and END_TEXT; drawing reads TEXT, the digit, END_TEXT, IMAGE, the
tiles and END_IMAGE. `N` counts the rows before IMAGE. A token at row `t` sits at `(t, t)`,
pixel `(y, x)` of the padded image at `(N + 1 + y, N + 1 + x)`, and a tile's row at its last
pixel. Each row predicts the next slot; fork `j` sees the `N + 1 + j` rows before tile `j`'s row.
-/

@[expose] public section

namespace Transformer.CapriCenti.TwoPass

open Capri

/-- A main-stream row: control `c` (TEXT, END_TEXT, IMAGE, END_IMAGE), the digit, or tile `j`. -/
inductive Slot (T : ℕ) where
  | control (c : Fin 4)
  | digit
  | tile (j : Fin T)
  deriving DecidableEq

/-- §9: the recognition order (`labelFirst = false`) and the drawing order. -/
def slots (T : ℕ) (labelFirst : Bool) : List (Slot T) :=
  if labelFirst then [.control 0, .digit, .control 1, .control 2] ++ (List.finRange T).map .tile ++ [.control 3]
  else .control 2 :: (List.finRange T).map .tile ++ [.control 3, .control 0, .digit, .control 1]

/-- `N`, the rows before IMAGE. -/
def opening (labelFirst : Bool) : ℕ := if labelFirst then 3 else 0

theorem slots_length (T : ℕ) (b : Bool) : (slots T b).length = T + 5 := by
  cases b <;> simp [slots]

private theorem tiles_getElem? {T : ℕ} (j : Fin T) (rest : List (Slot T)) :
    ((List.finRange T).map Slot.tile ++ rest)[(j : ℕ)]? = some (.tile j) := by
  rw [List.getElem?_append_left (by simp)]
  simp

private theorem tiles_getElem?_add {T : ℕ} (rest : List (Slot T)) (i : ℕ) :
    ((List.finRange T).map Slot.tile ++ rest)[T + i]? = rest[i]? := by
  rw [List.getElem?_append_right (by simp)]
  simp

private theorem slots_false (T : ℕ) (i : ℕ) :
    (slots T false)[i + 1]? = ((List.finRange T).map Slot.tile ++ [.control 3, .control 0, .digit, .control 1])[i]? := by
  simp only [slots, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.getElem?_cons_succ]

private theorem slots_true (T : ℕ) (i : ℕ) :
    (slots T true)[i + 4]? = ((List.finRange T).map Slot.tile ++ [.control 3])[i]? := by
  simp only [slots, ↓reduceIte, List.cons_append, List.nil_append, List.getElem?_cons_succ]

/-- Tile `j`'s row is main row `N + 1 + j`, so fork `j` sees the `N + 1 + j` rows before it. -/
theorem slots_tile (T : ℕ) (b : Bool) (j : Fin T) : (slots T b)[opening b + 1 + j]? = some (.tile j) := by
  cases b
  · rw [show opening false + 1 + (j : ℕ) = j + 1 by simp [opening]; omega, slots_false, tiles_getElem?]
  · rw [show opening true + 1 + (j : ℕ) = j + 4 by simp [opening]; omega, slots_true, tiles_getElem?]

/-- The last tile's row predicts END_IMAGE in both orders. -/
theorem slots_endImage (T : ℕ) (b : Bool) : (slots T b)[opening b + 1 + T]? = some (.control 3) := by
  cases b
  · rw [show opening false + 1 + T = T + 1 by simp [opening]; omega, slots_false]
    exact tiles_getElem?_add _ 0
  · rw [show opening true + 1 + T = T + 4 by simp [opening]; omega, slots_true]
    exact tiles_getElem?_add _ 0

/-- The row of TEXT, which predicts the digit: first in the drawing order, after END_IMAGE in recognition. -/
def textRow (T : ℕ) (labelFirst : Bool) : ℕ := if labelFirst then 0 else T + 2

theorem slots_text (T : ℕ) (b : Bool) :
    (slots T b)[textRow T b]? = some (.control 0) ∧ (slots T b)[textRow T b + 1]? = some .digit := by
  cases b
  · simp only [textRow, Bool.false_eq_true, ↓reduceIte]
    rw [show T + 2 = (T + 1) + 1 by omega, slots_false, tiles_getElem?_add,
      show T + 1 + 1 + 1 = (T + 2) + 1 by omega, slots_false, tiles_getElem?_add]
    exact ⟨rfl, rfl⟩
  · simp [slots, textRow]

/-- §2: pixel `k` of tile `j` at its padded image coordinates `(y, x)`, both shifted by `N + 1`.
As in the code, `y` comes first and is read by the even bands (`bandAxis`); the notes write
`(N + 1 + x, N + 1 + y)`. Both bands of a pair share a base frequency, so the two orders differ
by exchanging the bands of every pair, a relabeling of the weights (an observation, not proved here). -/
def pixelPoint (n : ℕ) (b : Bool) (j : Fin (n * n)) (k : Fin 81) : AxialPoint 2 :=
  Stream.tilePoint (opening b + 1) #v[((pixel n j k).1 : ℤ), ((pixel n j k).2 : ℤ)]

/-- §2: a token at main row `t` at `(t, t)`; the row of tile `j` at its last pixel. -/
def mainPoint (n : ℕ) (b : Bool) (t : ℕ) : AxialPoint 2 :=
  match (slots (n * n) b)[t]? with
  | some (.tile j) => pixelPoint n b j 80
  | _ => Stream.globalPoint t

theorem mainPoint_tile (n : ℕ) (b : Bool) (j : Fin (n * n)) :
    mainPoint n b (opening b + 1 + j) = pixelPoint n b j 80 := by
  simp [mainPoint, slots_tile]

/-- Rotary offsets between pixels are differences of image coordinates, in either order. -/
theorem pixelPoint_sub (n : ℕ) (b : Bool) (j j' : Fin (n * n)) (k k' : Fin 81) :
    (pixelPoint n b j k).get 0 - (pixelPoint n b j' k').get 0 = (pixel n j k).1 - ((pixel n j' k').1 : ℤ) ∧
      (pixelPoint n b j k).get 1 - (pixelPoint n b j' k').get 1 = (pixel n j k).2 - ((pixel n j' k').2 : ℤ) :=
  ⟨Stream.tilePoint_sub (opening b + 1) _ _ 0, Stream.tilePoint_sub (opening b + 1) _ _ 1⟩

/-- In recognition order IMAGE is row 0, the first tile row is row 1 and the digit row 260. -/
example : (slots 256 false).length = 261 ∧ (slots 256 false)[1]? = some (.tile 0) ∧
    (slots 256 false)[257]? = some (.control 3) ∧ (slots 256 false)[259]? = some .digit :=
  ⟨slots_length 256 false, slots_tile 256 false 0, slots_endImage 256 false, (slots_text 256 false).2⟩

end Transformer.CapriCenti.TwoPass
