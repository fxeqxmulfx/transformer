module

public import Transformer.CapriCenti.V2.Fresh
public import Transformer.Capri.Defs

/-!
# Capri-Centi v2: tokens, `read` and `target`

Source: the capri_centi notes, `model_v2.md` §0, §1 and §7, `read` and `target` of its
`read.py`. The vocabulary holds TEXT = 0, the digits `D_c = 1 + c`, END_TEXT = 11, IMAGE = 12,
the pixels `pixel(v) = 13 + v`, END_IMAGE = 269 and the size token MEDIUM_IMAGE = 270 of a
128 × 128 image. `read` lays out a text as TEXT, its tokens and END_TEXT, and an image as
IMAGE, the size token at row `N`, its 272 tiles and END_IMAGE. A token at row `t` sits at
`(t, t)`, canvas pixel `(y, x)` at `(N + 1 + y, N + 1 + x)` and a tile's row at its last pixel.
Row `t` predicts the next token, the first canvas pixel after the size token, and nothing
before a tile, whose first pixel is the row's own last pixel (`tileOf_last`).
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open Capri

/-- §0, and the run `two-pass-w64-both` of §11: 271 tokens, `d = 64` as four heads of eight
bands (`d_h = 16`), four blocks, `I = 128`. The context bound 512 holds the longest causal list,
a fork of 276 main rows and 81 pixels. -/
def shape : Shape := ⟨271, 4, 8, 4, 512, some 128⟩

/-- §0: the control tokens, the digits `D_c` and the pixels `pixel(v)`. -/
def text : Token shape := ⟨0, by decide⟩
def digit (c : Fin 10) : Token shape := ⟨1 + c, by change _ < 271; omega⟩
def endText : Token shape := ⟨11, by decide⟩
def image : Token shape := ⟨12, by decide⟩
def pixelToken (v : Fin 256) : Token shape := ⟨13 + v, by change _ < 271; omega⟩
def endImage : Token shape := ⟨269, by decide⟩
def mediumImage : Token shape := ⟨270, by decide⟩

/-- §0: a token of a text lies strictly between TEXT and END_TEXT. -/
def isText (tok : Token shape) : Bool := decide (0 < (tok : ℕ) ∧ (tok : ℕ) < 11)

/-- The text tokens are exactly the ten digits. -/
theorem isText_iff (tok : Token shape) : isText tok = true ↔ ∃ c, tok = digit c := by
  simp only [isText, decide_eq_true_eq]
  refine ⟨fun h => ⟨⟨tok - 1, by omega⟩, Fin.ext (by simp [digit]; omega)⟩, ?_⟩
  rintro ⟨c, rfl⟩
  simp only [digit]
  omega

@[simp] theorem isText_digit (c : Fin 10) : isText (digit c) = true := (isText_iff _).2 ⟨c, rfl⟩

@[simp] theorem isText_pixelToken (v : Fin 256) : isText (pixelToken v) = false := by
  unfold isText pixelToken
  exact decide_eq_false (show ¬(0 < 13 + (v : ℕ) ∧ 13 + (v : ℕ) < 11) by omega)

/-- §0: an SD19 image, 128 × 128 bytes. -/
abbrev Image := Fin 128 → Fin 128 → Fin 256

/-- §1: a position `(p_y, p_x)`. -/
abbrev Pos := ℕ × ℕ

/-- §1: a tile, its 81 pixels in reading order, each a byte and a position. -/
abbrev Tile := Fin 81 → Fin 256 × Pos

/-- §1, `tiles`: tile `j` of an image whose size token is at row `N`; `canvas_digit` gives the
16 strips of 17 tiles. -/
def tileOf (img : Image) (N : ℕ) (j : Fin 272) (k : Fin 81) : Fin 256 × Pos :=
  (canvas img (place 17 j k).1 (place 17 j k).2, (N + 1 + (place 17 j k).1, N + 1 + (place 17 j k).2))

/-- The last pixel of tile `j`, byte and position, is the first pixel of tile `j + 1`. -/
theorem tileOf_last (img : Image) (N : ℕ) (j : Fin 272) (h : (j : ℕ) + 1 < 272) :
    tileOf img N j 80 = tileOf img N ⟨j + 1, h⟩ 0 := by
  simp only [tileOf]
  rw [show ((80 : Fin 81) : ℕ) = 80 from rfl, show ((0 : Fin 81) : ℕ) = 0 from rfl,
    place_last (by norm_num) j]

/-- SD19: tile 16 ends at the turn of the snake, where tile 17 starts. -/
example (img : Image) : tileOf img 1 16 80 = tileOf img 1 17 0 := tileOf_last img 1 16 (by norm_num)

/-- §1: a row of the context, a token or a tile. -/
inductive Slot where
  | token (tok : Token shape)
  | tile (T : Tile)

/-- §0: an element of the input, a text of digits or an image. -/
inductive Segment where
  | text (digits : List (Fin 10))
  | image (img : Image)

/-- §1, `read` from row `t` on: rows and their positions. -/
def readFrom : ℕ → List Segment → List (Slot × Pos)
  | _, [] => []
  | t, .text cs :: rest =>
    ((text :: cs.map digit ++ [endText]).mapIdx fun i tok => (.token tok, (t + i, t + i))) ++
      readFrom (t + cs.length + 2) rest
  | t, .image img :: rest =>
    [(.token image, (t, t)), (.token mediumImage, (t + 1, t + 1))] ++
      List.ofFn (fun j => (.tile (tileOf img (t + 1) j), (tileOf img (t + 1) j 80).2)) ++
      [(.token endImage, (t + 274, t + 274))] ++ readFrom (t + 275) rest

/-- §1, `read`: the rows `X` and positions `P` of an input, as pairs. -/
def read (seq : List Segment) : List (Slot × Pos) := readFrom 0 seq

/-- §1, `target`: what row `t` of the main stream predicts. -/
def target (X : List Slot) (t : ℕ) : Option (Token shape) :=
  match X[t + 1]? with
  | some (.token tok) => some tok
  | some (.tile T) =>
    match X[t]? with
    | some (.token tok) => if tok = mediumImage then some (pixelToken (T 0).1) else none
    | _ => none
  | none => none

/-- §7: example `i` of a batch: the image, then its digit for even `i` (recognition); the
digit, then the image for odd `i` (drawing). -/
def pair (img : Image) (c : Fin 10) (i : ℕ) : List Segment :=
  if i % 2 = 0 then [.image img, .text [c]] else [.text [c], .image img]

/-- The size token is at row `N = 1` in recognition and `N = 4` in drawing. -/
theorem read_size (img : Image) (c : Fin 10) :
    (read (pair img c 0))[1]? = some (.token mediumImage, (1, 1)) ∧
      (read (pair img c 1))[4]? = some (.token mediumImage, (4, 4)) := by
  simp only [read, pair, readFrom, Nat.zero_mod, Nat.one_mod, ite_true, one_ne_zero, ite_false,
    List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mapIdx_cons, List.mapIdx_nil,
    List.getElem?_cons_succ, List.getElem?_cons_zero, List.length_cons, List.length_nil]
  simp

/-- §1: the drawing order's tile `j` at row `N + 1 + j = 5 + j`, at the position of its last pixel. -/
theorem read_tile (img : Image) (c : Fin 10) (j : Fin 272) :
    (read (pair img c 1))[5 + (j : ℕ)]? = some (.tile (tileOf img 4 j), (tileOf img 4 j 80).2) := by
  rw [show 5 + (j : ℕ) = j + 1 + 1 + 1 + 1 + 1 by omega]
  simp only [read, pair, readFrom, Nat.one_mod, one_ne_zero, ite_false,
    List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mapIdx_cons, List.mapIdx_nil,
    List.getElem?_cons_succ, List.append_assoc]
  rw [List.getElem?_append_left (by simp only [List.length_ofFn]; exact j.isLt), List.getElem?_ofFn]
  simp only [j.isLt, dite_true, List.length_cons, List.length_nil]

end Transformer.CapriCenti.V2
