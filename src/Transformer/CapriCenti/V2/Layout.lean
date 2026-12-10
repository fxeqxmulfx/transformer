module

public import Transformer.CapriCenti.V2.Fresh
public import Transformer.Capri.Defs

/-!
# Capri-Centi v2: tokens, `read` and `target`

Source: the capri_centi notes, `model_v2.md` §0, §1 and §7, `read` and `target` of its
`read.py`. The vocabulary holds TEXT = 0, the digits `D_c = 1 + c`, END_TEXT = 11, IMAGE = 12,
the pixels `pixel(v) = 13 + v`, END_IMAGE = 269 and the size token MEDIUM_IMAGE = 270 of a
128 × 128 image. `read` lays out a text as TEXT, its tokens and END_TEXT, and an image as
IMAGE, the size token, its 289 tiles and END_IMAGE. Positions follow a cursor `c`: a token sits
at `c` and moves it by `(1, 1)`; the canvas starts at `c`, its pixel `(y, x)` sits at
`c + (y, x)`, and it moves `c` by its size `(137, 137)`; a tile's row sits at its center, pixel
40, which differs from tile to tile (`tileOf_center_injective`), so RoPE tells the tile rows
apart. The snake ends at the bottom right corner of the canvas, so END_IMAGE sits one diagonal
step after the last pixel (`readFrom_endImage`). Row `t` predicts the next token, and before a tile
its first pixel: after the size token the first canvas pixel, after a tile the tile's own last
pixel (`tileOf_last`).
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open Capri

/-- §0, and the run `two-pass-w64-both` of §11: 271 tokens, `d = 64` as four heads of eight
bands (`d_h = 16`), four blocks, `I = 128`. The context bound 512 holds the longest causal list,
a fork of 293 main rows and 80 pixels. -/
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

/-- §1, `tiles`: tile `j` of an image whose canvas starts at the cursor `c`; `canvas_digit`
gives the 17 strips of 17 tiles. -/
def tileOf (img : Image) (c : Pos) (j : Fin 289) (k : Fin 81) : Fin 256 × Pos :=
  (canvas img (place 17 j k).1 (place 17 j k).2, c + place 17 j k)

/-- The last pixel of tile `j`, byte and position, is the first pixel of tile `j + 1`. -/
theorem tileOf_last (img : Image) (c : Pos) (j : Fin 289) (h : (j : ℕ) + 1 < 289) :
    tileOf img c j 80 = tileOf img c ⟨j + 1, h⟩ 0 := by
  simp only [tileOf]
  rw [show ((80 : Fin 81) : ℕ) = 80 from rfl, show ((0 : Fin 81) : ℕ) = 0 from rfl,
    place_last (by norm_num) j]

/-- SD19: tile 16 ends at the turn of the snake, where tile 17 starts. -/
example (img : Image) : tileOf img (2, 2) 16 80 = tileOf img (2, 2) 17 0 :=
  tileOf_last img (2, 2) 16 (by norm_num)

/-- The first pixel of the first tile sits at the cursor, the last pixel of the last tile
`(136, 136)` past it. -/
theorem tileOf_corners (img : Image) (c : Pos) :
    (tileOf img c 0 0).2 = c ∧ (tileOf img c 288 80).2 = c + (136, 136) := by
  obtain ⟨h0, h1⟩ := place_corners (ny := 17) (nx := 17) (by norm_num) (by norm_num)
  exact ⟨by simp only [tileOf]; rw [show ((0 : Fin 289) : ℕ) = 0 from rfl,
      show ((0 : Fin 81) : ℕ) = 0 from rfl, h0, Prod.mk_zero_zero, add_zero],
    by simp only [tileOf]; rw [show ((288 : Fin 289) : ℕ) = 17 * 17 - 1 from rfl,
      show ((80 : Fin 81) : ℕ) = 80 from rfl, h1]⟩

/-- §1: the centers of different tiles sit at different positions, so the 289 tile rows of an
image have 289 positions. -/
theorem tileOf_center_injective (img : Image) (c : Pos) :
    Function.Injective (fun j => (tileOf img c j 40).2) := by
  intro j j' h
  simp only [tileOf, add_right_inj] at h
  exact Fin.ext (place_center_unique (by norm_num) (by norm_num) h).1

/-- SD19: last pixels would not tell tile rows apart. Tiles 0 and 32 end at one corner of the
tile grid, and the last pixels of the 289 tiles lie at only 161 places. -/
example (img : Image) (c : Pos) : (tileOf img c 0 80).2 = (tileOf img c 32 80).2 ∧
    ((List.range 289).map fun j => place 17 j 80).dedup.length = 161 :=
  ⟨rfl, by decide +kernel⟩

/-- §1: a row of the context, a token or a tile. -/
inductive Slot where
  | token (tok : Token shape)
  | tile (T : Tile)

/-- §0: an element of the input, a text of digits or an image. -/
inductive Segment where
  | text (digits : List (Fin 10))
  | image (img : Image)

/-- §1, `read` from the cursor `c` on: rows and their positions. -/
def readFrom : Pos → List Segment → List (Slot × Pos)
  | _, [] => []
  | c, .text cs :: rest =>
    ((text :: cs.map digit ++ [endText]).mapIdx fun i tok => (.token tok, c + (i, i))) ++
      readFrom (c + (cs.length + 2, cs.length + 2)) rest
  | c, .image img :: rest =>
    [(.token image, c), (.token mediumImage, c + (1, 1))] ++
      List.ofFn (fun j => (.tile (tileOf img (c + (2, 2)) j), (tileOf img (c + (2, 2)) j 40).2)) ++
      [(.token endImage, c + (2, 2) + (137, 137))] ++ readFrom (c + (2, 2) + (137, 137) + (1, 1)) rest

/-- §1, `read`: the rows `X` and positions `P` of an input, as pairs. -/
def read (seq : List Segment) : List (Slot × Pos) := readFrom (0, 0) seq

/-- §1, `target`: what row `t` of the main stream predicts. -/
def target (X : List Slot) (t : ℕ) : Option (Token shape) :=
  match X[t + 1]? with
  | some (.token tok) => some tok
  | some (.tile T) => some (pixelToken (T 0).1)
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

/-- §1: the drawing order's tile `j` at row `5 + j`, the canvas at the cursor `(5, 5)`, at the
position of its center. -/
theorem read_tile (img : Image) (c : Fin 10) (j : Fin 289) :
    (read (pair img c 1))[5 + (j : ℕ)]? = some (.tile (tileOf img (5, 5) j), (tileOf img (5, 5) j 40).2) := by
  rw [show 5 + (j : ℕ) = j + 1 + 1 + 1 + 1 + 1 by omega]
  simp only [read, pair, readFrom, Nat.one_mod, one_ne_zero, ite_false,
    List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mapIdx_cons, List.mapIdx_nil,
    List.getElem?_cons_succ, List.append_assoc]
  rw [List.getElem?_append_left (by simp only [List.length_ofFn]; exact j.isLt), List.getElem?_ofFn]
  simp only [j.isLt, dite_true, List.length_cons, List.length_nil, Prod.mk_add_mk]

/-- §1: of an image read from the cursor `c`, the last tile's row 290 sits at the tile's center
`c + (134, 134)`. The snake ends at the bottom right corner of the canvas, `c + (138, 138)`, so
END_IMAGE, row 291, sits one diagonal step after the last tile's last pixel. -/
theorem readFrom_endImage (c : Pos) (img : Image) (rest : List Segment) :
    ((readFrom c (.image img :: rest))[290]?.map Prod.snd) = some (c + (134, 134)) ∧
      (tileOf img (c + (2, 2)) 288 80).2 = c + (138, 138) ∧
      (readFrom c (.image img :: rest))[291]? = some (.token endImage, c + (139, 139)) := by
  have hl : (List.ofFn (fun j => ((Slot.tile (tileOf img (c + (2, 2)) j)), (tileOf img (c + (2, 2)) j 40).2))).length = 289 :=
    List.length_ofFn
  simp only [readFrom, List.cons_append, List.nil_append, List.getElem?_cons_succ, List.append_assoc]
  refine ⟨?_, ?_, ?_⟩
  · rw [List.getElem?_append_left (by rw [hl]; norm_num), List.getElem?_ofFn]
    simp only [show 288 < 289 by norm_num, dite_true, Option.map_some, tileOf, add_assoc]
    rfl
  · rw [(tileOf_corners img _).2, add_assoc]
    rfl
  · rw [List.getElem?_append_right (by rw [hl]), hl]
    simp only [Nat.sub_self, List.getElem?_cons_zero, add_assoc]
    rfl

end Transformer.CapriCenti.V2
