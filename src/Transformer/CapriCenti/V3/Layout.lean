module

public import Transformer.CapriCenti.V2.Layout

/-!
# Capri-Centi v3: tokens, `read` and `target`

Source: the capri_centi notes, `model_v3.md` §0 and §1 at revision `20f247b`, `read` and `target`.
The vocabulary is that of v2 and EOS: TEXT = 0, the digits `D_c = 1 + c`, END_TEXT = 11, IMAGE =
12, the pixels `pixel(v) = 13 + v`, END_IMAGE = 269, the size token MEDIUM_IMAGE = 270 of a
128 × 128 image, and EOS = 271, 272 tokens. EOS is never a row: it is the target of the last row
of an example. The canvas, the snake of tiles and the positions are those of v2 (`V2.tileOf`): a
token sits at the cursor `c` and moves it by `(1, 1)`, canvas pixel `(y, x)` sits at `c + (y, x)`,
and a tile row at its tile's center. `target` follows one rule with no exception: row `t` predicts
the first token of row `t + 1`, for a tile the pixel it starts with, and the last row predicts EOS
(`target_last`). So the row of a tile predicts the tile's own last pixel, and the row of the last
tile END_IMAGE (`target_tile`).
-/

@[expose] public section

namespace Transformer.CapriCenti.V3

open Capri
open V2 (Image Pos Tile Segment tileOf tileOf_last pair)

/-- §0, and the run `two-pass-w64-both` of §12: 272 tokens, `d = 64` as four heads of eight
bands (`d_h = 16`), four blocks, `I = 128`. The context bound 512 holds the longest causal list,
a branch that reads 293 main rows and 81 pixels. -/
def shape : Shape := ⟨272, 4, 8, 4, 512, some 128⟩

/-- §0: the control tokens, the digits `D_c`, the pixels `pixel(v)` and EOS. -/
def text : Token shape := ⟨0, by decide⟩
def digit (c : Fin 10) : Token shape := ⟨1 + c, by change _ < 272; omega⟩
def endText : Token shape := ⟨11, by decide⟩
def image : Token shape := ⟨12, by decide⟩
def pixelToken (v : Fin 256) : Token shape := ⟨13 + v, by change _ < 272; omega⟩
def endImage : Token shape := ⟨269, by decide⟩
def mediumImage : Token shape := ⟨270, by decide⟩
def eos : Token shape := ⟨271, by decide⟩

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

@[simp] theorem isText_eos : isText eos = false := by decide

/-- §1: a row of the context, a token or a tile. -/
inductive Slot where
  | token (tok : Token shape)
  | tile (T : Tile)

/-- §1, `read` from the cursor `c` on: rows and their positions. A text is TEXT, its tokens and
END_TEXT; an image is IMAGE, the size token, its 289 tiles and END_IMAGE. -/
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

/-- §1, `target`: what row `t` of the main stream predicts. The first token of row `t + 1`: the
token itself, or the pixel a tile starts with; EOS after the last row; past it nothing. -/
def target (X : List Slot) (t : ℕ) : Option (Token shape) :=
  match X[t + 1]? with
  | some (.token tok) => some tok
  | some (.tile T) => some (pixelToken (T 0).1)
  | none => if t < X.length then some eos else none

/-- §1: the last row of an example predicts EOS. -/
theorem target_last {X : List Slot} (h : X ≠ []) : target X (X.length - 1) = some eos := by
  obtain ⟨a, l, rfl⟩ := List.exists_cons_of_ne_nil h
  simp [target]

example (T : Tile) : target [.token image, .tile T] 1 = some eos := target_last (by simp)

/-- §1: an empty context has no targets. -/
theorem target_nil (t : ℕ) : target [] t = none := by
  simp [target]

/-- Rows after a prefix predict what they predict without it. -/
theorem target_append (A B : List Slot) (t : ℕ) : target (A ++ B) (A.length + t) = target B t := by
  unfold target
  rw [show A.length + t + 1 = A.length + (t + 1) by omega,
    List.getElem?_append_right (by omega), Nat.add_sub_cancel_left]
  split <;> simp [List.length_append]

/-- §1: of an image read from the cursor `c`, tile `j` is row `2 + j`, at the position of its
center. -/
theorem readFrom_tile (c : Pos) (img : Image) (rest : List Segment) (j : Fin 289) :
    (readFrom c (.image img :: rest))[2 + (j : ℕ)]? =
      some (.tile (tileOf img (c + (2, 2)) j), (tileOf img (c + (2, 2)) j 40).2) := by
  have hl : (List.ofFn (fun j => ((Slot.tile (tileOf img (c + (2, 2)) j)),
      (tileOf img (c + (2, 2)) j 40).2))).length = 289 := List.length_ofFn
  rw [show 2 + (j : ℕ) = j + 1 + 1 by omega]
  simp only [readFrom, List.cons_append, List.nil_append, List.getElem?_cons_succ, List.append_assoc]
  rw [List.getElem?_append_left (by rw [hl]; exact j.isLt), List.getElem?_ofFn]
  simp only [j.isLt, dite_true]

/-- §1: of an image read from the cursor `c`, END_IMAGE is row 291, one diagonal step after the
last tile's last pixel, the bottom right corner of the canvas. -/
theorem readFrom_endImage (c : Pos) (img : Image) (rest : List Segment) :
    (tileOf img (c + (2, 2)) 288 80).2 = c + (138, 138) ∧
      (readFrom c (.image img :: rest))[291]? = some (.token endImage, c + (139, 139)) := by
  have hl : (List.ofFn (fun j => ((Slot.tile (tileOf img (c + (2, 2)) j)),
      (tileOf img (c + (2, 2)) j 40).2))).length = 289 := List.length_ofFn
  refine ⟨?_, ?_⟩
  · rw [(V2.tileOf_corners img _).2, add_assoc]
    rfl
  · simp only [readFrom, List.cons_append, List.nil_append, List.getElem?_cons_succ, List.append_assoc]
    rw [List.getElem?_append_right (by rw [hl]), hl]
    simp only [Nat.sub_self, List.getElem?_cons_zero, add_assoc]
    rfl

/-- §1: of an image read from the cursor `c`, the row of tile `j` predicts the tile's own last
pixel, the pixel tile `j + 1` starts with; the row of the last tile predicts END_IMAGE. -/
theorem target_image (c : Pos) (img : Image) (rest : List Segment) (j : Fin 289) :
    target ((readFrom c (.image img :: rest)).map Prod.fst) (2 + j) =
      some (if (j : ℕ) < 288 then pixelToken (tileOf img (c + (2, 2)) j 80).1 else endImage) := by
  unfold target
  rw [List.getElem?_map]
  by_cases h : (j : ℕ) < 288
  · simp only [h, ↓reduceIte]
    rw [show 2 + (j : ℕ) + 1 = 2 + ((⟨j + 1, by omega⟩ : Fin 289) : ℕ) by simp only; omega,
      readFrom_tile, tileOf_last img _ j (by omega)]
    rfl
  · simp only [h, ↓reduceIte]
    rw [show 2 + (j : ℕ) + 1 = 291 by omega, (readFrom_endImage c img rest).2]
    rfl

/-- §1: in an SD19 example the row of tile `j` predicts its own last pixel and the row of the last
tile END_IMAGE: row `2 + j` in recognition, the canvas at `(2, 2)`, and row `5 + j` in drawing,
the canvas at `(5, 5)`. -/
theorem target_tile (img : Image) (c : Fin 10) (j : Fin 289) :
    target ((read (pair img c 0)).map Prod.fst) (2 + j) =
        some (if (j : ℕ) < 288 then pixelToken (tileOf img (2, 2) j 80).1 else endImage) ∧
      target ((read (pair img c 1)).map Prod.fst) (5 + j) =
        some (if (j : ℕ) < 288 then pixelToken (tileOf img (5, 5) j 80).1 else endImage) := by
  have h0 := target_image (0, 0) img [.text [c]] j
  rw [show ((0, 0) : Pos) + (2, 2) = (2, 2) from rfl] at h0
  refine ⟨h0, ?_⟩
  let A := ((text :: [c].map digit ++ [endText]).mapIdx fun i tok => (Slot.token tok, ((0, 0) : Pos) + (i, i)))
  let B := readFrom ((0, 0) + ([c].length + 2, [c].length + 2)) [.image img]
  have hd : (read (pair img c 1)).map Prod.fst = A.map Prod.fst ++ B.map Prod.fst := by
    rw [← List.map_append]
    rfl
  have hA : (A.map Prod.fst).length = 3 := by simp [A]
  have h1 := target_image ((0, 0) + ([c].length + 2, [c].length + 2)) img [] j
  rw [show ((0, 0) : Pos) + ([c].length + 2, [c].length + 2) + (2, 2) = (5, 5) from rfl] at h1
  have happ := target_append (A.map Prod.fst) (B.map Prod.fst) (2 + j)
  rw [hA] at happ
  rw [hd, show 5 + (j : ℕ) = 3 + (2 + j) by omega, happ]
  exact h1

end Transformer.CapriCenti.V3
