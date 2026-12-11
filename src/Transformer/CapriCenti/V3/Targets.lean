module

public import Transformer.CapriCenti.V3.Layout
public import Transformer.CapriCenti.V2.Targets
public import Transformer.CapriCenti.V2.Fresh

/-!
# Capri-Centi v3: the targets of an SD19 example

Source: the capri_centi notes, `model_v3.md` §1, §5 and §7 at revision `5466351`. Whether row `t`
has a target, and whether that target is a text token, depends only on the kinds of the rows
(`V2.Kind`): the kind of row `t + 1`, and for the last row EOS, which is no text. An SD19 example
has 295 rows in either order, and every row has a target: one predicts the digit, five a control
token, EOS among them, and 289 the pixel the next tile starts with. The 289 tile rows predict no
text token, so neither do the rows of the last pixels of their branches, which predict the same
(§5). In its own tile every pixel is the target of exactly one row: pixel 0 of the stream row
before the tile, pixel `k ≥ 1` of branch row `k − 1`. Besides, the row of the last pixel of the
branch of tile `j` predicts the pixel tile `j + 1` starts with: a copy, at the place of its own
pixel 80 (`copy_place`); after the last tile it predicts END_IMAGE. So an image of `n` tiles has
`81·n + n − 1` pixel targets (`card_pixelTarget`). A target is fresh where the snake meets its
canvas pixel first: a pixel of its own tile that no earlier tile contains (`V2.Fresh`); a copy
never is, since pixel 80 of its tile comes before it. Every canvas pixel is fresh at exactly one
target (`card_freshTarget`). For SD19: 23,697 pixel targets, 18,769 fresh and 4,928 repeats; of
the fresh ones 16,384 are the image's pixels and 2,385 padding (`V2.canvas_digit`).
-/

@[expose] public section

namespace Transformer.CapriCenti.V3

open V2 (Kind Image pair recognitionKinds drawingKinds tileOf pixelAt Fresh card_fresh place_last tileCount)

def Slot.kind : Slot → Kind
  | .token tok => if isText tok then .text else .other
  | .tile _ => .tile

/-- `target` on kinds: `some b` when row `t` has a target, `b` telling whether it is a text
token; the last row predicts EOS, no text. -/
def targetKind (K : List Kind) (t : ℕ) : Option Bool :=
  match K[t + 1]? with
  | some .text => some true
  | some _ => some false
  | none => if t < K.length then some false else none

theorem target_map_isText (X : List Slot) (t : ℕ) :
    (target X t).map isText = targetKind (X.map Slot.kind) t := by
  unfold target targetKind
  rw [List.getElem?_map, List.length_map]
  rcases X[t + 1]? with _ | (tok | T)
  · split_ifs <;> simp
  · simp only [Option.map_some, Slot.kind]
    split_ifs with h <;> simp [h]
  · simp [Slot.kind]

example (tok : Capri.Token shape) (T : V2.Tile) : (target [.token tok, .tile T] 1).map isText =
    targetKind [Slot.kind (.token tok), .tile] 1 := target_map_isText _ 1

@[simp] theorem kind_text : Slot.kind (.token text) = .other := by decide
@[simp] theorem kind_endText : Slot.kind (.token endText) = .other := by decide
@[simp] theorem kind_image : Slot.kind (.token image) = .other := by decide
@[simp] theorem kind_endImage : Slot.kind (.token endImage) = .other := by decide
@[simp] theorem kind_mediumImage : Slot.kind (.token mediumImage) = .other := by decide
@[simp] theorem kind_digit (c : Fin 10) : Slot.kind (.token (digit c)) = .text := by
  simp [Slot.kind]

/-- §7: the kinds of the rows of an SD19 example, those of v2: recognition is IMAGE, the size
token, 289 tiles, END_IMAGE, TEXT, the digit, END_TEXT; drawing is TEXT, the digit, END_TEXT,
IMAGE, the size token, 289 tiles, END_IMAGE. -/
theorem kinds_pair (img : Image) (c : Fin 10) (i : ℕ) :
    (read (pair img c i)).map (Slot.kind ∘ Prod.fst) =
      if i % 2 = 0 then recognitionKinds else drawingKinds := by
  have tiles (c : V2.Pos) : List.map (Slot.kind ∘ Prod.fst)
      (List.ofFn (fun j => ((Slot.tile (tileOf img c j)), (tileOf img c j 40).2))) =
        List.replicate 289 .tile := by
    rw [List.map_ofFn]
    exact List.ofFn_const 289 Kind.tile
  unfold pair
  split_ifs <;>
    simp only [read, readFrom, recognitionKinds, drawingKinds, List.map_append, List.map_cons,
      List.map_nil, List.mapIdx_cons, List.mapIdx_nil, List.cons_append, List.nil_append, tiles,
      Function.comp_apply, kind_text, kind_endText, kind_image, kind_endImage, kind_mediumImage,
      kind_digit, List.append_nil, List.append_assoc]

/-- The rows of example `i` and the kinds of their slots. -/
abbrev rowsOf (img : Image) (c : Fin 10) (i : ℕ) : List Slot := (read (pair img c i)).map Prod.fst

/-- Whether row `t` of a context `X` holds a tile. -/
def isTile (X : List Slot) (t : ℕ) : Bool := (X.map Slot.kind)[t]? == some .tile

/-- An SD19 example in either order: 295 rows, every one with a target, one a text token and 294
others: four control tokens, EOS and the pixels the 289 tiles start with. The 289 tile rows
predict no text token. -/
theorem targets_pair (img : Image) (c : Fin 10) (i : ℕ) :
    (read (pair img c i)).length = 295 ∧
      (List.range 295).countP (fun t => ((target (rowsOf img c i) t).map isText).any id) = 1 ∧
      (List.range 295).countP (fun t => ((target (rowsOf img c i) t).map isText).any (!·)) = 294 ∧
      (List.range 295).countP (fun t => isTile (rowsOf img c i) t) = 289 ∧
      (List.range 295).countP (fun t => isTile (rowsOf img c i) t &&
        ((target (rowsOf img c i) t).map isText).any (!·)) = 289 ∧
      (List.range 295).countP (fun t => isTile (rowsOf img c i) t &&
        ((target (rowsOf img c i) t).map isText).any id) = 0 := by
  have hk := kinds_pair img c i
  have hl : (read (pair img c i)).length = 295 := by
    rw [← List.length_map (f := Slot.kind ∘ Prod.fst), hk]
    split_ifs <;> decide +kernel
  simp only [rowsOf, isTile, target_map_isText, List.map_map, hk]
  refine ⟨hl, ?_⟩
  split_ifs <;> decide +kernel

/-- §7: the pixel targets of an image of `n_y × n_x` tiles: pixel `k` of tile `j` (`inl`), and the
copy of the last pixel of tile `j < n − 1` by the row of the last pixel of its branch (`inr`). -/
abbrev PixelTarget (ny nx : ℕ) := (Fin (ny * nx) × Fin 81) ⊕ Fin (ny * nx - 1)

/-- §7: the canvas place of a pixel target. -/
def targetPlace {ny nx : ℕ} : PixelTarget ny nx → Fin (8 * ny + 1) × Fin (8 * nx + 1)
  | .inl (j, k) => pixelAt ny nx j k
  | .inr j => pixelAt ny nx ⟨j, by omega⟩ 80

/-- §7: a target is fresh when it is a pixel of its own tile that no earlier tile contains; a copy
repeats the pixel of the row before it in its branch. -/
def FreshTarget {ny nx : ℕ} : PixelTarget ny nx → Prop
  | .inl (j, k) => Fresh ny nx j k
  | .inr _ => False

/-- §5: the copy of tile `j` sits at its pixel 80 and, with `n_x` odd, where tile `j + 1` starts. -/
theorem copy_place {ny nx : ℕ} (hodd : nx % 2 = 1) (j : Fin (ny * nx - 1)) :
    targetPlace (.inr j) = targetPlace (.inl (⟨j, by omega⟩, 80)) ∧
      targetPlace (.inr j) = targetPlace (.inl (⟨j + 1, by omega⟩, 0)) := by
  refine ⟨rfl, ?_⟩
  have hp := place_last hodd j
  simp only [targetPlace, pixelAt, Prod.mk.injEq, Fin.mk.injEq]
  exact ⟨congrArg Prod.fst hp, congrArg Prod.snd hp⟩

example (j : Fin (17 * 17 - 1)) : targetPlace (.inr j) = targetPlace (.inl (⟨j + 1, by omega⟩, 0)) :=
  (copy_place (by norm_num) j).2

/-- §7: `81·n + n − 1` pixel targets. -/
theorem card_pixelTarget (ny nx : ℕ) : Nat.card (PixelTarget ny nx) = ny * nx * 81 + (ny * nx - 1) := by
  simp only [Nat.card_eq_fintype_card, Fintype.card_sum, Fintype.card_prod, Fintype.card_fin]

/-- §7: the fresh targets are as many as the canvas pixels. -/
theorem card_freshTarget {ny nx : ℕ} (hy : 0 < ny) (hx : 0 < nx) :
    Nat.card {t : PixelTarget ny nx // FreshTarget t} = (8 * ny + 1) * (8 * nx + 1) := by
  rw [← card_fresh hy hx]
  refine Nat.card_congr
    { toFun := fun
        | ⟨.inl jk, h⟩ => ⟨jk, h⟩
        | ⟨.inr _, h⟩ => h.elim
      invFun := fun jk => ⟨.inl jk.1, jk.2⟩
      left_inv := fun
        | ⟨.inl _, _⟩ => rfl
        | ⟨.inr _, h⟩ => h.elim
      right_inv := fun _ => rfl }

example : Nat.card {t : PixelTarget 1 3 // FreshTarget t} = 9 * 25 :=
  card_freshTarget (by norm_num) (by norm_num)

/-- §7, SD19: 289 tiles, 23,697 pixel targets, 18,769 of them fresh and 4,928 repeats. -/
theorem pixel_targets_digit :
    tileCount 128 * tileCount 128 = 289 ∧ Nat.card (PixelTarget 17 17) = 23697 ∧
      Nat.card {t : PixelTarget 17 17 // FreshTarget t} = 18769 ∧
      Nat.card {t : PixelTarget 17 17 // ¬FreshTarget t} = 4928 := by
  classical
  have fresh := card_freshTarget (ny := 17) (nx := 17) (by norm_num) (by norm_num)
  have all := card_pixelTarget 17 17
  refine ⟨by decide, by rw [all], by rw [fresh], ?_⟩
  rw [Nat.card_eq_fintype_card] at fresh all
  rw [Nat.card_eq_fintype_card, Fintype.card_subtype_compl, fresh, all]

end Transformer.CapriCenti.V3
