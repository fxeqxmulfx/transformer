module

public import Transformer.CapriCenti.V2.Layout

/-!
# Capri-Centi v2: the main-stream targets of an SD19 example

Source: the capri_centi notes, `model_v2.md` §1, §6 and §7. Whether row `t` has a target, and
whether that target is a text token, depends only on the kind of row `t + 1`: text token, other
token or tile. An SD19 example has 295 rows in either order, and every row but the last has a
target: one predicts the digit, four a control token and 289 the first pixel of the next tile.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

/-- The kind of a row: a text token, another token, or a tile. -/
inductive Kind where
  | text
  | other
  | tile
  deriving DecidableEq

def Slot.kind : Slot → Kind
  | .token tok => if isText tok then .text else .other
  | .tile _ => .tile

/-- `target` on kinds: `some b` when row `t` has a target, `b` telling whether it is a text token. -/
def targetKind (K : List Kind) (t : ℕ) : Option Bool :=
  match K[t + 1]? with
  | some .text => some true
  | some _ => some false
  | none => none

theorem target_map_isText (X : List Slot) (t : ℕ) :
    (target X t).map isText = targetKind (X.map Slot.kind) t := by
  unfold target targetKind
  rw [List.getElem?_map]
  rcases X[t + 1]? with _ | (tok | T)
  · rfl
  · simp only [Option.map_some, Slot.kind]
    split_ifs with h <;> simp [h]
  · simp [Slot.kind]

example (tok : Capri.Token shape) (T : Tile) : (target [.token tok, .tile T] 0).map isText =
    targetKind [Slot.kind (.token tok), .tile] 0 := target_map_isText _ 0

/-- §7, recognition: IMAGE, the size token, 289 tiles, END_IMAGE, TEXT, the digit, END_TEXT. -/
def recognitionKinds : List Kind :=
  [.other, .other] ++ List.replicate 289 .tile ++ [.other, .other, .text, .other]

/-- §7, drawing: TEXT, the digit, END_TEXT, IMAGE, the size token, 289 tiles, END_IMAGE. -/
def drawingKinds : List Kind :=
  [.other, .text, .other, .other, .other] ++ List.replicate 289 .tile ++ [.other]

@[simp] theorem kind_text : Slot.kind (.token text) = .other := by decide
@[simp] theorem kind_endText : Slot.kind (.token endText) = .other := by decide
@[simp] theorem kind_image : Slot.kind (.token image) = .other := by decide
@[simp] theorem kind_endImage : Slot.kind (.token endImage) = .other := by decide
@[simp] theorem kind_mediumImage : Slot.kind (.token mediumImage) = .other := by decide
@[simp] theorem kind_digit (c : Fin 10) : Slot.kind (.token (digit c)) = .text := by
  simp [Slot.kind]

theorem kinds_pair (img : Image) (c : Fin 10) (i : ℕ) :
    (read (pair img c i)).map (Slot.kind ∘ Prod.fst) =
      if i % 2 = 0 then recognitionKinds else drawingKinds := by
  have tiles (c : Pos) : List.map (Slot.kind ∘ Prod.fst)
      (List.ofFn (fun j => ((Slot.tile (tileOf img c j)), (tileOf img c j 80).2))) =
        List.replicate 289 .tile := by
    rw [List.map_ofFn]
    exact List.ofFn_const 289 Kind.tile
  unfold pair
  split_ifs <;>
    simp only [read, readFrom, recognitionKinds, drawingKinds, List.map_append, List.map_cons,
      List.map_nil, List.mapIdx_cons, List.mapIdx_nil, List.cons_append, List.nil_append, tiles,
      Function.comp_apply, kind_text, kind_endText, kind_image, kind_endImage, kind_mediumImage,
      kind_digit, List.append_nil, List.append_assoc]

/-- An SD19 example in either order: 295 rows; among the main-stream targets one text token and
293 others, four control tokens and the first pixels of the 289 tiles; 289 tile rows. -/
theorem targets_pair (img : Image) (c : Fin 10) (i : ℕ) :
    (read (pair img c i)).length = 295 ∧
      (List.range 295).countP (fun t => ((target ((read (pair img c i)).map Prod.fst) t).map isText).any id) = 1 ∧
      (List.range 295).countP (fun t => ((target ((read (pair img c i)).map Prod.fst) t).map isText).any (!·)) = 293 ∧
      (List.range 295).countP (fun t => ((read (pair img c i)).map (Slot.kind ∘ Prod.fst))[t]? == some .tile) = 289 := by
  have hk := kinds_pair img c i
  have hl : (read (pair img c i)).length = 295 := by
    rw [← List.length_map (f := Slot.kind ∘ Prod.fst), hk]
    split_ifs <;> decide +kernel
  simp only [target_map_isText, List.map_map, hk]
  refine ⟨hl, ?_⟩
  split_ifs <;> decide +kernel

end Transformer.CapriCenti.V2
