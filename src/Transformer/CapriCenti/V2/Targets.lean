module

public import Transformer.CapriCenti.V2.Layout

/-!
# Capri-Centi v2: the main-stream targets of an SD19 example

Source: the capri_centi notes, `model_v2.md` §1, §6 and §7. Whether row `t` has a target, and
whether that target is a text token, depends only on the kinds of rows `t` and `t + 1`: text
token, size token, other token or tile. An SD19 example has 278 rows in either order. Six of
them predict a token: one predicts the digit and five a control token or the first canvas pixel.
The other 271 tile rows and the last row predict nothing.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

/-- The kind of a row: a text token, the size token, another token, or a tile. -/
inductive Kind where
  | text
  | size
  | other
  | tile
  deriving DecidableEq

def Slot.kind : Slot → Kind
  | .token tok => if isText tok then .text else if tok = mediumImage then .size else .other
  | .tile _ => .tile

/-- `target` on kinds: `some b` when row `t` has a target, `b` telling whether it is a text token. -/
def targetKind (K : List Kind) (t : ℕ) : Option Bool :=
  match K[t + 1]? with
  | some .tile => if K[t]? = some .size then some false else none
  | some .text => some true
  | some _ => some false
  | none => none

theorem target_map_isText (X : List Slot) (t : ℕ) :
    (target X t).map isText = targetKind (X.map Slot.kind) t := by
  unfold target targetKind
  rw [List.getElem?_map, List.getElem?_map]
  rcases X[t + 1]? with _ | (tok | T)
  · rfl
  · simp only [Option.map_some, Slot.kind]
    split_ifs with h1 h2 <;> simp [h1]
  · rcases X[t]? with _ | (tok' | T')
    · rfl
    · have hm : isText mediumImage = false := by decide
      simp only [Option.map_some, Slot.kind]
      split_ifs <;> simp_all
    · simp [Slot.kind]

example (tok : Capri.Token shape) (T : Tile) : (target [.token tok, .tile T] 0).map isText =
    targetKind [Slot.kind (.token tok), .tile] 0 := target_map_isText _ 0

/-- §7, recognition: IMAGE, the size token, 272 tiles, END_IMAGE, TEXT, the digit, END_TEXT. -/
def recognitionKinds : List Kind :=
  [.other, .size] ++ List.replicate 272 .tile ++ [.other, .other, .text, .other]

/-- §7, drawing: TEXT, the digit, END_TEXT, IMAGE, the size token, 272 tiles, END_IMAGE. -/
def drawingKinds : List Kind :=
  [.other, .text, .other, .other, .size] ++ List.replicate 272 .tile ++ [.other]

@[simp] theorem kind_text : Slot.kind (.token text) = .other := by decide
@[simp] theorem kind_endText : Slot.kind (.token endText) = .other := by decide
@[simp] theorem kind_image : Slot.kind (.token image) = .other := by decide
@[simp] theorem kind_endImage : Slot.kind (.token endImage) = .other := by decide
@[simp] theorem kind_mediumImage : Slot.kind (.token mediumImage) = .size := by decide
@[simp] theorem kind_digit (c : Fin 10) : Slot.kind (.token (digit c)) = .text := by
  simp [Slot.kind]

theorem kinds_pair (img : Image) (c : Fin 10) (i : ℕ) :
    (read (pair img c i)).map (Slot.kind ∘ Prod.fst) =
      if i % 2 = 0 then recognitionKinds else drawingKinds := by
  have tiles (t : ℕ) : List.map (Slot.kind ∘ Prod.fst)
      (List.ofFn (fun j => ((Slot.tile (tileOf img (t + 1) j)), (tileOf img (t + 1) j 80).2))) =
        List.replicate 272 .tile := by
    rw [List.map_ofFn]
    exact List.ofFn_const 272 Kind.tile
  unfold pair
  split_ifs <;>
    simp only [read, readFrom, recognitionKinds, drawingKinds, List.map_append, List.map_cons,
      List.map_nil, List.mapIdx_cons, List.mapIdx_nil, List.cons_append, List.nil_append, tiles,
      Function.comp_apply, kind_text, kind_endText, kind_image, kind_endImage, kind_mediumImage,
      kind_digit, List.append_nil, List.append_assoc]

/-- An SD19 example in either order: 278 rows; among the main-stream targets one text token,
five other tokens; 272 tile rows. -/
theorem targets_pair (img : Image) (c : Fin 10) (i : ℕ) :
    (read (pair img c i)).length = 278 ∧
      (List.range 278).countP (fun t => ((target ((read (pair img c i)).map Prod.fst) t).map isText).any id) = 1 ∧
      (List.range 278).countP (fun t => ((target ((read (pair img c i)).map Prod.fst) t).map isText).any (!·)) = 5 ∧
      (List.range 278).countP (fun t => ((read (pair img c i)).map (Slot.kind ∘ Prod.fst))[t]? == some .tile) = 272 := by
  have hk := kinds_pair img c i
  have hl : (read (pair img c i)).length = 278 := by
    rw [← List.length_map (f := Slot.kind ∘ Prod.fst), hk]
    split_ifs <;> decide +kernel
  simp only [target_map_isText, List.map_map, hk]
  refine ⟨hl, ?_⟩
  split_ifs <;> decide +kernel

end Transformer.CapriCenti.V2
