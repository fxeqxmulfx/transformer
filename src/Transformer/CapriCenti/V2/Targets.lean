module

public import Transformer.CapriCenti.V2.Layout

/-!
# Capri-Centi v2: the main-stream targets and the rows before the first tile

Source: the capri_centi notes, `model_v2.md` §1, §2, §6 and §7. Whether row `t` has a target, and
whether that target is a text token, depends only on the kind of row `t + 1`: text token, other
token or tile. An SD19 example has 295 rows in either order, and every row but the last has a
target: one predicts the digit, four a control token and 289 the first pixel of the next tile.
The rows before the first tile, which every tile reads in pass 1, are tokens (`prefixRows`): rows
`0 … N`, IMAGE and the size token, and in the drawing order the text before them.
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

/-- §2, `stream`: the rows of `X` before its first tile, tokens at their positions. Their number
`n` is the row of the first tile, or the length of `X` if it has none; every tile of pass 1
reads their cache `KV_pre` (§4). -/
def prefixRows : List (Slot × Pos) → List (Capri.Token shape × Pos)
  | [] => []
  | (.token tok, p) :: X => (tok, p) :: prefixRows X
  | (.tile _, _) :: _ => []

/-- `prefixRows` are the first `n` rows of `X`, and row `n` is no token: it is the first tile, or
`X` has ended. -/
theorem prefixRows_spec (X : List (Slot × Pos)) :
    (prefixRows X).map (fun r => (.token r.1, r.2)) = X.take (prefixRows X).length ∧
      ∀ tok p, X[(prefixRows X).length]? ≠ some (.token tok, p) := by
  induction X with
  | nil => simp [prefixRows]
  | cons r X ih =>
    rcases r with ⟨tok | T, p⟩
    · simp only [prefixRows, List.map_cons, List.length_cons, List.take_succ_cons,
        List.getElem?_cons_succ, ih.1, ih.2, ne_eq, not_false_eq_true, implies_true, and_self]
    · simp [prefixRows]

/-- §2: an image read from the cursor `c` has two rows before its first tile, IMAGE and the size
token. -/
theorem prefixRows_image (c : Pos) (img : Image) (rest : List Segment) :
    prefixRows (readFrom c (.image img :: rest)) = [(image, c), (mediumImage, c + (1, 1))] := by
  rw [readFrom, List.ofFn_succ]
  simp only [List.cons_append, List.nil_append, prefixRows]

/-- §2: in an example with an image, the rows before the first tile are rows `0 … N`: IMAGE and
the size token in recognition, `N = 1`, and the text before them in drawing, `N = 4`. -/
theorem prefixRows_pair (img : Image) (c : Fin 10) :
    prefixRows (read (pair img c 0)) = [(image, (0, 0)), (mediumImage, (1, 1))] ∧
      prefixRows (read (pair img c 1)) =
        [(text, (0, 0)), (digit c, (1, 1)), (endText, (2, 2)), (image, (3, 3)), (mediumImage, (4, 4))] := by
  simp only [read, pair, Nat.zero_mod, Nat.one_mod, one_ne_zero, ite_true, ite_false]
  refine ⟨by rw [prefixRows_image]; rfl, ?_⟩
  rw [readFrom]
  simp only [List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mapIdx_cons,
    List.mapIdx_nil, prefixRows, prefixRows_image]
  rfl

end Transformer.CapriCenti.V2
