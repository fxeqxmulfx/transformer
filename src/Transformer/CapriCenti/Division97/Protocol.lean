module

public import Transformer.CapriCenti.ImageEdit.Inference
public import Transformer.Rotate90.Reference.FirstHit
public import Transformer.Grokking.Geometry.ProbabilityLoss

/-!
# Draw and caption a field quotient

The image-only arithmetic profile in `capri_centi_image_recognize/train-arithmetic.sh`
uses 32 channels, two heads, three blocks, one pass and 4 × 4 RGB tiles.
The input is the assembled operand / slash / operand raster. The host fixes the
output image extent and the image-to-text transition. The caption reads the
same regional context that received the generated tile summaries.
-/

@[expose] public section

namespace Transformer.CapriCenti.Division97

open Capri ImageEdit
open CapriMilli.V1 (embeddingRow)

abbrev alphabet : Alphabet := .inventory ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ' ', 'r', 'e', 's', 'u', 'l', 't'] (by decide)
def profile : Shape := { ImageEdit.shape alphabet with heads := 2, bands := 8, layers := 3, ffnWidth := some 64 }
def geometry (side : ℕ+ := 32) : Geometry := ⟨side, 3 * side, 4, 4⟩

abbrev CharId := Fin 17
def decode (c : CharId) : Char := alphabet.decode c
abbrev Choice := Fin 18
abbrev Region := Context profile 4

def symbols : Grid.Tokens profile :=
  let t := ids alphabet
  ⟨t.padding, t.summary, t.pastPatch, t.nextPatch, t.drawLatent, t.cellStart, t.firstCell, t.otherCells⟩

/-- The generator uses Capri-Micro's numerator-major equation table and its field quotient. -/
def answer (slot : Fin 9312) : Fin 97 := Rotate90.Reference.quotient (Rotate90.Reference.operands slot)

def digit (d : Fin 10) : CharId := d.castLE (by decide)

def decimalDigits (q : Fin 97) : List CharId :=
  if h : q.val < 10 then [digit ⟨q.val, h⟩]
    else [digit ⟨q.val / 10, by have := q.isLt; omega⟩, digit ⟨q.val % 10, by omega⟩]

def caption (q : Fin 97) : List CharId :=
  let stem : List CharId := [11, 12, 13, 14, 15, 16, 10]
  stem ++ decimalDigits q

/-- Every possible label decodes to the same decimal caption as the native sampler. -/
theorem caption_correct : ∀ q : Fin 97, (caption q).map decode = ("result " ++ toString q.val).toList := by
  intro q
  simp only [String.toList_append, Nat.toString_eq_repr, Nat.repr_eq_ofList_toDigits, String.toList_ofList]
  simp only [caption, List.map_append]
  apply congrArg₂ List.append
  · decide
  · have decimal (d : Fin 10) : decode (digit d) = d.val.digitChar := by
      apply Char.toNat_inj.mp
      rw [Nat.toNat_digitChar_of_lt_ten d.isLt]
      revert d
      decide
    by_cases h : q.val < 10
    · simp [decimalDigits, h, Nat.toDigits_of_lt_base h, decimal]
    · have ht : q.val / 10 < 10 := by have := q.isLt; omega
      rw [Nat.toDigits_of_base_le (by decide) (Nat.le_of_not_gt h), Nat.toDigits_of_lt_base ht]
      simp [decimalDigits, h, decimal]

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

example : answer 673 = 52 ∧ (caption 52).map decode = "result 52".toList := by
  constructor
  · change (7 : ZMod 97) / 2 = 52
    exact (div_eq_iff (by decide : (2 : ZMod 97) ≠ 0)).mpr (by decide)
  · decide +kernel


noncomputable def imagePrefix (w : Weights profile) (g : Geometry) (src : Image g) : Region :=
  let marker := fun i b => (promptPoint i, embeddingRow w (Boundary.token b alphabet))
  let tiles := historyBlocks g.layout (sourceTokens alphabet g src) symbols.padding
  [marker 0 .sourceStart] ++
    tiles.map (fun b => (b.1, encodeBlock 1 w symbols g.layout.block b.2)) ++
    [marker 1 .sourceEnd, marker 2 .targetStart]

/-- The source contributes only its tiles and three boundary rows, including IMAGE. -/
theorem imagePrefix_length (w : Weights profile) (g : Geometry) (src : Image g) :
    (imagePrefix w g src).length = (gridVolume (ND.blocksOf g.layout.history g.layout.block) : ℕ) + 3 := by
  simp [imagePrefix, historyBlocks]

/-- Independent uniform draws for valid output bytes and caption choices.
The random source is external to the exact-real network, as in the native sampler. -/
abbrev UniformDraw := {u : ℝ // 0 ≤ u ∧ u < 1}

structure Draws where
  pixel : ℕ → ℕ → UniformDraw
  text : ℕ → UniformDraw

/-- Inverse cumulative softmax at temperature one. The first cumulative
probability above the draw determines the selected category. -/
noncomputable def sample {n : ℕ} (scores : Fin (n + 1) → ℝ) (u : UniformDraw) : Fin (n + 1) := by
  classical
  let above := Finset.univ.filter fun i : Fin (n + 1) =>
    u.val < ∑ j, if j ≤ i then Grokking.Geometry.probability scores j else 0
  apply above.min'
  refine ⟨Fin.last n, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
  simpa only [Fin.le_last, ite_true, Grokking.Geometry.sum_probability scores (Fin.last n)] using u.property.2

noncomputable def sampleTile (w : Weights profile) (g : Geometry) (noise : Draws)
    (i : BlockNumber g.layout) (latent : Row profile ℝ) : ND.Tensor g.layout.block (Token profile) :=
  let choose := fun k (scores : Token profile → ℝ) =>
    rgb alphabet (sample (fun b : Byte => scores (rgb alphabet b)) (noise.pixel i.val k))
  let data := drawPrefixWith choose 1 w symbols g.layout.future g.layout.block ((ND.ordinal _).symm i)
    latent (gridVolume g.layout.block : ℕ)
  fun p => data[(ND.ordinal g.layout.block p).val]

noncomputable def draw (w : Weights profile) (g : Geometry) (src : Image g) (noise : Draws) :=
  drawFromWith 1 w w symbols g.layout (sampleTile w g noise) (List.finRange _) (imagePrefix w g src)

/-- The context passed to the caption contains every emitted tile summary in raster order. -/
theorem draw_feedback (w : Weights profile) (g : Geometry) (src : Image g) (noise : Draws) :
    let r := draw w g src noise
    let sites := List.finRange (gridVolume (ND.blocksOf g.layout.future g.layout.block) : ℕ)
    r.generated.length = sites.length ∧ r.context = imagePrefix w g src ++
      ((sites.map g.layout.futurePoint).zip (r.generated.map (encodeBlock 1 w symbols g.layout.block))) :=
  drawFromWith_feedback ..

def captionPoint (i : ℕ) : AxialPoint 4 := #v[2, (i : ℤ), 0, 0]

def choiceToken (i : Choice) : Token profile :=
  if h : i.val < 17 then textToken alphabet ⟨i.val, h⟩ else Boundary.textEnd.token alphabet

/-- The actual TXT or most recent character row predicts its successor.
The image end marker is at offset zero, TXT at one and the characters start at two. -/
noncomputable def captionScores (w : Weights profile) (afterImage : Region) (prior : List CharId) :
    Choice → ℝ :=
  let row := fun i t => (captionPoint i, embeddingRow w t)
  let past := afterImage ++ [row 0 (Boundary.targetEnd.token alphabet), row 1 (Boundary.textStart.token alphabet)]
    ++ prior.zipIdx.map (fun (c, i) => row (i + 2) (textToken alphabet c))
  let hidden := lastHidden 1 w (past.length - 1)
    (fun i => (past[i]?.map Prod.fst).getD (captionPoint 0))
    (fun i => (past[i]?.map Prod.snd).getD 0)
  fun i => tiedLogit w hidden (choiceToken i)

/-- At the character cap the decoder still checks whether the model closes the text. -/
noncomputable def writeCaption (w : Weights profile) (afterImage : Region) (noise : Draws) :
    ℕ → List CharId → List CharId × Bool
  | 0, prior => (prior, sample (captionScores w afterImage prior) (noise.text prior.length) == Fin.last 17)
  | fuel + 1, prior =>
    let next := sample (captionScores w afterImage prior) (noise.text prior.length)
    if h : next.val < 17 then writeCaption w afterImage noise fuel (prior ++ [⟨next.val, h⟩])
    else (prior, true)

/-- One drawing followed by at most nine characters ("result 96") and a closure flag. -/
noncomputable def generate (w : Weights profile) (g : Geometry) (src : Image g) (noise : Draws) :=
  let r := draw w g src noise
  let pixels := ND.join g.layout.future g.layout.block fun p =>
    let i := ND.ordinal _ p
    r.generated[i.val]'(by rw [(draw_feedback w g src noise).1, List.length_finRange]; exact i.isLt)
  (pixels, writeCaption w r.context noise "result 96".length [])

end Transformer.CapriCenti.Division97
