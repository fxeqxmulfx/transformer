module

public import Transformer.Capri.Grid.Defs

/-!
# Shared Capri calls on token grids

Generalize the encoder and drawer of `Transformer.Capri.Image` from binary
pixels to vocabulary tokens. A second 2D raster describes the sequence of
patch latents. The same Capri stack is used for all three calls.
-/

@[expose] public section

namespace Transformer.Capri.Grid

structure Tokens (s : Shape) where
  padding : Token s
  summary : Token s
  pastPatch : Token s
  nextPatch : Token s
  drawLatent : Token s
  cellStart : Token s
  firstCell : Token s
  otherCells : List (Token s)

variable {s : Shape} {A : Type} [AddCommGroup A]

/-- The latent is read at a separate summary token after the patch cells. -/
noncomputable def encodePatch (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Tokens s) (side : ℕ+) (patch : Patch side (Token s)) : Row s A :=
  summaryRow op (Image.encodePosition side) passes w
    (fun i => embedRow w (if h : i < Image.pixels side then patch ⟨i, h⟩ else ids.summary))
    (Image.pixels side)

noncomputable def patchRow (op : Ops A) (passes : MiddlePasses) (regionWeights patchWeights : Weights s A)
    (ids : Tokens s) (side : ℕ+) (patch : Patch side (Token s)) : Row s A :=
  embedRow regionWeights ids.pastPatch + encodePatch op passes patchWeights ids side patch

/-- The next patch query follows the observed and previously generated
latents, using the column count of the upper grid for its coordinates. -/
noncomputable def planPatch (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Tokens s) (columns : ℕ+) (prior : List (Row s A)) : Row s A :=
  summaryRow op (patchPosition columns (prior.length + 1)) passes w
    (fun i => prior[i]?.getD (embedRow w ids.nextPatch)) prior.length

def drawInput (w : Weights s A) (ids : Tokens s) (latent : Row s A)
    (prior : List (Token s)) : Stream s A
  | 0 => embedRow w ids.drawLatent + latent
  | 1 => embedRow w ids.cellStart
  | i + 2 => embedRow w (prior[i]?.getD ids.padding)

noncomputable def drawLogits (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Tokens s) (side : ℕ+) (latent : Row s A) (prior : List (Token s)) (i : ℕ) : Token s → A :=
  logitsRows op (Image.drawPosition side) passes w (drawInput w ids latent prior) (i + 1)

/-- The logits for the next cell see earlier cells only, even when training
provides the entire target patch as a teacher-forced sequence. -/
theorem drawLogits_append (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : Tokens s) (side : ℕ+) (latent : Row s A) (prior tail : List (Token s)) :
    drawLogits op passes w ids side latent (prior ++ tail) prior.length =
      drawLogits op passes w ids side latent prior prior.length := by
  apply logitsRows_agree op (Image.drawPosition side) passes w _ _ _ _ _ (Nat.le_refl _)
  intro i hi
  match i with
  | 0 | 1 => rfl
  | k + 2 =>
    have h : k < prior.length := by omega
    simp only [drawInput, List.getElem?_append_left h]

/-- Select the highest-scoring cell token. Ties keep the earliest candidate. -/
noncomputable def chooseCell (ids : Tokens s) (scores : Token s → ℝ) : Token s := by
  classical
  exact ids.otherCells.foldl (fun best q => if scores best < scores q then q else best) ids.firstCell

/-- At an edge, insert the padding token at positions outside the target
rectangle. Earlier padding is part of the causal input to later cells. -/
noncomputable def drawPrefix (passes : MiddlePasses) (w : Weights s) (ids : Tokens s)
    (d : Size) (side : ℕ+) (tile : ℕ) (latent : Row s ℝ) : ℕ → List (Token s)
  | 0 => []
  | i + 1 =>
    let prior := drawPrefix passes w ids d side tile latent i
    let q := if cellInBounds d side tile i then
      chooseCell ids (drawLogits realOps passes w ids side latent prior i)
    else ids.padding
    prior ++ [q]

/-- Each raster position accounts for one local input token, including padding. -/
theorem drawPrefix_length (passes : MiddlePasses) (w : Weights s) (ids : Tokens s)
    (d : Size) (side : ℕ+) (tile : ℕ) (latent : Row s ℝ) (n : ℕ) :
    (drawPrefix passes w ids d side tile latent n).length = n := by
  induction n with
  | zero => simp [drawPrefix]
  | succ n ih => simp [drawPrefix, ih]

noncomputable def drawPatch (passes : MiddlePasses) (w : Weights s) (ids : Tokens s)
    (d : Size) (side : ℕ+) (tile : ℕ) (latent : Row s ℝ) : Patch side (Token s) :=
  fun i => (drawPrefix passes w ids d side tile latent (Image.pixels side))[i.val]'(by
    rw [drawPrefix_length]
    exact i.isLt)

private def toy : Shape := ⟨10, 1, 16, 2, 8, none⟩
private def toyTokens : Tokens toy := ⟨4, 5, 6, 7, 8, 9, 0, [1, 2, 3]⟩

example : patchPosition 2 5 =
    .leRoPE2D [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)] := by decide

example (w : Weights toy) (latent : Row toy ℝ) :
    drawLogits realOps 1 w toyTokens 2 latent [2, 3] 1 =
      drawLogits realOps 1 w toyTokens 2 latent [2] 1 :=
  drawLogits_append realOps 1 w toyTokens 2 latent [2] [3]

end Transformer.Capri.Grid
