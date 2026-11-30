module

public import Transformer.Capri.Forward

/-!
# Shared Capri calls for binary image tiles

Source: `experiments/capri/src/engine/image_tiles/calls.rs` at 93a815ef.
One normalized row summarizes a tile. The stream and drawing calls add
latent vectors to their marker embeddings. Tile side length is a parameter
and the trained instance uses side two.
-/

@[expose] public section

namespace Transformer.Capri.Image

def pixels (side : ℕ+) : ℕ := (side : ℕ) * (side : ℕ)

abbrev Tile (side : ℕ+) := Fin (pixels side) → Bool

structure TileTokens (s : Shape) where
  pixel : Bool → Token s
  summary : Token s
  pastTile : Token s
  nextTile : Token s
  drawLatent : Token s
  pixelStart : Token s

/-- Raster order is also the causal order within a tile. -/
def pixelPoint (side : ℕ+) (i : ℕ) : GridPoint :=
  ((i / (side : ℕ) : ℕ), (i % (side : ℕ) : ℕ))

def encodePosition (side : ℕ+) : Position :=
  .leRoPE2D ((List.range (pixels side)).map (pixelPoint side) ++ [(0, 0)])

def drawPosition (side : ℕ+) : Position :=
  .leRoPE2D ((0, 0) :: (List.range (pixels side)).map (pixelPoint side))

variable {s : Shape} {A : Type} [AddCommGroup A]

def encodeInput (w : Weights s A) (ids : TileTokens s) (side : ℕ+) (tile : Tile side) :
    Stream s A :=
  fun t => embedRow w (if h : t < pixels side then ids.pixel (tile ⟨t, h⟩) else ids.summary)

/-- Read the summary after all the raster-ordered pixel tokens of this tile. -/
noncomputable def encodeTile (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : TileTokens s) (side : ℕ+) (tile : Tile side) : Row s A :=
  summaryRow op (encodePosition side) passes w (encodeInput w ids side tile) (pixels side)

def pastTileRow (w : Weights s A) (ids : TileTokens s) (latent : Row s A) : Row s A :=
  embedRow w ids.pastTile + latent

/-- Plan a tile at a temporary query following the embedded stream prefix. -/
noncomputable def planTile (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : TileTokens s) (prior : List (Row s A)) : Row s A :=
  summaryRow op .leRoPE passes w
    (fun t => prior[t]?.getD (embedRow w ids.nextTile)) prior.length

/-- A drawing call starts with the latent and a start token. At row `i+1`
the input contains the pixels strictly before pixel `i`. -/
def drawInput (w : Weights s A) (ids : TileTokens s) (latent : Row s A)
    (prior : List Bool) : Stream s A
  | 0 => embedRow w ids.drawLatent + latent
  | 1 => embedRow w ids.pixelStart
  | t + 2 => embedRow w (ids.pixel (prior[t]?.getD false))

noncomputable def drawLogits (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : TileTokens s) (side : ℕ+) (latent : Row s A) (prior : List Bool) (i : ℕ) :
    Token s → A :=
  logitsRows op (drawPosition side) passes w (drawInput w ids latent prior) (i + 1)

/-- Appending teacher pixels beyond the given prefix preserves its next-pixel readout. -/
theorem drawLogits_append (op : Ops A) (passes : MiddlePasses) (w : Weights s A)
    (ids : TileTokens s) (side : ℕ+) (latent : Row s A) (prior tail : List Bool) :
    drawLogits op passes w ids side latent (prior ++ tail) prior.length =
      drawLogits op passes w ids side latent prior prior.length := by
  apply logitsRows_agree op (drawPosition side) passes w _ _ _ _ _ (Nat.le_refl _)
  intro i hi
  match i with
  | 0 | 1 => rfl
  | k + 2 =>
    have h : k < prior.length := by omega
    simp only [drawInput, List.getElem?_append_left h]

/-- Generate the given number of pixels, with ties selecting the zero pixel
as in the CUDA experiment. -/
noncomputable def drawPrefix (passes : MiddlePasses) (w : Weights s)
    (ids : TileTokens s) (side : ℕ+) (latent : Row s ℝ) : ℕ → List Bool
  | 0 => []
  | i + 1 =>
    let prior := drawPrefix passes w ids side latent i
    let z := drawLogits realOps passes w ids side latent prior i
    prior ++ [decide (z (ids.pixel false) < z (ids.pixel true))]

/-- Drawing adds exactly one pixel to the local prefix per step. -/
theorem drawPrefix_length (passes : MiddlePasses) (w : Weights s) (ids : TileTokens s)
    (side : ℕ+) (latent : Row s ℝ) (n : ℕ) :
    (drawPrefix passes w ids side latent n).length = n := by
  induction n with
  | zero => simp [drawPrefix]
  | succ n ih => simp [drawPrefix, ih]

noncomputable def drawTile (passes : MiddlePasses) (w : Weights s) (ids : TileTokens s)
    (side : ℕ+) (latent : Row s ℝ) : Tile side :=
  fun p =>
    (drawPrefix passes w ids side latent (pixels side))[p.val]'(by
      rw [drawPrefix_length]
      exact p.isLt)

private def toy : Shape := ⟨10, 1, 16, 2, 7, none⟩

private def binaryTokens : TileTokens toy :=
  ⟨fun b => if b then 1 else 0, 5, 6, 7, 8, 9⟩

example : encodePosition 2 = .leRoPE2D [(0, 0), (0, 1), (1, 0), (1, 1), (0, 0)] := by
  decide

example : drawPosition 2 = .leRoPE2D [(0, 0), (0, 0), (0, 1), (1, 0), (1, 1)] := by
  decide

example (w : Weights toy) (latent : Row toy ℝ) :
    drawLogits realOps 1 w binaryTokens 2 latent [false, true] 1 =
      drawLogits realOps 1 w binaryTokens 2 latent [false] 1 :=
  drawLogits_append realOps 1 w binaryTokens 2 latent [false] [true]

end Transformer.Capri.Image
