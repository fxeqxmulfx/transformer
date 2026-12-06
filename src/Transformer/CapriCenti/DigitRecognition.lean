module

public import Transformer.CapriCenti.ImageEdit.Format
public import Transformer.CapriCenti.Stream

/-!
# Capri-Centi on a single handwritten digit

Source: the NIST SD19 profile of `experiments/capri_centi_image_recognize` and
Field Notes “Capri-Centi WIP”. The host opens one text segment after the
grayscale source. The ten digit tokens share the normalized embedding table
with input symbols. The classifier follows Part 1, mask 675, bit 64 off.
-/

@[expose] public section

namespace Transformer.CapriCenti.DigitRecognition

open Capri
open CapriMilli.V1 (embeddingRow)
open Landscape.Neural (crossEntropy)

def shape : Shape := ⟨279, 2, 32, 8, 1024, some 512⟩
def layout : ND.Layout 4 := ⟨![1, 128, 128, 1], 1, ![1, 8, 8, 1]⟩
abbrev Image := Fin 128 → Fin 128 → Fin 256

def byteToken (b : Fin 256) : Token shape := b.castLE (by decide)
def ids : Grid.Tokens shape :=
  ⟨256, 257, 258, 259, 260, 261, 0, (List.finRange 255).map fun i => byteToken i.succ⟩

/-- The frozen alphabet is ordered from '0' through '9', directly after the 269 reserved rows. -/
def digitToken (d : Fin 10) : Token shape := Fin.natAdd 269 d

/-- Digit profile of the shared stream tables. Control rows 264..268 are
TEXT, END_TEXT, IMAGE, END_IMAGE and END_ANSWER. -/
def tables (w : Weights shape) : Stream.Tables shape 10 5 where
  bytes b := embedRow w (byteToken b)
  text d := embedRow w (digitToken d)
  control i := embedRow w ⟨264 + i.val, by have := i.isLt; change _ < 279; omega⟩

/-- Read the 8 × 8 pixels of tile number k in raster order, using native local
and global rotary coordinates. Every SD19 tile is full. -/
def digitTile (im : Image) (k : Fin 256) : Stream.Tile :=
  let cell (j : Fin 64) : Stream.Cell :=
    let y : Fin 128 := ⟨k.val / 16 * 8 + j.val / 8, by have := k.isLt; have := j.isLt; omega⟩
    let x : Fin 128 := ⟨k.val % 16 * 8 + j.val % 8, by omega⟩
    (#v[0, (j.val / 8 : ℕ), (j.val % 8 : ℕ), 0], im y x)
  ⟨#v[0, (k.val / 16 : ℕ), (k.val % 16 : ℕ), 0], cell 0, List.ofFn fun j : Fin 63 => cell j.succ⟩

noncomputable def readImage (w : Weights shape) (im : Image) (loops : ℕ+ := 1) :
    Stream.Context shape × List ℝ :=
  let initial : Stream.Context shape := ⟨[], (ImageEdit.promptPoint 0, embeddingRow w 266)⟩
  Stream.run loops w (tables w) initial (List.ofFn fun k : Fin 256 => .tile (digitTile im k))

/-- Source byte losses and the five-way image closure. The fixed digit task
supplies TEXT as its next input. That row predicts the single digit. -/
noncomputable def hidden (w : Weights shape) (im : Image) (loops : ℕ+ := 1) : Row shape ℝ :=
  let image := (readImage w im loops).1
  let closed := Stream.push image (ImageEdit.promptPoint 1, embeddingRow w 267)
  Stream.hidden loops w (Stream.push closed (ImageEdit.promptPoint 2, embeddingRow w 264))

/-- SD19 native digit readout. Each digit competes through its tied row against the raw TEXT state. -/
noncomputable def logits (w : Weights shape) (im : Image) (d : Fin 10) (loops : ℕ+ := 1) : ℝ :=
  tiedLogit w (hidden w im loops) (digitToken d)

noncomputable def loss (w : Weights shape) (im : Image) (label : Fin 10) (loops : ℕ+ := 1) : ℝ :=
  crossEntropy (fun d => logits w im d loops) label

/-- Native digit objective: mean source byte CE plus one closure CE and one digit CE. -/
noncomputable def trainingLoss (w : Weights shape) (im : Image) (d : Fin 10) (loops : ℕ+ := 1) : ℝ :=
  let (g, bytes) := readImage w im loops
  let close := Stream.tokenStep loops w (tables w).control g (ImageEdit.promptPoint 1) 3
  bytes.sum / 16384 + close.2 + loss w im d loops

/-- Capri-Centi WIP, SD19 readout. All ten digit logits vanish at the zero
checkpoint, giving the uniform cross-entropy for every image and label. -/
theorem loss_zero (im : Image) (label : Fin 10) (loops : ℕ+ := 1) : loss 0 im label loops = Real.log 10 := by
  have hz (d : Fin 10) : logits 0 im d loops = 0 := by
    simp [logits, tiedLogit, dot, realOps, embeddingRow, embedRow, Landscape.Neural.rmsNorm]
  simp [loss, crossEntropy, hz]

end Transformer.CapriCenti.DigitRecognition
