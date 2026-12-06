module

public import Transformer.CapriCenti.ImageEdit.Format
public import Transformer.CapriCenti.Raster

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
  encoding := .grayPlanes
  bytes b := embedRow w (byteToken b)
  text d := embedRow w (digitToken d)
  control i := embedRow w ⟨264 + i.val, by have := i.isLt; change _ < 279; omega⟩

/-- The SD19 raster uses one channel and nominal 8-by-8 windows. -/
def digitTiles (im : Image) (cfg : Raster.Settings) :=
  (Raster.plan 128 128 1 8 8 cfg).map (Raster.teacherTile fun p => im p.1 p.2.1)

noncomputable def readImage (w : Weights shape) (im : Image) (stack : StackConfig := 1) (cfg : Raster.Settings := {}) :
    Stream.Context shape × List ℝ :=
  let initial : Stream.Context shape := Stream.seedImage (embeddingRow w 266)
  Stream.run stack w (tables w) initial ((digitTiles im cfg).map .tile)

/-- Source byte losses and the five-way image closure. The fixed digit task
supplies TEXT as its next input. That row predicts the single digit. -/
noncomputable def hidden (w : Weights shape) (im : Image) (stack : StackConfig := 1) (cfg : Raster.Settings := {}) : Row shape ℝ :=
  let image := (readImage w im stack cfg).1
  let closed := Stream.pushGlobal image (embeddingRow w 267)
  Stream.hidden stack w (Stream.pushGlobal closed (embeddingRow w 264))

/-- SD19 native digit readout. Each digit competes through its tied row against the raw TEXT state. -/
noncomputable def logits (w : Weights shape) (im : Image) (d : Fin 10) (stack : StackConfig := 1) (cfg : Raster.Settings := {}) : ℝ :=
  tiedLogit w (hidden w im stack cfg) (digitToken d)

noncomputable def loss (w : Weights shape) (im : Image) (label : Fin 10) (stack : StackConfig := 1) (cfg : Raster.Settings := {}) : ℝ :=
  crossEntropy (fun d => logits w im d stack cfg) label

/-- Native STREAM objective for one digit. Both nibbles of every source byte, the closure
and the digit each contribute one cross-entropy. -/
noncomputable def trainingLoss (w : Weights shape) (im : Image) (d : Fin 10) (stack : StackConfig := 1) (cfg : Raster.Settings := {}) : ℝ :=
  let (g, bytes) := readImage w im stack cfg
  let close := Stream.globalTokenStep stack w (tables w).control g 3
  bytes.sum + close.2 + loss w im d stack cfg

/-- Capri-Centi WIP, SD19 readout. All ten digit logits vanish at the zero
checkpoint, giving the uniform cross-entropy for every image and label. -/
theorem loss_zero (im : Image) (label : Fin 10) (stack : StackConfig := 1) (cfg : Raster.Settings := {}) : loss 0 im label stack cfg = Real.log 10 := by
  have hz (d : Fin 10) : logits 0 im d stack cfg = 0 := by
    simp [logits, tiedLogit, dot, realOps, embeddingRow, embedRow, Landscape.Neural.rmsNorm]
  simp [loss, crossEntropy, hz]

end Transformer.CapriCenti.DigitRecognition
