module

public import Transformer.CapriCenti.ImageEdit.Format
public import Transformer.Landscape.Neural.Loss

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

/-- SD19 prefix in raster order: SRC, 256 grayscale tile summaries, END_SRC, TEXT,
and the regional NEXT query. The eight stored layers each run once per call. -/
noncomputable def hidden (w : Weights shape) (im : Image) : Row shape ℝ :=
  let pixels : ND.Tensor layout.history (Token shape) := fun p => byteToken (im (p 1) (p 2))
  let tiles := (historyBlocks layout pixels ids.padding).map fun b =>
    (b.1, encodeBlock 1 w ids layout.block b.2)
  let symbol := fun (offset : ℕ) (t : Token shape) => (ImageEdit.promptPoint offset, embeddingRow w t)
  let past := [symbol 0 262] ++ tiles ++ [symbol 1 263, symbol 2 264]
  regionalHidden 1 w ids past id (ImageEdit.promptPoint 3)

/-- SD19 native digit readout. Each digit competes through its tied row against the raw NEXT state. -/
noncomputable def logits (w : Weights shape) (im : Image) (d : Fin 10) : ℝ :=
  tiedLogit w (hidden w im) (digitToken d)

noncomputable def loss (w : Weights shape) (im : Image) (label : Fin 10) : ℝ :=
  crossEntropy (logits w im) label

/-- Capri-Centi WIP, SD19 readout. All ten digit logits vanish at the zero
checkpoint, giving the uniform cross-entropy for every image and label. -/
theorem loss_zero (im : Image) (label : Fin 10) : loss 0 im label = Real.log 10 := by
  have hz (d : Fin 10) : logits 0 im d = 0 := by
    simp [logits, tiedLogit, dot, realOps, embeddingRow, embedRow, Landscape.Neural.rmsNorm]
  simp [loss, crossEntropy, hz]

end Transformer.CapriCenti.DigitRecognition
