module

public import Transformer.LFM3.Backbone
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# Liquid vision encoder and projector

Liquid AI, LFM3 technical report (arXiv:2612.00514), §4.1 and Figure 5.
Input pixels belong to already resized RGB frames.
-/

@[expose] public section

namespace Transformer.LFM3

open scoped BigOperators

abbrev Grid (rows cols : ℕ) := Fin rows × Fin cols
abbrev Pixels (rows cols : ℕ) := Grid (32 * rows) (32 * cols) → Vec 3

def visionSchedule : List MixerKind :=
  [.convolution, .convolution, .global, .convolution, .global, .convolution,
   .global, .convolution, .global, .convolution, .global, .convolution,
   .global, .convolution]

/-- Figure 5 uses eight spatial convolutions and six attention layers. -/
theorem vision_layer_counts :
    visionSchedule.length = 14 ∧
      visionSchedule.count .convolution = 8 ∧ visionSchedule.count .global = 6 := by decide

noncomputable section

def centeredNorm {d : ℕ} (eps : ℝ) (scale bias x : Vec d) : Vec d :=
  let mean := (∑ i, x i) / d
  rms eps scale (fun i => x i - mean) + bias

/-- The projectors use GELU with the Gaussian CDF. -/
def gelu (x : ℝ) : ℝ :=
  x * (1 / 2 + (∫ u in (0 : ℝ)..x / Real.sqrt 2, Real.exp (-(u ^ 2))) / Real.sqrt Real.pi)

abbrev SpatialOffset := Fin 3 × Fin 3
abbrev Patch := Fin 3 × Fin 2 × Fin 16 × Fin 16
abbrev MergeChannel := Fin 2 × Fin 2 × Fin 1024

/-- A centered 3 × 3 cross-correlation in storage order, with zero padding. -/
def spatialNeighbor {rows cols : ℕ} (p : Grid rows cols) (o : SpatialOffset) :
    Option (Grid rows cols) :=
  let r := p.1.val + o.1.val
  let c := p.2.val + o.2.val
  if h : 0 < r ∧ r ≤ rows ∧ 0 < c ∧ c ≤ cols then
    some (⟨r - 1, by omega⟩, ⟨c - 1, by omega⟩)
  else none

/-- Sixteen rotary pairs encode the row and sixteen encode the column. -/
def visionAngle {rows cols : ℕ} (p : Grid rows cols) (i : Fin 32) : ℝ :=
  let coord := if i.val < 16 then p.1.val else p.2.val
  (coord : ℝ) / (1000000 : ℝ) ^ (((i.val % 16 : ℕ) : ℝ) / 16)

def VisionMixer : MixerKind → Type
  | .convolution => ConvWeights 1024 SpatialOffset
  | .window | .global => AttentionWeights 1024 8 2 32

def visionMix {rows cols : ℕ} (kind : MixerKind) (w : VisionMixer kind)
    (x : Feature (Grid rows cols) 1024) : Feature (Grid rows cols) 1024 :=
  match kind with
  | .convolution => ConvWeights.forward w spatialNeighbor x
  | .window | .global => AttentionWeights.forward w normEps (fun _ => Finset.univ)
      visionAngle (fun _ _ => 1) x

structure VisionWeights where
  patchify : Fin 1024 → Patch → ℝ
  embeddingNorm : Vec 1024
  layers : (i : Fin visionSchedule.length) →
    LayerWeights 1024 2560 (VisionMixer (visionSchedule.get i)) false
  projectorNormScale : Vec 1024
  projectorNormBias : Vec 1024
  projectorFirst : (Fin 4096 → MergeChannel → ℝ) × Vec 4096
  projectorLast : Affine 4096 Width

/-- Each token before the projector represents one 16 × 16 patch of a
two-frame slice. The input tensor order is channel, frame, row, column. -/
def patchPixels {rows cols : ℕ} (frames : Fin 2 → Pixels rows cols)
    (p : Grid (2 * rows) (2 * cols)) (i : Patch) : ℝ :=
  let (color, frame, row, col) := i
  frames frame (⟨16 * p.1.val + row.val, by omega⟩, ⟨16 * p.2.val + col.val, by omega⟩) color

/-- A pair is encoded in isolation, with attention bidirectional over its
patches. LayerNorm acts on each patch before the 2 × 2 merge. -/
def VisionWeights.encodePair {rows cols : ℕ} (w : VisionWeights)
    (frames : Fin 2 → Pixels rows cols) : Feature (Grid rows cols) Width :=
  let patches := fun p => rms normEps w.embeddingNorm (project w.patchify (patchPixels frames p))
  let encoded := runStack (fun i =>
    (w.layers i).forward normEps (visionMix (visionSchedule.get i))) patches
  fun p =>
    let merge : MergeChannel → ℝ := fun (r, c, channel) =>
      let patch := (⟨2 * p.1.val + r.val, by omega⟩, ⟨2 * p.2.val + c.val, by omega⟩)
      centeredNorm (1 / 1000000) w.projectorNormScale w.projectorNormBias (encoded patch) channel
    let hidden := project w.projectorFirst.1 merge + w.projectorFirst.2
    affine w.projectorLast (fun i => gelu (hidden i))

/-- Still images are duplicated along the temporal axis (§4.1). -/
def VisionWeights.encodeImage {rows cols : ℕ} (w : VisionWeights) (image : Pixels rows cols) :
    Feature (Grid rows cols) Width :=
  w.encodePair (fun _ => image)

/-- Already sampled video frames are grouped consecutively in pairs. The
processor supplies any needed final-frame padding before this entry point. -/
def VisionWeights.encodeVideo {pairs rows cols : ℕ} (w : VisionWeights)
    (frames : Fin (2 * pairs) → Pixels rows cols) :
    Fin pairs → Feature (Grid rows cols) Width :=
  fun t => w.encodePair (fun j => frames ⟨2 * t.val + j.val, by omega⟩)

end

/-- §4.1. For an even number of frames, each 32 × 32 region contributes one
token per frame pair. Delimiters and timestamps are text tokens. -/
def visualTokenCount (frames height width : ℕ) : ℕ :=
  frames / 2 * (height / 32) * (width / 32)

example : visualTokenCount 8 64 96 = 24 := by decide

end Transformer.LFM3
