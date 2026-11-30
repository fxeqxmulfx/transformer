module

public import Transformer.Capri.Audio
public import Transformer.Capri.ND.Inference

/-!
# Blockwise PCM16 continuation

Run the same ND loop on audio tokens. Only the frame axis grows. Draw
from the byte codebook, re-encode each generated block, crop the final
edge and decode the result with its original channel count and rate.
-/

@[expose] public section

namespace Transformer.Capri.Audio

variable {s : Shape}

def continuationFormat (f : Format) (frames : ℕ+) : Format := ⟨frames, f.channels, f.rate⟩

def continuationLayout (f : Format) (frames capacity : ℕ+) : ND.Layout 3 :=
  ⟨f.extent, frames, (continuationFormat f capacity).extent⟩

theorem continuation_extent (f : Format) (frames capacity : ℕ+) :
    (continuationLayout f frames capacity).future = (continuationFormat f frames).extent := by
  funext a
  by_cases h : a.val = 0 <;> simp [continuationLayout, ND.Layout.future, Format.extent, continuationFormat, h]

def byteTokens (book : Codebook s) (ids : Grid.Tokens s) : Grid.Tokens s :=
  { ids with firstCell := book.token 0, otherCells := (List.finRange 256).map book.token }

/-- Generate a PCM16 continuation with the shared ND decoder. Padding is
cropped before the WAV sample boundary. -/
noncomputable def generate (w : Weights s) (book : Codebook s) (ids : Grid.Tokens s)
    (training : ND.TrainingExtents 3) (f : Format) (samples : Samples f Sample) (frames : ℕ+)
    (capacity : ℕ+ := blockFrames) (passes : MiddlePasses := trainedPasses) :
    Samples (continuationFormat f frames) (Option Sample) :=
  let layout := continuationLayout f frames capacity
  let past := encode book f samples
  let result := ND.generate w (byteTokens book ids) training layout
    (fun site => past.tokens (ND.ordinal layout.history site)) passes
  let future := continuationFormat f frames
  let volume := congrArg (fun e : AxialExtent 3 => (gridVolume e : ℕ)) (continuation_extent f frames capacity)
  decode book future fun i => result ((ND.ordinal layout.future).symm (i.cast volume.symm))

private def stereo : Format := ⟨129, 2, 48000⟩

example : (gridVolume (ND.blocksOf (continuationLayout stereo 257 blockFrames).future
    (continuationLayout stereo 257 blockFrames).block) : ℕ) = 3 := by decide

end Transformer.Capri.Audio
