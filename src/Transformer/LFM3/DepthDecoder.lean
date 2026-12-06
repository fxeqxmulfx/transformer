module

public import Transformer.LFM3.Codec

/-!
# Parallel speech depth decoder

Liquid AI, LFM3 technical report (arXiv:2612.00514), §4.4 and Figures 13 and
16. The Audio and Omni checkpoints share the codebook shapes.
-/

@[expose] public section

namespace Transformer.LFM3

open scoped BigOperators

abbrev SpeechCode := Fin 2017
abbrev SpeechFrame := Codebook → SpeechCode

def speechEOS : SpeechCode := ⟨2016, by decide⟩

/-- The release stops speech generation if any codebook emits its stop code.
A complete frame can enter the waveform decoder only when every code is valid. -/
def toCodecFrame (frame : SpeechFrame) : Option CodecFrame :=
  if h : ∀ book, (frame book).val < 2016 then
    some (fun book => ⟨(frame book).val, h book⟩)
  else none

example : toCodecFrame (fun _ => speechEOS) = none := by decide

/-- §4.4. Slots with the first four reveal ranks are predicted on pass zero,
the next four on pass one, and the last four on pass two. -/
def revealPass (rank : Codebook) : Fin 3 := ⟨rank.val / 4, by omega⟩

/-- §4.4 uses four codebooks per pass over the twelve reveal ranks. -/
theorem reveal_pass_sizes :
    ((List.finRange 12).map revealPass).count 0 = 4 ∧
      ((List.finRange 12).map revealPass).count 1 = 4 ∧
      ((List.finRange 12).map revealPass).count 2 = 4 := by decide

noncomputable section

structure DepthWeights where
  condition : Codebook → Affine Width 1024
  mask : Vec 1024
  embedding : Codebook → SpeechCode → Vec 1024
  outputNorm : Codebook → Vec 1024
  layers : Fin 3 → TemporalLayer 1024 2816 7 8 4 16 false .global
  finalNorm : Vec 1024

/-- All twelve positions attend bidirectionally within one audio frame. The
vocabulary projection for a codebook is tied to its own input embeddings. -/
def DepthWeights.logits (w : DepthWeights) (condition : Vec Width)
    (frame : Codebook → Option SpeechCode) : Codebook → SpeechCode → ℝ :=
  let x : Feature Codebook 1024 := fun i =>
    affine (w.condition i) condition +
      match frame i with
      | none => w.mask
      | some code => w.embedding i code
  let y := runStack (fun i => (w.layers i).forward normEps
    (temporalMix .global (fun _ => Finset.univ) (fun t => rotaryAngle 1000000 16 t.val))) x
  fun i =>
    project (w.embedding i) (rms normEps (w.outputNorm i) (rms normEps w.finalNorm (y i)))

/-- The permutation is the random reveal order sampled by the runtime. The
caller also supplies its sampling policy, which can account for frame history.
Within each pass the predictions use the same partial frame. -/
def DepthWeights.decode (w : DepthWeights) (condition : Vec Width)
    (rank : Codebook ≃ Codebook) (sample : Fin 3 → Codebook → (SpeechCode → ℝ) → SpeechCode) :
    SpeechFrame :=
  let first := fun i => sample 0 i (w.logits condition (fun _ => none) i)
  let partial₁ := fun i => if revealPass (rank i) = 0 then some (first i) else none
  let second := fun i => sample 1 i (w.logits condition partial₁ i)
  let partial₂ := fun i => if revealPass (rank i) = 1 then some (second i) else partial₁ i
  let third := fun i => sample 2 i (w.logits condition partial₂ i)
  fun i => if revealPass (rank i) = 0 then first i
    else if revealPass (rank i) = 1 then second i else third i

/-- Speech output is fed back through a distinct language-width embedding for
each codebook. These weights are separate from the depth decoder's weights. -/
structure SpeechWeights where
  depth : DepthWeights
  feedback : Codebook → SpeechCode → Vec Width
  codec : CodecDecoder

def SpeechWeights.embed (w : SpeechWeights) (frame : SpeechFrame) : Vec Width :=
  fun c => ∑ book, w.feedback book (frame book) c

/-- §9 and §10, the release's alternating text/speech schedule. -/
def interleavedMedia (step : ℕ) : Bool := step % 18 ≥ 6

example : interleavedMedia 5 = false ∧ interleavedMedia 6 = true ∧
    interleavedMedia 17 = true ∧ interleavedMedia 18 = false := by decide

end

end Transformer.LFM3
