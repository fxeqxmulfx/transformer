module

public import Transformer.LFM3.DepthDecoder

/-!
# LFM3 prompt embeddings and speech readout

Liquid AI, LFM3 technical report (arXiv:2612.00514), §8.1, §9.1 and §10.1.
A prompt carries encoder-slot indices from the processor. Resizing, sampling,
text tokenization and prompt templates are outside the forward equations.
-/

@[expose] public section

namespace Transformer.LFM3

inductive VisualInput where
  | image (rows cols : ℕ) (pixels : Pixels rows cols)
  | video (pairs rows cols : ℕ) (frames : Fin (2 * pairs) → Pixels rows cols)

def VisualInput.Index : VisualInput → Type
  | .image rows cols _ => Grid rows cols
  | .video pairs rows cols _ => Fin pairs × Grid rows cols

structure AudioInput where
  frames : ℕ
  logMel : Feature (Fin frames) 128

abbrev VisualSlot {assets : ℕ} (inputs : Fin assets → VisualInput) :=
  (i : Fin assets) × (inputs i).Index

abbrev AudioSlot {assets : ℕ} (inputs : Fin assets → AudioInput) :=
  (i : Fin assets) × Fin (audioLength (inputs i).frames)

structure VisionPrompt (n : ℕ) where
  assets : ℕ
  visual : Fin assets → VisualInput
  slots : Fin n → Token ⊕ VisualSlot visual

structure AudioPrompt (n : ℕ) where
  assets : ℕ
  audio : Fin assets → AudioInput
  slots : Fin n → Token ⊕ AudioSlot audio ⊕ SpeechFrame

structure OmniPrompt (n : ℕ) where
  visualAssets : ℕ
  audioAssets : ℕ
  visual : Fin visualAssets → VisualInput
  audio : Fin audioAssets → AudioInput
  slots : Fin n → Token ⊕ VisualSlot visual ⊕ AudioSlot audio ⊕ SpeechFrame

/-- d1-Omni can listen to questions and state, and uses answer slots for output. -/
structure DecisionOmniPrompt (n : ℕ) where
  visualAssets : ℕ
  audioAssets : ℕ
  visual : Fin visualAssets → VisualInput
  audio : Fin audioAssets → AudioInput
  slots : Fin n → Token ⊕ VisualSlot visual ⊕ AudioSlot audio

structure SpeechOutput (n : ℕ) where
  logits : Feature (Fin n) Vocabulary
  hidden : Feature (Fin n) Width

noncomputable section

def VisualInput.encode (w : VisionWeights) (input : VisualInput) : input.Index → Vec Width :=
  match input with
  | .image _ _ pixels => w.encodeImage pixels
  | .video _ _ _ frames =>
    let encoded := w.encodeVideo frames
    fun (pair, patch) => encoded pair patch

def VisionPrompt.embed {n : ℕ} (p : VisionPrompt n)
    (backbone : BackboneWeights) (vision : VisionWeights) : Feature (Fin n) Width :=
  let visual := fun i => (p.visual i).encode vision
  fun t =>
    match p.slots t with
    | .inl token => backbone.embedding token
    | .inr ⟨i, slot⟩ => visual i slot

def AudioPrompt.embed {n : ℕ} (p : AudioPrompt n) (backbone : BackboneWeights)
    (audio : AudioEncoderWeights) (speech : SpeechWeights) : Feature (Fin n) Width :=
  let clips := fun i => audio.encode (p.audio i).logMel
  fun t =>
    match p.slots t with
    | .inl token => backbone.embedding token
    | .inr (.inl ⟨i, slot⟩) => clips i slot
    | .inr (.inr frame) => speech.embed frame

def DecisionOmniPrompt.embed {n : ℕ} (p : DecisionOmniPrompt n)
    (backbone : BackboneWeights) (vision : VisionWeights) (audio : AudioEncoderWeights) :
    Feature (Fin n) Width :=
  let visual := fun i => (p.visual i).encode vision
  let clips := fun i => audio.encode (p.audio i).logMel
  fun t =>
    match p.slots t with
    | .inl token => backbone.embedding token
    | .inr (.inl ⟨i, slot⟩) => visual i slot
    | .inr (.inr ⟨i, slot⟩) => clips i slot

def OmniPrompt.embed {n : ℕ} (p : OmniPrompt n) (backbone : BackboneWeights)
    (vision : VisionWeights) (audio : AudioEncoderWeights) (speech : SpeechWeights) :
    Feature (Fin n) Width :=
  let visual := fun i => (p.visual i).encode vision
  let clips := fun i => audio.encode (p.audio i).logMel
  fun t =>
    match p.slots t with
    | .inl token => backbone.embedding token
    | .inr (.inl ⟨i, slot⟩) => visual i slot
    | .inr (.inr (.inl ⟨i, slot⟩)) => clips i slot
    | .inr (.inr (.inr frame)) => speech.embed frame

def toSpeechOutput {n : ℕ} (w : BackboneWeights) (x : Feature (Fin n) Width) : SpeechOutput n :=
  let hidden := w.hidden x
  ⟨(fun t => w.logits (hidden t)), hidden⟩

/-- A text/speech backbone position conditions one depth-decoded audio frame. -/
def SpeechOutput.nextFrame {n : ℕ} (output : SpeechOutput n) (w : SpeechWeights)
    (position : Fin n) (rank : Codebook ≃ Codebook)
    (sample : Fin 3 → Codebook → (SpeechCode → ℝ) → SpeechCode) : SpeechFrame :=
  w.depth.decode (output.hidden position) rank sample

end

end Transformer.LFM3
