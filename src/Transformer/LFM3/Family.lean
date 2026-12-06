module

public import Transformer.LFM3.Media
public import Transformer.LFM3.DecisionAnswers

/-!
# The seven released LFM3 checkpoints

Liquid AI, LFM3 technical report (arXiv:2612.00514), Figure 1 and §§5–11.
Model IDs, context limits and architecture shapes follow the checkpoint
configurations. Each checkpoint takes its own learned real-valued weights.
-/

@[expose] public section

namespace Transformer.LFM3

inductive Checkpoint where
  | base
  | text
  | vision
  | audio
  | omni
  | decision
  | decisionOmni
  deriving DecidableEq, Repr

def Checkpoint.modelId : Checkpoint → String
  | .base => "LiquidAI/LFM3-1.7B-Base"
  | .text => "LiquidAI/LFM3-1.7B"
  | .vision => "LiquidAI/LFM3-VL-2B"
  | .audio => "LiquidAI/LFM3-Audio-2B"
  | .omni => "LiquidAI/LFM3-Omni-2B"
  | .decision => "LiquidAI/d1-2B"
  | .decisionOmni => "LiquidAI/d1-Omni-2B"

/-- The model config's `max_position_embeddings`, in prepared language tokens. -/
def Checkpoint.contextLimit : Checkpoint → ℕ
  | .base | .text => 262144
  | .vision | .audio | .omni | .decision | .decisionOmni => 128000

structure VisionModelWeights where
  backbone : BackboneWeights
  vision : VisionWeights

structure AudioModelWeights where
  backbone : BackboneWeights
  encoder : AudioEncoderWeights
  speech : SpeechWeights

structure OmniModelWeights extends VisionModelWeights where
  encoder : AudioEncoderWeights
  speech : SpeechWeights

structure DecisionVisionWeights extends VisionModelWeights where
  calibration : DecisionCalibration

structure DecisionOmniWeights extends VisionModelWeights where
  encoder : AudioEncoderWeights
  calibration : DecisionCalibration

/-- One set of questions sharing one state and one backbone pass. The runtime
can break a larger request into sets, with a default of 16 questions. -/
structure DecisionBatch (n : ℕ) (Prompt : Type) where
  prompt : Prompt
  stateLength : Fin (n + 1)
  group : Fin n → ℕ
  questionCount : ℕ
  questions : Fin questionCount → DecisionQuestion n

def Checkpoint.Weights : Checkpoint → Type
  | .base | .text => BackboneWeights
  | .vision => VisionModelWeights
  | .audio => AudioModelWeights
  | .omni => OmniModelWeights
  | .decision => DecisionVisionWeights
  | .decisionOmni => DecisionOmniWeights

def Checkpoint.Prompt (kind : Checkpoint) (n : ℕ) : Type :=
  match kind with
  | .base | .text => Fin n → Token
  | .vision => VisionPrompt n
  | .audio => AudioPrompt n
  | .omni => OmniPrompt n
  | .decision => DecisionBatch n (VisionPrompt n)
  | .decisionOmni => DecisionBatch n (DecisionOmniPrompt n)

def Checkpoint.Output (kind : Checkpoint) {n : ℕ} (p : kind.Prompt n) : Type :=
  match kind with
  | .base | .text | .vision => Feature (Fin n) Vocabulary
  | .audio | .omni => SpeechOutput n
  | .decision => (q : Fin p.questionCount) → (p.questions q).Answer
  | .decisionOmni => (q : Fin p.questionCount) → (p.questions q).Answer

structure Checkpoint.Request (kind : Checkpoint) where
  length : ℕ
  fits : length ≤ kind.contextLimit
  prompt : kind.Prompt length

noncomputable section

/-- §11. Answer slots and span pointers share the hidden sequence of one
set-attention forward pass. No autoregressive loop is part of this readout. -/
def DecisionBatch.read {n : ℕ} {Prompt : Type} (p : DecisionBatch n Prompt)
    (embed : Prompt → Feature (Fin n) Width) (w : BackboneWeights)
    (calibration : DecisionCalibration) (q : Fin p.questionCount) :
    (p.questions q).Answer :=
  let hidden := w.hidden (embed p.prompt) (globalKeys := decisionKeys p.stateLength p.group)
  (p.questions q).readAnswer w hidden calibration

/-- Formal forward entry point for every released variant. -/
def Checkpoint.forward (kind : Checkpoint) (w : kind.Weights) (r : kind.Request) :
    kind.Output r.prompt :=
  match kind with
  | .base => w.forward r.prompt
  | .text => w.forward r.prompt
  | .vision =>
    let hidden := w.backbone.hidden (r.prompt.embed w.backbone w.vision)
    fun t => w.backbone.logits (hidden t)
  | .audio => toSpeechOutput w.backbone (r.prompt.embed w.backbone w.encoder w.speech)
  | .omni => toSpeechOutput w.backbone (r.prompt.embed w.backbone w.vision w.encoder w.speech)
  | .decision => r.prompt.read (fun p => p.embed w.backbone w.vision) w.backbone w.calibration
  | .decisionOmni =>
    r.prompt.read (fun p => p.embed w.backbone w.vision w.encoder) w.backbone w.calibration

end

end Transformer.LFM3
