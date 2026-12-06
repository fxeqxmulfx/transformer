module

public import Transformer.CapriCenti.ImageEdit.Reply.Protocol

/-!
# Teacher-forced mixed replies

Every model decision contributes one masked cross-entropy, including the
initial format, closing a text segment, choosing a new segment and stopping.
The fixed-size image segment contributes one term per real RGB channel.
The forced image-end marker contributes no learned decision.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit.Reply

open Capri
open Landscape.Neural (crossEntropy)

variable {a : Alphabet} {g : Geometry}

noncomputable def controlLoss (w : Weights (shape a)) (p : Prefix a g) (c : Control)
    (q : Candidates a c) : ℝ := crossEntropy (scores w p c) q

noncomputable def pictureLoss (w : Weights (shape a)) (p : Prefix a g) (im : Image g) : ℝ :=
  ∑ y, ∑ x, ∑ c, crossEntropy (imageScores w p im y x c) (im y x c)

noncomputable def lossFrom (w : Weights (shape a)) : {s : Phase} → Answer a g s → Prefix a g → ℝ
  | _, .first k body, p => controlLoss w p .initial k + lossFrom w body (p.push (k.startToken a))
  | _, .next k body, p => controlLoss w p .between (some k) + lossFrom w body (p.push (k.startToken a))
  | _, .stop, p => controlLoss w p .between none
  | _, .write c tail, p => controlLoss w p .text (some c) + lossFrom w tail (p.push (textToken a c))
  | _, .endText tail, p => controlLoss w p .text none + lossFrom w tail (p.push (Boundary.textEnd.token a))
  | _, .picture im tail, p => pictureLoss w p im + lossFrom w tail (p.picture im)

structure Example (a : Alphabet) (g : Geometry) where
  source : Image g
  instruction : Instruction a
  target : Answer a g .initial

noncomputable def exampleLoss (w : Weights (shape a)) (ex : Example a g) : ℝ :=
  lossFrom w ex.target (begin g ex.source ex.instruction)

/-- Uniform format or text scores cost the log of the legal candidate count. -/
theorem controlLoss_zero (p : Prefix a g) (c : Control) (q : Candidates a c) :
    controlLoss 0 p c q = Real.log (Fintype.card (Candidates a c)) := by
  have hz (i) : scores 0 p c i = 0 := by
    simp [scores, tiedLogit, dot, realOps, CapriMilli.V1.embeddingRow, embedRow, Landscape.Neural.rmsNorm]
  unfold controlLoss
  rw [show scores 0 p c = fun _ => 0 from funext hz]
  simp [crossEntropy]

/-- The RGB baseline is independent of which segments precede the image. -/
theorem pictureLoss_zero (p : Prefix a g) (im : Image g) :
    pictureLoss 0 p im = (g.height : ℕ) * ((g.width : ℕ) * (3 * Real.log 256)) := by
  have hz (y x c b) : imageScores 0 p im y x c b = 0 := by
    simp [imageScores, imageLogits, cellLogits, tiedLogit, dot, realOps, CapriMilli.V1.embeddingRow,
      embedRow, Landscape.Neural.rmsNorm]
  have ce (y x c) : crossEntropy (imageScores 0 p im y x c) (im y x c) = Real.log 256 := by
    rw [show imageScores 0 p im y x c = fun _ => 0 from funext (hz y x c)]
    simp only [crossEntropy, Real.exp_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one, sub_zero]
    rfl
  simp [pictureLoss, ce, nsmul_eq_mul]

def textThenImage (c : Fin a.size) (im : Image g) : Answer a g .initial :=
  .first .text (.write c (.endText (.next .image (.picture im .stop))))

/-- A one-character text followed by a picture pays for initial format,
character and text-end, transition and answer-end, and every RGB channel. -/
theorem textThenImage_zero (p : Prefix a g) (c : Fin a.size) (im : Image g) :
    lossFrom 0 (textThenImage c im) p = Real.log 2 + 2 * Real.log (a.size + 1 : ℝ) +
      2 * Real.log 3 + (g.height : ℕ) * ((g.width : ℕ) * (3 * Real.log 256)) := by
  obtain ⟨h₁, h₂, h₃⟩ := candidate_counts a
  simp only [textThenImage, lossFrom, pictureLoss_zero]
  rw [controlLoss_zero p .initial .text, controlLoss_zero _ .text (some c), controlLoss_zero _ .text none,
    controlLoss_zero _ .between (some .image), controlLoss_zero _ .between none, h₁, h₂, h₃]
  push_cast
  ring

end Transformer.CapriCenti.ImageEdit.Reply
