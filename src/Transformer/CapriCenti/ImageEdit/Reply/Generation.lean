module

public import Transformer.CapriCenti.ImageEdit.Reply.Protocol

/-!
# Generation of a variable-format answer

The regional model chooses each format and text action by the same masked
scores used in teacher forcing. The image decoder receives the entire prefix
at the chosen segment. An exhausted step budget returns no finished answer.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit.Reply

open Capri

variable {a : Alphabet} {g : Geometry}

noncomputable def generateFrom (w : Weights (shape a)) :
    ℕ → (s : Phase) → Prefix a g → Option (Answer a g s)
  | 0, _, _ => none
  | fuel + 1, .initial, p =>
    let k : Modality := select w p .initial
    (generateFrom w fuel k.phase (p.push (k.startToken a))).map (Answer.first k)
  | fuel + 1, .between, p =>
    match (select w p .between : Option Modality) with
    | none => some .stop
    | some k => (generateFrom w fuel k.phase (p.push (k.startToken a))).map (Answer.next k)
  | fuel + 1, .text, p =>
    match (select w p .text : Option (Fin a.size)) with
    | none => (generateFrom w fuel .between (p.push (Boundary.textEnd.token a))).map Answer.endText
    | some c => (generateFrom w fuel .text (p.push (textToken a c))).map (Answer.write c)
  | fuel + 1, .image, p =>
    let im := drawImage w p
    (generateFrom w fuel .between (p.picture im)).map (Answer.picture im)

noncomputable def generate (w : Weights (shape a)) (fuel : ℕ) (g : Geometry)
    (src : Image g) (instruction : Instruction a) : Option (Answer a g .initial) :=
  generateFrom w fuel .initial (begin g src instruction)

/-- At a boundary the final available action can finish exactly when the
model selects the end-of-answer row. A continuation needs more budget. -/
theorem last_step_between (w : Weights (shape a)) (p : Prefix a g) :
    generateFrom w 1 .between p = some .stop ↔ (select w p .between : Option Modality) = none := by
  cases h : (select w p .between : Option Modality) <;> simp [generateFrom, h]
  rfl

/-- A single step can select the first format but cannot return a completed answer. -/
theorem one_step_initial (w : Weights (shape a)) (p : Prefix a g) :
    generateFrom w 1 .initial p = none := by simp [generateFrom]

end Transformer.CapriCenti.ImageEdit.Reply
