module

public import Transformer.CapriCenti.ImageEdit.Training
public import Mathlib.Data.Fintype.Option
public import Mathlib.Data.Finset.Max

/-!
# Answer format choices on Capri-Centi's shared table

An answer starts by choosing a segment kind. Between complete segments it
can choose another kind or finish. A text segment emits active characters
until its closing marker. An image action carries a complete RGB tensor
of the declared geometry, so a boundary cannot interrupt its channels.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit.Reply

open Capri

inductive Modality | text | image deriving DecidableEq, Fintype, Inhabited
inductive Phase | initial | between | text | image
inductive Control | initial | between | text

def Modality.phase : Modality → Phase
  | .text => .text | .image => .image

def Modality.startToken (a : Alphabet) : Modality → Token (shape a)
  | .text => Boundary.textStart.token a | .image => Boundary.targetStart.token a

def Candidates (a : Alphabet) : Control → Type
  | .initial => Modality
  | .between => Option Modality
  | .text => Option (Fin a.size)

instance (a : Alphabet) (c : Control) : Fintype (Candidates a c) := by
  cases c <;> unfold Candidates <;> infer_instance

instance (a : Alphabet) (c : Control) : Nonempty (Candidates a c) := by
  cases c <;> unfold Candidates <;> infer_instance

def candidate (a : Alphabet) : (c : Control) → Candidates a c → Token (shape a)
  | .initial, k => k.startToken a
  | .between, none => Boundary.answerEnd.token a
  | .between, some k => k.startToken a
  | .text, none => Boundary.textEnd.token a
  | .text, some i => textToken a i

/-- Cardinalities of the three learned control decisions. The pixel decoder
has its own 256-way readout on this same table. -/
theorem candidate_counts (a : Alphabet) :
    Fintype.card (Candidates a .initial) = 2 ∧ Fintype.card (Candidates a .between) = 3 ∧
    Fintype.card (Candidates a .text) = a.size + 1 := by
  have h : Fintype.card Modality = 2 := by decide
  change Fintype.card Modality = 2 ∧ Fintype.card (Option Modality) = 3 ∧
    Fintype.card (Option (Fin a.size)) = a.size + 1
  simp [h]

/-- Only a segment boundary can finish a reply; an image must have the
full physical shape before its continuation is available. -/
inductive Answer (a : Alphabet) (g : Geometry) : Phase → Type
  | first (k : Modality) (body : Answer a g k.phase) : Answer a g .initial
  | next (k : Modality) (body : Answer a g k.phase) : Answer a g .between
  | stop : Answer a g .between
  | write (c : Fin a.size) (tail : Answer a g .text) : Answer a g .text
  | endText (tail : Answer a g .between) : Answer a g .text
  | picture (im : Image g) (tail : Answer a g .between) : Answer a g .image

structure Prefix (a : Alphabet) (g : Geometry) where
  past : List (Located a g)
  offset : ℕ

variable {a : Alphabet} {g : Geometry}

def begin (g : Geometry) (src : Image g) (instruction : Instruction a) : Prefix a g :=
  ⟨conditioning g src instruction, instruction.length + 4⟩

def Prefix.push (p : Prefix a g) (t : Token (shape a)) : Prefix a g :=
  ⟨p.past ++ [symbol g p.offset t], p.offset + 1⟩

def Prefix.picture (p : Prefix a g) (im : Image g) : Prefix a g :=
  let tiles := List.ofFn (locateFuture a g im)
  (⟨p.past ++ tiles, p.offset⟩ : Prefix a g).push (Boundary.targetEnd.token a)

/-- Choosing image first recreates the conditioning of the image-only model. -/
theorem begin_image (src : Image g) (instruction : Instruction a) :
    ((begin g src instruction).push (Modality.image.startToken a)).past = sourcePrefix g src instruction := rfl

/-- Capri-Centi WIP, mixed replies. Apply the mask-675 classifier to the
regional query for both text characters and segment choices. -/
noncomputable def scores (w : Weights (shape a)) (p : Prefix a g) (c : Control) (q : Candidates a c) : ℝ :=
  let h := regionalHidden passes w (ids a) p.past (readEntry g w w) (promptPoint p.offset)
  tiedLogit w h (candidate a c q)

/-- All format and text logits gather rows of the same table used for RGB.
An argmax over the current candidates supplies an admissible control action. -/
noncomputable def select (w : Weights (shape a)) (p : Prefix a g) (c : Control) : Candidates a c :=
  Classical.choose (Finset.exists_max_image Finset.univ (scores w p c) Finset.univ_nonempty)

theorem select_max (w : Weights (shape a)) (p : Prefix a g) (c : Control) (q : Candidates a c) :
    scores w p c q ≤ scores w p c (select w p c) :=
  (Classical.choose_spec (Finset.exists_max_image Finset.univ (scores w p c) Finset.univ_nonempty)).2 q
    (Finset.mem_univ q)

noncomputable def imageScores (w : Weights (shape a)) (p : Prefix a g) (im : Image g) :=
  imageLogits w g im fun i =>
    planBlock passes w (ids a) (p.past ++ earlierTiles a g im i) (readEntry g w w) (g.layout.futurePoint i)

/-- The mixed path uses the original pixel logits for a first image segment. -/
theorem first_image_logits (w : Weights (shape a)) (ex : Pair a g) :
    imageScores w ((begin g ex.source ex.instruction).push (Modality.image.startToken a)) ex.target =
      logits w g ex := rfl

/-- Generate a full cropped image using the prefix present at this segment. -/
noncomputable def drawImage (w : Weights (shape a)) (p : Prefix a g) : Image g :=
  let ctx := p.past.map fun e => (e.1, readEntry g w w e.2)
  fun y x c => let cell := targetIndex g y x c
               ⟨(tokensFrom w w g ctx cell).val, tokensFrom_rgb w w g ctx cell⟩

end Transformer.CapriCenti.ImageEdit.Reply
