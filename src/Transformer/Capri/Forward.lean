module

public import Transformer.Capri.Block
public import Transformer.InklingLoop

/-!
# Additive replay and tied logits of Capri

Sources: `experiments/capri/src/engine.rs` and `engine/schedule.rs` at
7f938a90 and 632bb70b. Each pass restarts from the saved first-layer
output. Every later middle-layer application receives the normalized
previous pass output at the same token. The two boundary layers run once.
-/

@[expose] public section

namespace Transformer.Capri

/-- The positive pass budget counts the first pass through the middle stack. -/
abbrev MiddlePasses := ℕ+
def trainedPasses : MiddlePasses := 3

/-- Number of block applications with the two boundaries run once each. -/
def Shape.applications (s : Shape) (passes : MiddlePasses) : ℕ :=
  min 2 (s.layers : ℕ) + ((s.layers : ℕ) - 2) * (passes : ℕ)

def firstLayer (s : Shape) : Layer s := ⟨0, s.layers.pos⟩

def lastLayer (s : Shape) : Layer s :=
  ⟨(s.layers : ℕ) - 1, by have h := s.layers.pos; omega⟩

/-- Omit both boundary layers, and retain the order of the stored core. -/
def middleLayers (s : Shape) : List (Layer s) :=
  ((List.finRange (s.layers : ℕ)).drop 1).take ((s.layers : ℕ) - 2)

variable {s : Shape} {A I : Type} [AddCommGroup A]

noncomputable def addMessage (op : Ops A) (x : I → Row s A) (m : I → Option (Row s A)) :
    I → Row s A :=
  fun t => match m t with
    | none => x t
    | some row => addWrite op (gain s) (x t) row

/-- Apply the shared middle layers, adding the same message at each layer. -/
noncomputable def middleWith (op : Ops A) (step : Layer s → (I → Row s A) → I → Row s A)
    (prelude : I → Row s A) (m : I → Option (Row s A)) : I → Row s A :=
  (middleLayers s).foldl (fun x l => step l (addMessage op x m)) prelude

/-- The Capri stack shares one prelude across passes. The model supplies the
block and the reader for the previous pass's message. -/
noncomputable def runStack (op : Ops A) (step : Layer s → (I → Row s A) → I → Row s A)
    (read : (I → Row s A) → I → Row s A) (passes : MiddlePasses)
    (input : I → Row s A) : I → Row s A :=
  let prelude := step (firstLayer s) input
  if (s.layers : ℕ) = 1 then prelude
  else
    let middleOutput := if 2 < (s.layers : ℕ) then
      InklingLoop.passes (middleWith op step) read prelude ((passes : ℕ) - 1)
      else prelude
    step (lastLayer s) middleOutput

/-- Agreement on a set of positions survives the shared Capri schedule
whenever the block and the replay reader each preserve that agreement. -/
theorem runStack_eqOn (op : Ops A) (step : Layer s → (I → Row s A) → I → Row s A)
    (read : (I → Row s A) → I → Row s A) (positions : Set I)
    (blockAgree : ∀ l x y, Set.EqOn x y positions → Set.EqOn (step l x) (step l y) positions)
    (readAgree : ∀ x y, Set.EqOn x y positions → Set.EqOn (read x) (read y) positions)
    (passes : MiddlePasses) (x y : I → Row s A) (h : Set.EqOn x y positions) :
    Set.EqOn (runStack op step read passes x) (runStack op step read passes y) positions := by
  have middleAgree (a b : I → Row s A) (m n : I → Option (Row s A))
      (hab : Set.EqOn a b positions) (hmn : Set.EqOn m n positions) :
      Set.EqOn (middleWith op step a m) (middleWith op step b n) positions := by
    unfold middleWith
    induction middleLayers s generalizing a b with
    | nil => exact hab
    | cons l ls ih =>
      simp only [List.foldl_cons]
      apply ih
      apply blockAgree
      intro i hi
      simp only [addMessage, hab hi, hmn hi]
  have prelude := blockAgree (firstLayer s) x y h
  unfold runStack
  split
  · exact prelude
  · apply blockAgree
    split
    · generalize (passes : ℕ) - 1 = extra
      induction extra with
      | zero => exact middleAgree _ _ _ _ prelude (fun _ _ => rfl)
      | succ n ih =>
        apply middleAgree _ _ _ _ prelude
        intro i hi
        exact congrArg some (readAgree _ _ ih hi)
    · exact prelude

noncomputable def middle (op : Ops A) (mode : Position) (w : Weights s A)
    (prelude : Stream s A) (m : ℕ → Option (Row s A)) : Stream s A :=
  middleWith op (block op mode w) prelude m

noncomputable def readMessage (op : Ops A) (previous : Stream s A) : Stream s A :=
  fun t => rms op rowEps (previous t)

/-- Run the shared stack from already embedded rows, including injected latents. -/
noncomputable def hiddenRows (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (input : Stream s A) : Stream s A :=
  runStack op (block op mode w) (readMessage op) passes input

def embedRow (w : Weights s A) (token : Token s) : Row s A :=
  fun j => w (.embedding token j)

/-- A one-layer model returns the prelude. Two layers run through both boundaries. -/
noncomputable def hidden (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (tokens : ℕ → Token s) : Stream s A :=
  hiddenRows op mode passes w (fun t => embedRow w (tokens t))

/-- The exported latent is the normalized row immediately before the tied readout. -/
noncomputable def summaryRow (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (input : Stream s A) (t : ℕ) : Row s A :=
  rms op rowEps (hiddenRows op mode passes w input t)

/-- The classifier uses the same embedding table as the input lookup. -/
noncomputable def logitsRows (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (input : Stream s A) (t : ℕ) : Token s → A :=
  fun q => dot op (summaryRow op mode passes w input t) (embedRow w q)

noncomputable def logits (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (tokens : ℕ → Token s) (t : ℕ) : Token s → A :=
  logitsRows op mode passes w (fun i => embedRow w (tokens i)) t

noncomputable def forward (w : Weights s) (tokens : ℕ → Token s) (t : ℕ)
    (passes : MiddlePasses := trainedPasses) : Token s → ℝ :=
  logits realOps .capri passes w tokens t

open InklingLoop in
/-- Capri preserves prefix causality for row inputs, including injected latent rows,
at every replay budget and in each positional mode. -/
theorem hiddenRows_agree (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (t : ℕ) (x y : Stream s A) (h : Agree t x y) :
    Agree t (hiddenRows op mode passes w x) (hiddenRows op mode passes w y) := by
  let positions : Set ℕ := {i | i ≤ t}
  have blocks (l : Layer s) (a b : Stream s A) (hab : Set.EqOn a b positions) :
      Set.EqOn (block op mode w l a) (block op mode w l b) positions := by
    intro i hi
    have visible : (fun u : Fin (i + 1) => a u.val) = (fun u : Fin (i + 1) => b u.val) := by
      funext u
      exact hab (le_trans (Nat.lt_succ_iff.mp u.isLt) hi)
    unfold block
    rw [hab hi, visible]
  have reader (a b : Stream s A) (hab : Set.EqOn a b positions) :
      Set.EqOn (readMessage op a) (readMessage op b) positions :=
    fun _ hi => congrArg (rms op rowEps) (hab hi)
  have same := runStack_eqOn op (block op mode w) (readMessage op) positions blocks reader
    passes x y (fun i hi => h i hi)
  exact fun _ hi => same hi

open InklingLoop in
/-- Tied readout preserves the row-input decoder's prefix causality. -/
theorem logitsRows_agree (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (t : ℕ) (x y : Stream s A) (h : Agree t x y) :
    Agree t (logitsRows op mode passes w x) (logitsRows op mode passes w y) := by
  intro i hi
  unfold logitsRows summaryRow
  rw [hiddenRows_agree op mode passes w t x y h i hi]

open InklingLoop in
/-- Token embedding preserves prefix causality for the input-token interface. -/
theorem logits_agree (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (t : ℕ) (x y : ℕ → Token s) (h : Agree t x y) :
    Agree t (logits op mode passes w x) (logits op mode passes w y) := by
  apply logitsRows_agree
  intro i hi
  exact congrArg (embedRow w) (h i hi)

private def tiny : Shape := ⟨2, 1, 1, 3, 2, some 5⟩

example : middleLayers tiny = [(1 : Layer tiny)] := by decide

example : tiny.applications 4 = 6 := by decide

example (w : Weights tiny) :
    InklingLoop.Agree 0 (fun t => forward w (fun _ => 0) t 4)
      (fun t => forward w (fun i => if i = 0 then 0 else 1) t 4) := by
  apply logits_agree
  intro i hi
  have : i = 0 := by omega
  simp [this]

end Transformer.Capri
