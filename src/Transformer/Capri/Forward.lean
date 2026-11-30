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

variable {s : Shape} {A : Type} [AddCommGroup A]

noncomputable def addMessage (op : Ops A) (x : Stream s A) (m : ℕ → Option (Row s A)) :
    Stream s A :=
  fun t => match m t with
    | none => x t
    | some row => addWrite op (gain s) (x t) row

noncomputable def middle (op : Ops A) (mode : Position) (w : Weights s A)
    (prelude : Stream s A) (m : ℕ → Option (Row s A)) : Stream s A :=
  (middleLayers s).foldl (fun x l => block op mode w l (addMessage op x m)) prelude

noncomputable def readMessage (op : Ops A) (previous : Stream s A) : Stream s A :=
  fun t => rms op rowEps (previous t)

/-- The residual before the final RMSNorm. A one-layer model returns the
prelude, and a two-layer model runs straight through its two boundaries. -/
noncomputable def hidden (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (tokens : ℕ → Token s) : Stream s A :=
  let prelude := block op mode w (firstLayer s) (fun t i => w (.embedding (tokens t) i))
  if (s.layers : ℕ) = 1 then prelude
  else
    let input :=
      if 2 < (s.layers : ℕ) then
        InklingLoop.passes (middle op mode w) (readMessage op) prelude ((passes : ℕ) - 1)
      else prelude
    block op mode w (lastLayer s) input

/-- The classifier uses the same embedding table as the input lookup. -/
noncomputable def logits (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (tokens : ℕ → Token s) (t : ℕ) : Token s → A :=
  let row := rms op rowEps (hidden op mode passes w tokens t)
  fun q => dot op row (fun j => w (.embedding q j))

noncomputable def forward (w : Weights s) (tokens : ℕ → Token s) (t : ℕ)
    (passes : MiddlePasses := trainedPasses) : Token s → ℝ :=
  logits realOps .capri passes w tokens t

open InklingLoop in
/-- The concrete Capri decoder preserves prefix causality at every supported
replay budget and in every positional mode. -/
theorem logits_agree (op : Ops A) (mode : Position) (passes : MiddlePasses)
    (w : Weights s A) (t : ℕ) (x y : ℕ → Token s) (h : Agree t x y) :
    Agree t (logits op mode passes w x) (logits op mode passes w y) := by
  have blocks (k : ℕ) (l : Layer s) (a b : Stream s A) (hab : Agree k a b) :
      Agree k (block op mode w l a) (block op mode w l b) := by
    intro i hi
    have visible : (fun u : Fin (i + 1) => a u.val) = (fun u : Fin (i + 1) => b u.val) := by
      funext u
      exact hab u.val (le_trans (Nat.lt_succ_iff.mp u.isLt) hi)
    unfold block
    rw [hab i hi, visible]
  have core (t' : ℕ) (a b : Stream s A) (m n : ℕ → Option (Row s A))
      (hab : Agree t' a b) (hmn : Agree t' m n) :
      Agree t' (middle op mode w a m) (middle op mode w b n) := by
    unfold middle
    have folds (ls : List (Layer s)) (a b : Stream s A) (hab : Agree t' a b) :
        Agree t'
          (ls.foldl (fun x l => block op mode w l (addMessage op x m)) a)
          (ls.foldl (fun x l => block op mode w l (addMessage op x n)) b) := by
      induction ls generalizing a b with
      | nil => exact hab
      | cons l ls ih =>
        apply ih
        apply blocks t' l
        intro i hi
        simp only [addMessage, hab i hi, hmn i hi]
    exact folds (middleLayers s) a b hab
  have emb : Agree t (fun i j => w (.embedding (x i) j))
      (fun i j => w (.embedding (y i) j)) := by
    intro i hi
    exact congrArg (fun token j => w (.embedding token j)) (h i hi)
  have pre := blocks t (firstLayer s) _ _ emb
  have states : Agree t (hidden op mode passes w x) (hidden op mode passes w y) := by
    unfold hidden
    split
    · exact pre
    · apply blocks t
      split
      · apply passes_agree _ _ core _ _ _ _ pre
        intro k a b hab i hi
        unfold readMessage
        rw [hab i hi]
      · exact pre
  intro i hi
  unfold logits
  rw [states i hi]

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
