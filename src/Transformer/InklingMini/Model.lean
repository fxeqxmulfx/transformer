module

public import Transformer.InklingMini.Block

/-!
# The shared middle blocks and the final read

Source: Thinking Machines Lab, *Introducing Inkling 2 Mini*, “Looping design”,
`Inkling2LoopTextModel.forward` at Transformers 046bdb8cc2ce and
`experiments/inkling_stress/src/text.rs`, `Model::inner`. The loop state at a
token is the pair of completed core sums. The saved embedding and prelude are
available on every pass. Neither belongs in the previous-pass message.

The arguments of the loop are shared across all passes. In particular,
`Model.messages` has a layer axis but no pass axis.
-/

@[expose] public section

namespace Transformer.InklingMini

open InklingLoop (passes)

/-- The two middle blocks own distinct parameters, reused on each pass. -/
inductive Middle where
  | first
  | second

/-- Parameters of the four physical blocks, the two outer gains and the feedback path.
A separate learned query and controller serve each of the four roles
of every layer of both middle blocks. No pass index occurs in this table. -/
structure Model (width rank sliding : ℕ) where
  embeddingGain : Row width
  prelude : Block width sliding
  middle : Middle → Block width sliding
  controllers : Middle → LayerAddress sliding → Role → Controller width rank
  coda : Block width sliding
  finalReader : Reader width

/-- Per-token state stored at the two block boundaries of a pass. -/
abbrev Pair (width : ℕ) := Row width × Row width

/-- Per-token message table. The released shape has twelve layers by four roles. -/
abbrev Messages (width sliding : ℕ) :=
  Middle → LayerAddress sliding → Role → Row width

variable {width rank sliding : ℕ}

/-- The outer blocks and the first pass have no incoming messages. -/
def unchanged (width sliding : ℕ) : LayerAddress sliding → ℕ → Mixing width :=
  fun _ _ _ => id

/-- Retain both the normalized token embedding and the prelude's raw sum. -/
noncomputable def Model.save (model : Model width rank sliding)
    (embeddings : ℕ → Row width) : ℕ → Pair width :=
  let embedded := fun position => scaleNormalized model.embeddingGain (embeddings position)
  let prelude := model.prelude.run (completed := 0) (fun position _ => embedded position)
    (unchanged width sliding)
  fun position => (embedded position, prelude position)

/-- Read two completed core outputs at this same position. A trained
query can give different weights to them for each destination and role. -/
noncomputable def Model.messages (model : Model width rank sliding)
    (previous : ℕ → Pair width) (position : ℕ) : Messages width sliding :=
  fun middle address role => read (model.controllers middle address role).query
    ![(previous position).1, (previous position).2]

/-- The first pass bypasses the gate completely. Even a zero message
could otherwise change the current read through the forget projection. -/
noncomputable def Model.mixing (model : Model width rank sliding)
    (incoming : ℕ → Option (Messages width sliding)) (middle : Middle)
    (address : LayerAddress sliding) (position : ℕ) : Mixing width :=
  fun role current => match incoming position with
    | none => current
    | some messages => (model.controllers middle address role).mix current
        (messages middle address role)

/-- First core block in a fresh pass. The two completed sources are fixed. -/
noncomputable def Model.first (model : Model width rank sliding)
    (saved : ℕ → Pair width) (incoming : ℕ → Option (Messages width sliding)) : ℕ → Row width :=
  (model.middle .first).run (completed := 1)
    (fun position => ![(saved position).1, (saved position).2]) (model.mixing incoming .first)

/-- The second block also sees this pass's first sum. Both blocks
receive messages computed from the same preceding pair. -/
noncomputable def Model.core (model : Model width rank sliding)
    (saved : ℕ → Pair width) (incoming : ℕ → Option (Messages width sliding)) : ℕ → Pair width :=
  let first := model.first saved incoming
  let second := (model.middle .second).run (completed := 2)
    (fun position => ![(saved position).1, (saved position).2, first position])
    (model.mixing incoming .second)
  fun position => (first position, second position)

/-- `extra` counts replays after the first pass, as in `InklingLoop.passes`. -/
noncomputable def Model.iterate (model : Model width rank sliding)
    (saved : ℕ → Pair width) (extra : ℕ) : ℕ → Pair width :=
  passes model.core model.messages saved extra

/-- Only the last pass's pair reaches the coda. -/
def completedHistory (saved last : ℕ → Pair width) (position : ℕ) : History width 3 :=
  ![(saved position).1, (saved position).2, (last position).1, (last position).2]

/-- Run the coda once and perform the final five-source read and RMSNorm.
The output is the hidden row immediately before vocabulary projection. -/
noncomputable def Model.finish (model : Model width rank sliding)
    (saved last : ℕ → Pair width) (position : ℕ) : Row width :=
  let history := completedHistory saved last
  let coda := model.coda.run history (unchanged width sliding)
  scaleNormalized model.finalReader.gain
    (model.finalReader.input (history position) (some (coda position)))

/-- The full residual and replay computation for one or more passes. -/
noncomputable def Model.forward (model : Model width rank sliding)
    (embeddings : ℕ → Row width) (extra : ℕ) : ℕ → Row width :=
  let saved := model.save embeddings
  model.finish saved (model.iterate saved extra)

/-- Release configuration `7a67ae2314b4/config.json`: width 2304, rank 64,
five sliding layers then one full layer per block, three total passes. -/
noncomputable def released (model : Model 2304 64 5) (embeddings : ℕ → Row 2304) : ℕ → Row 2304 :=
  model.forward embeddings 2

/-- Number of layer visits with the two outer blocks evaluated once. -/
def applications (sliding extra : ℕ) : ℕ :=
  (sliding + 1) + (extra + 1) * (2 * (sliding + 1)) + (sliding + 1)

example : applications 5 2 = 48 ∧ applications 1 2 = 16 := by decide

/-- The released budget expanded alongside the three calls to the middle
stack in `Model::inner`. In particular the third pass reads the second
one, and the coda cannot access the first two pairs directly. -/
example (model : Model 2304 64 5) (embeddings : ℕ → Row 2304) :
    let saved := model.save embeddings
    let initial := model.core saved (fun _ => none)
    let second := model.core saved (fun position => some (model.messages initial position))
    let third := model.core saved (fun position => some (model.messages second position))
    released model embeddings = model.finish saved third := by
  rfl

/-- At the first sliding layer of the first core block, the preceding
pass's pair is only visible through the gate. With no incoming message
the role consumes the current two-source read, even when the controller
has trained nonzero projections. -/
example (model : Model 2304 64 5) (saved : ℕ → Pair 2304) (position : ℕ) (port : Port) :
    let reader := ((model.middle .first).window 0).attentionReader ()
    let history := ![(saved position).1, (saved position).2]
    reader.prepare history none (model.mixing (fun _ => none) .first (some 0) position)
      (.attention port) = scaleNormalized reader.gain (read reader.query history) := by
  rfl

end Transformer.InklingMini
