module

public import Transformer.InklingMini.Model

/-!
# Prefix causality of normalized block reads and replay

Source: *Introducing Inkling 2 Mini*, “Looping design”, and
`experiments/inkling_stress/src/tests.rs`, the future-token perturbation
check. The comparison is for arbitrary real parameters, input sequences
and pass budgets. No causality hypothesis on a message reader is needed.

The key induction step uses the two current-pass blocks in sequence.
The preceding pass provides a separate read-only pair. A change addressed
only to the second block cannot flow backwards within the pass.
-/

@[expose] public section

namespace Transformer.InklingMini

namespace Model

open InklingLoop (Agree passes_agree)

variable {width rank sliding : ℕ} (model : Model width rank sliding) {limit : ℕ}

/-- The input saved by `Inkling2LoopTextModel.forward` depends only on the
embedding prefix, for both the embedding source and the prelude source. -/
theorem save_agree {first second : ℕ → Row width} (same : Agree limit first second) :
    Agree limit (model.save first) (model.save second) := by
  intro position visible
  apply Prod.ext
  · exact congrArg (scaleNormalized model.embeddingGain) (same position visible)
  · refine model.prelude.run_agree (limit := limit) ?_ (fun _ _ _ => rfl) position visible
    intro earlier before
    simp only [same earlier before]

/-- Each `Inkling2LoopMessageAttentionResidual` reads only the two rows at
the addressed position. In particular, no future message can enter the prefix. -/
theorem messages_agree {previous other : ℕ → Pair width} (same : Agree limit previous other) :
    Agree limit (model.messages previous) (model.messages other) := by
  intro position visible
  unfold messages
  rw [same position visible]

/-- `Inkling2LoopMessageGate` processes each role at a single position. -/
theorem mixing_agree {incoming other : ℕ → Option (Messages width sliding)}
    (same : Agree limit incoming other) (middle : Middle) (address : LayerAddress sliding) :
    Agree limit (model.mixing incoming middle address) (model.mixing other middle address) := by
  intro position visible
  unfold mixing
  rw [same position visible]

/-- Within a pass, agreement of the first sum is needed to establish
agreement of the second one. Both blocks use the same incoming messages. -/
theorem core_agree {saved otherSaved : ℕ → Pair width}
    {incoming otherIncoming : ℕ → Option (Messages width sliding)}
    (past : Agree limit saved otherSaved) (memory : Agree limit incoming otherIncoming) :
    Agree limit (model.core saved incoming) (model.core otherSaved otherIncoming) := by
  have firstSame : Agree limit (model.first saved incoming) (model.first otherSaved otherIncoming) := by
    apply (model.middle .first).run_agree _ (model.mixing_agree memory .first)
    intro position visible
    simp only [past position visible]
  intro position visible
  apply Prod.ext (firstSame position visible)
  refine (model.middle .second).run_agree (limit := limit) ?_
    (model.mixing_agree memory .second) position visible
  intro earlier before
  simp only [past earlier before, firstSame earlier before]

/-- Instantiate `InklingLoop.passes_agree` with the actual learned reads,
gates, and both raw sums. The conclusion includes the entire replay state. -/
theorem iterate_agree {saved other : ℕ → Pair width} (past : Agree limit saved other)
    (extra : ℕ) : Agree limit (model.iterate saved extra) (model.iterate other extra) := by
  exact passes_agree model.core model.messages
    (fun _ _ _ _ _ same memory => model.core_agree same memory)
    (fun _ _ _ same => model.messages_agree same) limit saved other past extra

/-- The coda's four-source history and the final five-source read preserve
the prefix determined by the saved pair and the final pass's pair. -/
theorem finish_agree {saved otherSaved last otherLast : ℕ → Pair width}
    (past : Agree limit saved otherSaved) (finalPass : Agree limit last otherLast) :
    Agree limit (model.finish saved last) (model.finish otherSaved otherLast) := by
  have history : Agree limit (completedHistory saved last)
      (completedHistory otherSaved otherLast) := by
    intro position visible
    unfold completedHistory
    rw [past position visible, finalPass position visible]
  have codaSame := model.coda.run_agree (mixing := unchanged width sliding)
    (otherMixing := unchanged width sliding) history (fun _ _ _ => rfl)
  intro position visible
  dsimp only [finish]
  rw [history position visible, codaSame position visible]

/-- Future perturbations cannot change any hidden output at or before the
limit, at any fixed number of passes. Source: `Model::inner` in the Rust model. -/
theorem forward_agree {first second : ℕ → Row width} (same : Agree limit first second)
    (extra : ℕ) : Agree limit (model.forward first extra) (model.forward second extra) := by
  have saved := model.save_agree same
  exact model.finish_agree saved (model.iterate_agree saved extra)

example (embeddings : ℕ → Row 2304) :
    Agree 8 embeddings (fun position => if position ≤ 8 then embeddings position else 0) := by
  intro position visible
  simp only [visible, ite_true]

example (saved last : ℕ → Pair 2304) (incoming : ℕ → Option (Messages 2304 5)) :
    Agree 8 saved saved ∧ Agree 8 last last ∧ Agree 8 incoming incoming :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩

/-- A perturbation that can change every future embedding of the released model. -/
example (network : Model 2304 64 5) (embeddings : ℕ → Row 2304) :
    Agree 8 (released network embeddings)
      (released network (fun position => if position ≤ 8 then embeddings position else 0)) := by
  apply network.forward_agree
  intro position visible
  simp only [visible, ite_true]

/-- Routing within a pass is directed. Messages addressed to the second
block can change its sum but have no path back to the first block of that
same pass. Source: the layer-indexed message queries of `Model::inner`. -/
theorem first_agree_of_first_messages (saved : ℕ → Pair width)
    (incoming other : ℕ → Messages width sliding)
    (same : Agree limit (fun position => incoming position .first)
      (fun position => other position .first)) :
    Agree limit (model.first saved (fun position => some (incoming position)))
      (model.first saved (fun position => some (other position))) := by
  apply (model.middle .first).run_agree (fun _ _ => rfl)
  intro address position visible
  have equal : incoming position .first = other position .first := same position visible
  funext role current
  dsimp only [Model.mixing]
  rw [equal]

/-- Two tables can be unrelated at the second block and agree at the first. -/
example (first second other : ℕ → LayerAddress 5 → Role → Row 2304) :
    let incoming := fun position middle => match middle with
      | Middle.first => first position
      | Middle.second => second position
    let changed := fun position middle => match middle with
      | Middle.first => first position
      | Middle.second => other position
    Agree 8 (fun position => incoming position Middle.first)
      (fun position => changed position Middle.first) := by
  exact fun _ _ => rfl

end Model

end Transformer.InklingMini
