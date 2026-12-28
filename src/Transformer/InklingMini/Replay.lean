module

public import Transformer.InklingMini.Causality

/-!
# Closed gates and stabilization of the two-block memory

Sources: *Introducing Inkling 2 Mini*, “Looping design”, and
`experiments/inkling_stress/src/text.rs`, `Model::inner`. The claims concern
a deterministic forward evaluation with fixed weights. Agreement of output
labels alone does not imply the agreement of states used below.

Two sufficient conditions are useful here. A repeated pair fixes the output
from the earlier pass onward. Repeated messages alone fix the output from
the next pass onward, since the original prelude is shared. Neither result
asserts that iteration from arbitrary parameters converges.
Both conclusions apply to the entire hidden prefix.
-/

@[expose] public section

namespace Transformer.InklingMini

open InklingLoop (Agree closed_replay stable_prefix)
open AttentionResiduals (depthWeight)

variable {width rank sliding : ℕ}

/-- Expansion of `Inkling2LoopMessageAttentionResidual` for a physical layer
and role. Only the two normalized core sums contribute, including at the
first layer of a replay. The coefficients use these same normalized keys. -/
theorem Model.messages_two (model : Model width rank sliding) (previous : ℕ → Pair width)
    (position : ℕ) (middle : Middle) (address : LayerAddress sliding) (role : Role) :
    let query := (model.controllers middle address role).query
    let first := (previous position).1
    let second := (previous position).2
    let scores := ![score query first, score query second]
    model.messages previous position middle address role =
      depthWeight scores 0 • normalize first + depthWeight scores 1 • normalize second := by
  dsimp only [messages, read, AttentionResiduals.attend, Residual.weightedSum]
  rw [Fin.sum_univ_two]
  have coordinates (query first second : Row width) :
      (fun source => score query (![first, second] source)) =
        ![score query first, score query second] := by
    funext source
    fin_cases source <;> rfl
  rw [coordinates]
  rfl

/-- Close all four gates at every middle layer, changing only the two
output projections of each controller. -/
noncomputable def Model.close (model : Model width rank sliding) : Model width rank sliding :=
  { model with controllers := fun middle address role =>
      (model.controllers middle address role).close }

/-- With closed gates an arbitrary incoming table induces the same
transformation as the initial pass without any messages. -/
theorem Model.mixing_close (model : Model width rank sliding)
    (incoming : ℕ → Option (Messages width sliding)) (middle : Middle) :
    model.close.mixing incoming middle = unchanged width sliding := by
  funext address position role current
  unfold mixing
  cases incoming position with
  | none => rfl
  | some messages =>
    exact (model.controllers middle address role).mix_close current
      (messages middle address role)

/-- Closing both output projections makes the first and second sums
independent of the entire incoming table. -/
theorem Model.core_close (model : Model width rank sliding) (saved : ℕ → Pair width)
    (incoming : ℕ → Option (Messages width sliding)) :
    model.close.core saved incoming = model.core saved (fun _ => none) := by
  dsimp only [core, first]
  rw [model.mixing_close incoming .first, model.mixing_close incoming .second]
  rfl

/-- For the actual shared blocks and readers, every closed replay gives
the complete first-pass pair, for arbitrary branch computations. -/
theorem Model.iterate_close (model : Model width rank sliding)
    (saved : ℕ → Pair width) (extra : ℕ) :
    model.close.iterate saved extra = model.iterate saved 0 := by
  have independent (incoming : ℕ → Messages width sliding) :
      model.close.core saved (fun position => some (incoming position)) =
        model.close.core saved (fun _ => none) := by
    rw [model.core_close, model.core_close]
  exact (closed_replay model.close.core model.close.messages saved independent extra).trans
    (model.core_close saved (fun _ => none))

/-- End-to-end closed-gate identity for `Model::inner`, including the
coda and learned final read. The comparison model keeps its original gates. -/
theorem Model.forward_close (model : Model width rank sliding)
    (embeddings : ℕ → Row width) (extra : ℕ) :
    model.close.forward embeddings extra = model.forward embeddings 0 := by
  dsimp only [forward]
  rw [model.iterate_close]
  rfl

/-- The hypothesis is equality of both core sums through the chosen token.
The coda and final read then agree at every larger budget. This instantiates
`InklingLoop.stable_prefix` with the learned normalized message reader. -/
theorem Model.forward_stable (model : Model width rank sliding)
    (embeddings : ℕ → Row width) (limit extra further : ℕ)
    (stable : Agree limit (model.iterate (model.save embeddings) (extra + 1))
      (model.iterate (model.save embeddings) extra)) :
    Agree limit (model.forward embeddings (extra + further)) (model.forward embeddings extra) := by
  apply model.finish_agree (fun _ _ => rfl)
  refine stable_prefix model.core model.messages (model.save embeddings) limit extra ?_ stable further
  intro previous other same
  apply model.core_agree (fun _ _ => rfl)
  intro position visible
  exact congrArg some (model.messages_agree same position visible)

/-- Any two consecutive budgets at initialization satisfy the stability
hypothesis, on every prefix of any embedded sequence. -/
example (model : Model 2304 64 5) (embeddings : ℕ → Row 2304) (limit extra : ℕ) :
    Agree limit (model.close.iterate (model.close.save embeddings) (extra + 1))
      (model.close.iterate (model.close.save embeddings) extra) := by
  rw [model.iterate_close, model.iterate_close]
  exact fun _ _ => rfl

/-- The three-pass release at initialization agrees with one pass with the same branch weights. -/
example (model : Model 2304 64 5) (embeddings : ℕ → Row 2304) :
    released model.close embeddings = model.forward embeddings 0 :=
  model.forward_close embeddings 2

/-- Equality of all incoming messages suffices, even when the two raw
pairs that generated them differ. Stability of the output starts one
pass later. Source: “Looping design”, repeated application of the same core. -/
theorem Model.forward_stable_of_messages (model : Model width rank sliding)
    (embeddings : ℕ → Row width) (limit extra further : ℕ)
    (stable : Agree limit
      (model.messages (model.iterate (model.save embeddings) (extra + 1)))
      (model.messages (model.iterate (model.save embeddings) extra))) :
    Agree limit (model.forward embeddings (extra + 1 + further))
      (model.forward embeddings (extra + 1)) := by
  apply model.forward_stable
  let saved := model.save embeddings
  have same : Agree limit
      (fun position => some (model.messages (model.iterate saved (extra + 1)) position))
      (fun position => some (model.messages (model.iterate saved extra) position)) :=
    fun position visible => congrArg some (stable position visible)
  exact model.core_agree (saved := saved) (otherSaved := saved) (fun _ _ => rfl) same

example (model : Model 2304 64 5) (saved : ℕ → Pair 2304) (limit extra : ℕ) :
    Agree limit (model.close.messages (model.close.iterate saved (extra + 1)))
      (model.close.messages (model.close.iterate saved extra)) := by
  rw [model.iterate_close, model.iterate_close]
  exact fun _ _ => rfl

end Transformer.InklingMini
