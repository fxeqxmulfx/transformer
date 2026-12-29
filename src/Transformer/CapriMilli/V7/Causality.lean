module

public import Transformer.CapriMilli.V7.Replay

/-!
# Causality through all passes of v7

Source: Field Notes, *Capri-Milli v7*, “What does another pass get to see?”,
and the causal mask in `kernels/attention.kernite` and `kernels/division.kernite`.
The branch inputs and the previous-pass messages can vary after the
selected position. This statement concerns mathematical logits, independently
of the separate finite-precision checks used during training.
-/

@[expose] public noncomputable section

namespace Transformer.CapriMilli.V7

open InklingLoop (Agree)

variable {limit count vocabulary : ℕ} {mix otherMix : Mixing}
  {past otherPast : ℕ → History count} {input otherInput : ℕ → State}

/-- Causal attention at each of the four heads. Source: `model.rs`,
`attention`. The key and value ports can differ from the query port. -/
theorem Layer.head_agree (layer : Layer) (offsets : Offsets)
    (gates : Agree limit mix otherMix) (rows : Agree limit input otherInput) :
    Agree limit (layer.head offsets mix input) (layer.head offsets otherMix otherInput) := by
  intro position visible
  funext head
  have earlier (index : Fin (position + 1)) : index.val ≤ limit := by omega
  dsimp only [Layer.head]
  rw [gates position visible, rows position visible]
  congr 1
  · funext index
    rw [gates index.val (earlier index), rows index.val (earlier index)]
  · funext index
    rw [gates index.val (earlier index), rows index.val (earlier index)]

example : Agree 2 (fun _ => (0 : State)) (fun token => if token ≤ 2 then 0 else 1) := by
  intro token visible
  simp [visible]

/-- Both normalized writes preserve prefix agreement. Source:
`model.rs`, `layer`, with the second read after the attention write. -/
theorem Layer.run_agree (layer : Layer) (offsets : Offsets)
    (gates : Agree limit mix otherMix) (histories : Agree limit past otherPast)
    (rows : Agree limit input otherInput) :
    Agree limit (layer.run offsets mix past input)
      (layer.run offsets otherMix otherPast otherInput) := by
  intro position visible
  have heads := layer.head_agree offsets gates rows position visible
  dsimp only [Layer.run, attentionWrite, feedForwardWrite]
  rw [heads, histories position visible, gates position visible]

/-- Depth reads add no token dependencies. Source: `model.rs`, `read`. -/
theorem ReaderLayer.run_agree (layer : ReaderLayer) (offsets : Offsets)
    (gates : Agree limit mix otherMix) (histories : Agree limit past otherPast) :
    Agree limit (layer.run offsets mix past) (layer.run offsets otherMix otherPast) := by
  apply layer.toLayer.run_agree offsets gates histories
  intro position visible
  dsimp only
  rw [histories position visible]

example (mix : Mixing) (past : ℕ → History 2) (rows : ℕ → State) :
    Agree 5 mix mix ∧ Agree 5 past past ∧ Agree 5 rows rows :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩

/-- Feedback reads the preceding four writes at this token alone.
Source: `model.rs`, `merge`. -/
theorem mixing_agree (controllers : Controllers)
    {first second : ℕ → History 6} (same : Agree limit first second) :
    Agree limit (mixing controllers (some (fun token => (first token).memory)))
      (mixing controllers (some (fun token => (second token).memory))) := by
  intro position visible
  dsimp only [mixing]
  rw [same position visible]

example (past : ℕ → History 6) : Agree 0 past past := fun _ _ => rfl

/-- The recurrent state remains causal with all eight gains open.
Source: `model.rs`, `build_plan`, loop over the two middle layers. -/
theorem Model.iterate_agree (model : Model vocabulary) (extra : ℕ)
    {first second : ℕ → History 2} (same : Agree limit first second) :
    Agree limit (model.iterate first extra) (model.iterate second extra) := by
  induction extra with
  | zero =>
    rw [iterate, iterate]
    exact model.third.run_agree _ (fun _ _ => rfl)
      (model.second.run_agree _ (fun _ _ => rfl) same)
  | succ extra previous =>
    rw [iterate, iterate]
    exact model.third.run_agree _ (mixing_agree model.thirdGates previous)
      (model.second.run_agree _ (mixing_agree model.secondGates previous) same)

example (saved : ℕ → History 2) : Agree 2 saved saved := fun _ _ => rfl

/-- No future token can change any logit on the agreed prefix, for
any number of passes. Source: Field Notes, “What does another pass get
to see?”, with the prefix mask from `kernels/attention.kernite`. -/
theorem Model.logits_agree (model : Model vocabulary) (extra : ℕ)
    {first second : ℕ → Fin vocabulary} (same : Agree limit first second) :
    Agree limit (model.logits first extra) (model.logits second extra) := by
  have saved : Agree limit (model.save first) (model.save second) := by
    apply model.first.run_agree model.offsets (fun _ _ => rfl)
    · intro token visible
      dsimp only
      rw [same token visible]
    · intro token visible
      dsimp only
      rw [same token visible]
  have finalRows : Agree limit (model.finalHistory first extra) (model.finalHistory second extra) :=
    model.last.run_agree model.offsets (fun _ _ => rfl) (model.iterate_agree extra saved)
  intro position visible
  funext candidate
  dsimp only [logits]
  rw [finalRows position visible]

example : Agree 2 (fun _ => (4 : Fin 97))
    (fun token => if token ≤ 2 then 4 else 5) := by
  intro token visible
  simp [visible]

end Transformer.CapriMilli.V7
