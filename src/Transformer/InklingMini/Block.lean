module

public import Transformer.InklingMini.Read

/-!
# A block of Inkling 2 Mini

Sources: `experiments/inkling_stress/src/text/block.rs`, `Layer::apply`, and
the four decoder layer classes in Transformers' `modeling_inkling2_loop`
at 046bdb8cc2ce. Token attention and expert computation, including their
output convolutions, are parameters that receive exactly the visible
prefix. The depth reads, gate placement, normalization, and raw residual
updates are explicit. The released block has five sliding layers and one
full layer. The small comparison has one of each.
-/

@[expose] public section

namespace Transformer.InklingMini

/-- Three ports supplied to the token attention branch. -/
inductive Port where
  | query
  | key
  | value

/-- One previous-pass message per port and a fourth for the experts. -/
inductive Role where
  | attention (port : Port)
  | experts

/-- A residual history always contains the embedding. -/
abbrev History (width completed : ℕ) := Fin (completed + 1) → Row width

/-- A role-specific input transformation at one token. -/
abbrev Mixing (width : ℕ) := Role → Row width → Row width

/-- A branch can read every row up to and including the current token.
The output includes the branch's short convolution, before residual addition. -/
abbrev Branch (Input : Type) (width : ℕ) :=
  (position : ℕ) → (Fin (position + 1) → Input) → Row width

/-- `Index` is `Unit` for a shared sliding read and `Port` for three full reads. -/
structure Layer (width : ℕ) (Index : Type) where
  attentionReader : Index → Reader width
  expertReader : Reader width
  attention : Branch (Port → Row width) width
  experts : Branch (Row width) width

variable {width completed sliding : ℕ} {Index : Type}

/-- Apply a causal branch at every token, including the first one. -/
def applyBranch {Input : Type} (branch : Branch Input width) (inputs : ℕ → Input)
    (position : ℕ) : Row width :=
  branch position (fun earlier => inputs earlier.val)

/-- `Layer::apply` merges the role's message before applying its RMS gain. -/
noncomputable def Reader.prepare (reader : Reader width) (history : History width completed)
    (current : Option (Row width)) (mixing : Mixing width) (role : Role) : Row width :=
  scaleNormalized reader.gain (mixing role (reader.input history current))

/-- A missing partial sum denotes a block boundary. Start with the attention
write alone there. The old block remains accessible in the completed history. -/
noncomputable def Layer.afterAttention (layer : Layer width Index) (select : Port → Index)
    (history : ℕ → History width completed) (mixing : ℕ → Mixing width)
    (current : ℕ → Option (Row width)) (position : ℕ) : Row width :=
  let inputs := fun token port => (layer.attentionReader (select port)).prepare
    (history token) (current token) (mixing token) (.attention port)
  (current position).getD 0 + applyBranch layer.attention inputs position

/-- The expert read includes the attention write of the very same layer.
Only the two raw writes are added to the running sum. -/
noncomputable def Layer.run (layer : Layer width Index) (select : Port → Index)
    (history : ℕ → History width completed) (mixing : ℕ → Mixing width)
    (current : ℕ → Option (Row width)) (position : ℕ) : Row width :=
  let updated := layer.afterAttention select history mixing current
  let inputs := fun token => layer.expertReader.prepare (history token)
    (some (updated token)) (mixing token) .experts
  updated position + applyBranch layer.experts inputs position

/-- The final, full-attention layer has its own index `none` in the
message table. Each sliding layer is addressed by `some index`. -/
abbrev LayerAddress (sliding : ℕ) := Option (Fin sliding)

structure Block (width sliding : ℕ) where
  window : Fin sliding → Layer width Unit
  full : Layer width Port

/-- Apply the sliding layers in order, starting with an absent partial sum.
A sliding layer shares its current read across all three attention ports,
while their messages and gates remain distinct. -/
noncomputable def Block.run (block : Block width sliding)
    (history : ℕ → History width completed)
    (mixing : LayerAddress sliding → ℕ → Mixing width) : ℕ → Row width :=
  let accumulated := (List.finRange sliding).foldl
    (fun current index position => some ((block.window index).run (fun _ => ())
      history (mixing (some index)) current position)) (fun _ => none)
  block.full.run id history (mixing none) accumulated

open InklingLoop (Agree)

/-- Causality is intrinsic to the input type of both branch computations. -/
theorem applyBranch_agree {Input : Type} (branch : Branch Input width)
    {first second : ℕ → Input} {limit : ℕ} (same : Agree limit first second) :
    Agree limit (applyBranch branch first) (applyBranch branch second) := by
  intro position visible
  apply congrArg (branch position)
  funext earlier
  exact same earlier.val (Nat.le_trans (Nat.lt_succ_iff.mp earlier.isLt) visible)

example : Agree 2 (fun position => position) (fun position => min position 2) := by
  intro position visible
  exact (Nat.min_eq_left visible).symm

/-- Prefix agreement survives both reads and both residual writes of a
decoder layer, including the first attention at a new block boundary. -/
theorem Layer.run_agree (layer : Layer width Index) (select : Port → Index)
    {history otherHistory : ℕ → History width completed} {mixing otherMixing : ℕ → Mixing width}
    {current otherCurrent : ℕ → Option (Row width)} {limit : ℕ}
    (past : Agree limit history otherHistory) (gates : Agree limit mixing otherMixing)
    (partialSum : Agree limit current otherCurrent) :
    Agree limit (layer.run select history mixing current)
      (layer.run select otherHistory otherMixing otherCurrent) := by
  have attentionSame : Agree limit (layer.afterAttention select history mixing current)
      (layer.afterAttention select otherHistory otherMixing otherCurrent) := by
    intro position visible
    dsimp only [afterAttention]
    rw [partialSum position visible]
    apply congrArg ((otherCurrent position).getD 0 + ·)
    refine applyBranch_agree layer.attention (limit := limit) ?_ position visible
    intro earlier before
    simp only [past earlier before, partialSum earlier before, gates earlier before]
  intro position visible
  dsimp only [run]
  rw [attentionSame position visible]
  apply congrArg (layer.afterAttention select otherHistory otherMixing otherCurrent position + ·)
  refine applyBranch_agree layer.experts (limit := limit) ?_ position visible
  intro earlier before
  simp only [past earlier before, attentionSame earlier before, gates earlier before]

/-- Causality of the entire block for any number of sliding layers. -/
theorem Block.run_agree (block : Block width sliding)
    {history otherHistory : ℕ → History width completed}
    {mixing otherMixing : LayerAddress sliding → ℕ → Mixing width} {limit : ℕ}
    (past : Agree limit history otherHistory)
    (gates : ∀ address, Agree limit (mixing address) (otherMixing address)) :
    Agree limit (block.run history mixing) (block.run otherHistory otherMixing) := by
  apply block.full.run_agree id past (gates none)
  generalize List.finRange sliding = indices
  suffices all : ∀ current otherCurrent : ℕ → Option (Row width),
      Agree limit current otherCurrent → Agree limit
        (indices.foldl (fun state index position => some ((block.window index).run
          (fun _ => ()) history (mixing (some index)) state position)) current)
        (indices.foldl (fun state index position => some ((block.window index).run
          (fun _ => ()) otherHistory (otherMixing (some index)) state position)) otherCurrent) from
    all _ _ (fun _ _ => rfl)
  induction indices with
  | nil => exact fun _ _ same => same
  | cons index rest inductionStep =>
    intro current otherCurrent same
    apply inductionStep
    intro position visible
    exact congrArg some ((block.window index).run_agree (fun _ => ())
      past (gates (some index)) same position visible)

example (history : ℕ → History 2304 1) (mixing : LayerAddress 5 → ℕ → Mixing 2304)
    (current : ℕ → Option (Row 2304)) :
    Agree 7 history history ∧ (∀ address, Agree 7 (mixing address) (mixing address)) ∧
      Agree 7 current current :=
  ⟨fun _ _ => rfl, fun _ _ _ => rfl, fun _ _ => rfl⟩

end Transformer.InklingMini
