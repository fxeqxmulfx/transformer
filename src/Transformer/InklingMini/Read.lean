module

public import Transformer.InklingLoop
public import Transformer.AttentionResiduals.Section3_Attention
public import Transformer.Landscape.Neural.Basic

/-!
# The two depth reads of Inkling 2 Mini

Sources: Thinking Machines Lab, *Introducing Inkling 2 Mini*, “Looping design”,
Transformers revision 046bdb8cc2ce, `Inkling2LoopBlockAttentionResidual`,
`Inkling2LoopMessageAttentionResidual` and `Inkling2LoopMessageGate`.
See also `experiments/inkling_stress/src/text.rs`, `read_states` and `Gate::forward`.

Both reads act at a single token. The learned queries are independent of the token.
The keys **and** values are the same normalized stack. The gain belongs to the
input normalization after the gate. All operations here are over the reals.
-/

@[expose] public section

namespace Transformer.InklingMini

open AttentionResiduals (attend depthWeight depthWeight_zero attend_const)
open Landscape.Neural (rmsNorm)

abbrev Row (width : ℕ) := Fin width → ℝ

variable {width rank : ℕ} {Source : Type} [Fintype Source]

/-- The unweighted RMS normalization, with the released stabilizer. -/
noncomputable def normalize (state : Row width) : Row width :=
  rmsNorm (1 / 1000000) state

/-- One learned query scored against one source, scaled by the hidden width. -/
noncomputable def score (query state : Row width) : ℝ :=
  (∑ channel, query channel * normalize state channel) / Real.sqrt width

/-- The last axis of the softmax ranges over sources at one position. -/
noncomputable def read (query : Row width) (states : Source → Row width) : Row width :=
  attend (fun source => score query (states source)) (fun source => normalize (states source))

/-- The zero-query initialization in `Inkling2LoopBlockAttentionResidual`
averages the normalized rows, even if their original lengths differ. -/
theorem read_zero_query (states : Source → Row width) :
    read 0 states = (1 / (Fintype.card Source : ℝ)) • ∑ source, normalize (states source) := by
  have zeroScore : (fun source => score 0 (states source)) = fun _ => 0 := by
    funext source
    simp [score]
  unfold read
  rw [zeroScore]
  simp only [attend, Residual.weightedSum, depthWeight_zero, Finset.smul_sum]

/-- When all sources agree, even a trained query reads the normalized row.
This also describes a message with identical preceding block outputs. -/
theorem read_repeated [Nonempty Source] (query state : Row width) :
    read query (fun _ : Source => state) = normalize state := by
  exact attend_const (fun _ : Source => score query state) (normalize state)

example (state : Row 2304) : read 0 (fun _ : Fin 2 => state) = normalize state :=
  read_repeated 0 state

/-- A query and the gain of the subsequent input normalization. Sliding
attention shares these between the three ports. Each full port has its own. -/
structure Reader (width : ℕ) where
  query : Row width
  gain : Row width

noncomputable def scaleNormalized (gain state : Row width) : Row width :=
  fun channel => gain channel * normalize state channel

/-- The first attention of a block sees only completed sources. Inside the
block its raw sum becomes an extra source. Only the very first attention
in the decoder bypasses this read, taking the embedding as supplied. -/
noncomputable def Reader.input {completed : ℕ} (reader : Reader width)
    (history : Fin (completed + 1) → Row width) (current : Option (Row width)) : Row width :=
  match current with
  | none => if completed = 0 then history 0 else read reader.query history
  | some state => read reader.query (Sum.elim history (fun _ : Unit => state))

/-- A low-rank gate per role, with the two halves of the concatenated
input indexed by the left and right summands. No affine biases. -/
structure Controller (width rank : ℕ) where
  query : Row width
  narrow : Fin rank → (Fin width ⊕ Fin width) → ℝ
  forget : Fin width → Fin rank → ℝ
  admit : Fin width → Fin rank → ℝ

/-- The bottleneck consumes the two normalized rows. -/
noncomputable def Controller.bottleneck (controller : Controller width rank)
    (current message : Row width) : Row rank :=
  fun unit => ∑ channel, controller.narrow unit channel *
    Sum.elim (normalize current) (normalize message) channel

/-- Each of the two output projections has its own signed tanh response. -/
noncomputable def response (projection : Fin width → Fin rank → ℝ) (hidden : Row rank) :
    Row width :=
  fun channel => Real.tanh (∑ unit, projection channel unit * hidden unit)

/-- `Inkling2LoopMessageGate.forward` applies the gates to the original
two reads, using normalized copies only inside the bottleneck. -/
noncomputable def Controller.mix (controller : Controller width rank)
    (current message : Row width) : Row width :=
  let hidden := controller.bottleneck current message
  InklingLoop.gate (response controller.forget hidden) (response controller.admit hidden)
    current message

/-- Initialization keeps the learned query and the input projection intact. -/
noncomputable def Controller.close (controller : Controller width rank) : Controller width rank :=
  { controller with forget := 0, admit := 0 }

/-- Zero output projections close the gate for all inputs, even with
nonzero message queries and a trained bottleneck. Source: “Looping design”. -/
theorem Controller.mix_close (controller : Controller width rank) (current message : Row width) :
    controller.close.mix current message = current := by
  have zeroResponse (hidden : Row rank) : response (0 : Fin width → Fin rank → ℝ) hidden = 0 := by
    funext channel
    simp [response]
  unfold mix
  simp only [close, zeroResponse]
  funext channel
  simp [InklingLoop.gate]

/-- At a block boundary after the prelude, a zero query gives exactly
the average of the available sources. There is no empty-block entry. -/
theorem input_start_zero {earlier : ℕ} (gain : Row width)
    (history : Fin (earlier + 2) → Row width) :
    (Reader.mk 0 gain).input history none =
      (1 / ((earlier + 2 : ℕ) : ℝ)) • ∑ source, normalize (history source) := by
  change read 0 history = _
  rw [read_zero_query, Fintype.card_fin]

/-- Once a branch has written, the same zero query includes exactly
one more normalized source, even when that branch wrote a zero vector.
Source: `Inkling2LoopBlockAttentionResidual`, concatenation before softmax. -/
theorem input_inside_zero {completed : ℕ} (gain state : Row width)
    (history : Fin (completed + 1) → Row width) :
    (Reader.mk 0 gain).input history (some state) =
      (1 / ((completed + 2 : ℕ) : ℝ)) •
        ((∑ source, normalize (history source)) + normalize state) := by
  change read 0 (Sum.elim history (fun _ : Unit => state)) = _
  rw [read_zero_query, Fintype.card_sum, Fintype.card_fin, Fintype.card_unit,
    Fintype.sum_sum_type, Fintype.sum_unique (ι := Unit)]
  rfl

/-- Reading zero writes stays zero, regardless of the learned query. -/
theorem read_zero_states [Nonempty Source] (query : Row width) :
    read query (fun _ : Source => 0) = 0 := by
  rw [read_repeated]
  funext channel
  simp [normalize, rmsNorm]

end Transformer.InklingMini
