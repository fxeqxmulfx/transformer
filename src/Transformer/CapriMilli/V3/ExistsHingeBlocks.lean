module

public import Transformer.CapriMilli.V3.ExistsHinge
public import Transformer.CapriMilli.V3.ExistsHingeWeights
public import Transformer.CapriMilli.V3.ExistsPass

/-!
# Weights that answer with SiLU: the limits of the logits

Source: `experiments/capri_milli_mixed/src/model.rs`, `trace`, the network of the ten seeds of
`experiments/capri_milli_convergence/task.md`, on the checkpoint of `ExistsHingeWeights`.

When the scale of `Up` grows, and `Down` is divided by it, the third row of the stream after a block
tends to the same `Plan.limitRow` as with the bounded SiLU (`tendsto_visitWith_silu`), and so do the
logits (`tendsto_questionLogitsWith_silu`). The attention is that of the other checkpoint, for it
does not see the units.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Filter Topology
open Capri (Channel Layer Row rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (silu tiedReadout)

variable {shape : Shape} {plan : Plan shape}
  {step : ℕ → ℕ → Channel (divisionShape shape).toShape → ℝ} (question : Question)

/-- The attention does not see the units. -/
theorem afterAttention_hingeWeights (scale : ℝ) (block : Layer (divisionShape shape).toShape)
    (rows : Fin 3 → Row (divisionShape shape).toShape ℝ) (position : Fin 3) :
    afterAttention (plan.hingeWeights step scale) block rows position =
      afterAttention (plan.weights 1 1) block rows position := rfl

/-- No block writes to the channel of the constant. -/
theorem visitWith_silu_constant (writes : plan.Writes step) (scale : ℝ)
    (block : Layer (divisionShape shape).toShape)
    (rows : Fin 3 → Row (divisionShape shape).toShape ℝ) (position : Fin 3) :
    visitWith silu (plan.hingeWeights step scale) block rows position
      (plan.channels (.inr .constant)) = rows position (plan.channels (.inr .constant)) := by
  have silent : feedForwardWriteWith silu (plan.hingeWeights step scale) block
      (afterAttention (plan.hingeWeights step scale) block rows position)
        (plan.channels (.inr .constant)) = 0 := by
    simp [feedForwardWriteWith, Landscape.Neural.rmsNorm, Landscape.Neural.dense, hingeWeights,
      writes.1]
  rw [visitWith, addScaled, silent, mul_zero, add_zero, afterAttention_hingeWeights, afterAttention,
    addScaled, attentionWrite_constant, mul_zero, add_zero]

/-- **Each block does its part, with SiLU**: its hinges write the stage of the place they read. -/
theorem tendsto_visitWith_silu (fits : plan.Fits) (writes : plan.Writes step)
    {block : Layer (divisionShape shape).toShape}
    {rows : ℝ → Fin 3 → Row (divisionShape shape).toShape ℝ}
    (converges : Tendsto (fun scale => rows scale 2) atTop
      (𝓝 (spread plan.channels (plan.limitRow question block.val))))
    (one : ∀ scale position, rows scale position (plan.channels (.inr .constant)) = 1)
    (fresh : block.val = 0 → ∀ scale position, rows scale position =
      tableRow (plan.weights 1 1) (questionTokens question position)) :
    Tendsto (fun scale => visitWith silu (plan.hingeWeights step scale) block (rows scale) 2) atTop
      (𝓝 (spread plan.channels (plan.limitRow question (block.val + 1)))) := by
  have middle : Tendsto (fun scale => afterAttention (plan.hingeWeights step scale) block
      (rows scale) 2) atTop (𝓝 (spread plan.channels (plan.limitMiddle question block.val))) :=
    by
    simp only [afterAttention_hingeWeights]
    exact tendsto_afterAttention (activationBound := 1) question fits converges one fresh
  have write := tendsto_feedForwardWriteWith_silu (block := block)
    (weights := plan.hingeWeights step)
    (probe := fun unit => spread plan.channels
      (plan.probeAt block (hingePlace (start block) 126 unit)))
    (step := fun unit => step block unit) (fun _ _ _ => rfl) (fun _ _ _ => rfl) middle
  have value : (fun output => ∑ unit : Capri.Inner (divisionShape shape).toShape,
      max (Landscape.Neural.dense (fun input (other : Capri.Inner (divisionShape shape).toShape) =>
        spread plan.channels (plan.probeAt block (hingePlace (start block) 126 other)) input)
          (spread plan.channels (plan.limitMiddle question block.val)) unit) 0 *
            step block unit output) =
      unnormalize rowEps (spread plan.channels
        (plan.stage block (plan.read question block))) := by
    have reading (unit : Capri.Inner (divisionShape shape).toShape) :
        Landscape.Neural.dense (fun input (other : Capri.Inner (divisionShape shape).toShape) =>
          spread plan.channels (plan.probeAt block (hingePlace (start block) 126 other)) input)
            (spread plan.channels (plan.limitMiddle question block.val)) unit =
          plan.level block (plan.read question block) -
            plan.level block (hingePlace (start block) 126 unit) :=
      reading_at question block.val _
    funext output
    simp only [reading]
    refine (Fin.sum_univ_eq_sum_range (fun unit => max (plan.level block
      (plan.read question block) - plan.level block (hingePlace (start block) 126 unit)) 0 *
        step block unit output) _).trans ((writes.2 block output _).trans ?_)
    split_ifs with inside
    · rfl
    · rw [stage_outside question inside, spread_zero, unnormalize_zero, Pi.zero_apply]
  rw [value, rmsNorm_unnormalize rowEps_pos (fits.stage_below _ _)] at write
  rw [limitRow_succ, spread_add_smul]
  exact tendsto_pi_nhds.2 fun channel => (tendsto_pi_nhds.1 middle channel).add
    ((tendsto_pi_nhds.1 write channel).const_mul _)

/-- **The limits of the logits, with SiLU**, are those of `tendsto_questionLogits`. -/
theorem tendsto_questionLogitsWith_silu (one_pass : shape.passes = 1)
    (blocks : 4 ≤ (shape.layers : ℕ)) (fits : plan.Fits) (writes : plan.Writes step)
    (candidate : ZMod 97) :
    Tendsto (fun scale => questionLogitsWith silu (plan.hingeWeights step scale)
      question (residueToken candidate)) atTop
      (𝓝 (plan.letter * plan.push *
          ∑ index, code (answer question) index * code candidate index + 1 +
        plan.small ^ 2 * (plan.logarithm question.2 * plan.logarithm candidate +
          question.2.val * candidate.val))) := by
  have table (residue : ZMod 97) := tableRow_weights plan 1 1 residue (fits.rowValues_below residue)
  have folded := foldl_finRange_induction (shape.layers : ℕ)
    (step := fun (current : ℝ → Fin 3 → Row (divisionShape shape).toShape ℝ) block scale =>
      visitWith silu (plan.hingeWeights step scale) block (current scale))
    (initial := fun _ position => tableRow (plan.weights 1 1) (questionTokens question position))
    (motive := fun block current =>
      Tendsto (fun scale => current scale 2) atTop
        (𝓝 (spread plan.channels (plan.limitRow question block))) ∧
      (∀ scale position, current scale position (plan.channels (.inr .constant)) = 1) ∧
      (block = 0 → ∀ scale position, current scale position =
        tableRow (plan.weights 1 1) (questionTokens question position)))
    ⟨tendsto_const_nhds.congr fun _ => (table question.2).symm, fun _ position => by
      obtain ⟨residue, token⟩ : ∃ residue, questionTokens (shape := shape) question position =
          residueToken residue := by fin_cases position <;> exact ⟨_, rfl⟩
      rw [token, table, spread_apply, rowValues], fun _ _ _ => rfl⟩
    fun block current holds =>
      ⟨tendsto_visitWith_silu question fits writes holds.1 holds.2.1 holds.2.2,
        fun scale position => (visitWith_silu_constant writes scale block (current scale)
          position).trans (holds.2.1 scale position), fun absurd => by omega⟩
  have product := tendsto_finsetSum (Finset.univ (α := Channel (divisionShape shape).toShape))
    fun channel _ => (tendsto_pi_nhds.1 folded.1 channel).mul_const
      (spread plan.channels (plan.rowValues candidate) channel)
  rw [← sum_limitRow_mul question blocks]
  refine product.congr fun scale => ?_
  rw [← foldl_family (fun scale current block =>
    visitWith silu (plan.hingeWeights step scale) block current)]
  have passes : ((divisionShape shape).passes : ℕ) = 1 := by
    rw [show (divisionShape shape).passes = 1 from one_pass, PNat.one_coe]
  rw [questionLogitsWith, logitsWith, passes, Function.iterate_one, tiedReadout]
  change _ = ∑ channel, _ * tableRow (plan.weights 1 1) (residueToken candidate) channel
  rw [table]
  rfl

end Transformer.CapriMilli.V3.Plan
