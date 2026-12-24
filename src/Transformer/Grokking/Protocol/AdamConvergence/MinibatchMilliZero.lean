module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchMilliReadout

/-!
# Capri-Milli v3: the zero checkpoint is critical for every triple

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`. With all numbers `0` the
writes of all blocks are `0`, and so are the rows of the table, hence the states (`hidden_zero`). A
logit is a sum of products of a state and a row entry. Both factors are `0` at the zero checkpoint
and differentiable there, so the logits have the derivative `0`, and so does the loss of every
single triple (`questionSlopes_zero`).

So all triples have one gradient at the zero checkpoint: the hypotheses of `MinibatchMilli` are met,
and the runs of `MinibatchMilliRun` that start there stay there.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.CapriMilli.V3
open Transformer.Capri (Layer Row Token rowEps)
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (dense rmsNorm analyticAt_parameter)

variable {shape : Shape} (activationBound : ℝ)

/-- With zero weights a block leaves the stream alone. -/
lemma visit_zero {length : ℕ} (block : Layer shape.toShape)
    (rows : Fin length → Row shape.toShape ℝ) :
    visit activationBound (0 : Weights shape) block rows = rows := by
  have writes : ∀ (index output : Type) [Fintype index] [Fintype output] (row : index → ℝ),
      rmsNorm rowEps (dense (fun (_ : index) (_ : output) => (0 : ℝ)) row) = 0 :=
    fun index output _ _ row => by
      funext channel
      simp [rmsNorm, dense]
  funext position channel
  simp only [visit, afterAttention, attentionWrite, feedForwardWrite, Pi.zero_apply, writes,
    addScaled, mul_zero, add_zero]

/-- With zero weights the states are zero. -/
theorem hidden_zero {length : ℕ} (tokens : Fin length → Token shape.toShape) :
    CapriMilli.V3.hidden activationBound (0 : Weights shape) tokens = 0 := by
  have same_pass : pass (length := length) activationBound (0 : Weights shape) = id := by
    funext rows
    simp only [pass, visit_zero, List.foldl_fixed, id]
  rw [CapriMilli.V3.hidden, same_pass, Function.iterate_id]
  funext position channel
  simp [tableRow, rmsNorm]

/-- **The zero checkpoint is critical for every triple by itself.** -/
theorem questionSlopes_zero (question : Question) :
    questionSlopes activationBound question (0 : Weights (divisionShape shape)) = 0 := by
  let origin : EuclideanSpace ℝ (Coordinate (divisionShape shape)) := WithLp.toLp 2 0
  have logits_flat : ∀ token, HasFDerivAt (fun point : EuclideanSpace ℝ
      (Coordinate (divisionShape shape)) =>
        questionLogits activationBound (WithLp.ofLp point) question token) 0 origin :=
          fun token => by
    have product : ∀ channel, HasFDerivAt (fun point : EuclideanSpace ℝ
        (Coordinate (divisionShape shape)) =>
          CapriMilli.V3.hidden activationBound (WithLp.ofLp point) (questionTokens question) 2
            channel * tableRow (WithLp.ofLp point) token channel) 0 origin := fun channel => by
      have state := (analyticAt_hidden activationBound (analyticAt_parameter · origin)
        (questionTokens question) 2 channel).differentiableAt.hasFDerivAt
      have row := (analyticAt_tableRow (analyticAt_parameter · origin) token
        channel).differentiableAt.hasFDerivAt
      refine (state.mul row).congr_fderiv ?_
      have state_zero : CapriMilli.V3.hidden activationBound (WithLp.ofLp origin)
          (questionTokens question) 2 channel = 0 := by
        change CapriMilli.V3.hidden activationBound 0 (questionTokens question) 2 channel = 0
        rw [hidden_zero]
        rfl
      have row_zero : tableRow (WithLp.ofLp origin) token channel = 0 := by
        simp [origin, tableRow, rmsNorm]
      rw [state_zero, row_zero, zero_smul, zero_smul, add_zero]
    exact (HasFDerivAt.fun_sum fun channel (_ : channel ∈ Finset.univ) =>
      product channel).congr_fderiv Finset.sum_const_zero
  have loss_flat : HasFDerivAt (fun point : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      questionLoss activationBound (WithLp.ofLp point) question)
      (0 : EuclideanSpace ℝ (Coordinate (divisionShape shape)) →L[ℝ] ℝ) origin := by
    have exponentials := HasFDerivAt.fun_sum (u := Finset.univ) fun token _ =>
        (logits_flat token).exp
    have total := exponentials.log (Landscape.Neural.sum_exp_pos
      (questionLogits activationBound (WithLp.ofLp origin) question)
      (CapriMilli.V3.residueToken (answer question))).ne'
    refine (total.sub (logits_flat (CapriMilli.V3.residueToken (answer question)))).congr_fderiv ?_
    simp
  funext coordinate
  change gradient _ origin coordinate = 0
  simp [gradient, loss_flat.fderiv]

/-! The witnesses, at the trained shape. -/

example (block : Layer trainedShape.toShape) (rows : Fin 3 → Row trainedShape.toShape ℝ) :=
  visit_zero 6 block rows

example := questionSlopes_zero (shape := trainedShape) 6 ((0, 1), 1)

end Transformer.Grokking.Protocol.AdamConvergence
