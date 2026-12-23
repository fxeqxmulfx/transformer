module

public import Transformer.CapriMilli.V3.Analytic
public import Transformer.CapriMilli.V3.Division

/-!
# Capri-Milli v3: the training loss is analytic at every checkpoint

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`, in
the real arithmetic of `V3.Defs` and `V3.Division`.

The parts of a block are analytic (`V3.Analytic`). A block adds two writes to each row, a pass is
the fold of the blocks over the list `0, …, L - 1`, and the stream is the `R`-th iterate of a pass
from the rows of the table. Two inductions, over the list of blocks and over the number of passes,
carry analyticity to the stream (`analyticAt_hidden`) and to the logits (`analyticAt_logits`). The
cross-entropy is the logarithm of a positive sum of exponentials minus a logit, so the loss of a
triple (`analyticAt_questionLoss`) and the mean loss of a set of triples (`analyticAt_meanLoss`)
are analytic at every point of the space of parameters, for every shape, every number of passes
and every bound `c` of the activation, so for every `c > 0`.

The hypotheses that target T7 puts on the damping are in `V3.AnalyticDamping`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Layer Row Token)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Landscape.Neural (analyticAt_crossEntropy analyticAt_meanCrossEntropy analyticAt_parameter
  analyticAt_tiedReadout)

variable {P : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P] {point : P}
  {shape : Shape} {weights : P → Weights shape} {length : ℕ}

/-- The stream after a block is analytic in the checkpoint and the rows together. -/
theorem analyticAt_visit (activationBound : ℝ)
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (block : Layer shape.toShape) {rows : P → Fin length → Row shape.toShape ℝ}
    (rows_analytic : ∀ position channel, AnalyticAt ℝ (fun other => rows other position channel)
      point) (position : Fin length) (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other =>
      visit activationBound (weights other) block (rows other) position channel) point := by
  have after (channel : Channel shape.toShape) : AnalyticAt ℝ (fun other =>
      afterAttention (weights other) block (rows other) position channel) point :=
    (rows_analytic position channel).fun_add <| analyticAt_const.fun_mul <|
      analyticAt_attentionWrite analytic block position (fun _ => rows_analytic _) channel
  exact (after channel).fun_add <| analyticAt_const.fun_mul <|
    analyticAt_feedForwardWrite activationBound analytic block after channel

/-- **A pass is analytic**: induction over the list of its blocks. -/
theorem analyticAt_pass (activationBound : ℝ)
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    {rows : P → Fin length → Row shape.toShape ℝ}
    (rows_analytic : ∀ position channel, AnalyticAt ℝ (fun other => rows other position channel)
      point) (position : Fin length) (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other =>
      pass activationBound (weights other) (rows other) position channel) point := by
  unfold pass
  induction List.finRange (shape.layers : ℕ) generalizing rows with
  | nil => exact rows_analytic position channel
  | cons block _ inductive_step =>
    exact inductive_step (analyticAt_visit activationBound analytic block rows_analytic)

/-- **Any number of passes is analytic**: induction over the passes. -/
theorem analyticAt_iterate_pass (activationBound : ℝ)
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (passes : ℕ) {rows : P → Fin length → Row shape.toShape ℝ}
    (rows_analytic : ∀ position channel, AnalyticAt ℝ (fun other => rows other position channel)
      point) (position : Fin length) (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other =>
      (pass activationBound (weights other))^[passes] (rows other) position channel) point := by
  induction passes generalizing rows with
  | zero => exact rows_analytic position channel
  | succ _ inductive_step =>
    exact inductive_step (analyticAt_pass activationBound analytic rows_analytic)

/-- The stream of a window after the network's `R` passes is analytic. -/
theorem analyticAt_hidden (activationBound : ℝ)
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (tokens : Fin length → Token shape.toShape) (position : Fin length)
    (channel : Channel shape.toShape) :
    AnalyticAt ℝ (fun other => hidden activationBound (weights other) tokens position channel)
      point :=
  analyticAt_iterate_pass activationBound analytic _
    (fun position => analyticAt_tableRow analytic (tokens position)) position channel

/-- **The logits of Capri-Milli v3 are analytic** in all its numbers, for a window of any length. -/
theorem analyticAt_logits (activationBound : ℝ)
    (analytic : ∀ coordinate, AnalyticAt ℝ (fun other => weights other coordinate) point)
    (tokens : Fin length → Token shape.toShape) (position : Fin length)
    (category : Token shape.toShape) :
    AnalyticAt ℝ (fun other => logits activationBound (weights other) tokens position category)
      point :=
  analyticAt_tiedReadout (analyticAt_tableRow analytic)
    (analyticAt_hidden activationBound analytic tokens position) category

/-- **The loss of one triple is analytic at every checkpoint.** -/
theorem analyticAt_questionLoss (activationBound : ℝ) (question : Question)
    (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    AnalyticAt ℝ (fun parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      questionLoss activationBound (WithLp.ofLp parameters) question) point :=
  analyticAt_crossEntropy (analyticAt_logits activationBound (analyticAt_parameter · point)
    (questionTokens question) 2) _

/-- **The training loss is analytic at every checkpoint**, for every set of seen triples. The empty
set has the loss `0` by the convention for division, a nonempty one its mean cross-entropy. -/
theorem analyticAt_meanLoss (activationBound : ℝ) (seen : Finset Question)
    (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    AnalyticAt ℝ (meanLoss (shape := shape) activationBound seen) point :=
  analyticAt_meanCrossEntropy seen (fun question _ =>
    analyticAt_logits activationBound (analyticAt_parameter · point) (questionTokens question) 2) _

/-! The witnesses: the variable point is the checkpoint itself, at every shape and every
checkpoint, and the losses are those of the recorded runs. -/

section

variable (point : EuclideanSpace ℝ (Coordinate shape)) (tokens : Fin 3 → Token shape.toShape)

example (block : Layer shape.toShape) := analyticAt_visit (weights := WithLp.ofLp) 6
  (analyticAt_parameter · point) block
  fun position => analyticAt_tableRow (analyticAt_parameter · point) (tokens position)

example := analyticAt_pass (weights := WithLp.ofLp) 6 (analyticAt_parameter · point)
  fun position => analyticAt_tableRow (analyticAt_parameter · point) (tokens position)

example := analyticAt_iterate_pass (weights := WithLp.ofLp) 6 (analyticAt_parameter · point) 2
  fun position => analyticAt_tableRow (analyticAt_parameter · point) (tokens position)

example := analyticAt_hidden (weights := WithLp.ofLp) 6 (analyticAt_parameter · point) tokens 2

example := analyticAt_logits (weights := WithLp.ofLp) 6 (analyticAt_parameter · point) tokens 2

end

example (question : Question) := analyticAt_questionLoss (shape := trainedShape) 6 question 0

example (seen : Finset Question) := analyticAt_meanLoss (shape := trainedShape) 6 seen 0

end Transformer.CapriMilli.V3
