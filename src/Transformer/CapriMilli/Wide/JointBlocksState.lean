module

public import Transformer.CapriMilli.Wide.TrainingStage
public import Transformer.CapriMilli.V3.AnalyticLoss
public import Mathlib.Analysis.Normed.Module.FiniteDimension

/-!
# A much wider Capri-Milli, all weights trained together: the states between two stages

`TrainedUpTo activationBound tolerance weights stage` is what the induction over the blocks in
`TrainingAnswers.lean` carries: the network is ready for the stage of the block with this number
(`StageReady`), and every earlier block has a write within `tolerance` of the best (`NearlyBest`).

Here the weights are random, so the states have to form a measurable set
(`measurableSet_trainedUpTo`). They do because the row of a question before each stage is an
analytic function of all weights (`analyticAt_stageRow`). `TrainedUpTo.exists_writes` says what the
last state gives: the logits of the network are the products of the last row with the table, and
this row is made by nearly best writes.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the training in stages is chosen here.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (analyticAt_crossEntropy analyticAt_dense analyticAt_rmsNorm
  crossEntropy meanSquare tiedReadout)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The state before the stage of the block `stage`: ready for this stage, and every earlier block
has a write within `tolerance` of the best. -/
structure TrainedUpTo (activationBound tolerance : ℝ) (weights : Weights (divisionShape shape))
    (stage : ℕ) : Prop where
  ready : StageReady activationBound weights stage
  nearly : ∀ block : Layer (divisionShape shape).toShape, block.val < stage →
    NearlyBest activationBound tolerance weights block

/-- Each weight is an analytic function of the weights. -/
theorem analyticAt_weight (coordinate : Coordinate (divisionShape shape))
    (point : Weights (divisionShape shape)) :
    AnalyticAt ℝ (fun weights : Weights (divisionShape shape) => weights coordinate) point :=
  (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Coordinate (divisionShape shape) => ℝ)
    coordinate).analyticAt point

/-- The units of a block on rows that depend analytically on the weights do so too. -/
theorem analyticAt_unitsOn (activationBound : ℝ) (block : Layer (divisionShape shape).toShape)
    {rows : Weights (divisionShape shape) → Question → Row (divisionShape shape).toShape ℝ}
    {point : Weights (divisionShape shape)}
    (analytic : ∀ question channel, AnalyticAt ℝ (fun weights => rows weights question channel)
      point) (question : Question) (unit : Inner (divisionShape shape).toShape) :
    AnalyticAt ℝ (fun weights => unitsOn activationBound weights block (rows weights) question unit)
      point :=
  analyticAt_boundedSilu activationBound (analyticAt_dense
    (fun input output => analyticAt_weight (.up block input output) point) (analytic question) unit)

/-- So does the write of a block. -/
theorem analyticAt_blockWrite (activationBound : ℝ) (block : Layer (divisionShape shape).toShape)
    {rows : Weights (divisionShape shape) → Question → Row (divisionShape shape).toShape ℝ}
    {point : Weights (divisionShape shape)}
    (analytic : ∀ question channel, AnalyticAt ℝ (fun weights => rows weights question channel)
      point) (question : Question) (channel : Channel (divisionShape shape).toShape) :
    AnalyticAt ℝ (fun weights => written rowEps
      (unitsOn activationBound weights block (rows weights)) (downOf weights block) question
        channel) point :=
  analyticAt_rmsNorm rowEps_pos (fun channel => analyticAt_dense
    (fun input output => analyticAt_weight (.down block input output) point)
      (analyticAt_unitsOn activationBound block analytic question) channel) channel

/-- **The row of a question before each stage is an analytic function of the weights.** -/
theorem analyticAt_stageRow (activationBound : ℝ) (stage : ℕ) (question : Question)
    (channel : Channel (divisionShape shape).toShape) (point : Weights (divisionShape shape)) :
    AnalyticAt ℝ (fun weights => stageRow activationBound weights stage question channel)
      point := by
  induction stage generalizing question channel with
  | zero => exact analyticAt_attendedRow _ question channel point
  | succ stage previous =>
    by_cases inside : stage < shape.layers
    · simp only [stageRow_succ inside]
      exact (previous question channel).fun_add (analyticAt_const.fun_mul
        (analyticAt_blockWrite activationBound ⟨stage, inside⟩ previous question channel))
    · simp only [stageRow, dite_eq_right inside]
      exact previous question channel

/-- The loss after a write that depends analytically on the weights. -/
theorem continuous_crossEntropy_after (activationBound : ℝ) (stage : ℕ) (question : Question)
    {write : Weights (divisionShape shape) → Row (divisionShape shape).toShape ℝ}
    (analytic : ∀ channel point, AnalyticAt ℝ (fun weights => write weights channel) point) :
    Continuous fun weights : Weights (divisionShape shape) =>
      crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
        (stageRow activationBound weights stage question) (write weights))
          (residueToken (answer question)) := by
  refine continuous_iff_continuousAt.2 fun point => AnalyticAt.continuousAt (𝕜 := ℝ)
    (analyticAt_crossEntropy (fun token => ?_) _)
  exact Finset.analyticAt_fun_sum _ fun channel _ => ((analyticAt_stageRow activationBound stage
    question channel point).fun_add (analyticAt_const.fun_mul (analytic channel point))).fun_mul
      (analyticAt_tableRow (fun coordinate => analyticAt_weight coordinate point) token channel)

/-- **The states between two stages are a measurable set.** -/
theorem measurableSet_trainedUpTo (activationBound tolerance : ℝ) (stage : ℕ) :
    MeasurableSet {weights : Weights (divisionShape shape) |
      TrainedUpTo activationBound tolerance weights stage} := by
  have split : {weights : Weights (divisionShape shape) |
      TrainedUpTo activationBound tolerance weights stage} =
      {weights | ∀ block : Layer (divisionShape shape).toShape, 0 < block.val →
        ∀ input output, weights (.out block input output) = 0} ∩
      ({weights | ∀ block : Layer (divisionShape shape).toShape, stage ≤ block.val →
        ∀ input output, weights (.down block input output) = 0} ∩
      ({weights | ∀ reader, LinearIndependent ℝ (unitsOn activationBound weights reader
        (stageRow activationBound weights stage))} ∩
      {weights | ∀ block : Layer (divisionShape shape).toShape, block.val < stage →
        NearlyBest activationBound tolerance weights block})) :=
    Set.ext fun weights => ⟨fun ⟨⟨silent, still, independent⟩, nearly⟩ =>
      ⟨silent, still, independent, nearly⟩, fun ⟨silent, still, independent, nearly⟩ =>
        ⟨⟨silent, still, independent⟩, nearly⟩⟩
  rw [split]
  refine .inter ?_ (.inter ?_ (.inter ?_ ?_))
  · simp only [Set.ofPred_forall]
    exact .iInter fun block => .iInter fun _ => .iInter fun input => .iInter fun output =>
      (isClosed_eq (continuous_apply _) continuous_const).measurableSet
  · simp only [Set.ofPred_forall]
    exact .iInter fun block => .iInter fun _ => .iInter fun input => .iInter fun output =>
      (isClosed_eq (continuous_apply _) continuous_const).measurableSet
  · simp only [Set.ofPred_forall]
    refine .iInter fun reader => IsOpen.measurableSet ?_
    have continuous : Continuous fun weights : Weights (divisionShape shape) =>
        unitsOn activationBound weights reader (stageRow activationBound weights stage) :=
      continuous_pi fun question => continuous_pi fun unit =>
        continuous_iff_continuousAt.2 fun point => (analyticAt_unitsOn activationBound reader
          (fun question channel => analyticAt_stageRow activationBound stage question channel point)
            question unit).continuousAt
    exact isOpen_setOfPred_linearIndependent.preimage continuous
  · simp only [Set.ofPred_forall, NearlyBest]
    refine .iInter fun block => .iInter fun _ => (isClosed_iInter fun question =>
      isClosed_iInter fun write => isClosed_iInter fun _ => ?_).measurableSet
    have own := continuous_crossEntropy_after activationBound block.val question
      (write := fun weights => written rowEps (unitsOn activationBound weights block
        (stageRow activationBound weights block.val)) (downOf weights block) question)
      fun channel point => analyticAt_blockWrite activationBound block (fun other index =>
        analyticAt_stageRow activationBound block.val other index point) question channel
    have best := (continuous_crossEntropy_after activationBound block.val question
      (write := fun _ : Weights (divisionShape shape) => write) fun _ _ =>
        analyticAt_const).add (continuous_const (y := tolerance))
    exact isClosed_le own best

/-- **After the last stage the logits come from a row that nearly best writes have made.** -/
theorem TrainedUpTo.exists_writes (one_pass : shape.passes = 1) {activationBound tolerance : ℝ}
    {weights : Weights (divisionShape shape)}
    (trained : TrainedUpTo activationBound tolerance weights shape.layers) (question : Question) :
    ∃ writes : ℕ → Row (divisionShape shape).toShape ℝ,
      (∀ stage, stageRow activationBound weights (stage + 1) question =
        addScaled (divisionShape shape) (stageRow activationBound weights stage question)
          (writes stage)) ∧
      (∀ stage < (shape.layers : ℕ), ∀ write : Row (divisionShape shape).toShape ℝ,
        meanSquare write ≤ 1 →
        crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
            (stageRow activationBound weights stage question) (writes stage))
            (residueToken (answer question)) ≤
          crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
            (stageRow activationBound weights stage question) write)
            (residueToken (answer question)) + tolerance) ∧
      questionLogits activationBound weights question =
        tiedReadout (tableRow weights)
          (stageRow activationBound weights shape.layers question) := by
  refine ⟨fun stage => if inside : stage < shape.layers then
    written rowEps (unitsOn activationBound weights ⟨stage, inside⟩
      (stageRow activationBound weights stage)) (downOf weights ⟨stage, inside⟩) question
    else 0, fun stage => ?_, fun stage inside write write_le => ?_,
      questionLogits_eq one_pass trained.ready.silent question⟩
  · by_cases inside : stage < shape.layers
    · simp only [dite_eq_left inside, stageRow_succ inside]
      rfl
    · simp only [dite_eq_right inside, stageRow]
      funext channel
      simp [addScaled]
  · simp only [dite_eq_left inside]
    exact trained.nearly ⟨stage, inside⟩ inside question write write_le

/-! The witnesses, at the recorded shape. `TrainedUpTo.exists_writes` is applied to trained weights
in `JointBlocksAnswers.lean`. -/

example (unit : Inner (divisionShape trainedShape).toShape) :=
  analyticAt_unitsOn (shape := trainedShape) 6 1 (rows := fun _ _ _ => 1) (point := 0)
    (fun _ _ => analyticAt_const) ((0, 1), 0) unit

example := analyticAt_blockWrite (shape := trainedShape) 6 1 (rows := fun _ _ _ => 1) (point := 0)
  (fun _ _ => analyticAt_const) ((0, 1), 0) (0, 0, 0)

example := continuous_crossEntropy_after (shape := trainedShape) 6 2 ((0, 1), 0)
  (write := fun _ _ => 1) fun _ _ => analyticAt_const

end Transformer.CapriMilli.Wide
