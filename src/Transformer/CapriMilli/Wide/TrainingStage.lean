module

public import Transformer.CapriMilli.Wide.FeaturesReady
public import Transformer.CapriMilli.Wide.Stage
public import Transformer.CapriMilli.Wide.StageNetwork
public import Transformer.CapriMilli.Wide.Training

/-!
# A much wider Capri-Milli: one stage of the training in the network

Target T9, one stage of the training of `Training.lean`, in the network of
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, with one pass. The parts are

* `stageLoss_eq_meanLoss` (T9a): the loss of the network as a function of `Down` of the block is the
  loss `stageLoss` on the units of the block, for the rows that enter it;
* `stage_nearly_best` (T9b): gradient descent on `stageLoss` converges from almost every start, and
  from some step on every write is nearly the best;
* `ae_stageReady_after` (T9a): after any number of steps the network is ready for the next stage. In
  particular the rows of different questions are still different (`StageReady.rows_different`).

`exists_rate_stage` joins them. The bound of the rate depends on the shape and on the bound of the
activation only, so it is known before any weight is drawn. The bound of the weight decay depends on
the network before the stage. `NearlyBest` is the property of a trained block that the last part of
the proof needs, and the training of the later blocks does not change it
(`NearlyBest.withDown_later`).
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer card_question)
open Transformer.Grokking.Protocol.AdamConvergence (isProbabilityMeasure_initialLaw undecayedStart)
open Transformer.Landscape.Neural (crossEntropy meanSquare rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The write of a block gives every question a loss within `tolerance` of the least one that any
write of mean square at most `1` can give it, for the row that enters the block. -/
def NearlyBest (activationBound tolerance : ℝ) (weights : Weights (divisionShape shape))
    (block : Layer (divisionShape shape).toShape) : Prop :=
  ∀ question, ∀ write : Row (divisionShape shape).toShape ℝ, meanSquare write ≤ 1 →
    crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
        (stageRow activationBound weights block.val question)
        (written rowEps (unitsOn activationBound weights block
          (stageRow activationBound weights block.val)) (downOf weights block) question))
        (residueToken (answer question)) ≤
      crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
        (stageRow activationBound weights block.val question) write)
        (residueToken (answer question)) + tolerance

/-- The training of a later block leaves the write of a block as it is. -/
theorem NearlyBest.withDown_later {activationBound tolerance : ℝ}
    {weights : Weights (divisionShape shape)} {block later : Layer (divisionShape shape).toShape}
    (nearly : NearlyBest activationBound tolerance weights block) (order : block < later)
    (down : DownMatrix shape) :
    NearlyBest activationBound tolerance (withDown weights later down) block := by
  have unchanged : downOf (withDown weights later down) block = downOf weights block := by
    simp only [downOf, withDown, ite_eq_right order.ne]
  intro question write write_le
  rw [stageRow_withDown down order.le, unchanged]
  exact nearly question write write_le

/-- The write of the block that was trained last. -/
theorem nearlyBest_withDown {activationBound tolerance : ℝ}
    {weights : Weights (divisionShape shape)} {block : Layer (divisionShape shape).toShape}
    {down : DownMatrix shape}
    (best : ∀ question, ∀ write : Row (divisionShape shape).toShape ℝ, meanSquare write ≤ 1 →
      crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
          (stageRow activationBound weights block.val question)
          (written rowEps (unitsOn activationBound weights block
            (stageRow activationBound weights block.val)) down question))
          (residueToken (answer question)) ≤
        crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
          (stageRow activationBound weights block.val question) write)
          (residueToken (answer question)) + tolerance) :
    NearlyBest activationBound tolerance (withDown weights block down) block := by
  have replaced : downOf (withDown weights block down) block = down := by
    ext entry
    simp [downOf, withDown]
  intro question write write_le
  rw [stageRow_withDown down le_rfl, replaced]
  exact best question write write_le

/-- **One stage of the network.** One pass, more channels than the `97` classes. Below a rate that
depends on the shape and the bound of the activation only: if the network is ready for the stage of
`block`, then for every small weight decay and almost every start of its `Down`, gradient descent on
the loss of the network converges, and at every late enough stop the network is ready for the next
stage and the write of the block is within `tolerance` of the best for every question. -/
theorem exists_rate_stage (one_pass : shape.passes = 1) (room : 97 < shape.width)
    {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    ∃ rateBound > (0 : ℝ), ∀ (weights : Weights (divisionShape shape))
      (block : Layer (divisionShape shape).toShape), StageReady activationBound weights block.val →
      ∀ tolerance > (0 : ℝ), ∃ decayBound > (0 : ℝ), ∀ decay, 0 < decay → decay < decayBound →
      ∀ rate, 0 < rate → rate < rateBound → ∀ᵐ start : DownMatrix shape,
        (∃ limit, Tendsto (trainedDown activationBound decay rate weights block start) atTop
          (𝓝 limit)) ∧
        ∀ᶠ stop in atTop,
          let after := withDown weights block
            (trainedDown activationBound decay rate weights block start stop)
          StageReady activationBound after (block.val + 1) ∧
            NearlyBest activationBound tolerance after block := by
  obtain ⟨rateBound, rateBound_pos, nearly⟩ := stage_nearly_best (question := Question)
    (unit := Inner (divisionShape shape).toShape) (channel := Channel (divisionShape shape).toShape)
    (category := Token (divisionShape shape).toShape)
    (by rw [card_channel, Fintype.card_fin]; exact room) rowEps_pos
    (writeScale (divisionShape shape)) activationBound
    √(Fintype.card (Channel (divisionShape shape).toShape))
  refine ⟨min rateBound 1, lt_min rateBound_pos one_pos, fun weights block ready tolerance
    tolerance_pos => ?_⟩
  obtain ⟨decayBound, decayBound_pos, reaches⟩ := nearly
    (unitsOn activationBound weights block (stageRow activationBound weights block.val))
    (tableRow weights) (ready.independent block)
    (fun _ _ => (abs_boundedSilu_lt bound_pos _).le) (abs_tableRow_le weights) tolerance
    tolerance_pos
  refine ⟨min decayBound 1, lt_min decayBound_pos one_pos, fun decay decay_pos decay_lt rate
    rate_pos rate_lt => ?_⟩
  have regular : rate * decay ≠ 1 := ((mul_lt_mul'' (rate_lt.trans_le (min_le_right _ _))
    (decay_lt.trans_le (min_le_right _ _)) rate_pos.le decay_pos.le).trans_eq (one_mul 1)).ne
  have same : networkStageLoss activationBound decay weights block = _ :=
    (stageLoss_eq_meanLoss one_pass ready block.isLt decay).symm
  filter_upwards [reaches decay decay_pos (decay_lt.trans_le (min_le_left _ _))
      (stageRow activationBound weights block.val)
      (fun question => residueToken (answer question)) rate rate_pos
      (rate_lt.trans_le (min_le_left _ _)),
    ae_stageReady_after ready block.isLt regular] with start found keeps
  have run : trainedDown activationBound decay rate weights block start =
      stageRun rowEps (writeScale (divisionShape shape)) decay rate
        (unitsOn activationBound weights block (stageRow activationBound weights block.val))
        (stageRow activationBound weights block.val) (tableRow weights)
        (fun question => residueToken (answer question)) start := by
    funext step
    rw [trainedDown, same]
    rfl
  rw [run]
  exact ⟨found.1, found.2.mono fun stop best => ⟨keeps stop, nearlyBest_withDown best⟩⟩

/-! The witnesses: the recorded shape, where zero weights give every class the score `0` after
every write, and the same shape with one unit for each question in place of `128`, with weights that
are ready for the first stage because almost all starts are. -/

private theorem zero_scores (base write : Row (divisionShape trainedShape).toShape ℝ) :
    scoresAfter (writeScale (divisionShape trainedShape)) (tableRow 0) base write = 0 := by
  funext category
  simp [scoresAfter, tableRow, rmsNorm]

private theorem zero_nearlyBest : NearlyBest (shape := trainedShape) 6 1 0 0 := fun _ _ _ => by
  rw [zero_scores, zero_scores]
  exact le_add_of_nonneg_right zero_le_one

example := zero_nearlyBest.withDown_later (later := 1) (by decide) 0

example := nearlyBest_withDown (shape := trainedShape) (activationBound := 6) (tolerance := 1)
  (weights := 0) (block := 0) (down := 0) fun _ _ _ => by
    rw [zero_scores, zero_scores]
    exact le_add_of_nonneg_right zero_le_one

private abbrev wideUnits : Shape := ⟨⟨97, 4, 16, 4, 3, some 903264⟩, 1⟩

example : ∃ weights : Weights (divisionShape wideUnits), ∃ decay > (0 : ℝ), ∃ rate > (0 : ℝ),
    ∀ᵐ start, ∀ᶠ stop in atTop,
      NearlyBest 6 1 (withDown weights 0 (trainedDown 6 decay rate weights 0 start stop)) 0 := by
  have := isProbabilityMeasure_initialLaw decays 1 (undecayedStart (divisionShape wideUnits))
  obtain ⟨start, ready⟩ := (ae_stageReady_silenced (shape := wideUnits) card_question.le
    (activationBound := 6) (by norm_num) (variance := 1) fun _ _ => one_pos).exists
  obtain ⟨rateBound, rateBound_pos, stage⟩ := exists_rate_stage (shape := wideUnits) rfl
    (by decide) (activationBound := 6) (by norm_num)
  obtain ⟨decayBound, decayBound_pos, reaches⟩ := stage _ 0 ready 1 one_pos
  exact ⟨_, _, half_pos decayBound_pos, _, half_pos rateBound_pos,
    (reaches _ (half_pos decayBound_pos) (half_lt_self decayBound_pos) _ (half_pos rateBound_pos)
      (half_lt_self rateBound_pos)).mono fun _ found => found.2.mono fun _ => And.right⟩

end Transformer.CapriMilli.Wide
