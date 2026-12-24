module

public import Transformer.CapriMilli.Wide.Features
public import Transformer.CapriMilli.Wide.FeaturesLater
public import Transformer.CapriMilli.Wide.FeaturesNetwork

/-!
# The network is ready for every stage of a training block by block

Part of target T9a. Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and
`train_division`, one pass, on `q = (a / b + c) mod 97`; the training in stages is chosen here and
is not the recorded one. The weights are ready for a stage (`StageReady`) when only the first block
has attention, the matrices `Down` of this block and of the later ones are zero, and the units of
every block are linearly independent over the `903264` questions on the row that the network has
now. Then:

* almost every start of the program's initialization, with `Out` of the later blocks and all `Down`
  set to zero, is ready for the first stage (`ae_stageReady_silenced`);
* the rows that the network has before a stage are different for all questions, and none is zero
  (`StageReady.rows_different`);
* the loss that the stage trains is the mean cross-entropy of the whole network over all questions,
  plus the weight decay on `Down` (`stageLoss_eq_meanLoss`);
* if the weights are ready for a stage, then for almost every start of its `Down` they are ready for
  the next one after any number of steps of gradient descent, at any rate with `rate · decay ≠ 1`
  (`ae_stageReady_after`).

So the hypothesis of a stage, independent features, fails only on null sets. The statements are
nested: for almost every start of the weights, and then at each stage for almost every start of its
`Down` in the sense of Lebesgue measure, with everything before it fixed. Nothing here is about one
law of the starts of all stages; that is `JointBlocksTimetable.lean`. That a stage ends near its
best write, and that enough stages give right answers, are targets T9b and T9c.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open MeasureTheory
open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)
open Transformer.Landscape.Neural (dense)

variable {shape : Shape} {activationBound : ℝ} {weights : Weights (divisionShape shape)}

/-- The state of the weights before the stage of block `stage`. -/
structure StageReady (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (stage : ℕ) : Prop where
  /-- Only the first block has attention. -/
  silent : ∀ block : Layer (divisionShape shape).toShape, 0 < block.val →
    ∀ input output, weights (.out block input output) = 0
  /-- This block and the later ones write nothing yet. -/
  still : ∀ block : Layer (divisionShape shape).toShape, stage ≤ block.val →
    ∀ input output, weights (.down block input output) = 0
  /-- The units of every block tell the questions apart on the row that the network has now. -/
  independent : ∀ reader, LinearIndependent ℝ
    (unitsOn activationBound weights reader (stageRow activationBound weights stage))

/-- The weights with `Out` of the blocks after the first and `Down` of all blocks set to zero. -/
def silenced (weights : Weights shape) : Weights shape
  | .out block input output => if block.val = 0 then weights (.out block input output) else 0
  | .down _ _ _ => 0
  | other => weights other

/-- **Almost every start is ready for the first stage.** -/
theorem ae_stageReady_silenced (units : Fintype.card Question ≤ shape.projectedWidth)
    (bound_pos : 0 < activationBound) {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∀ᵐ start ∂initialLaw decays variance (undecayedStart (divisionShape shape)),
      StageReady activationBound (silenced start) 0 := by
  filter_upwards [ae_linearIndependent_units_reader units bound_pos variance_pos] with start apart
  refine ⟨fun block later input output => ite_eq_right later.ne', fun _ _ _ _ => rfl,
    fun reader => ?_⟩
  exact apart ⟨0, shape.layers.pos⟩ reader

/-- Before every stage the rows of all questions are different, and none is zero. -/
theorem StageReady.rows_different {stage : ℕ} (ready : StageReady activationBound weights stage) :
    Function.Injective (stageRow activationBound weights stage) ∧
      ∀ question, stageRow activationBound weights stage question ≠ 0 := by
  have apart := ready.independent ⟨0, shape.layers.pos⟩
  refine ⟨fun first second same => apart.injective ?_, fun question zero =>
    apart.ne_zero question ?_⟩
  · funext unit
    rw [unitsOn, same, unitsOn]
  · funext unit
    simp [unitsOn, zero, dense, boundedSilu]

/-- The row after a stage, when `Down` of its block is replaced. -/
theorem stageRow_succ_withDown {stage : ℕ} (inside : stage < shape.layers)
    (down : EuclideanSpace ℝ (Inner (divisionShape shape).toShape ×
      Channel (divisionShape shape).toShape)) :
    stageRow activationBound (withDown weights ⟨stage, inside⟩ down) (stage + 1) =
      rowAfterStage rowEps (writeScale (divisionShape shape))
        (unitsOn activationBound weights ⟨stage, inside⟩ (stageRow activationBound weights stage))
        (stageRow activationBound weights stage) down := by
  have replaced : downOf (withDown weights ⟨stage, inside⟩ down) ⟨stage, inside⟩ = down := by
    ext entry
    simp [downOf, withDown]
  rw [stageRow_succ inside, stageRow_withDown down le_rfl, replaced]
  rfl

/-- **The loss of a stage is the loss of the network**: the mean cross-entropy of its logits over
all questions as a function of `Down` of one block, plus the weight decay on it. -/
theorem stageLoss_eq_meanLoss (one_pass : shape.passes = 1) {stage : ℕ}
    (ready : StageReady activationBound weights stage) (inside : stage < shape.layers)
    (decay : ℝ) :
    stageLoss rowEps (writeScale (divisionShape shape)) decay
        (unitsOn activationBound weights ⟨stage, inside⟩ (stageRow activationBound weights stage))
        (stageRow activationBound weights stage) (tableRow weights)
        (fun question => residueToken (answer question)) =
      fun down => meanLoss activationBound Finset.univ
        (WithLp.toLp 2 (withDown weights ⟨stage, inside⟩ down)) + decay / 2 * ‖down‖ ^ 2 := by
  funext down
  have last : stageRow activationBound (withDown weights ⟨stage, inside⟩ down) shape.layers =
      stageRow activationBound (withDown weights ⟨stage, inside⟩ down) (stage + 1) :=
    stageRow_of_still inside fun block later input output => by
      have other : block ≠ ⟨stage, inside⟩ := fun same =>
        (Nat.lt_of_succ_le later).ne' (congrArg Fin.val same)
      simpa only [withDown, ite_eq_right other] using
        ready.still block (Nat.le_of_succ_le later) input output
  have logits_eq : questionLogits activationBound (withDown weights ⟨stage, inside⟩ down) =
      fun question => scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
        (stageRow activationBound weights stage question)
        (written rowEps (unitsOn activationBound weights ⟨stage, inside⟩
          (stageRow activationBound weights stage)) down question) := by
    funext question
    rw [questionLogits_eq one_pass (weights := withDown weights ⟨stage, inside⟩ down)
      ready.silent, last, stageRow_succ_withDown]
    rfl
  rw [stageLoss, meanLoss, logits_eq]

/-- **Every stage leaves the network ready for the next one.** For almost every start of `Down`,
after any number of steps of gradient descent on the loss of the stage. -/
theorem ae_stageReady_after {stage : ℕ} (ready : StageReady activationBound weights stage)
    (inside : stage < shape.layers) {rate decay : ℝ} (regular : rate * decay ≠ 1) :
    ∀ᵐ start : EuclideanSpace ℝ (Inner (divisionShape shape).toShape ×
      Channel (divisionShape shape).toShape), ∀ step,
      StageReady activationBound (withDown weights ⟨stage, inside⟩
        (stageRun rowEps (writeScale (divisionShape shape)) decay rate
          (unitsOn activationBound weights ⟨stage, inside⟩ (stageRow activationBound weights stage))
          (stageRow activationBound weights stage) (tableRow weights)
          (fun question => residueToken (answer question)) start step)) (stage + 1) := by
  have : Nonempty (Channel (divisionShape shape).toShape) := ⟨probeChannels _ 0⟩
  filter_upwards [ae_run_independent rowEps_pos activationBound
    (scale := writeScale (divisionShape shape))
    (features := unitsOn activationBound weights ⟨stage, inside⟩
      (stageRow activationBound weights stage))
    (up := fun (reader : Layer (divisionShape shape).toShape) input output =>
      weights (.up reader input output)) ready.independent (tableRow weights)
    (fun question => residueToken (answer question)) regular] with start apart step
  refine ⟨ready.silent, fun block later input output => ?_, fun reader => ?_⟩
  · have other : block ≠ ⟨stage, inside⟩ := fun same =>
      (Nat.lt_of_succ_le later).ne' (congrArg Fin.val same)
    simpa only [withDown, ite_eq_right other] using
      ready.still block (Nat.le_of_succ_le later) input output
  · rw [stageRow_succ_withDown]
    exact apart step reader

/-! The witnesses: the recorded shape with one unit for each question in place of `128`, and
weights that are ready for the first stage because almost all starts are. -/

private abbrev oneUnitEach : Shape := ⟨⟨97, 4, 16, 4, 3, some 903264⟩, 1⟩

example := ae_stageReady_silenced (shape := oneUnitEach)
  Transformer.Grokking.FlatSpectrum.DivisionSum.card_question.le (activationBound := 6)
  (by norm_num) (variance := 1) fun _ _ => one_pos

private theorem exists_ready :
    ∃ weights : Weights (divisionShape oneUnitEach), StageReady 6 weights 0 := by
  have probability := isProbabilityMeasure_initialLaw decays 1
    (undecayedStart (divisionShape oneUnitEach))
  obtain ⟨start, ready⟩ := (ae_stageReady_silenced (shape := oneUnitEach)
    Transformer.Grokking.FlatSpectrum.DivisionSum.card_question.le (activationBound := 6)
    (by norm_num) (variance := 1) fun _ _ => one_pos).exists
  exact ⟨_, ready⟩

example := exists_ready.choose_spec.rows_different

example := stageRow_succ_withDown (shape := oneUnitEach) (activationBound := 6) (weights := 0)
  (stage := 0) (by decide) 0

example := stageLoss_eq_meanLoss (shape := oneUnitEach) rfl exists_ready.choose_spec (by decide)
  (1 / 100)

example := ae_stageReady_after exists_ready.choose_spec (by decide) (rate := 1 / 1000)
  (decay := 1 / 100) (by norm_num)

end Transformer.CapriMilli.Wide
