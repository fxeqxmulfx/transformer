module

public import Transformer.CapriMilli.Wide.JointBlocksNear
public import Transformer.CapriMilli.Wide.JointBlocksTimetable
public import Transformer.CapriMilli.Wide.TrainingLaw
public import Transformer.CapriMilli.Wide.TrainingWidths

/-!
# A much wider Capri-Milli, all weights trained together: many blocks answer every question

**`released_training_answers`.** Capri-Milli v3 with one pass, any number of blocks, more than `97`
channels and at least one unit of the feed-forward layer for each of the `903264` questions
`q = (a / b + c) mod 97`. All numbers are drawn at once and nothing is ever frozen: at every step
all weights of the network train, by gradient descent on the loss of all weights (`releasedRun`).
There is one stage for each block, in which `Down` of this block moves at the full rate and every
other weight at any pace between `0` and `paceBound` times the rate, by any schedule. After the last
stage every question is answered right, for all draws outside of a set whose probability exceeds by
less than `chance` that of the tables for which nearly best writes are not enough (`EnoughStages`).

`JointBlocksWidths.lean` counts the blocks: with enough of them, and with `27` at the recorded `128`
channels, few tables are left out.

So the end-to-end theorem of `Main.lean` does not rest on the frozen weights. Unlike the theorems of
`JointRateOne.lean` for one rate from the first step on, which ask for a table of a variance below
`10⁻¹⁶ eps` and more than `10¹⁶` channels, it holds at the start and the number of channels of the
program.

What is chosen by hand and is not the recorded training (`experiments/capri_milli_v3`):

* `Out` of the blocks after the first and all `Down` are `0` at the beginning, and `Down` of a block
  takes its drawn value at the beginning of its stage. The program draws and uses all at once;
* the other weights are slow, by a factor `paceBound` that comes from continuity, depends on the
  timetable and is not computed. The program has one rate for all weights;
* the weight decay changes from stage to stage; it and the lengths of the stages are chosen before
  the draw, they exist and are not computed;
* `903264` units or more in place of `128`, and plain gradient descent on all questions in real
  arithmetic in place of AdamW on drawn batches of a part of them.

What the weights do after the last stage is the subject of `JointBlocksGood.lean`.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Layer)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- What the matrices `Down` do not change holds after every stage of the training block by block if
it holds at the beginning. -/
theorem frozenState_property {property : Weights (divisionShape shape) → Prop}
    (stays : ∀ weights block down, property weights → property (withDown weights block down))
    (activationBound : ℝ) (plan : Timetable) {draw : Weights (divisionShape shape)}
    (begins : property (silenced draw)) (stage : ℕ) :
    property (frozenState activationBound plan draw stage) := by
  induction stage with
  | zero => exact begins
  | succ stage previous =>
    by_cases inside : stage < shape.layers
    · rw [frozenState_succ _ _ _ inside]
      exact stays _ _ _ previous
    · rw [frozenState, releasedRun, dite_eq_right inside]
      exact previous

/-- **Nearly best writes of all blocks answer every question right**, if they are enough. -/
theorem TrainedUpTo.largestLogit (one_pass : shape.passes = 1) {activationBound : ℝ}
    {weights : Weights (divisionShape shape)} (trained : TrainedUpTo activationBound
      (1 / (4 * (shape.layers : ℕ))) weights shape.layers) (enough : EnoughStages weights)
    (question : Question) : LargestLogit activationBound weights question := by
  obtain ⟨writes, adds, near, logits⟩ := trained.exists_writes one_pass question
  intro other different
  rw [logits]
  exact enough question (fun stage => stageRow activationBound weights stage question) writes rfl
    adds near other different

/-- The weights that answer every question right are an open set. -/
theorem isOpen_largestLogit (activationBound : ℝ) :
    IsOpen {weights : Weights (divisionShape shape) |
      ∀ question, LargestLogit activationBound weights question} := by
  have logit (question : Question) (token : Capri.Token (divisionShape shape).toShape) :
      Continuous fun weights : Weights (divisionShape shape) =>
        questionLogits activationBound weights question token :=
    continuous_iff_continuousAt.2 fun point => (analyticAt_logits activationBound
      (fun coordinate => analyticAt_weight coordinate point) _ _ _).continuousAt
  simp only [LargestLogit, Set.ofPred_forall]
  exact isOpen_iInter_of_finite fun question => isOpen_iInter_of_finite fun token =>
    isOpen_iInter_of_finite fun _ => isOpen_lt (logit _ _) (logit _ _)

/-- **All weights trained at every step, many blocks: every question is answered right.** The head
of the file says what is chosen by hand. -/
theorem released_training_answers (one_pass : shape.passes = 1) (room : 97 < shape.width)
    (units : 903264 ≤ shape.projectedWidth) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) :
    ∃ rateBound > (0 : ℝ), ∀ rate, 0 < rate → rate < rateBound →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      ∀ chance : ENNReal, 0 < chance →
      ∃ decay : ℕ → ℝ, (∀ stage, 0 < decay stage) ∧ ∃ steps : ℕ → ℕ, ∃ paceBound > (0 : ℝ),
      initialLaw decays variance (undecayedStart (divisionShape shape)) {draw |
          ∀ pace, SlowOthers paceBound pace → ∀ question, LargestLogit activationBound
            (releasedRun activationBound ⟨rate, decay, steps⟩ pace draw shape.layers) question}ᶜ ≤
        initialLaw decays variance (undecayedStart (divisionShape shape))
          {draw | ¬ EnoughStages (silenced draw)} + chance := by
  obtain ⟨rateBound, rateBound_pos, rates⟩ := exists_timetable one_pass room units bound_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt variance variance_pos chance
    chance_pos => ?_⟩
  have layers_pos : (0 : ℝ) < (shape.layers : ℕ) := by exact_mod_cast shape.layers.pos
  obtain ⟨decay, decay_pos, steps, trained⟩ := rates rate rate_pos rate_lt
    (1 / (4 * (shape.layers : ℕ))) (by positivity) variance variance_pos chance chance_pos
      shape.layers le_rfl
  set law := initialLaw decays variance (undecayedStart (divisionShape shape)) with law_eq
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  obtain ⟨paceBound, paceBound_pos, -, slow⟩ := exists_paceBound activationBound
    ⟨rate, decay, steps⟩ shape.layers (isOpen_largestLogit (shape := shape) activationBound)
    (law := law) (chance := law {draw | ¬ EnoughStages (silenced draw)} + chance) (by
      refine lt_of_le_of_lt ((measure_mono fun draw wrong => ?_).trans (measure_union_le _ _))
        (ENNReal.add_lt_add_left (measure_ne_top _ _) trained)
      by_contra outside
      simp only [Set.mem_union, not_or, Set.mem_ofPred_eq, Set.mem_compl_iff, not_not] at outside
      exact wrong (outside.2.largestLogit one_pass (frozenState_property (fun _ _ _ => id)
        activationBound _ outside.1 _)))
  exact ⟨decay, decay_pos, steps, paceBound, paceBound_pos, slow.le⟩

/-! The witnesses: the recorded shape with one unit for each question, and for the nearly best
writes `27` blocks and the variances of the program. -/

example := frozenState_property (shape := wideRecordedShape)
  (property := fun weights => weights (.table 0 (0, 0, 0)) = 0) (fun _ _ _ still => still) 6
    ⟨1, 1, 1⟩ (draw := 0) rfl 3

example : ∃ weights : Weights (divisionShape wideShape),
    ∀ question, LargestLogit 6 weights question := by
  have units : 0 < wideShape.projectedWidth := show 0 < 903264 by norm_num
  obtain ⟨rateBound, rateBound_pos, rates⟩ := exists_timetable (shape := wideShape) rfl (by decide)
    le_rfl (activationBound := 6) (by norm_num)
  obtain ⟨decay, -, steps, trained⟩ := rates _ (half_pos rateBound_pos)
    (half_lt_self rateBound_pos) (1 / (4 * (27 : ℕ))) (by positivity) (programVariance _)
      (fun coordinate _ => programVariance_pos units coordinate) (1 / 900)
        (by simp) 27 le_rfl
  have := isProbabilityMeasure_initialLaw decays (programVariance (divisionShape wideShape))
    (undecayedStart (divisionShape wideShape))
  have few := twenty_seven_enoughStages (shape := wideShape) rfl rfl le_rfl
    (variance := programVariance _) (fun _ _ => rfl) (undecayedStart _)
  by_contra none
  have all := (measure_mono (μ := initialLaw decays (programVariance (divisionShape wideShape))
    (undecayedStart (divisionShape wideShape))) fun draw (_ : draw ∈ Set.univ) => ?_).trans
      ((measure_union_le _ _).trans (add_le_add trained.le few))
  · rw [measure_univ, ← ENNReal.add_div] at all
    exact absurd all (not_le.2 (ENNReal.div_lt_of_lt_mul (by norm_num)))
  · by_contra outside
    simp only [Set.mem_union, not_or, Set.mem_ofPred_eq, Set.mem_compl_iff, not_not] at outside
    exact none ⟨_, outside.1.largestLogit rfl (frozenState_property (fun _ _ _ => id) 6 _
      outside.2 _)⟩

example := released_training_answers (shape := wideRecordedShape) rfl (by decide) le_rfl
  (activationBound := 6) (by norm_num)

end Transformer.CapriMilli.Wide
