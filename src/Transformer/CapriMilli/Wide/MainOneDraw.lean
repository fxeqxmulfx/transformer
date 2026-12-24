module

public import Transformer.CapriMilli.Wide.JointBlocksWidths

/-!
# A much wider Capri-Milli, trained block by block: one probability for everything that is drawn

`training_answers_every_question` (`Main.lean`) speaks of the starts of the matrices `Down` stage by
stage: for almost every one at each stage, with the weight decay and the length of a stage chosen
after the earlier stages. Here is the same training of target T9 with the other order of the
choices, for Capri-Milli v3 (`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, one
pass, real arithmetic) on `q = (a / b + c) mod 97`:

1. the rate, and then a weight decay and a number of steps for each stage, are fixed first;
2. then all numbers of the network are drawn at once, the starts of all matrices `Down` with them,
   from the law of the program's start;
3. then the training runs without any further choice (`frozenState`). `Out` of the blocks after the
   first and all `Down` are set to `0`. In the stage of a block its `Down` takes the drawn value and
   makes the fixed number of steps of gradient descent on the loss of the whole network over all
   questions, and everything else is frozen (`frozenState_succ`).

At the end all `903264` questions are answered right, with one probability over the whole draw that
is as near to `1` as one likes if there are enough blocks (`one_draw_training_answers`), and at
least `449 / 450` with `27` blocks and `128` channels (`twenty_seven_blocks_one_draw_answers`).

What this form loses against `Main.lean`: the weight decays and the numbers of steps are some that
work, where there every small weight decay and every late enough stop does. They depend on the
shape, the rate, the bound of the activation and the variances, exist and are not computed.

What is chosen by hand and what is not claimed is the same as in `Main.lean`: at least one unit for
each question in place of `128` units, many blocks in place of `4`, one matrix at a time, and
full-batch gradient descent with weight decay in place of AdamW on minibatches. Nothing is said
about unseen questions.

Both theorems are cases of those of `JointBlocksWidths.lean`, in which the other weights may move
slowly: here they have the pace `0`.
-/

@[expose] public section

open MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- Weights that do not move at all are slow. -/
theorem slowOthers_stagePace {paceBound : ℝ} (nonneg : 0 ≤ paceBound) :
    SlowOthers (shape := shape) paceBound fun stage _ => stagePace stage where
  own _ _ _ _ := ite_eq_left rfl
  slow stage _ coordinate other := by
    have still : stagePace stage coordinate = 0 := by
      cases coordinate with
      | down block input output => exact ite_eq_right (other block input output rfl)
      | _ => rfl
    rw [still]
    exact ⟨le_rfl, nonneg⟩

/-- What fails with at most the probability `1 - probability` holds with at least `probability`. -/
theorem le_measure_of_compl_le {point : Type*} [MeasurableSpace point] {law : Measure point}
    [IsProbabilityMeasure law] {property : point → Prop} {probability : ENNReal}
    (at_most : probability ≤ 1) (fails : law {start | property start}ᶜ ≤ 1 - probability) :
    probability ≤ law {start | property start} :=
  let ⟨_, _, likely, all⟩ := exists_measurable_starts at_most fails
  likely.trans (measure_mono all)

/-- **A much wider Capri-Milli v3, trained block by block, learns the whole table of
`(a / b + c) mod 97` from one draw of all its numbers, with probability as close to `1` as one
likes.**

For every `probability < 1` there is a number of blocks `least` such that the following holds for
every network with one pass, at least `least` blocks, more than `97` channels and at least `903264`
feed-forward units, and for every bound of the activation. For every rate below some bound, and for
the variance `1 / width` of the table and any positive variances of the matrices, there are a
positive weight decay and a number of steps for each stage with this property: draw all numbers of
the network from the law of the program's start, and train the blocks one after another with these
numbers (`frozenState`). Then with at least the given `probability` the network that was trained
gives the right class the strictly largest logit at all questions.

The head of the file says what is chosen by hand and what is not claimed. -/
theorem one_draw_training_answers {probability : ENNReal} (below : probability < 1) :
    ∃ least : ℕ, ∀ shape : Shape, shape.passes = 1 → least ≤ shape.layers → 97 < shape.width →
      903264 ≤ shape.projectedWidth → ∀ activationBound > (0 : ℝ), ∃ rateBound > (0 : ℝ),
      ∀ rate, 0 < rate → rate < rateBound → ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, variance (.table token channel) = 1 / shape.width) →
      ∃ decay : ℕ → ℝ, (∀ stage, 0 < decay stage) ∧ ∃ steps : ℕ → ℕ,
        probability ≤ initialLaw decays variance (undecayedStart (divisionShape shape)) {draw |
          ∀ question, LargestLogit activationBound
            (frozenState activationBound ⟨rate, decay, steps⟩ draw shape.layers) question} := by
  obtain ⟨least, answers⟩ := all_weights_training_answers (tsub_pos_of_lt below)
  refine ⟨least, fun shape one_pass many room units activationBound bound_pos => ?_⟩
  obtain ⟨rateBound, rateBound_pos, rates⟩ :=
    answers shape one_pass many room units activationBound bound_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt variance variance_pos table => ?_⟩
  obtain ⟨decay, decay_pos, steps, paceBound, paceBound_pos, most⟩ :=
    rates rate rate_pos rate_lt variance variance_pos table
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  exact ⟨decay, decay_pos, steps, le_measure_of_compl_le below.le ((measure_mono fun draw =>
    mt fun right => right _ (slowOthers_stagePace paceBound_pos.le)).trans most)⟩

/-- **`27` blocks at `128` channels**, with one probability for everything that is drawn: at least
`449 / 450`. The recorded runs have the same `128` channels, `4` blocks and `128` units in place of
`903264`. -/
theorem twenty_seven_blocks_one_draw_answers (width : shape.width = 128)
    (one_pass : shape.passes = 1) (many : 27 ≤ (shape.layers : ℕ))
    (units : 903264 ≤ shape.projectedWidth) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) :
    ∃ rateBound > (0 : ℝ), ∀ rate, 0 < rate → rate < rateBound →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, variance (.table token channel) = 1 / 128) →
      ∃ decay : ℕ → ℝ, (∀ stage, 0 < decay stage) ∧ ∃ steps : ℕ → ℕ,
        449 / 450 ≤ initialLaw decays variance (undecayedStart (divisionShape shape)) {draw |
          ∀ question, LargestLogit activationBound
            (frozenState activationBound ⟨rate, decay, steps⟩ draw shape.layers) question} := by
  obtain ⟨rateBound, rateBound_pos, rates⟩ :=
    twenty_seven_blocks_released_answers width one_pass many units bound_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt variance variance_pos table => ?_⟩
  obtain ⟨decay, decay_pos, steps, paceBound, paceBound_pos, most⟩ :=
    rates rate rate_pos rate_lt variance variance_pos table
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  have split : (1 : ENNReal) - 449 / 450 = 1 / 450 := by
    rw [ENNReal.sub_eq_of_eq_add (by finiteness)]
    rw [← ENNReal.add_div]
    norm_num
    exact (ENNReal.div_self (by norm_num) (by norm_num)).symm
  refine ⟨decay, decay_pos, steps,
    le_measure_of_compl_le (ENNReal.div_le_of_le_mul (by norm_num)) ?_⟩
  rw [split]
  exact (measure_mono fun draw =>
    mt fun right => right _ (slowOthers_stagePace paceBound_pos.le)).trans most

/-! The witnesses: `4` heads of `16` bands, one unit for each question, the bound `6` of the
activation and the law of the program for all numbers. -/

example := slowOthers_stagePace (shape := trainedShape) (paceBound := 0) le_rfl

example := le_measure_of_compl_le (law := Measure.dirac (0 : ℝ)) (property := fun _ => True)
  (probability := 1) le_rfl (by simp)

/-- One pass, `4` heads of `16` bands, one unit for each question, any number of blocks. -/
private abbrev withBlocks (blocks : ℕ+) : Shape := ⟨⟨97, 4, 16, blocks, 3, some 903264⟩, 1⟩

example : ∃ blocks : ℕ+, ∃ plan : Timetable,
    99 / 100 ≤ initialLaw decays (programVariance (divisionShape (withBlocks blocks)))
      (undecayedStart (divisionShape (withBlocks blocks))) {draw | ∀ question, LargestLogit 6
        (frozenState (shape := withBlocks blocks) 6 plan draw blocks) question} := by
  obtain ⟨least, answers⟩ := one_draw_training_answers
    (probability := 99 / 100) (ENNReal.div_lt_of_lt_mul (by norm_num))
  have units : 0 < (withBlocks least.succPNat).projectedWidth := show 0 < 903264 by norm_num
  obtain ⟨rateBound, rateBound_pos, rates⟩ := answers (withBlocks least.succPNat) rfl
    (Nat.le_succ least) (show 97 < 128 by norm_num) (show 903264 ≤ 903264 from le_rfl) 6
    (by norm_num)
  obtain ⟨decay, -, steps, likely⟩ := rates _ (half_pos rateBound_pos)
    (half_lt_self rateBound_pos) (programVariance _)
    (fun coordinate _ => programVariance_pos units coordinate) fun _ _ => rfl
  exact ⟨_, _, likely⟩

example : ∃ plan : Timetable,
    449 / 450 ≤ initialLaw decays (programVariance (divisionShape wideShape))
      (undecayedStart (divisionShape wideShape)) {draw | ∀ question, LargestLogit 6
        (frozenState (shape := wideShape) 6 plan draw 27) question} := by
  have units : 0 < wideShape.projectedWidth := show 0 < 903264 by norm_num
  obtain ⟨rateBound, rateBound_pos, rates⟩ := twenty_seven_blocks_one_draw_answers
    (shape := wideShape) rfl rfl le_rfl le_rfl (activationBound := 6) (by norm_num)
  obtain ⟨decay, -, steps, likely⟩ := rates _ (half_pos rateBound_pos)
    (half_lt_self rateBound_pos) (programVariance _)
    (fun coordinate _ => programVariance_pos units coordinate) fun _ _ => rfl
  exact ⟨_, likely⟩

end Transformer.CapriMilli.Wide
