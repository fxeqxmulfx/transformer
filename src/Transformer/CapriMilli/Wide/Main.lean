module

public import Transformer.CapriMilli.Wide.TrainingLaw
public import Transformer.CapriMilli.Wide.TrainingWidths

/-!
# A much wider Capri-Milli, trained block by block, answers every question

Target T9. The network is Capri-Milli v3 of `experiments/capri_milli_v3/capri_milli_v3.cu`,
`struct Reference`, with one pass and in real arithmetic, on the task `q = (a / b + c) mod 97`, with
the `97` classes of `train_division` there. Its forward pass is the one of `V3.Defs`, unchanged.
The main theorem is
`training_answers_every_question`; `twenty_seven_blocks_training_answers` is the case of `128`
channels with numbers.

**What is random.** All numbers of the network are drawn at once as in `initial` of
`experiments/capri_milli_v2/capri_milli_v2.cu`: independent centered Gaussians for the table and all
matrices, with the variance `1 / width` for the table and any positive variances for the rest,
offsets `0` and gains `1`. Later each block draws a start for its matrix `Down`, from any law
without a singular part, for example independent Gaussians (`programDownLaw`).

**What is set to zero by hand.** `Out` of every block after the first, for good, and `Down` of every
block until its stage (`silenced`). So only the first block has attention, and every later block is
the identity before its stage (`visit_of_still`). The first block adds its attention write from the
beginning.

**What is trained, and in which order.** Only the matrices `Down`, one block after another from the
first to the last. The stage of a block is gradient descent on the mean cross-entropy of the whole
network over all `903264` questions plus a weight decay on this `Down`. It converges, may stop at
any late enough step, and then this `Down` is frozen (`StagesAnswer`).

**What stays as it was drawn.** The table, the queries, keys and values, `Up` of every block and
`Out` of the first one.

**What this is not.**

* It is learning of the full table. There is at least one feed-forward unit for each question, so
  each question may get its own unit, and every question is in the training set. Nothing is said
  about unseen questions, and nothing about a method such as adding angles.
* The width is far from the recorded network: `903264` units and more against `128`, and `4` blocks
  there against a number here that is `27` in the case with numbers and not computed in general.
* The optimizer is not that of the program. It is gradient descent at a constant rate on all
  questions with the weight decay in the loss, and one matrix at a time; the program runs AdamW on
  minibatches of a part of the questions and trains all numbers at once.
* The bounds of the rate and of the weight decay and the step from which a stage may stop exist and
  are not computed.

**All weights together** (`Joint.lean`). What is proved: the other weights need not be frozen, they
may move slowly in every stage, by an uncomputed factor (`all_weights_training_answers`); one common
rate for all weights from the first step on, which falls with time, is enough for one block, a very
small start and more than `10¹⁶` channels (`falling_rate_training_answers`); and at every width
training of all weights at one rate ends without any right answer with positive probability, for
gradient descent and for AdamW on the full table (`joint_training_fails_with_positive_probability`,
`program_fails_with_positive_probability`), so no width makes it succeed for almost every start.
What is open: whether training of all weights at one rate from the program's start succeeds with
probability near `1` at any width, and anything of this kind for AdamW or for minibatches.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Layer)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **A much wider Capri-Milli v3, trained block by block, learns the whole table of
`(a / b + c) mod 97`, with probability as close to `1` as one likes.**

For every `probability < 1` there is a number of blocks `least` such that the following holds for
every network of the architecture with one pass, at least `least` blocks, more than `97` channels
and at least `903264` feed-forward units, one for each question, and for every bound of the
activation. As in the program, the vocabulary is `97` and the window `3` (`divisionShape`).

There is a bound of the rate, known before anything is drawn. Draw all numbers of the network from
the law of the program's start; the table has the variance `1 / width`, and the matrices may have
any positive variances. Set `Out` of the blocks after the first and `Down` of all blocks to zero
(`silenced`). With at least the given `probability` the network that was drawn has this property
(`StagesAnswer`): go through the blocks in their order; at each block, for every small weight decay
and every rate below the bound, from almost every start of its `Down` under any law `downLaw`
without a singular part, gradient descent on the loss of the whole network over all questions
converges, and it may stop at any late enough step; after the last block the network gives the right
class the strictly largest logit (`LargestLogit`) at all `903264` questions.

The table, the attention of the first block and all `Up` keep their random start. The bound of the
weight decay of a stage may depend on everything drawn and trained before it, and the late enough
step also on the start of this `Down`. The quantifiers are nested stage by stage; nothing is said
here about the product law of the starts of all stages. `one_draw_training_answers`
(`MainOneDraw.lean`) has one probability for everything that is drawn, with the weight decays and
the numbers of steps chosen before the draw.

Every question is trained on, and each may get a unit of its own, so this is learning of the full
table and says nothing about unseen questions. The width is far from the recorded `128` units, and
the training is full-batch gradient descent with weight decay, one matrix at a time, not AdamW on
minibatches. -/
theorem training_answers_every_question {probability : ENNReal} (below : probability < 1) :
    ∃ least : ℕ, ∀ shape : Shape, shape.passes = 1 → least ≤ shape.layers → 97 < shape.width →
      903264 ≤ shape.projectedWidth → ∀ activationBound > (0 : ℝ), ∃ rateBound > (0 : ℝ),
      ∀ downLaw : Layer (divisionShape shape).toShape → Measure (DownMatrix shape),
      (∀ block, downLaw block ≪ volume) →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, variance (.table token channel) = 1 / shape.width) →
      ∃ starts : Set (Weights (divisionShape shape)), MeasurableSet starts ∧
        probability ≤ initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
        ∀ start ∈ starts, StagesAnswer activationBound rateBound downLaw
          (List.finRange shape.layers) (silenced start) := by
  obtain ⟨least, enough⟩ := exists_blocks_enoughStages_everyWidth (tsub_pos_of_lt below).ne'
  refine ⟨least, fun shape one_pass many room units activationBound bound_pos => ?_⟩
  obtain ⟨rateBound, rateBound_pos, fails⟩ :=
    exists_rate_not_stagesAnswer_le one_pass room units bound_pos
  refine ⟨rateBound, rateBound_pos, fun downLaw continuous variance variance_pos table => ?_⟩
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  exact exists_measurable_starts below.le ((fails downLaw continuous variance variance_pos).trans
    (enough shape room.le one_pass many variance _ table))

/-- **`27` blocks at `128` channels**: the statement of `training_answers_every_question` with
numbers. The table has the variance `1 / 128`, as in the program at this width. The probability is
at least `899 / 900`. The recorded runs have the same `128` channels, `4` blocks and `128` units in
place of `903264`. -/
theorem twenty_seven_blocks_training_answers (width : shape.width = 128)
    (one_pass : shape.passes = 1) (many : 27 ≤ (shape.layers : ℕ))
    (units : 903264 ≤ shape.projectedWidth) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) :
    ∃ rateBound > (0 : ℝ),
      ∀ downLaw : Layer (divisionShape shape).toShape → Measure (DownMatrix shape),
      (∀ block, downLaw block ≪ volume) →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, variance (.table token channel) = 1 / 128) →
      ∃ starts : Set (Weights (divisionShape shape)), MeasurableSet starts ∧
        899 / 900 ≤ initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
        ∀ start ∈ starts, StagesAnswer activationBound rateBound downLaw
          (List.finRange shape.layers) (silenced start) := by
  obtain ⟨rateBound, rateBound_pos, fails⟩ :=
    exists_rate_not_stagesAnswer_le one_pass (by omega) units bound_pos
  refine ⟨rateBound, rateBound_pos, fun downLaw continuous variance variance_pos table => ?_⟩
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  have split : (1 : ENNReal) - 899 / 900 = 1 / 900 := by
    rw [ENNReal.sub_eq_of_eq_add (by finiteness)]
    rw [← ENNReal.add_div]
    norm_num
    exact (ENNReal.div_self (by norm_num) (by norm_num)).symm
  refine exists_measurable_starts (ENNReal.div_le_of_le_mul (by norm_num)) ?_
  rw [split]
  exact (fails downLaw continuous variance variance_pos).trans
    (twenty_seven_enoughStages width one_pass many table _)

/-! The witnesses: `4` heads of `16` bands, one unit for each question, the bound `6` of the
activation and the law of the program for all matrices. Each example follows one run of the training
to a network that answers every question right. -/

/-- One pass, `4` heads of `16` bands, one unit for each question, any number of blocks. -/
private abbrev withBlocks (blocks : ℕ+) : Shape := ⟨⟨97, 4, 16, blocks, 3, some 903264⟩, 1⟩

example : ∃ blocks : ℕ+, ∃ trained : Weights (divisionShape (withBlocks blocks)),
    ∀ question, LargestLogit 6 trained question := by
  obtain ⟨least, answers⟩ := training_answers_every_question
    (probability := 99 / 100) (ENNReal.div_lt_of_lt_mul (by norm_num))
  have units : 0 < (withBlocks least.succPNat).projectedWidth := show 0 < 903264 by norm_num
  obtain ⟨rateBound, rateBound_pos, stages⟩ := answers (withBlocks least.succPNat) rfl
    (Nat.le_succ least) (show 97 < 128 by norm_num) (show 903264 ≤ 903264 from le_rfl) 6
    (by norm_num)
  obtain ⟨starts, -, likely, all⟩ := stages (fun _ => programDownLaw _)
    (fun _ => programDownLaw_absolutelyContinuous units) (programVariance _)
    (fun coordinate _ => programVariance_pos units coordinate) fun _ _ => rfl
  obtain ⟨start, member⟩ := nonempty_of_measure_ne_zero
    ((ENNReal.div_pos (by norm_num) (by norm_num)).trans_le likely).ne'
  obtain ⟨trained, -, right⟩ :=
    (all start member).exists_weights rateBound_pos fun _ => programDownLaw_ne_zero _
  exact ⟨_, trained, right⟩

example : ∃ trained : Weights (divisionShape wideShape),
    ∀ question, LargestLogit 6 trained question := by
  have units : 0 < wideShape.projectedWidth := show 0 < 903264 by norm_num
  obtain ⟨rateBound, rateBound_pos, stages⟩ := twenty_seven_blocks_training_answers
    (shape := wideShape) rfl rfl le_rfl le_rfl (activationBound := 6) (by norm_num)
  obtain ⟨starts, -, likely, all⟩ := stages (fun _ => programDownLaw _)
    (fun _ => programDownLaw_absolutelyContinuous units) (programVariance _)
    (fun coordinate _ => programVariance_pos units coordinate) fun _ _ => rfl
  obtain ⟨start, member⟩ := nonempty_of_measure_ne_zero
    ((ENNReal.div_pos (by norm_num) (by norm_num)).trans_le likely).ne'
  obtain ⟨trained, -, right⟩ :=
    (all start member).exists_weights rateBound_pos fun _ => programDownLaw_ne_zero _
  exact ⟨trained, right⟩

end Transformer.CapriMilli.Wide
