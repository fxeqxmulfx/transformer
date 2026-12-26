module

public import Transformer.CapriMilli.Wide.Defs
public import Transformer.CapriMilli.Wide.Features
public import Transformer.CapriMilli.Wide.FeaturesFar
public import Transformer.CapriMilli.Wide.FeaturesLater
public import Transformer.CapriMilli.Wide.FeaturesNetwork
public import Transformer.CapriMilli.Wide.FeaturesNull
public import Transformer.CapriMilli.Wide.FeaturesProbe
public import Transformer.CapriMilli.Wide.FeaturesProfile
public import Transformer.CapriMilli.Wide.FeaturesRate
public import Transformer.CapriMilli.Wide.FeaturesReady
public import Transformer.CapriMilli.Wide.FeaturesRows
public import Transformer.CapriMilli.Wide.FeaturesStage
public import Transformer.CapriMilli.Wide.FeaturesSteps
public import Transformer.CapriMilli.Wide.FeaturesTail
public import Transformer.CapriMilli.Wide.FeaturesUnits
public import Transformer.CapriMilli.Wide.GrowthBlocks
public import Transformer.CapriMilli.Wide.GrowthCosine
public import Transformer.CapriMilli.Wide.GrowthExists
public import Transformer.CapriMilli.Wide.GrowthExplicit
public import Transformer.CapriMilli.Wide.GrowthLong
public import Transformer.CapriMilli.Wide.GrowthLoss
public import Transformer.CapriMilli.Wide.GrowthNetwork
public import Transformer.CapriMilli.Wide.GrowthPairs
public import Transformer.CapriMilli.Wide.GrowthParallel
public import Transformer.CapriMilli.Wide.GrowthRows
public import Transformer.CapriMilli.Wide.GrowthSeparated
public import Transformer.CapriMilli.Wide.GrowthStages
public import Transformer.CapriMilli.Wide.GrowthStart
public import Transformer.CapriMilli.Wide.GrowthSuffice
public import Transformer.CapriMilli.Wide.GrowthTable
public import Transformer.CapriMilli.Wide.GrowthTilt
public import Transformer.CapriMilli.Wide.GrowthWidth
public import Transformer.CapriMilli.Wide.GrowthWidthBlocks
public import Transformer.CapriMilli.Wide.Joint
public import Transformer.CapriMilli.Wide.Main
public import Transformer.CapriMilli.Wide.MainOneDraw
public import Transformer.CapriMilli.Wide.Stage
public import Transformer.CapriMilli.Wide.StageBall
public import Transformer.CapriMilli.Wide.StageBest
public import Transformer.CapriMilli.Wide.StageCost
public import Transformer.CapriMilli.Wide.StageDual
public import Transformer.CapriMilli.Wide.StageLoss
public import Transformer.CapriMilli.Wide.StageNetwork
public import Transformer.CapriMilli.Wide.StageNorm
public import Transformer.CapriMilli.Wide.StageRate
public import Transformer.CapriMilli.Wide.StageResting
public import Transformer.CapriMilli.Wide.StageRoot
public import Transformer.CapriMilli.Wide.StageSaddle
public import Transformer.CapriMilli.Wide.StageSlope
public import Transformer.CapriMilli.Wide.StageSteady
public import Transformer.CapriMilli.Wide.Training
public import Transformer.CapriMilli.Wide.TrainingAnswers
public import Transformer.CapriMilli.Wide.TrainingLaw
public import Transformer.CapriMilli.Wide.TrainingStage
public import Transformer.CapriMilli.Wide.TrainingStart
public import Transformer.CapriMilli.Wide.TrainingWidths

/-!
# A much wider Capri-Milli learns the full table of `(a / b + c) mod 97`

Target T9: an end-to-end theorem about learning for the architecture of Capri-Milli v3
(`experiments/capri_milli_v3/capri_milli_v3.cu`, one pass, real arithmetic, forward pass of
`V3.Defs`) on `q = (a / b + c) mod 97`, made much wider than the recorded network: at least one
feed-forward unit for each of the `903264` questions, more than `97` channels and enough blocks.
From a random start and trained block by block on the full table, it answers every question, with
probability as close to `1` as one likes if there are enough blocks for that probability
(`training_answers_every_question` in `Main`). The probability is that of the table, the attention
and all `Up`; the starts of the matrices `Down` are treated stage by stage, almost every one at
each. With `128` channels and `27` blocks the probability is at least `899 / 900`
(`twenty_seven_blocks_training_answers`). `one_draw_training_answers` in `MainOneDraw` has one
probability for everything that is drawn, the starts of all `Down` with it, and a weight decay and
a number of steps for each stage that are chosen before the draw.

The training is chosen by hand: `Out` is zero after the first block, `Down` is zero until the stage
of its block, a stage is full-batch gradient descent with a small weight decay on `Down` of one
block, and everything else keeps its random start. It is not the AdamW training of the program, and
learning a table with a unit for each question says nothing about unseen questions.

**The features (T9a).** Almost every start tells all questions apart (`target_features`).

* `FeaturesProfile`, `FeaturesUnits`: stretched copies of the activation are independent, so some
  matrix `Up` has independent units on any different rows.
* `FeaturesProbe`, `FeaturesNull`, `FeaturesRows`, `Features`: the rows after the first attention
  are different, and the units on them are independent, for almost every start.
* `FeaturesStage`, `FeaturesTail`, `FeaturesFar`, `FeaturesSteps`, `FeaturesRate`, `FeaturesLater`:
  any number of steps of gradient descent on `Down` keeps this for the later blocks.
* `FeaturesNetwork`, `FeaturesReady`: the same inside the network; the loss of a stage is the loss
  of the network.

**One stage (T9b).** Gradient descent from almost every start converges, and every question ends
with nearly its best write (`target_stage`, `stage_nearly_best`).

* `Defs`, `StageNorm`, `StageCost`, `StageDual`, `StageLoss`: the loss of a stage and its gradient.
* `StageSaddle`, `StageBall`, `StageResting`, `StageBest`: at a critical point that is no strict
  saddle every write is nearly the best.
* `StageRoot`, `StageSteady`, `StageSlope`, `StageRate`, `Stage`: one rate for all stages, and the
  convergence.
* `StageNetwork`: the write and the scores of a stage in the network.

**Enough stages (T9c).** Nearly best writes add up to the right answer (`target_stages_suffice`).

* `GrowthLoss`, `GrowthExists`, `GrowthStages`, `GrowthSuffice`: at each stage the exponential of
  the loss of a question, less `1`, falls by a factor, up to the tolerance.
* `GrowthSeparated`, `GrowthTable`, `GrowthRows`, `GrowthNetwork`, `GrowthParallel`: almost every
  table separates its rows, with one gap for all but a small part of the tables.
* `GrowthTilt`, `GrowthCosine`, `GrowthPairs`, `GrowthExplicit`, `GrowthBlocks`, `GrowthStart`:
  `27` blocks for `128` channels.
* `GrowthLong`, `GrowthWidth`, `GrowthWidthBlocks`: `1800` blocks for a balanced table of any width.

**The training of the network.**

* `Training`: the training block by block as a recursion over the blocks (`StagesAnswer`).
* `TrainingStage`: one stage in the network. `TrainingAnswers`: all stages, by induction.
* `TrainingLaw`, `TrainingStart`, `TrainingWidths`: the law of the start and the number of blocks.
* `Main`: the theorem and its case with numbers, stage by stage. `MainOneDraw`: the same for one
  draw of all numbers.

**All weights together.** `Joint` imports the part in which every weight may move and says what it
proves, what stays open, and how the theorems of this folder differ from the program. In short: the
frozen weights may move slowly instead; one rate for all weights from the first step on is proved to
be enough only for a start and a width that are far from the program's; at every width such a
training, with weight decay, ends without any right answer with a positive probability, which is not
computed; and that it succeeds from the program's start with probability near `1`, at any width, is
not proved.
-/
