module

public import Transformer.CapriMilli.Wide.JointAnswersHeld
public import Transformer.CapriMilli.Wide.JointBlocksGood
public import Transformer.CapriMilli.Wide.JointBlocksWidths
public import Transformer.CapriMilli.Wide.JointEnough
public import Transformer.CapriMilli.Wide.JointFallOne
public import Transformer.CapriMilli.Wide.JointPaceWitness
public import Transformer.CapriMilli.Wide.JointRateOne
public import Transformer.CapriMilli.Wide.JointRateWitness
public import Transformer.CapriMilli.Wide.JointSilent
public import Transformer.CapriMilli.Wide.JointTrapSilu
public import Transformer.CapriMilli.Wide.JointTrapStart
public import Transformer.CapriMilli.Wide.JointUnevenPairs

/-!
# A much wider Capri-Milli with all weights trained together

The end-to-end theorem of target T9 (`Main.lean`) trains one matrix at a time and freezes everything
else. This part is about the loss of all weights (`jointLoss`), the mean cross-entropy over all
`903264` questions `q = (a / b + c) mod 97` plus the weight decay of the table and the matrices, and
about training in which every weight of Capri-Milli v3 moves.

**All weights learn the table, under conditions that are chosen by hand.** There are two kinds.

* Many blocks, more than `97` channels, the table of the program, one stage for each block with the
  other weights slow, then one rate for all weights: `blocks_training_answers_for_good`
  (`JointBlocksGood.lean`). There are at least `903264` units, where the recorded network has `128`.
  `Out` of the later blocks and all `Down` are set to `0` at the beginning, and `Down` of a block
  takes its drawn value at the beginning of its stage. How slow the other weights have to be comes
  from continuity and is not computed. With `27` blocks and `128` channels all questions are
  answered right after the stages with the probability `449 / 450` at least
  (`twenty_seven_blocks_released_answers`, `JointBlocksWidths.lean`).
* One block and one rate for all weights from the first step on, with a very small start of the
  table and of `Down` and more than `10¹⁶` channels: `falling_rate_training_answers`
  (`JointFallAnswers.lean`) for ever with a rate that falls, `one_rate_training_answers_until`
  (`JointFallOne.lean`) at a constant rate up to any time chosen beforehand.
  `joint_training_answers` (`JointAnswers.lean`) and `one_rate_training_answers`
  (`JointRateOne.lean`) are their forerunners, in which the answers stay right only until an offset
  or a gain passes a bound.

**Where the loss of all weights rests.** At a critical point that is no strict saddle and whose last
features are independent every question has nearly the best last write, by a bound in the decay and
the gap of the features (`joint_excess_le`, `JointPoint.lean`). Whether there is any such point with
independent last features is not decided. Right answers need more: a margin that one write can make
(`joint_right_of_margin`, `JointEnough.lean`), and enough blocks that write
(`last_block_not_enough`, `writers_of_right`).

**Training that stays wrong.** At every width gradient descent on all weights ends without any
answer from an open set of starts of positive probability
(`joint_training_fails_with_positive_probability`, `JointTrapLaw.lean`), and so does the program's
AdamW on the full table (`JointTrapProgram.lean`), with SiLU too, which the ten seeds of
`experiments/capri_milli_convergence/task.md` have (`JointTrapSilu.lean`). So at no width do they
end at right answers with probability `1`. At the trained shape a run that ends there, or lets an
offset or a gain pass a bound, has positive probability as well (`JointTrapStart.lean`).

This trap is a fact about the full table and not a reason why recorded runs stand still. It is a
small ball around the zero weights, and at the trained shape a start within `1 / 100` of them has a
probability of at most `10⁻⁴⁰⁵⁶³²` (`JointTrapSize.lean`). On an uneven set of seen questions no
ball around the zero weights is a trap for all small rates: one row of the table, raised a little,
lowers the loss (`JointUneven.lean`, `JointUnevenEnergy.lean`, `JointUnevenRun.lean`). One hidden
pair is enough for this (`JointUnevenPairs.lean`), and the seen halves of the ten seeds are uneven
by a count.

**What is not proved.** That training of all weights at one rate from the recorded start succeeds,
at any width; that AdamW does; whether a point where the loss of all weights rests can have
independent last features and a wrong answer (`JointSilent.lean` has one without independent
features); and nothing about questions held out of the training. With a unit for each question the
matrix `Down` can store the table, so none of this explains how the recorded network learns.

**Beside the program.** A second reader compared the main theorems with
`experiments/capri_milli_v3/capri_milli_v3.cu` and `experiments/capri_milli_v2/capri_milli_v2.cu`.
The forward pass is the program's (`CapriMilli.V3.Defs`), the loss is its mean cross-entropy, over
all `903264` triples where the program has half of them, and the law of the start has its variances
where a theorem says so (`programVariance`). In the theorems in which training succeeds from a
random start the rest is not the program's: gradient descent in place of AdamW, many more units, and
a start or a timetable that is chosen by hand. The theorems on failure in `JointTrapProgram.lean`
and `JointTrapSilu.lean` have its AdamW, its start, its shape and its rates; from the program they
differ by the full table at each update, real arithmetic and no cooldown.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`.
-/
