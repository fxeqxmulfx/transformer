module

public import Transformer.TwoBases.SelfFound.AdamFirst
public import Transformer.TwoBases.SelfFound.BatchReturns
public import Transformer.TwoBases.SelfFound.BatchStaysNumbers
public import Transformer.TwoBases.SelfFound.BatchSurelyStart
public import Transformer.TwoBases.SelfFound.DynamicsDirichletRace
public import Transformer.TwoBases.SelfFound.DynamicsLayer
public import Transformer.TwoBases.SelfFound.DynamicsWaveRace
public import Transformer.TwoBases.SelfFound.EndsExplicit
public import Transformer.TwoBases.SelfFound.EndsMain
public import Transformer.TwoBases.SelfFound.EndsServedEnds
public import Transformer.TwoBases.SelfFound.EndsServedLines
public import Transformer.TwoBases.SelfFound.EndsServedSampleLayer
public import Transformer.TwoBases.SelfFound.EndsServedTables
public import Transformer.TwoBases.SelfFound.ForcedPrecisionTolerance
public import Transformer.TwoBases.SelfFound.ForcedReal
public import Transformer.TwoBases.SelfFound.JointCharacters
public import Transformer.TwoBases.SelfFound.JointLevel
public import Transformer.TwoBases.SelfFound.JointMain
public import Transformer.TwoBases.SelfFound.JointRateSharp
public import Transformer.TwoBases.SelfFound.JointRateSharpest
public import Transformer.TwoBases.SelfFound.JointSmallest
public import Transformer.TwoBases.SelfFound.JointStepCost
public import Transformer.TwoBases.SelfFound.JointTwoBases
public import Transformer.TwoBases.SelfFound.JointTwoWaves
public import Transformer.TwoBases.SelfFound.JointWatchConverge
public import Transformer.TwoBases.SelfFound.JointWatchRate
public import Transformer.TwoBases.SelfFound.Main
public import Transformer.TwoBases.SelfFound.SizeLeast
public import Transformer.TwoBases.SelfFound.SizeSmallNetwork
public import Transformer.TwoBases.SelfFound.SpeedBlindNetwork
public import Transformer.TwoBases.SelfFound.SpeedExamples
public import Transformer.TwoBases.SelfFound.SpeedLargeNetwork
public import Transformer.TwoBases.SelfFound.SpeedLateNetwork
public import Transformer.TwoBases.SelfFound.SpeedSteps
public import Transformer.TwoBases.SelfFound.TrainingJointEmpty

/-!
# Does a network find the two bases of `a / b + c` by itself?

Source: the question whether a network that learns `(a / b + c) mod 97` finds its two bases by
itself, Dirichlet characters for the division and additive waves for the sum. In
`Transformer.Grokking.FlatSpectrum.DivisionSum` a network is trained on targets that contain the
characters. Here the data are the plain labels: `1` at the right answer and `0` elsewhere.

**In short.** Inside each of the two operations, yes, for two layers of units that multiply their
inputs. That the task consists of two operations is told to the network, by training one layer after
the other. With both layers trained at once the two bases are one end among several, and each has
starts of positive volume near it: no weights at all, a part of the denominators, one wave with a
table of the denominators, half of the waves with two characters mixed in each unit, and any number
of waves with one character in each unit. Which of them the usual random starts find is not proved.

## What it finds by itself

`two_bases_by_descent` (`Main`). The network has a first layer of 97 units for `a / b` and a second
layer of 97 units that adds `c`. The weights start anywhere, and the units are trained one after
another. Every step moves one unit against the gradient of half the squared error between the labels
and the scores of the layer built so far, on all data of its stage (`iterate_dataDescend`,
`dataError_leftOnData`). For almost every start there are rates, as small as wanted, with which
every unit of the first layer ends with one Dirichlet character, every unit of the second with one
additive wave, every character and every wave is found, and the network reproduces the labels of all
questions. Two units of the first layer share the trivial character, for the numerator `0` stands
apart, and one of them may read only whether `a = 0`. Finitely many steps are enough to give the
right answer the largest score at every one of the 903,264 questions (`descent_answers_all`).
`two_bases_found` has the same for units that are set to their best values in turn.

Nothing in the model, the labels, the training or the starts names a character or a wave. They come
from the operations:

* *A unit alone.* A unit at rest that holds a mixture of several characters, with none of
  its three functions zero, is at a saddle: it can lower the error by leaning to one of them
  (`singleWave_of_critical`). Almost no run ends at such a point or loses one of the three
  functions (`ae_descent_keeps_functions`), so almost every run ends with one character, at
  every rate `1 / (count + 1)` with a large `count` (`one_unit_of_descent`). How large depends
  on the start. The first two theorems are about the error against the table that a unit sees,
  and the third carries them over to the error on the data. Which character wins depends on
  the start too. In an even start every character has the same size in the three functions,
  and its three phases cancel. From there gradient flow, the limit of ever smaller steps,
  ends with the largest character (`sum_unit_race_winner`). Even starts have measure zero
  (`ae_not_evenStart`), so this shows how the race goes and not what a random start does. For
  starts whose law sees no phases, in a ball and with a gap between the sizes, each of the 97
  waves has the chance `1 / 97` (`sum_unit_waves_equally_likely`).
* *All units together.* A unit meets what the units before it left, and that lacks the characters
  that they found. So the next unit finds another one, until none is left.
* *Without any training.* With 97 units in each layer every exact fit has the two bases
  (`two_bases_forced`), and no layer can be narrower (`two_layers_least_width`). At any width the
  exact fits of least weight decay have them (`two_bases_of_least_decay`; `least_size` for one
  operation), and with a small weight decay every global minimum is close to them
  (`two_bases_of_small_decay`). Scores that are only close to the labels give units close to
  characters, up to a share of the unit (`two_bases_near_in_proportion`), but the precision that
  this asks for is far below the rounding of a real run.

## What is chosen by hand

* **The split.** The first layer is trained alone on the questions with `c = 0`, whose answers are
  the quotients. Then it is frozen, and the second layer learns the sum.
* **The units.** A unit multiplies one function of each input, and its weights are complex. With
  real weights no layer of 97 units fits the sums at all (`real_weights_never_fit`).
* **The order.** The units are trained one after another, each with a constant rate. The rates may
  be chosen when the starts are known, before any training, and one rate may do for all units. It is
  enough that it is small against every start (`two_bases_at_every_rate`).
* **No weight decay.** With it a run from a small start may lose all its weights, as
  `joint_descent_empties` proves for both layers trained at once.
* **The widths and the data.** There are 97 units in each layer, and training sees every question,
  so nothing is said about answers to hidden questions.

These choices matter. With one unit more than 97 an exact fit need not have a character in every
unit (`one_more_unit_fits`), a wide layer can be a lookup table (`lookup_table_fits`), and 25 units
without waves rank the right sum first (`powers_rank_answer_first`). Right answers alone do not show
that a network uses the two bases.

## Both layers at once

Then nothing tells the network to divide first. With weight decay gradient descent converges, from
almost every start to a point that is no strict saddle (`joint_descent_converges`). Such points are
of more than one kind. Each kind here has an open set of starts of positive volume, so none of them
is an exception that measure zero could excuse. But all these starts lie near the ends. So the list
says what is possible, and not what is usual.

* *No weights.* Small starts end in the network without weights (`joint_descent_empties`).
* *The two bases.* With at least 97 units in each layer and a small weight decay some runs end in a
  global minimum that answers every question right and is as close as wanted to one character in
  each used unit of the first layer and one wave in each of the second
  (`joint_descent_can_end_in_two_bases`). Every run that comes close enough to the least loss stays
  there (`joint_descent_keeps_two_bases`).
* *Right answers with a single wave.* From some starts, at which every answer is off by the same
  shift, the run ends with all 903,264 answers right and a table in the first layer: one unit for
  each of the 96 denominators, none near a Dirichlet character
  (`joint_descent_finds_right_answers`). The run only turns a wrong phase; the wave and the table
  are there from the start. With one wave the characters do as well: other runs end with one
  character in each unit, at exactly the same loss (`one_wave_ends_with_table_or_characters`).
* *A part of the division.* For every nonempty set of denominators some runs start and end with
  right answers for these, in a local minimum, and with some wrong ones for every other denominator
  (`joint_descent_stops_at_a_part`).
* *Half of the waves, and two characters in each unit.* Some runs end in a local minimum with little
  more than half of the loss of the network without weights, where every question is answered right
  by more than a third of what the labels ask for, and no unit of the first layer is near one
  Dirichlet character (`joint_descent_ends_at_half_the_loss`). They have the waves of the 48 squares
  modulo 97. These waves cannot tell a character from its product with the Legendre symbol, and each
  unit of the first layer mixes the two evenly. Runs end with any proportions of them, chosen
  beforehand, and always at the same loss, with the pure characters too
  (`squares_end_with_any_mixture`). Units that serve all of these waves can hold nothing else
  (`two_characters_of_squares`).
* *Any of the waves, with the characters.* For every nonempty set of waves that are not constant
  some runs end with one unit for each of them and one for each character, with all answers right
  (`joint_descent_ends_with_any_waves`).

The ends with a single wave hardly fit the labels. Each unit of a layer can take `1 / 97` off the
loss of the network without weights, so one wave leaves 446,976 of 451,632
(`le_jointLoss_of_few_second`), and the right answer leads by less than `2.2 / 10 ^ 5` where the
labels ask for `1`. The answers are right because only the order of the scores counts. A run that
fits better ends elsewhere: if its loss is below `4656 * (97 - n)` at some step, it ends with
weights in more than `n` units of each layer (`joint_descent_keeps_many_units`). These units need
not hold one character each. At widths of at least 96 and 48 and a small enough weight decay no
level above 228,144 asks for that, for the runs with half of the waves end below it. With exactly 97
units in each layer and a tiny weight decay an explicit level does ask for it, a multiple of the
weight decay (`characters_of_low_loss`). What holds between the two is not proved.

How large may the rate be, with weight decay? `loss_never_rises` has a formula in the loss at the
start and the decay with which the loss never rises. At the decay `1 / 100` and the loss of the
network without weights, close to that of a random start, it is below `10 ^ (-36)`. And no formula
in these two numbers does better by a factor of `4`: for a decay of at most `1`, layers of at least
97 and 98 units and every loss from 451,632 on some start with this loss has it raised by every rate
from `4 * largestRate` to `1 / (256 * decay)` (`largestRate_sharp`). That start is no random one: it
has five very large weights, and an error of about 1% of the loss. Whoever sees the weights knows
more: `seenRate`, from the loss, the gradient and six numbers of the tables, is for one step at a
time, and a run that takes a share of it at every step converges (`seen_run_converges`). In the runs
of `experiments/capri_milli_convergence/tracks/joint-certificate.md` it is at the end between a
ninth and a quarter of the largest rate that is stable there, and far less before. A step need not
go against the gradient: `IsSafeStep` is a condition on the change of the weights, under which the
loss does not rise (`falls_at_safe_step`). It asks for short steps (`norm_le_of_isSafeStep`), at the
random starts of these runs far shorter than the first one of AdamW at usual rates.

When is a run safe? For a decay of at most `3 / 4` no network has a loss below `lossFloor decay`,
about `1334.7 * decay` (`lossFloor_le`). For one of at most `2 / 3` all 903,264 answers are right
below `rightLevel decay`, about `1 / 4 + 1334 * decay` (`picksFirst_of_lt_rightLevel`), and with at
least 97 units in each layer some network is below it (`exists_lt_rightLevel`). From there on the
answers stay right at every later step that is allowed (`stays_right`, `safe_run_stays_right`). That
a run gets below `rightLevel` is not proved.

What do drawn batches change? With them a step can go where the loss rises. For gradient descent on
batches of `n` questions, drawn from all with replacement, there is an explicit rate for the loss at
the start, the weight decay, `n` and a number `rise`, and a time, by which the rates of all steps
together are measured. With no rate above this one, and for this time, the loss is at every step at
most `rise` above that of the start, with probability at least `1 - exp (-n / 2)`. These are
`3613056 * n ^ 2` steps or more (`drawn_run_rises_little`). For the first `4516320` steps at this
rate no luck is needed at a decay of at most `3 / 4`: the run cannot go far enough
(`drawn_run_rises_little_surely`). All answers stay right for some time when the loss starts far
enough below `rightLevel` (`drawn_run_right_for_a_time`), and for ever when the squared rates have a
small sum (`stays_right_ever_with_batches_of_2048`). The rates are far below those of any training,
`10 ^ (-21)` near the floor of the loss at the decay `1 / 100`. At a constant rate the answers
cannot be kept right for ever in this way: if its product with the decay is below `2`, almost every
sequence of batches brings the loss back above every level below `903263 / 2` again and again
(`ae_drawn_run_returns`), though not in the time of any training.

And AdamW? The moments and the weight decay choose where a step goes before its rate comes in. If
the loss falls to first order there, the step is safe at every small enough rate
(`adam_step_falls`). If it rises, every small enough rate raises the loss (`adam_step_rises`). It
falls when the first moment, with the pull of the decay, is not further from the gradient on all
questions than `0` is, in the measure of AdamW (`HasFreshMoments`), and then the step is safe if the
rate times the bend is at most a mean of the roots of the second moment (`isSafeStep_adam`,
`adam_run_stays_right`). On all questions, from a start where the loss has enough slope, this holds
for as many updates as one likes, at a rate that depends on their number (`adam_run_falls`). Moments
need not be fresh, even without batches: for every first rate up to `1 / 100` there is a network
with six weights from which the first update of AdamW goes too far and the second raises the loss,
at every rate up to twice the first one (`second_update_raises`). Any step at all raises the loss by
at most `stepCost`, a number computed from the weights, the gradient and the step
(`jointLoss_add_le`). How often these conditions hold in runs of this network under AdamW with
batches is counted in `experiments/capri_milli_convergence/tracks/optimizer-steps.md`.

What asks for the characters? Not one wave: for it every orthonormal basis of the functions of `b`,
a table or the characters, gives the same scores at the same loss (`jointScores_basisNetwork`,
`jointLoss_basisNetwork`). Nor just any more waves, but waves whose ratios generate the nonzero
residues. If the same numerators are the best ones for two waves with such a ratio, up to a factor,
the denominators of the unit are a Dirichlet character (`character_of_two_waves`), and every
character serves all waves in this way (`partner_character`). For any other ratio all characters
with a share in the unit agree at it (`agree_of_two_waves`). The ratios of the 48 squares are
squares, and that leaves at most two characters in each unit. With more than 48 waves the ratios
always generate, and units that serve all of them have characters (`SharedLines.exists_character`).
That is algebra: that a training makes its units serve many waves is not proved. The other known
reasons are an exact fit with the fewest units and the least weight decay, from above.

## What is open

* **Both layers at once, from a usual random start.** The starts of the theorems lie near the ends.
  Which share of the random starts goes to which end is not proved. Nor is it whether a run with a
  loss below 228,144, little more than half of that without weights, must end with one character in
  each unit. A little above this level it need not (`joint_descent_ends_at_half_the_loss`). In a
  small experiment with this network and a small weight decay, 16 of 16 random starts of one range
  of sizes came to all answers right with nearly all characters and waves. Smaller starts were not
  done in the time given, and larger weight decay emptied the network
  (`experiments/capri_milli_convergence/tracks/joint-layers.md`).
* **From the start of a run to `rightLevel`.** What is proved for both layers at once is what
  follows when the loss of a run is that low. That it gets there, and after how many steps, is open.
* **Why the loss falls at the rates that are used.** The theorems on batches and on AdamW ask for
  far smaller rates than a training has. In the runs that were measured most steps of AdamW go down
  to first order, and nearly all are too long for the theorems.
* **How fast.** Every choice of rates works that fits the starts, by a condition on the three sizes
  of each unit at its start (`two_bases_at_every_rate`). A far larger rate fails when none of the
  functions is small, so no rates that are chosen before the starts do for almost every start
  (`no_rates_for_almost_every_start`). What rates in between do is open. From the step at which a
  unit has brought the error below that without the unit, by four fifths of the most it can win, an
  explicit number of steps is enough (`right_after_enough_steps`). It is a worst case and no
  estimate for a real run. Almost every run gets there, and from some number of steps on, the same
  for all `194` units, every answer is right (`ae_right_from_some_step_on`). That number has to
  depend on the start, at any rates that fit some start (`no_steps_for_almost_every_start`), and no
  formula gives it that is continuous wherever the rates fit (`no_continuous_number_of_steps`).
  Which share of the starts a given number does for is open.
* **Hidden questions.** The best layer for the sums answers hidden pairs as well, and `HiddenPairs` says
  how many may be hidden, for three measures of the best: the least cost, the least weight decay and the
  largest margin at a given cost. The `500` pairs of each of the ten recorded seeds are covered for all three.
  All this is for complex weights. The largest margin at a given weight decay is what a cross-entropy with a
  penalty on the squares of the weights asks for as the coefficient of the penalty goes to zero. With every pair
  seen a clock has it (`LeadsByDecay`), and with hidden pairs that is open for complex weights. For real weights
  and one hidden pair modulo 7 no clock has it. That training ends at a best layer when pairs are hidden is not
  proved.
* **Real weights, and the trained architecture** with its attention and feed-forward blocks.

## What was measured in real networks

`experiments/capri_milli_bases` reads 51 weight files of five trained Capri-Milli networks with four
blocks each. They were trained on the answers of `a / b + c` alone, with nobody splitting the task.
These are measurements and not theorems.

* At the position of `b` the quotient stands in Dirichlet characters in all five: the largest
  character is above chance in 382 of 392 readings. It is not one character but several. At the end
  of the three long runs 23, 15 and 7 of the 48 hold 90% after block 3. Nor is the quotient always
  much of the stream at `b`: at the end of one of the three, of Capri-Milli v3, it is at most 4.6%.
  The characters say nothing of the value at quotient `0`, which is over half of the function in 60
  of the readings.
* At the position of `c`, where the answer is read, the three long runs, with 500 pairs `(a / b, c)`
  hidden, end in waves: 9, 11 and 13 waves hold 90% of all that depends on the quotient. The basis
  changes in block 4 in two of these runs, and over blocks 3 and 4 in the third.
* Waves of the sum are there while the hidden pairs are still guessed. When these come right, the
  largest wave overtakes the largest character. Few waves remain only in the last tenth of training,
  and in one of the three the summand `c` stands in both bases to the end.
* In the two shorter runs without hidden pairs the characters stay ahead at `c`, and every held-out
  question is answered right all the same.

So both bases, and the quotient by itself, at `b`, appear in networks that were told of neither.
These numbers are shares of variance and do not show that a network uses a basis. For that,
`experiments/capri_milli_remove_waves` takes characters and waves out of the last weights of the
same five networks and counts the right answers.

* The three long runs read the answer from waves in the last row at `c`. There 9, 11 and 13 waves
  hold 90% of the function of the quotient. Without them between 0.5% and 1.6% of the answers are
  right, as by guessing. With them alone, the rest of that function gone, all are. Turned by the
  phase of a shift, they move every answer by that shift.
* As many characters taken out there break nothing, but they hold less of the function, and at the
  same size a removal does not tell the bases apart. What speaks for the waves is how few are
  enough: the four largest alone keep 95% to 99.9% of the held-out answers right, the four largest
  characters 5% to 8%. No single wave is needed.
* Characters are read earlier. At `b`, without 5 of them after block 2 in one long run and without 4
  after block 1 in another, 9.6% and 4.5% of the held-out answers are right.
* In the two shorter runs no small set of waves carries the answer: without the 16 largest 28% and
  34% are still right. That this comes from the hidden pairs, which they lack, is not shown.

There is one run of each seed, and the theorems above do not explain these networks, whose units,
weights and training are different.
-/
