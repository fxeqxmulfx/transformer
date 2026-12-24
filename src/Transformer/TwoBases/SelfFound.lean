module

public import Transformer.TwoBases.SelfFound.DynamicsDirichletRace
public import Transformer.TwoBases.SelfFound.DynamicsLayer
public import Transformer.TwoBases.SelfFound.DynamicsWaveRace
public import Transformer.TwoBases.SelfFound.ForcedPrecisionTolerance
public import Transformer.TwoBases.SelfFound.ForcedReal
public import Transformer.TwoBases.SelfFound.Main
public import Transformer.TwoBases.SelfFound.SizeLeast
public import Transformer.TwoBases.SelfFound.SizeSmallNetwork
public import Transformer.TwoBases.SelfFound.TrainingJointEmpty

/-!
# Does a network find the two bases of `a / b + c` by itself?

Source: the question whether a network that learns `(a / b + c) mod 97` finds its two bases by
itself, Dirichlet characters for the division and additive waves for the sum. In
`Transformer.Grokking.FlatSpectrum.DivisionSum` a network is trained on targets that contain the
characters. Here the data are the plain labels: `1` at the right answer and `0` elsewhere.

**In short.** Inside each of the two operations, yes, for two layers of units that multiply their
inputs. That the task consists of two operations is told to the network, by training one layer after
the other. Whether it would find that too is open.

## What it finds by itself

`two_bases_by_descent` (`Main`). The network has a first layer of 97 units for `a / b` and a second
layer of 97 units that adds `c`. The weights start anywhere, and gradient descent lowers the squared
error against the labels, one unit after another. For almost every start there are rates, as small
as wanted, with which every unit of the first layer ends with one Dirichlet character, every unit of
the second with one additive wave, every character and every wave is found, and the network
reproduces the labels of all questions. Finitely many steps are enough to give the right answer the
largest score at every one of the 903,264 questions (`descent_answers_all`). `two_bases_found` has
the same for units that are set to their best values in turn.

Nothing in the model, the labels, the training or the starts names a character or a wave. They come
from the operations:

* *A unit alone.* A unit that holds a mixture of several characters is at a saddle: it can lower the
  error by leaning to one of them, and almost no run ends there (`singleWave_of_critical`). Which
  character wins depends on the start. From an even start the largest one does
  (`sum_unit_race_winner`), and for starts whose law sees no phases, in a ball and with a gap
  between the sizes, each of the 97 waves has the chance `1 / 97`
  (`sum_unit_waves_equally_likely`).
* *All units together.* A unit meets what the units before it left, and that lacks the characters
  that they found. So the next unit finds another one, until none is left.
* *Without any training.* With 97 units in each layer every exact fit has the two bases
  (`two_bases_forced`), and no layer can be narrower (`two_layers_least_width`). At any width the
  exact fits of least weight decay have them (`two_bases_of_least_decay`; `least_size` for one
  operation), and with a small weight decay every global minimum is close to them
  (`two_bases_of_small_decay`). Scores that are only close to the labels give units close to
  characters, but the precision that this asks for is far below the rounding of a real run
  (`two_bases_near`).

## What is chosen by hand

* **The split.** The first layer is trained alone on the questions with `c = 0`, whose answers are
  the quotients. Then it is frozen, and the second layer learns the sum.
* **The units.** A unit multiplies one function of each input, and its weights are complex. With
  real weights no layer of 97 units fits the sums at all (`real_weights_never_fit`).
* **The order.** The units are trained one after another. Each gets its best scale before the next
  one starts, and a constant rate of its own, chosen after those of the units before it.
* **The widths and the data.** There are 97 units in each layer, and training sees every question,
  so nothing is said about answers to hidden questions.

These choices matter. With one unit more than 97 an exact fit need not have a character in every
unit (`one_more_unit_fits`), a wide layer can be a lookup table (`lookup_table_fits`), and 25 units
without waves rank the right sum first (`powers_rank_answer_first`). Right answers alone do not show
that a network uses the two bases.

## What is open

* **All units and both layers at once.** Then nothing tells the network to divide first. With weight
  decay gradient descent converges, from almost every start to a point that is no strict saddle
  (`joint_descent_converges`), but not from almost every start to the two bases: small starts end in
  the network without weights (`joint_descent_empties`). Where the other starts end is not known.
* **How fast.** One rate for all units, how small the rates must be, and how many steps are needed.
* **Hidden questions, real weights, and the trained architecture** with its attention and
  feed-forward blocks.

## What was measured in real networks

`experiments/capri_milli_bases` reads 51 weight files of five trained Capri-Milli networks with four
blocks each. They were trained on the answers of `a / b + c` alone, with nobody splitting the task.
These are measurements and not theorems.

* At the position of `b` the quotient stands in Dirichlet characters in all five: the largest
  character is above chance in 382 of 392 readings.
* At the position of `c`, where the answer is read, the three long runs, with 500 pairs `(a / b, c)`
  hidden, end in waves: 9, 11 and 13 waves hold 90% of all that depends on the quotient. The basis
  changes in block 4 in two of these runs, and over blocks 3 and 4 in the third.
* Waves of the sum are there while the hidden pairs are still guessed. When these come right, the
  largest wave overtakes the largest character. Few waves remain only in the last tenth of training,
  and in one of the three the summand `c` stands in both bases to the end.
* In the two shorter runs without hidden pairs the characters stay ahead at `c`, and every held-out
  question is answered right all the same.

So both bases, and the quotient as a step of its own, appear in networks that were told of neither.
But there is one run of each seed, the numbers are shares of variance, and no character or wave was
taken out to see what breaks. They do not show that the networks compute with the bases, and the
theorems above do not explain these networks, whose units, weights and training are different.
-/
