module

public import Transformer.TwoBases.TablePrice.DecayNumbers
public import Transformer.TwoBases.TablePrice.FewHidden
public import Transformer.TwoBases.TablePrice.HeightFalls
public import Transformer.TwoBases.TablePrice.HeightOthers
public import Transformer.TwoBases.TablePrice.RealWitnesses
public import Transformer.TwoBases.TablePrice.Recorded
public import Transformer.TwoBases.TablePrice.RecordedPairTerm
public import Transformer.TwoBases.TablePrice.RecordedReal
public import Transformer.TwoBases.TablePrice.SeenLift
public import Transformer.TwoBases.TablePrice.SeenLoss
public import Transformer.TwoBases.TablePrice.WrongWinnerPrice

/-!
# Is the clock the cheaper solution of `(a / b + c) mod 97`?

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E: "The clock wins because it is
cheaper: at the same size of the weights it gives every pair a larger margin than a table of 9,409
entries can. With fewer values of `c` or `x` the table is cheaper and the switch does not come."

The scores are a function of the pair `(x, c)`, `x = a / b`, and of the candidate `q`. A *clock* is
a function of `q - x - c`. What stands against it is a layer that knows the seen pairs and does not
know the hidden ones, and this can mean three things: it is silent at the hidden pairs, it sinks
their answers, or it has a wrong winner there. The layers must lead every wrong candidate by `1` at
the seen pairs, and the theorems compare the least sizes at which some layer does. They are about
least sizes and not about training: none says that a run ends at a least one, and the trained
network, with its attention, softmax and RMSNorm, is not among the models.

**In short.** It depends on the measure, on how the pair is made and on what the other layer does at
the hidden pairs. If a unit must multiply something it reads of `x` by something it reads of `c`,
then by the product of the three sizes, on each of the ten recorded splits, the clock is cheaper
than every layer that leads at the seen pairs and does not lift the hidden answers on the mean, if
both have real weights or both complex ones. The cheapest layer that is silent at the 500 hidden
pairs costs between `1.008` and `1.38` clocks with real weights, as in the network, and between
`1.036` and `1.53` with complex ones. With complex weights the clock is even the cheapest of all
layers that lead at the seen pairs of a recorded split, and one wrong winner at a hidden pair makes
a layer dearer. With real weights, as in the network, the clock is known to be no dearer
than a layer that lifts the hidden answers by at most `0.32` on the mean, or all answers by at least
what the clock does. For the others that is open, and so is the order in the plain weight decay. If
a network could hold free weights for each pair, the scores that are silent there would be the
cheaper ones, by at least 2.6 percent.

## The recorded splits, by the product of the three sizes (`Layer.price`)

* **With complex weights the clock is the cheapest layer that leads by `1` at the seen pairs**,
  whatever it does at the hidden ones (`recorded_isLeast`), and a layer as cheap leads by exactly
  `1` at every pair (`recorded_lead_eq`). So a layer with one wrong winner, or one tie, costs more
  than the clock (`recorded_wrong_winner_dearer`), and some layer with a wrong winner at every
  hidden pair less than `1.24` (`recorded_wrong_everywhere`). The other bullets have numbers where
  this has only an order, or are about real weights.
* A layer that leads by `1` at the 8,909 seen pairs, and lifts the hidden answers above the mean
  candidate by nothing on the mean, costs more than `1.036` clocks (`recorded_silent_price`). Some
  layer that is silent at the hidden pairs, with the scores of `tableLayer`, costs less than `1.53`
  (`recorded_same_scores`).
* **So a layer no dearer than the clock knows something of the hidden pairs**: it lifts their
  answers by more than `3 / 5` on the mean, where the clock lifts them by `96 / 97`
  (`recorded_hidden_lift`). That each hidden answer then wins is not shown.
* With real weights a layer that leads at the seen pairs and lifts the hidden answers by nothing on
  the mean costs more than `1.008` clocks with real weights (`recorded_real_dearer`), and some layer
  with those scores less than `1.38`. One that is no dearer than the clock lifts the hidden
  answers by more than `0.32` on the mean (`recorded_real_hidden_lift`). Whatever it does there, a
  layer that leads at the seen pairs costs more than `0.994` clocks (`recorded_real_least`).
* **By how much of a clock there is.** The mean lift of all 9,409 answers is the lift of the clock
  part of the scores (`sum_lift_eq_clockPart`), `96 / 97` for the whole clock. With real weights a
  layer that leads at the seen pairs and has at most `0.95` of it is dearer than the clock
  (`recorded_low_height_dearer`), and one that has `96 / 97` or more is not cheaper
  (`recorded_real_clock_le`). So a cheaper one, if there is one, lies between. The bounds from below
  fall as this height grows (`recorded_height_le`), and for each height some layer costs less than
  `1 + 7.08 (96 / 97 - height)` clocks (`exists_height`, `exists_height_price`). The prices fall
  too, up to the height of the clock: a mix with the clock is cheaper than the layer
  (`recorded_height_falls`), with real weights if the layer has at most `0.95`
  (`recorded_height_falls_real`). Below the height `0.937` a layer that leads at the seen pairs
  has hidden answers under the mean candidate (`Layer.Leads.hidden_lift_le`).
* **From the height of the clock on** the least price is in proportion to the height
  (`isLeast_price_of_height`, `isLeast_real_price_of_height`). With complex weights only clocks are
  so cheap (`isClock_of_price_of_height`). With real weights others are, at each height above that
  of the clock (`exists_least_price_not_isClock`).
* **Without a lead.** A layer that is wrong at seen pairs too is compared with the clock that lifts
  the seen answers by the same mean, each pair with a weight that belongs to the split. With complex
  weights the clock is never dearer (`recorded_mean_lift_price`). With real weights it is cheaper if
  the layer lifts the hidden answers by at most `0.32` of that mean
  (`recorded_real_mean_lift_price`).
* **For the cross-entropy of the seen pairs plus a decay times the price** no clock is the best real
  layer as soon as one pair is hidden, if its scores are the labels times a positive number
  (`exists_better_than_clock`). The best one may be near it, and nothing is said of its answers at
  the hidden pairs.
* **Lifts that sum to nothing.** A layer that takes from the hidden answers what it gives the seen
  ones, and leads at the seen pairs, costs more than `2.94` clocks with real weights and more than
  `4.17` with complex ones (`recorded_sunk_price`). Some layer does that for less than `8.01`
  (`exists_sunk`).
* **The table of the experiment**, the term `pairs` of the scores (`pairTerm`, `IsPairTerm`), has
  such lifts, but it is more special. On none of the ten splits is a term of this kind right at all
  the seen pairs by itself, whatever it costs (`recorded_pairTerm_not_right`): that takes two hidden
  pairs with each `x` and with each `c`, and each split has a line with fewer. For its price it
  lifts the seen answers, on the mean, by at most `1 / 2.94` of what the clock with real weights
  does (`recorded_pairTerm_mean`).
* **A wrong winner at each hidden pair** is another matter, for the answer may be lifted all the
  same. Some layer with real weights that leads at the seen pairs has a wrong candidate that wins,
  by little, at each hidden pair, for less than `1.17` clocks (`strict_wrong_winner_price`). Whether
  every such layer with real weights costs more than one clock is open: more than `0.994` is proved.
  Weights on the pairs alone, the method of these bounds, cannot settle it: whatever they are, for
  some such layer they prove less than one clock (`pair_weights_miss_wrong_winners`).

## One unit for each pair

The plainest table has a unit for each pair that reads this pair only (`Layer.ReadsOnePair`). It is
a dear way to build it. The numbers here are for such units and not for every table.

* In the plain weight decay (`Layer.decay`), the sum of all squares, they need
  `3 (96 / 97) ^ (1/3) · n` for `n` pairs (`isLeast_decay_readsOnePair`). With real weights that is
  less than any clock up to 121 pairs, and from 419 on a clock of the eight waves `8 ^ i mod 97`
  needs less (`real_decay_turns`, `eightWaves_gap`). With complex ones the numbers are 96 and 231
  (`decay_turns`). Between them the order is open, for the least weight decay of a clock is not
  known.
* By the product of the sizes they cost exactly `√(96 / 97) · n` (`isLeast_readsOnePair`), and a
  clock exactly `96 √97` for any `n ≥ 1` (`isLeast_clock`). The order turns between 950 and 951
  pairs (`price_turns`), with real weights between 1,344 and 1,345 (`real_price_turns`). On 8,909
  pairs they cost more than 9 clocks (`recorded_pairs`).
* From 5,180 pairs on the clock, with one unit for each hidden pair to silence it, has the same
  scores for less (`same_scores_lt_onePair`). In the plain weight decay it has them for less than a
  sixth on 8,909 pairs (`recorded_same_scores_decay`).

## Any layer, when few pairs are hidden

* When every pair is seen, no layer at all is cheaper than the clock (`isLeast_of_all_seen`), and
  none that has to be right on `n` pairs costs less than `n / 9409` of it
  (`Layer.Leads.card_le_of_reads`).
* If on each line, the pairs with one `x`, with one `c` or with one answer, at most 2 of the 97
  pairs are hidden, no layer that leads at the seen pairs is cheaper than the clock, and each one as
  cheap is a clock and leads at the hidden pairs too (`isLeast_of_few_hidden`,
  `isClock_of_few_hidden`). Any 500 hidden pairs put more than 2 on some line, for `97 · 2 = 194`,
  so no split of the experiment is covered.
* The preference is weak. To be silent at one hidden pair costs at most `√(96 / 97)` more than the
  `945.5` of the clock (`exists_one_silent`).

## Fewer values of `c`

With every `x` and only `b` values of `c` seen, units of one pair each are cheaper than a clock up
to `b = 9` and dearer from 10 on (`summands_turn`). The cheapest of all layers is the clock cut to
the seen values, at `96 √b` (`isLeast_of_summands`). By its scores it *is* the table of the seen
pairs (`scores_clockLayer_eq`), silent at the other `c`, and it costs less than the whole clock for
every `b < 97`. So where nothing is asked of the other values of `c`, knowing nothing of them is
cheaper, as the second sentence of the hypothesis says. Pairs hidden among the values in use, which
the switch of the experiment is about, are not treated here.

## Free weights for every pair, by the nuclear norm (`FreePairs`, `FreeTable`)

There the first sentence of the hypothesis is false. The scores of a table need at most
`96 √(n / 97)` and a clock at least `96 √97`, so the order never turns before the last pair is seen
(`freeTable_lt_clock`), and the cheapest scores of all are zero at every hidden pair
(`hidden_zero_of_least`). On the recorded splits the table is the cheaper one by at least 2.6
percent (`recorded_freeTable`).

## How it is proved

By duality (`Pairing`): each pair gets a weight, and a unit gets only so much out of the weighed
pairs for its sizes.

* On the recorded splits a seen pair has the weight `1` and a hidden one `-1`. The square of what a
  unit gets is sorted by the shift between two pairs with one answer (`Shifts`), and at each shift
  the hidden pairs are even enough over the rows and columns (`EvenTable`, `Flips`), which the
  kernel counts (`Masks`, `Tally`, `Splits`).
* With real weights a hidden pair has the weight `-9 / 20`, and the seen ones have weights between
  `0.8` and `1.4` such that all lines sum to the same (`SplitWeights`, `Splits.Weights`). What a
  unit gets is sorted by characters: a real function has at most half of its square at one, and of
  what is left of the weights it gets little (`Faint`, `WavePart`, `RealShares`, `RealBound`,
  `RealRoom`). For that the kernel squares matrices of 97 rows (`PackedPower`), and sums the
  products of rows at each lag (`PackedLags`). Mixed with even weights until the hidden pairs have
  the weight `0`, the same weights bound a layer of which nothing is known there (`RealLeast`).
* That the clock is the cheapest with complex weights is a theorem of `HiddenPairs`. It is carried
  over in `RecordedLeast`, after the kernel has repeated the shuffles of the ten seeds
  (`RecordedDraws`).
* For few hidden pairs the weights that certify the clock are zero there and are balanced over the
  three lines through each hidden pair (`Balance`), and a unit that mixes characters loses by it
  (`Mixed`, `Along`, `UnitBound`, `Certificate`).
-/
