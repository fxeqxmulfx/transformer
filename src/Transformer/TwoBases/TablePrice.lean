module

public import Transformer.TwoBases.TablePrice.ClockHeight
public import Transformer.TwoBases.TablePrice.DecayNumbers
public import Transformer.TwoBases.TablePrice.FewHidden
public import Transformer.TwoBases.TablePrice.RealWitnesses
public import Transformer.TwoBases.TablePrice.Recorded
public import Transformer.TwoBases.TablePrice.RecordedPairTerm
public import Transformer.TwoBases.TablePrice.RecordedReal
public import Transformer.TwoBases.TablePrice.WrongWinnerPrice

/-!
# Is the clock the cheaper solution of `(a / b + c) mod 97`?

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E: "The clock wins because it is
cheaper: at the same size of the weights it gives every pair a larger margin than a table of 9,409
entries can. With fewer values of `c` or `x` the table is cheaper and the switch does not come."

The scores are a function of the pair `(x, c)`, `x = a / b`, and of the candidate `q`. A *clock* is
a function of `q - x - c`. A *table* in the experiment is scores that know each seen pair by itself
and nothing of the hidden ones. A layer of either kind must lead every wrong candidate by `1` at the
seen pairs, and the theorems compare the least sizes at which some layer does. They are about least
sizes and not about training: none says that a run ends at a least one, and the trained network,
with its attention, softmax and RMSNorm, is not among the models.

**In short.** It depends on how the pair is made, and the difference may be small. If a unit must
multiply something it reads of `x` by something it reads of `c`, then on each of the ten recorded
splits the clock is the cheaper one. The cheapest layer that is silent at the 500 hidden pairs costs
between `1.008` and `1.38` clocks with real weights, as in the network, and between `1.036` and
`1.53` with complex ones. If a network could hold free weights for each pair, the scores of the
table would be the cheaper ones, by at least 2.6 percent.

## The recorded splits, by the product of the three sizes (`Layer.price`)

* A layer that leads by `1` at the 8,909 seen pairs, and lifts the hidden answers above the mean
  candidate by nothing on the mean, costs more than `1.036` clocks (`recorded_silent_price`). Some
  layer with exactly the scores of a table costs less than `1.53` (`recorded_same_scores`).
* **So a layer no dearer than the clock knows something of the hidden pairs**: it lifts their
  answers by more than `3 / 5` on the mean, where the clock lifts them by `96 / 97`
  (`recorded_hidden_lift`). That each hidden answer then wins is not shown.
* With real weights a layer that leads at the seen pairs and lifts the hidden answers by nothing on
  the mean costs more than `1.008` clocks with real weights (`recorded_real_dearer`), and some layer
  with the scores of a table less than `1.38`. One that is no dearer than the clock lifts the hidden
  answers by more than `0.32` on the mean (`recorded_real_hidden_lift`). Whatever it does there, a
  layer that leads at the seen pairs costs more than `0.988` clocks (`recorded_real_least`).
* **A table as the experiment has it is not silent but wrong at the hidden pairs.** It is a term of
  the scores whose lifts sum to nothing over all pairs. A layer with such scores that leads at the
  seen pairs costs more than `2.94` clocks with real weights and more than `4.17` with complex ones
  (`recorded_sunk_price`), and some layer does it for less than `8.01` (`exists_sunk`).
* **Being wrong is another matter when it only means that a wrong candidate wins.** The answer may
  then be lifted all the same, and a wrong winner at each hidden pair is had for less than `1.17`
  clocks with real weights (`wrong_winner_price`). Whether it costs more than one is open.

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
* With real weights a hidden pair has the weight `-9 / 20`, and the seen ones have weights near `1`
  such that all lines sum to the same (`SplitWeights`, `Splits.Weights`). What a unit gets is sorted
  by characters: a real function has at most half of its square at one, and of what is left of the
  weights it gets little (`Faint`, `WavePart`, `RealShares`, `RealBound`, `RealRoom`). For that the
  kernel squares matrices of 97 rows (`PackedPower`), and sums the products of rows at each lag
  (`PackedLags`).
* For few hidden pairs the weights that certify the clock are zero there and are balanced over the
  three lines through each hidden pair (`Balance`), and a unit that mixes characters loses by it
  (`Mixed`, `Along`, `UnitBound`, `Certificate`).
-/
