module

public import Transformer.TwoBases.TablePrice.FewHidden
public import Transformer.TwoBases.TablePrice.FreeTable
public import Transformer.TwoBases.TablePrice.Numbers

/-!
# Is the clock the cheaper solution of `(a / b + c) mod 97`?

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E: "The clock wins because it is
cheaper: at the same size of the weights it gives every pair a larger margin than a table of 9,409
entries can. With fewer values of `c` or `x` the table is cheaper and the switch does not come."

The scores are read as a function of the pair `(x, c)`, `x = a / b`, and of the candidate `q`. A
*table* reads one pair in each unit, a *clock* is a function of `q - x - c`, and each must lead
every wrong candidate by `1` at the `n` seen pairs. The theorems compare the least sizes that do
this. They are about least sizes and not about training: none says that a run ends at a least one,
and the trained network, with its attention, softmax and RMSNorm, is not among the models.

**In short.** It depends on how the pair is made. If a unit must multiply something it reads of `x`
by something it reads of `c`, the clock is the cheaper one from 951 of the 9,409 pairs on. If a
network could hold free weights for each pair, the table would be the cheaper one until all pairs
are seen.

## Product units, by the product of the three sizes (`Layer.price`)

* A table costs exactly `√(96 / 97) · n` (`isLeast_table`), a clock exactly `96 √97` whatever `n`
  is (`isLeast_clock`). So the order turns between 950 and 951 pairs (`price_turns`).
* With real weights a table costs the same and a clock `√2` times as much (`isLeast_real_clock`),
  and the order turns between 1,344 and 1,345 pairs (`real_price_turns`).
* On the recorded split, 8,909 seen pairs, a table costs more than 9 clocks, and every layer whose
  units read at most 86 of the 97 values of `x` or of `c` costs more than one (`recorded_pairs`).
* When every pair is seen, no layer at all is cheaper than the clock (`isLeast_of_all_seen`), and
  none that has to be right on `n` pairs costs less than `n / 9409` of it
  (`Layer.Leads.card_le_of_reads`).
* **The cheapest layer answers pairs it never saw.** If on each line, the pairs with one `x`, with
  one `c` or with one answer, at most 2 of the 97 pairs are hidden, no layer that leads at the seen
  pairs is cheaper than the clock, and each one as cheap is a clock and leads at the hidden pairs
  too (`isLeast_of_few_hidden`, `isClock_of_few_hidden`). A random split of 500 hidden pairs has
  more than 2 on some lines, so the recorded split is not covered.
* **Fewer values of `c`.** With every `x` and only some summands seen, the clock that reads those
  summands is the cheapest of all layers, for any number of them (`isLeast_of_summands`). So for
  the least size the second sentence of the hypothesis is false.

## Product units, by the plain weight decay (`Layer.decay`)

The sum of all squares favours few loud units. A table needs `3 (96 / 97) ^ (1/3) · n`
(`isLeast_decay_table`). Up to 96 pairs it is the cheaper one, and from 443 pairs on the clock of
all 96 waves is, or from 886 on the one with real weights (`decay_turns`). Between these numbers
the order is open, for the clock of the least weight decay is not known.

## Free weights for every pair, by the nuclear norm (`FreePairs`, `FreeTable`)

There the first sentence of the hypothesis is false. A table needs at most `96 √(n / 97)` and a
clock at least `96 √97`, so the order never turns before the last pair is seen
(`freeTable_lt_clock`), and the cheapest scores of all are zero at every hidden pair
(`hidden_zero_of_least`).

## How it is proved

By duality (`Pairing`): each seen pair gets a weight, and a unit gets only so much out of the
weighed pairs for its sizes. For few hidden pairs the weights that certify the clock are found by
balancing them over the three lines through each hidden pair (`Balance`), and a unit that mixes
characters loses by it (`Mixed`, `Along`, `Certificate`).
-/
