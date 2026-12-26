module

public import Transformer.TwoBases.HiddenPairs.FewSeenRight
public import Transformer.TwoBases.HiddenPairs.HiddenLine
public import Transformer.TwoBases.HiddenPairs.LeastWitness
public import Transformer.TwoBases.HiddenPairs.NearWitness
public import Transformer.TwoBases.HiddenPairs.RecordedRuns
public import Transformer.TwoBases.HiddenPairs.SolutionWitness

/-!
# Why right answers on the seen pairs carry over to hidden ones

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units, and
`experiments/capri_milli_mixed/README.md`, § *Pairs `(x, c)` held out whole*, for the hidden pairs of
the runs. The layer is that of `SelfFound`: units that multiply three complex numbers, one of
`x = a / b`, one of `c` and one of the candidate. Its cost is the sum over the units of the product of
their three sizes. Some pairs `(x, c)` are hidden. When does the best layer for the seen pairs answer
them?

**The condition** is on the set of pairs alone (`Defs`, `Direction`). It is enough that the seen pairs
carry weights with the same total on every row, column and answer, and that in one of these directions
the weights are near `1` in the mean square, within `√2 - 1`.

**What follows from it**

* `Least`: a layer that fits the seen pairs costs at least `|G| ^ (3/2)`, as if every pair were seen,
  and at this cost it is made of single characters and answers every hidden pair.
* `Margin`, `MarginClock`, `EvenClock`: the same for the largest margin on the seen pairs at a given
  cost, when the weights of the seen pairs are also positive. The hidden pairs get exactly this margin.
* `NearLeast`, `SmallDecay`: near the least cost, and with a small decay on the cost, the error at a
  hidden pair is at most in proportion to what is missing. This needs a `Trade` for the hidden pair
  besides: numbers on the seen pairs that stand in for it.

**Sets that satisfy it**

* `FewHidden`, `NearFewHidden`: at most a tenth of each row, column and answer is hidden.
* `FiveHundred`: 500 pairs of 9409, spread as evenly as a random draw mostly spreads them.
* `Recorded`, `RecordedRuns`: the 500 pairs that each of the ten recorded seeds hides, drawn and
  counted by the kernel.
* `HiddenLine`: all hidden pairs on one line, of which `s` with `6 |G| ≤ s²` pairs are seen: modulo 97
  it is enough to see 25 of 97.

**Sets for which the clock is not the least layer**

* `FewSeen`: when fewer than `√|G|` pairs of some line are seen, a layer that is no clock fits the seen
  pairs at a smaller cost: modulo 97 when at most 9 are seen.
* `FewSeenRight`: this cheaper layer still puts the right answer of every hidden pair first, unless no
  pair of the line is seen. So `FewSeen` is about the clock and not about wrong answers.
* `SilentLine`: when a line is hidden whole, a least layer scores `0` on it.

So for the clock to be the least layer, when all pairs off one line are seen, between `√|G|` and
`2.45 √|G|` pairs of the line have to be seen. Whether the least layer still ranks the hidden answers
of the line right when fewer are seen, but at least one, is open.

**What it does not say.** It speaks of the best layers and of those near them, not of where training
ends. The hypothesis on the size does the work: the runs of the recorded seeds without weight decay
hide the same pairs and answer them as by guessing (`RecordedRuns`). It is about one operation with
`a / b` given, about complex weights and about a cost that is not the weight decay of Capri-Milli. The
network with attention and rectified units is not covered.
-/
