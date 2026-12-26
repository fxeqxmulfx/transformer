module

public import Transformer.TwoBases.HiddenPairs.DecayLeadsRecorded
public import Transformer.TwoBases.HiddenPairs.DecayReal
public import Transformer.TwoBases.HiddenPairs.DecaySilentLine
public import Transformer.TwoBases.HiddenPairs.DecaySilentWitness
public import Transformer.TwoBases.HiddenPairs.DecayWitness
public import Transformer.TwoBases.HiddenPairs.FewSeenRight
public import Transformer.TwoBases.HiddenPairs.HiddenLine
public import Transformer.TwoBases.HiddenPairs.LeastWitness
public import Transformer.TwoBases.HiddenPairs.NearWitness
public import Transformer.TwoBases.HiddenPairs.RecordedRuns
public import Transformer.TwoBases.HiddenPairs.SmallWeightDecayNumbers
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

**With the ordinary weight decay**, the sum of the squares of all weights, in place of the cost. The
clock has `3 |G| ^ (4/3)`.

* `DecayVolume`, `DecayAttained`, `DecayLeast`: under the condition above **no layer that fits the seen
  pairs has less weight decay than the clock, and one with no more is made of single characters and
  answers every hidden pair.** So the condition is the same as for the cost.
* `DecayLeastSets`: this for the sets above, among them the `500` pairs of each of the ten recorded seeds.
* `VolumeNear`, `DecayDisturbed`, `DecayChange`, `DecayNear`, `DecayObjective`, `DecayObjectiveSets`: right
  answers without an exact fit, for a layer that is no worse than the clock for half the squared errors of the
  seen pairs plus a small positive coefficient times the weight decay. **So every global minimum of this sum,
  with at least `97` units, answers the `500` recorded hidden pairs right**, when the coefficient is positive
  and at most `1 / 700000`. This needs a `Trade` for each hidden pair, as with the cost, so `HiddenLine` is not
  covered.
* `DecayClock`: as the coefficient goes to zero these minima come close to the clock in every weight. This
  needs no `Trade`, and has no number.
* `DecayLeads`, `DecayLeadsRecorded`: the bound is for scores that are the labels. With less weight decay than
  the clock of the labels has, a layer can lead by `1` at all pairs that a recorded run sees and be wrong at
  `100` of the `500` hidden ones, for a lead is cheaper than the labels. It is not the least layer for leads.
* `DecayReal`: with real weights, as the runs have them, every layer that fits the seen pairs has more weight
  decay than the complex clock. So these theorems do not say which real layer has the least.

Older and weaker, by the cost and by the number of the hidden pairs alone:

* `DecayLevels`, `DecayCost`: without any condition on the hidden pairs a layer that fits the seen ones has
  at least `3 ∑ (n z) ^ (1/3)`, with the number `n z` of seen pairs with the answer `z`.
* `DecayExcess`, `LeastDecay`, `SmallWeightDecay`, `SmallWeightDecayRight`, `SmallWeightDecayNumbers`: right
  answers for `7` hidden pairs modulo 97, or `20` with at most three on each line. The files above cover
  these too. For any three hidden pairs the coefficient `1 / 100000` is small enough.

With very few seen pairs on a line:

* `DecayFewSeen`, `DecaySilentLine`: with `s` seen pairs on some line and `3 s < |G| ^ (1/3)`, modulo 97
  with at most one, some layer has less weight decay than the clock. With none a least layer has no
  answer on the line.

**What it does not say.** It speaks of the best layers and of those near them, not of where training
ends. The loss for the weight decay is the squared error against the labels. For a cross-entropy, which asks
for leads, `LeadsByDecay` has the layer of least weight decay when every pair is seen: with complex weights it is
a clock. With pairs hidden it is not known, and with real weights it need not be a clock: modulo 7 with one pair
hidden a layer is cheaper than all real clocks and wrong at that pair. The hypothesis on the size does the
work: the runs of the recorded seeds without weight decay hide the same pairs and answer them as by guessing
(`RecordedRuns`). It is about one operation with `a / b` given and about complex weights. With
real weights and hidden pairs nothing here says that a clock is the cheapest layer. With every pair seen
`TablePrice.isLeast_real_of_all_seen` says it for the cost, among the layers that lead by `1`. For two layers
that have to find `a / b` themselves nothing is proved about hidden pairs. The network with attention and
rectified units is not covered.
-/
