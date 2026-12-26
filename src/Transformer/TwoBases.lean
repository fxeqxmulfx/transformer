module

public import Transformer.TwoBases.AdaptiveStandstill
public import Transformer.TwoBases.Clocks
public import Transformer.TwoBases.ConditionHiddenQuestions
public import Transformer.TwoBases.ConditionShareLimits
public import Transformer.TwoBases.ConditionSharp
public import Transformer.TwoBases.Cooldown
public import Transformer.TwoBases.Gauss
public import Transformer.TwoBases.HiddenDecay
public import Transformer.TwoBases.HiddenPairs
public import Transformer.TwoBases.HiddenScale
public import Transformer.TwoBases.LeadsByDecay
public import Transformer.TwoBases.Ledger
public import Transformer.TwoBases.Pace
public import Transformer.TwoBases.Roads
public import Transformer.TwoBases.SelfFed
public import Transformer.TwoBases.SelfFedCoins
public import Transformer.TwoBases.SelfFedEven
public import Transformer.TwoBases.SelfFedEvenApart
public import Transformer.TwoBases.SelfFedEvenLegs
public import Transformer.TwoBases.SelfFedEvenRoot
public import Transformer.TwoBases.SelfFedEvenRun
public import Transformer.TwoBases.SelfFedMoves
public import Transformer.TwoBases.SelfFedOwn
public import Transformer.TwoBases.SelfFedPrice
public import Transformer.TwoBases.SelfFedRest
public import Transformer.TwoBases.SelfFedRun
public import Transformer.TwoBases.SelfFedStep
public import Transformer.TwoBases.SelfFedTie
public import Transformer.TwoBases.SelfFedWall
public import Transformer.TwoBases.SelfFedWallAlong
public import Transformer.TwoBases.SelfFedWallDrift
public import Transformer.TwoBases.SelfFedWallMany
public import Transformer.TwoBases.SelfFedWallPower
public import Transformer.TwoBases.SelfFedWallRun
public import Transformer.TwoBases.SelfFedWallShare
public import Transformer.TwoBases.SelfFedWallWait
public import Transformer.TwoBases.SelfFound
public import Transformer.TwoBases.Standstill
public import Transformer.TwoBases.TableAtRest
public import Transformer.TwoBases.TablePrice
public import Transformer.TwoBases.Takeover
public import Transformer.TwoBases.TakeoverLaw
public import Transformer.TwoBases.TakeoverLogistic
public import Transformer.TwoBases.TakeoverPace
public import Transformer.TwoBases.TwoRoads
public import Transformer.TwoBases.Valley
public import Transformer.TwoBases.WeightSize

/-!
# Capri-Milli computes a / b + c in two bases

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`). The note's mathematics, in the order of its
sections; the arguments about a network's scores hold for any scores:

* `Gauss`: every Gauss sum of a nontrivial Dirichlet character and a nonconstant additive wave
  modulo 97 has size `√97`, so a character is all 96 nonconstant waves in equal amounts and a wave
  is all 96 characters in nearly equal amounts (§ *Can one wave be simple in both bases?*).
* `Clocks`: an additive clock of the distance `q − (a / b + c)`, and a Dirichlet clock of the notch
  `log(q − c) − log(a / b)`, are each right on one triple exactly when they are right on all
  (§ *Two roads to the answer*).
* `Ledger`: the parts of the scores that depend on `a`, `b`, `c` or the quotient alone, besides the
  candidate, lift the answers by exactly 0 over the table (§ *What eats the clock's lead?*).

Of the switch from the table of the pairs to the clock, `experiments/capri_milli_mixed/README.md`,
§ *The switch to the clock*:

* `Roads`: the clocks are the scores that no shift of the pair and its answer changes, so one right
  pair gives every other, and the part of the scores that is no clock takes from the hidden pairs
  what it gives the seen ones.
* `TakeoverLaw`, `Takeover`, `TakeoverLogistic`: in a model of two numbers, a clock and a table that
  share a seen pair's margin, each of units of two factors, the table never falls without a decay that
  pulls on both and dies with it. The network keeps to this only before its switch, and its weight
  decay is no such pull.
* `HiddenScale`, `HiddenDecay`: on the weights whose scale the scores do not see, AdamW's decay is a
  growing rate, whatever the others do.
* `WeightSize`: without the decay such weights grow on a line, and with it they come to rest.
* `Valley`: on a road with walls the drift goes by the square of the step, and not by the noise.
* `Pace`: so the decay sets how fast training goes, not where; without it the same road takes
  `(e^(rest · t) − 1) / rest` updates in place of `t`.
* `TakeoverPace`: the clock and the table at that pace. The table dies without weight decay too.
* `TableAtRest`: the same two numbers for units of three factors. There a clock beside a table has to
  pass a least share of the lead, or it dies, and at the coefficient `0.01` of the decay both die. The
  recorded seeds that keep the table show no such share. If all weights of a layer may move, the
  plain table is a strict saddle under the squared error, and so is the layer that it comes to under
  the cross-entropy when the hidden pairs, if any, have a symmetry.
* `SelfFed`, `SelfFedRun`: if the clock gains on the table by its own share, the wait before the
  switch is as long as the clock starts small, and the end of it always as short.
* `SelfFedStep`, `SelfFedEven`, `SelfFedEvenRun`: under right labels, with a clock and a table that
  are products of two factors and noisy steps of a fixed size, the log of the clock and the sum of
  those of the table's entries cannot both go faster, whatever the loss.
* `SelfFedEvenRoot`, `SelfFedEvenLegs`, `SelfFedEvenApart`: the same of the table's root mean
  square, which the runs read, while the clock grows and speeds up, if each pair is pulled by the
  loss of its own margin. Under other pulls it is not so.
* `SelfFedRest`, `SelfFedTie`: the rate of the two while the margin rests, in which no loss is left.
  In this model a slow switch means that the loss and the blur nearly cancel in both parts at every
  share.
* `SelfFedWall`, `SelfFedPrice`, `SelfFedWallDrift`, `SelfFedWallShare`, `SelfFedWallRun`,
  `SelfFedWallWait`: where the loss holds the margin of one pair from both sides, the noise of the
  steps moves the balance by the clock's own share, if each part is an exponential of its place and
  one number divides the whole gradient. No gain and ratio of it fit seed 4.
* `SelfFedWallPower`, `SelfFedWallAlong`, `SelfFedWallMany`: that law comes from the exponentials
  and not from the loss or the steps, noise along the road leaves it, and thousands of pairs under
  one clock end it.
* `SelfFedMoves`, `SelfFedCoins`, `SelfFedOwn`: with a denominator for each weight, as AdamW has it,
  a small clock grows at one rate and not by its share.

When the scores of a model answer every question, for a clock `F(d)`, the mean score at each
distance `d` from the answer, and the rest that it leaves:

* `ConditionClock`, `ConditionTilt`: a gap of the clock above twice the largest rest is enough, two
  is the best constant, and right answers everywhere make the clock right.
* `ConditionUnseen`, `ConditionSharp`: with a margin `m` on the seen questions, a rest below
  `m / min (4, 2 N / |S|)` is enough for the unseen ones, and the constant is the best.
* `ConditionShare`, `ConditionErrors`, `ConditionShareLimits`: the clock's share of the squares and
  its gap bound the number of wrong answers; the share alone does not.
* `ConditionPairs`, `ConditionHidden`, `ConditionHiddenQuestions`: a table of the pairs answers the
  pairs that have a seen question, however large the rest, and what it gives them it takes from the
  hidden pairs.

That the best layer of product units for the seen pairs answers the hidden ones, how many may be hidden,
and where it fails, is in `HiddenPairs`.

Which layer has the least weight decay when it only has to lead, as the cross-entropy asks, is in
`LeadsByDecay`: with every pair seen and complex weights a clock. With real weights and one pair hidden modulo 7
a layer is cheaper than every real clock and wrong at that pair.

Whether the clock is the cheaper of the two roads, by the size of the weights:

* `TablePrice`: the least size at which a layer leads by `1` at the seen pairs. On the recorded
  splits, by the product of the three sizes, the cheapest layer of product units that is silent at
  the hidden pairs costs more than the clock, by 0.8 to 38 percent with real weights and by 3.6 to
  53 percent with complex ones. With complex weights the clock is the cheapest of all layers that
  lead at the seen pairs of these splits, so a wrong winner at a hidden pair costs more. With real
  weights that is open, and so is the order for the plain weight decay. With free weights for each
  pair the silent scores are the cheaper ones. The table that the experiment takes out of the scores
  is not among these layers: by itself it is wrong at some seen pair of every recorded split.

That a network of product units finds the characters and the waves itself, from plain labels, is in
`SelfFound`.

What tells the standstill at 2/97 of the answers from progress, and how long gradient flow of a small
product network stays there, is in `Standstill`. How long AdamW waits, in a model of one mode whose
slope is small beside the noise of the batches, is in `AdaptiveStandstill`. With the numbers fitted to
them the recorded networks do not follow that model at other decays and batches.

What the falling rate of the last updates does near a minimum, in a model that keeps the noise of the
batches, is in `Cooldown`.

Which half of `(a / b) + c` a run learns by rote, the sums `(x, c)` or the divisions `(a, b)`, is the
question of `TwoRoads`: a network of units of both kinds, what each road costs, how steep it is, which
one grows first and where each half-learnt state rests.

The certificate that a held-out loss below `ln 2 / N` makes every held-out answer right is
`Transformer.DirichletClocks.forall_correct_of_mean_lt`, for any scores.
-/
