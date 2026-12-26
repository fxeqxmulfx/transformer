module

public import Transformer.TwoBases.TwoRoads.Costs
public import Transformer.TwoBases.TwoRoads.First
public import Transformer.TwoBases.TwoRoads.RoteReal

/-!
# Two roads to `a / b + c`: which half is learnt by rote?

Source: `experiments/capri_milli_convergence/tracks/roads.md`, provisional. A run learns one half of
`(a / b) + c` by a rule and the other by rote. 30 of 32 seeds divide by a character and add by a
table of the pairs `(x, c)`, `x = a / b`. 2 of 32 add by a clock and divide by a table of the pairs
`(a, b)`. This folder has the smallest network in which both roads exist, and what is proved of it.

* `Defs`: the network. A unit of the common road is a row of `a` times a row of `b` times a table of
  the 9,409 sums. A unit of the other road is a table of the 9,312 divisions times a row of `c`
  times a row of the candidate.
* `Meeting`, `MeetingBound`: the two halves meet in the quotient, and are of one size.
* `Slopes`, `Legendre`, `Sine`: how steep each road is at the standstill, with real weights.
* `Apart`: the steepest unit of one road does not feel that of the other.
* `Lines`, `Flow`, `Size`, `Fate`, `Race`, `RaceStarts`: from starts on these two lines gradient flow
  with a weight decay keeps to them, and each road grows or dies as if it were alone. From the same
  start there are decays at which the common road grows and the other dies; with twice the start of
  the common road the other one grows.
* `Ahead`, `First`: without a weight decay both grow, and the common road is first.
* `Bowl`, `UnitBowl`, `HalfLearnt`, `Costs`: the state with one road's steepest unit grown is at rest.
  Without a weight decay it is a saddle, with one a local minimum of the whole network.
* `NeverAsked`, `Rote`, `RoteReal`: one road trained by itself with a weight decay gives nothing for
  a question whose entry in its table was never asked for.
-/
