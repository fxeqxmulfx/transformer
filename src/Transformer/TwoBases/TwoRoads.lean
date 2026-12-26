module

public import Transformer.TwoBases.TwoRoads.CosineCharacter
public import Transformer.TwoBases.TwoRoads.Costs
public import Transformer.TwoBases.TwoRoads.DivisionMemory
public import Transformer.TwoBases.TwoRoads.OtherWay
public import Transformer.TwoBases.TwoRoads.PriceReal
public import Transformer.TwoBases.TwoRoads.RoteReal

/-!
# Two roads to `a / b + c`: which half is learnt by rote?

Source: `experiments/capri_milli_convergence/tracks/roads.md`. A run learns one half of
`(a / b) + c` by a rule and the other by rote. 30 of 32 seeds divide by a character and add by a
table of the pairs `(x, c)`, `x = a / b`. 2 of 32 add by a clock and divide by a table of the pairs
`(a, b)`. This folder has the smallest network in which both roads exist, and what is proved of it.

* `Defs`: the network. A unit of the common road is a row of `a` times a row of `b` times a table
  of the 9,409 sums. A unit of the other road is a table of the 9,312 divisions times a row of `c`
  times a row of the candidate. Real weights, squared error, all questions.
* `Meeting`, `MeetingBound`: the two halves meet in the quotient, and are of one size.
* `Price`, `PriceCommon`, `PriceReal`: with complex weights the whole task costs exactly the same
  on both roads, and with real ones no less.
* `Slopes`, `Legendre`, `Sine`: with real weights the steepest unit of the common road is `√2` times
  as steep at the standstill as that of the other. It reads the Legendre symbol, the one real
  character that is not constant, and does not divide.
* `CharacterShares`, `RealRows`, `WithoutLegendre`, `RealCharacter`, `CosineCharacter`: without the
  symbol the common road is no steeper than the other, and each of the 94 characters that are not
  real is exactly as steep as a wave.
* `Apart`: the steepest unit of one road does not feel that of the other.
* `Lines`, `Flow`, `Size`, `Fate`, `Race`, `RaceStarts`: from starts on these two lines gradient
  flow with a weight decay keeps to them, and each road grows or dies as if it were alone. From the
  same start there are decays at which the common road grows and the other dies; with twice the
  start of the common road the other one grows.
* `Ahead`, `First`: without a weight decay both grow, and the common road is first.
  `OtherWay` has closed examples of the race the other way round.
* `Bowl`, `UnitBowl`, `HalfLearnt`, `Costs`: the state with one road's steepest unit grown is at
  rest. Without a weight decay it is a saddle, with one a local minimum of the whole network.
* `NeverAsked`, `Rote`, `RoteReal`: one road trained by itself with a weight decay gives the score
  `0` where the entry in its table was never asked for.
* `Memory`, `FreeDivisions`, `DivisionMemory`: a memory that takes the same share everywhere slows
  both roads by one factor. One of whole divisions favours the unit of the other road, once it has
  more than half of them.

**What is not here.** The share of 30 to 2 is not derived: that takes random starts, and here every
start is on a line. How the triples known by rote help a wave is not explained: only that taking
away an even share of what is left to learn gives it no advantage.
-/
