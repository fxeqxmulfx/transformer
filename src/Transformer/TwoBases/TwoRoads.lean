module

public import Transformer.TwoBases.TwoRoads.BesideLearnt
public import Transformer.TwoBases.TwoRoads.CosineCharacter
public import Transformer.TwoBases.TwoRoads.Costs
public import Transformer.TwoBases.TwoRoads.CutRows
public import Transformer.TwoBases.TwoRoads.DecayPrice
public import Transformer.TwoBases.TwoRoads.OtherWay
public import Transformer.TwoBases.TwoRoads.RealPrices
public import Transformer.TwoBases.TwoRoads.RoteReal
public import Transformer.TwoBases.TwoRoads.StandstillState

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
* `Price`, `PriceCommon`, `DecayPrice`: with complex weights the whole task costs exactly the same
  on both roads, in the size of the products and in weight decay.
* `LeastRoads`, `LeastLoss`: with complex weights, all questions and any weight decay up to `100`
  each road alone, learnt to its end, is a least loss of the network, and both losses are equal.
* `PriceReal`, `RealPrices`: with real weights nothing is cheaper than these bounds, and in the size
  of the products the common road is cheaper than the other by about one part in 320. That is the
  Legendre symbol.
* `CappedSums`, `HeightSums`, `Heights`, `QuotientTable`, `KeptFamilies`, `KeptLabels`,
  `ComplexRoads`, `TableDistance`, `RealCosts`, `Phases`, `CheapCommon`: the tools for these.
* `Slopes`, `Legendre`, `Sine`: with real weights the steepest unit of the common road is `√2` times
  as steep at the standstill as that of the other. It reads the Legendre symbol, the one real
  character that is not constant, and does not divide.
* `CharacterShares`, `RealRows`, `WithoutLegendre`, `RealCharacter`, `CosineCharacter`: without the
  symbol the common road is no steeper than the other, and each of the 94 characters that are not
  real is exactly as steep as a wave.
* `Apart`: the steepest unit of one road does not feel that of the other.
* `Lines`, `Flow`, `Size`, `Fate`, `Race`: from starts on these two lines gradient flow with a
  weight decay keeps to them, and each road grows from above a rim of its own or dies, whatever size
  the other has on its line. So on these lines the roads do not compete.
* `RaceStarts`, `EqualStarts`: equal starts from which both grow, only the common road grows, or
  both die, and the head start that the other road needs, a factor near `√2` at least.
* `Ahead`, `First`: without a weight decay both grow, and from an equal start the common road is
  first. `OtherWay` has closed examples of the opposite.
* `BesideLearnt`: what one road has learnt is missing from the pull of the other. This is the one
  place where a road takes something from the other.
* `Bowl`, `UnitBowl`, `SteepestUnit`, `StandstillState`, `Costs`: the state with one steepest unit
  of a road at work, a first step and no learnt half, is at rest. Without a weight decay it is no
  local minimum, with one it is. The standstill is the same in both.
* `NeverAsked`, `Rote`, `RoteReal`: one road trained by itself with a weight decay gives the score
  `0` where the entry in its table was never asked for.
* `Memory`, `EvenMemory`: a memory that takes the same share everywhere shrinks both gains by one
  factor. It never helps the other road, and with a weight decay it can cost it its growth.
* `FreeDivisions`, `DivisionMemory`, `CutRows`: beside a memory of whole divisions a sine can be
  steeper than the uncut Legendre unit. If the divisions left are those by some denominators, a unit
  of the common road with a cut row is `√2` times as steep as the sine again.

**What the roads have to give differs between the files.** In `networkLoss` the guess of the
standstill is given and the roads learn what it misses. In `Rote` and in the prices of the plain
labels there is no guess, and one road or both have to give the labels.

**What is not here.** The share of 30 to 2 is not derived: that takes random starts, and here every
start is on a line. The costs do not give it either: they are equal or nearly so, and they are of
the end of a road. With real weights it is open which road needs the lower weight decay, and what
the least loss is. How the triples known by rote help a wave is not explained, only that it is not
by taking away an even share of what is left to learn.
-/
