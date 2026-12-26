module

public import Transformer.TwoBases.Standstill.Count
public import Transformer.TwoBases.Standstill.ReadingsMode
public import Transformer.TwoBases.Standstill.OnePart
public import Transformer.TwoBases.Standstill.OneWay
public import Transformer.TwoBases.Standstill.Ranking
public import Transformer.TwoBases.Standstill.Slope
public import Transformer.TwoBases.Standstill.UnitSpeed

/-!
# Why training on a / b + c can stand still at 2/97

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A. For tens
of thousands of updates the network answers `q = c` when `a = 0` and guesses elsewhere, which is
right on 2/97 of the questions. In the order of the argument:

* `Defs`, `Signal`: this guess is the mean of the right answers over `b`. What it misses of the
  labels adds up to `0` over each of `a`, `b`, `c` and the candidate, so scores that never use the
  three numbers together (`LacksJointUse`) hold nothing of it. They may use `a / b`, but not with
  `c`.
* `Floor`, `Near`: the mean cross-entropy of such scores is above `96 / 97 · log 96 ≈ 4.517`, comes
  as near to it as one likes, and never gets there.
* `Count`, `Ranking`: a reply that does not read `b` is right on 2/97 of the questions at most, and
  one that does not read `a` or does not read `c` on 1/97. But a sum of functions of two numbers
  each can have the right answer first on 49/97 of the questions with a loss as near to that bound
  as one likes, though never at all: a bound for the loss is no bound for the count.
* `Slope`, `OnePart`: the loss moves with such a change of the scores as it would with labels drawn
  from the guess. In two layers of product units neither the reading of `a` alone nor that of `b`
  alone lowers the loss below the bound, whatever the change; both together can give every answer.
* `Lift`: what the guess misses lengthens no function by more than `√97`. So a product of parts of
  the size `1` holds a signal of at most `√97`, which a character and a wave reach (`Character`,
  `Mode`).
* `Growth`, `Wait`, `Flow`, `Stay`: the least time to leave a saddle where a product of `power + 2`
  parts is missing, for gradient flow on a squared error, from every start of the size `start`:
  `(1 / start ^ power - 1 / finish ^ power) / (power · gain)`, or `log (finish / start) / gain` for
  two parts. `Path`, `Ray`, `OneWay`: no longer than that, up to a factor near `1`, along the best
  direction.
* `Size`, `Parts`, `Way`, `Network`, `Standing`: this for two layers of product units beside tables
  of any two of the numbers. A way through multiplies six parts, so the first derivative at the
  standstill that is not `0` is the sixth, and the least time, for the units to grow and for the
  loss to fall, is `1 / (4 · √97 · start ^ 4)`. The size is that of all weights together, so this is
  long only for a network that starts small as a whole.
* `OneMode`: one character with one wave grows in that time. It takes `48.5` of the 442,320 of the
  loss, so this is no time in which the loss leaves the standstill.
* `Readings`, `ReadingsMode`: with only the two readings missing the order is the second, and the
  time is `log (1 / start) / √97`.
* `UnitSpeed`: a descent that divides the slope by its size takes a mode from `start` to `finish` in
  the time `√6 · (finish - start)`, however small the start is.

For Capri-Milli v3 itself `Transformer.CapriMilli.V3.BlindLoss` has the bound of the loss, of the
count, and the first derivative, at checkpoints whose attentions read only whether a number is `0`.
One of them answers 2/97 of the questions right, has nearly the least loss, and feels the right
answers in the second derivative (`BlindLossCurve`). So the order of six is one of the product
network with all parts near `0`, and need not hold where the recorded networks stand still.

**What this does not say.** The times are those of gradient flow on the squared error, summed over
all the questions. AdamW divides each step by a running size of the slope. The simplest rule of that
kind takes a mode out without a wait (`UnitSpeed`), so a small slope alone does not explain the wait
of the recorded runs. A slope that is small beside its own noise may: `TwoBases.AdaptiveStandstill`
proves such a wait in a model of one mode, but not that the networks follow the model. A random half
of the questions gives slopes of its own. That a random start turns to a character is not shown
either. And how long a network takes until its loss falls visibly is bounded from below only.
-/
