module

public import Transformer.TwoBases.Standstill.Count
public import Transformer.TwoBases.Standstill.OneWay
public import Transformer.TwoBases.Standstill.Ranking
public import Transformer.TwoBases.Standstill.Slope

/-!
# Why training on a / b + c stands still at 2/97

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A. For tens
of thousands of updates the network answers `q = c` when `a = 0` and guesses elsewhere, which is
right on 2/97 of the questions. In the order of the argument:

* `Defs`, `Signal`: this guess is the mean of the right answers over `b`. What it misses of the
  labels adds up to `0` over each of `a`, `b`, `c` and the candidate, so scores that never use the
  three numbers together (`LacksQuotient`) hold nothing of it.
* `Floor`: the mean cross-entropy of such scores is above `96 / 97 · log 96 ≈ 4.517`, comes as near
  to it as one likes, and never gets there.
* `Count`, `Ranking`: a reply that does not read `b` is right on 2/97 of the questions at most, and
  one that does not read `a` or does not read `c` on 1/97. But a sum of functions of two numbers
  each can have the right answer first on 49/97 of the questions with a loss as near to that bound
  as one likes: a bound for the loss is no bound for the count.
* `Slope`: the loss moves with such a change of the scores as it would with labels drawn from the
  guess. In two layers of product units neither the reading of `a` alone nor that of `b` alone
  lowers the loss below the bound, whatever the change; both together can give every answer.
* `Growth`, `Wait`, `Flow`, `Path`, `Ray`, `OneWay`: the time to leave a saddle where a product of
  `power + 2` parts is missing, for gradient flow on a squared error: at least
  `(1 / start ^ power - 1 / finish ^ power) / (power · gain)` from every start of the size `start`,
  or `log (finish / start) / gain` for two parts, and no longer than that, up to a factor near `1`,
  along the best direction.

**What this does not say.** The times are those of gradient flow on the squared error of all the
questions. AdamW divides each step by the size of the slope, so a small slope alone does not hold it
back, and the noise of a batch and of a random half of the questions gives slopes of its own.
-/
