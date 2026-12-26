module

public import Transformer.TwoBases.AdaptiveStandstill.Examples
public import Transformer.TwoBases.AdaptiveStandstill.Momentum
public import Transformer.TwoBases.AdaptiveStandstill.RecipeLeave
public import Transformer.TwoBases.AdaptiveStandstill.Slope

/-!
# How long AdamW waits when a slope is hidden in the noise of the batches

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`. AdamW divides the slope by
the root of its second moment, and the noise of the batches fills that moment. So a mode of the
loss with a small mean slope moves at a speed proportional to signal over noise. This is a model of
one mode, with a signal, a noise for each window, a rate, a decay and a batch:

* `Model`: the model, `IsModeRun`. The share of the mode in the weights is multiplied by a factor and
  kicked by the noise. `Slope` has a loss with such a mode, and `Batch` the noise of a batch, from
  the draws of its windows.
* `Threshold`: once the size of the weights is at rest the mode grows if and only if
  `rate * decay / (2 - rate * decay) < batch * (signal / spread) ^ 2`.
* `Main`: above the threshold a least time to leave and a most time on the mean, both a logarithm
  over the growth. Below it a time that is at least exponential in the square of the share to reach.
* `Schedule`: for every schedule of rates and every decay a least number of windows, about
  `(spread / signal) ^ 2` times a logarithm.
* `Order`: a mode of higher order has a hill in front of it. `Momentum` does not move the threshold.
* `Recipe`, `RecipeWait`, `RecipeLeave`: with the numbers of the recipe, and the clearness that was
  fitted to the ten seeds, half of the runs have not left by update 17,800, and the mean time to
  leave is at most 46,000. At ten times the decay hardly a run leaves. `Examples` has other closed
  cases.

The proofs for any place that grows by a factor and is kicked by a fresh noise: `Noise`, `Tails`,
`Windows`, `WindowTails` are about the noise, `Wait` is the least time, `LeastRise`, `Potential`,
`Rise`, `Climb`, `Leave` the most time, and `GaussianSquare`, `RestRate`, `Exponent`, `Never` the
time below the threshold.

**What this does not say.** That the networks of the study have such a mode, or what its clearness
is. The law of the size, one root for the whole mode, and a root that is fixed before the batch is
drawn are put into the model by hand. And the model is at odds with some of the recorded runs; the
source says with which.
-/
