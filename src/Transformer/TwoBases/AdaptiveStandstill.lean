module

public import Transformer.TwoBases.AdaptiveStandstill.Examples
public import Transformer.TwoBases.AdaptiveStandstill.Momentum

/-!
# How long AdamW waits when a slope is hidden in the noise of the batches

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`. AdamW divides the slope by
the root of its second moment, and the noise of the batches fills that moment. So a mode of the
loss with a small mean slope moves at a speed proportional to signal over noise. This is a model of
one mode, with a signal, a noise for each window, a rate, a decay, a batch, and a wear that takes from
the mode what the size of the weights does not:

* `Model`: the model, `IsModeRun`. The share of the mode in the weights is multiplied by a factor and
  kicked by the noise. `Slope` has a loss with such a mode, `Batch` the noise of a batch from the draws
  of its windows, and `Plain` the simplest runs.
* `Threshold`: once the size of the weights is at rest the factor is above `1` if and only if
  `rate * decay / (2 - rate * decay) < batch * (signal / spread) ^ 2`, without added wear. Below it the
  share does not die out: it rests at the size that the noise keeps up (`RestSquare`).
* `Main`: above the threshold a least time to leave and a most time on the mean, both a logarithm
  over the growth. Below it a bound for the probability to have left, which is small only if the
  share to reach is several times the size at which the noise holds it.
* `Schedule`: for every schedule of rates the probability to have left is small as long as the windows
  seen are fewer than about `(spread / signal) ^ 2` times a logarithm, where that is positive.
* `Order`: the same bound below the threshold for a mode of higher order. `Momentum`: for a given
  shrink and pull it does not move the threshold.
* `Recipe`, `RecipeWait`, `RecipeLeave`, `Warmup`: with the numbers of the recipe, and the clearness
  that was fitted to the ten seeds, at least half of the runs have not left by update 17,000, or
  13,000 with the warmup, and the mean time to leave is at most 77,000. At ten times the decay hardly
  a run leaves. `Examples` has other closed cases.

The proofs for any place that grows by a factor and is kicked by a fresh noise: `Noise`, `Tails`,
`Windows`, `WindowTails` are about the noise, `Wait` is the least time, `LeastRise`, `Potential`,
`Rise`, `Climb`, `Leave` the most time, and `RestSquare`, `NextCosine`, `Never` are about a place that
shrinks.

**What this does not say.** That the networks of the study have such a mode, or what its clearness
is. The law of the size, one root for the whole mode, a root that is fixed before the batch is drawn,
and a noise that does not change are put into the model by hand. With the fitted clearness and no
added wear the model is refuted as an account of the recorded runs: at four times the decay they
leave much later than it allows. The source has the comparison.
-/
