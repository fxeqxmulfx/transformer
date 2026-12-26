module

public import Transformer.TwoBases.Cooldown.BowlExample
public import Transformer.TwoBases.Cooldown.Examples

/-!
# What the falling rate of the last updates does near a minimum

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`. The ten recorded networks have wrong
seen triples after 400,000 updates and none after 441,047. Over the last tenth of the updates the rate
falls to `0` as a cosine. This is a model of what that does, with the noise of the batches kept.

* `Bowl`: AdamW along one direction near a minimum. The loss is a bowl that need not be a parabola, the
  root may swing as the past decides, and the noise is any that is fresh and bounded.
* `Main`: **the mean square of the distance from the minimum, from both sides**, for the recipe's
  schedule. It follows the rate down until some `(length ^ 2 / (pull * peak)) ^ (1 / 3)` updates before
  the end, and stays then near the size that it has there. `Seldom` bounds the chance to be far away.
* `Spread`, `Cosine`, `Slow`, `LastRates`, `Stall`: the numbers behind this, for the mean square alone.
* `Normal`, `Tail`: for normal draws the chance of a wrong answer, exactly.
* `Count`, `TailPower`, `CountAlone`: the mean number of wrong answers after the spread has fallen, from
  the number before. It lies between a power of that number and that number, and **the number before does
  not tell where** (`count_alone_does_not_tell`).
* `Recipe`, `RecipeCount`: with the numbers of the recipe the mean square falls at least 4.6 times
  between the last two weight files. If all margins at the minimum are three and a half spreads, between
  100 and 1000 triples are wrong on the mean at the first file and none at the last, but for a
  probability of `10⁻⁶`. At a constant rate they would stay wrong.

**What this does not say.** That the networks are near a minimum, that it stays where it is, or what
their pulls and margins are. There is no momentum, and the root is fixed before the batch is drawn. The
source compares the model with the weight files and the logs. In six of the ten seeds the scatter of
the margins falls as the model says, within a factor of 1.5 and with the pulls of a linear theory, and in
the other four less. The margins of a file have no normal law, and the wrong answers go later than the
model says.
-/
