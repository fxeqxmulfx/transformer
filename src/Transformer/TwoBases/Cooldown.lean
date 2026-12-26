module

public import Transformer.TwoBases.Cooldown.Examples
public import Transformer.TwoBases.Cooldown.GrowthExample
public import Transformer.TwoBases.Cooldown.RecipeExample

/-!
# What the falling rate of the last updates does near a minimum

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`. The ten recorded networks have wrong
seen triples after 400,000 updates and none after 441,047. Over the last tenth of the updates the rate
falls to `0` as a cosine. This is a model of what that does, with the noise of the batches kept.

* `Bowl`: AdamW along one direction near a minimum. The loss is a bowl that need not be a parabola, the
  root may swing as the past decides, and the noise is any that is fresh and bounded.
* `Main`: **the mean square of the distance from the minimum, from both sides**, for the recipe's
  schedule. If it begins near the rest of the first rate, it follows the rate down until some
  `(length ^ 2 / (pull * peak)) ^ (1 / 3)` updates before the end. At the end it is near the size that it
  has there, whatever the start. The two sides are apart by a factor of about `2` before and of `25` at the
  end, and by more if the pulls and kicks swing. `Seldom` bounds the chance to be far away.
* `Spread`, `Cosine`, `Slow`, `LastRates`, `Stall`, `Start`, `Rest`: the numbers behind this, for the mean
  square alone.
* `Normal`, `Tail`: for normal draws the chance of a wrong answer, exactly.
* `Count`, `TailPower`, `CountAlone`: the mean number of wrong answers after the spread has fallen, from
  the number before. It lies between a power of that number, which is next to `0` for the recipe, and that
  number. **The number before does not tell where** (`count_alone_does_not_tell`).
* `Recipe`, `RecipeCount`, `Constant`: with the numbers of the recipe the mean square falls at least 4.6
  times between the last two weight files. **For margins chosen by hand**, three and a half spreads each,
  between 100 and 120 triples are wrong on the mean at the first file and none at the last, but for a
  probability of `10⁻⁶`. With the same margins and a constant rate the mean stays between 100 and 140.

**What this does not say.** That the networks are near a minimum, that it stays where it is, or what
their pulls and margins are. There is no momentum, and the root is fixed before the batch is drawn. The
source compares the model with the weight files and the logs. In six of the ten seeds the scatter of
the margins falls as the model says, within a factor of 1.5 and with the pulls of a linear theory, and in
the other four less. The margins of a file have no normal law, and the wrong answers go later than the
model says for margins that are all alike.
-/
