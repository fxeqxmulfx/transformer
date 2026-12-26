module

public import Transformer.TwoBases.LeadsByDecay.Hidden
public import Transformer.TwoBases.LeadsByDecay.HiddenRow
public import Transformer.TwoBases.LeadsByDecay.OtherGroup
public import Transformer.TwoBases.LeadsByDecay.QuietRecorded
public import Transformer.TwoBases.LeadsByDecay.RealRatio
public import Transformer.TwoBases.LeadsByDecay.SevenEntropy

/-!
# The least weight decay of a layer that has to lead

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The runs are trained
with the cross-entropy, which asks that the right answer leads, and not that the scores are the labels. Which
layer of product units has the least weight decay then, and is it right at the hidden pairs?

**Complex weights.**
* `Waves`: beside every layer there is a clock with the same weight decay, whose scores are the means of those
  of the layer over all pairs.
* `AllSeen`: so with every pair seen no layer is better than a clock, for leads and for the cross-entropy.
* `LeastClock`: among the layers that lead by `1` at every pair one of least weight decay exists, a clock.
* `Hidden`: with pairs hidden, a layer that is much cheaper than every clock is wrong at a hidden pair.

**Real weights**, as in the runs.
* `ThreeUnitsNumbers`, `ThreeUnitsLoud`, `ThreeUnits`, `ThreeUnitsSum`: a wave of `q - x - c` alone costs real
  units at least what three equal ones cost.
* `RealPrice`: so a clock with real weights pays `3 ^ (1/3)` times as much for its waves as one with complex
  weights.
* `RealClocks`: this is what it costs, and with every pair seen no real layer is cheaper than all real clocks by
  more than this factor.
* `RealRatio`: with every pair seen the least clock with real weights costs exactly `6 ^ (1/3) = 1.817` times the
  least layer with complex ones.

**Modulo 7.**
* `SevenNumbers`, `SevenWaves`, `Seven`: the least weight decay with every pair seen is `27.33` with complex
  weights, and that of a clock with real weights `49.66`.
* `SevenWrong`: **with real weights and the one pair `(0, 0)` hidden a layer of weight decay `49.55` leads at the
  other 48 pairs and gives a wrong answer at the hidden one.** So weight decay alone does not make a clock, and
  it does not make the hidden answers right.
* `SevenEntropy`: the same for the cross-entropy at the seen pairs with a penalty on the weights, for every small
  enough coefficient. Some layer that is wrong at the hidden pair has a smaller value than all real clocks.

**What stays open.** Whether the least layer for the 8909 seen pairs of a recorded run is a clock, and right at the
hidden pairs. The searches found nothing cheaper there than a known clock, and nothing wrong at a hidden pair, and
no proof is given. Which waves a least clock modulo 97 has. Whether with real weights and every pair seen some
layer is cheaper than the clocks. And all of this is about the best layers, not about where training ends.
-/
