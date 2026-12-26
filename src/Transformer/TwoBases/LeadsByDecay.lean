module

public import Transformer.TwoBases.LeadsByDecay.Hidden
public import Transformer.TwoBases.LeadsByDecay.LeastClock

/-!
# The least weight decay of a layer that has to lead

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The runs are trained
with the cross-entropy, which asks that the right answer leads, and not that the scores are the labels. Which
layer of product units has the least weight decay then, and is it right at the hidden pairs?

* `Waves`: beside every layer there is a clock with the same weight decay, whose scores are the means of those
  of the layer over all pairs.
* `AllSeen`: so with every pair seen no layer is better than a clock, for leads and for the cross-entropy.
* `LeastClock`: among the layers that lead by `1` at every pair one of least weight decay exists, a clock.
* `Hidden`: with pairs hidden, a layer that is much cheaper than every clock is wrong at a hidden pair.
-/
