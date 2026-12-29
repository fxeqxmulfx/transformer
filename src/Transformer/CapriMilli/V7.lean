module

public import Transformer.CapriMilli.V7.Causality
public import Transformer.CapriMilli.V7.Geometry
public import Transformer.CapriMilli.V7.Division

/-!
# Capri-Milli v7 (Norm-E)

Field Notes, *Normalize on write, scale on read* and *Capri-Milli v7.
Leave out one seed and the winner changes*. Reference implementation in
`experiments/capri_milli_v7`. The six linear maps of each layer, eight
feedback controllers, read priors, token attention and tied classifier
are explicit. `Model.logits` takes the number of additional passes, so
the five-pass setting uses four. At all pass counts the final history
has an embedding and eight writes.

The forward theorems concern real arithmetic. The independent module
`Division` derives finite comparisons from the published counts. Neither
the training process nor the conjectured effect of model capacity is
part of these claims.
-/
