module

public import Transformer.CapriMilli.V3.Cap
public import Transformer.CapriMilli.V3.Clock

/-!
# Capri-Milli v3

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, with the layout and AdamW of
`experiments/capri_milli_v2/capri_milli_v2.cu`; `experiments/capri_milli_v3/README.md`. Everything
is in real arithmetic.

* `V3.Defs`: the shape, the parameters and the forward pass, as `struct Reference` computes it.
* `V3.Basic`: each write has mean square below `γ²`; the logits depend only on the prefix.
* `V3.Layout`: the number of parameters; the attention is Capri's LeRoPE attention with SSMax.
* `V3.Division`: the task `(a / b + c) mod 97` and its mean cross-entropy; the zero checkpoint has
  the loss `log 97`.
* `V3.Cap`: the coordinates that AdamW decays, and the cap of the offsets' gradient.
* `V3.Clock`: at any weights either every question is right, or the clock of the scores has a gap of
  at most the spread of what it leaves, and the seen loss and that spread are not both small.
-/
