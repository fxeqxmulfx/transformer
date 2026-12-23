module

public import Transformer.CapriCenti.V4.Attention
public import Transformer.CapriCenti.V4.Block
public import Transformer.CapriCenti.V4.Model
public import Transformer.CapriCenti.V4.Loss
public import Transformer.CapriCenti.V4.Training
public import Transformer.CapriCenti.V4.Derivative

/-!
# Capri-Centi v4

The model of the capri_centi notes, `model_v4.md` at revision `fca8582`: v3 with the norms of
Capri-Milli v2 and without the loop. Attention, mask 26, puts head `h` of the projected queries
and head `h` of the projected keys each over its own RMS, turns them by LeRoPE and feeds the raw
scores to SSMax, `softmax(κ_h·ln(t + e)·r/√d_h)`; without a score norm `r/√d_h` stays strictly
between `−√d_h` and `√d_h` (`abs_score_div_lt`). Block writes this attention and v3's
feed-forward with `γ = 1/√(2·depth)`, stack mask 643, and runs the blocks `0..depth − 1` once
each: v3's ring at one turn (`hiddenAt_eq_ringStack`). Pass 1 keeps v3's invariances: a tile's
row depends only on its bytes and the parities of its strip and column (`enc_tileOf_eq`). Model,
Loss and Training are v3's passes, targets, losses and update over v4's stack; at the zero
checkpoint an SD19 example costs `ln 272` of text and `23,703 ln 272` of image. Derivative shows
both objectives differentiable. The activation of the feed-forward is a parameter of every
definition from the block up: v4 is the model at `silu`, v5 the same model at `V5.boundedSilu`. The notes compute in BF16 with FP32 sums and FP32 master weights;
these modules are the model in real arithmetic, where the masters are the parameters.
-/
