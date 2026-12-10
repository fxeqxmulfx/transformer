module

public import Transformer.CapriCenti.V2.Canvas
public import Transformer.CapriCenti.V2.Fresh
public import Transformer.CapriCenti.V2.Layout
public import Transformer.CapriCenti.V2.Targets
public import Transformer.CapriCenti.V2.Model
public import Transformer.CapriCenti.V2.Loss
public import Transformer.CapriCenti.V2.Training
public import Transformer.CapriCenti.V2.Derivative

/-!
# Capri-Centi v2

The model of the capri_centi notes, `model_v2.md` at revision `aec7f09`: SD19 digits and their images in one causal
context. Canvas pads an image with the background 255 to `n_y × n_x` tiles of 9 × 9 pixels,
`n_x` odd, and reads them in one snake in which a tile starts at the last pixel of the previous
one (`place_last`). Fresh shows that every canvas pixel is fresh at exactly one tile and place,
and counts the SD19 fork targets: 21,760, of which 4,088 are repeats. Layout defines the 271
tokens, `read` in both orders and `target`. Targets counts the main-stream targets of an
example. Model runs pass 1 (`enc`), the main stream and the forks with the Capri stack of
`Stream` and `TwoPass`, and defines `recognize`. Loss scores every target over the whole
vocabulary and splits the terms into `L_text` and `L_img`; at the zero checkpoint each
costs `ln 271`. Training defines the modality-normalized gradient, AdamW without decay on δ and
κ and without clip, and the warm-up and cosine rate. Derivative shows both objectives
differentiable.
-/
