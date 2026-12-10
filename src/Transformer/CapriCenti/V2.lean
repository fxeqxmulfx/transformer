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

The model of the capri_centi notes, `model_v2.md` at revision `7bab9d0`: SD19 digits and their
images in one causal context. Canvas pads an image with the background 255 to `n_y × n_x` tiles
of 9 × 9 pixels, both counts odd, and reads them in one snake from the top left corner of the
canvas to the bottom right one, in which a tile starts at the last pixel of the previous one
(`place_last`, `place_corners`). Fresh shows that every canvas pixel is fresh at exactly one tile
and place, and counts the SD19 fork targets: 23,120, of which 4,352 are repeats. Layout defines
the 271 tokens, `read` in both orders with positions placed by a cursor, and `target`. Targets
counts the main-stream targets of an example: every row but the last, a tile row predicting the
first pixel of the next tile. Model runs pass 1 (`enc`), the main stream and the
forks with the attention of `Stream` and `TwoPass` and a feed-forward without the RMSNorm after
SiLU, and defines `recognize`. Loss scores every target over the whole
vocabulary and splits the terms into `L_text` and `L_img`; at the zero checkpoint each
costs `ln 271`. Training defines the modality-normalized gradient, AdamW without decay on δ and
κ and without clip, and the warm-up and cosine rate. Derivative shows both objectives
differentiable.
-/
