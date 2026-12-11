module

public import Transformer.CapriCenti.V3.Layout
public import Transformer.CapriCenti.V3.Targets
public import Transformer.CapriCenti.V3.Block
public import Transformer.CapriCenti.V3.Model
public import Transformer.CapriCenti.V3.Loss
public import Transformer.CapriCenti.V3.Training
public import Transformer.CapriCenti.V3.Derivative

/-!
# Capri-Centi v3

The model of the capri_centi notes, `model_v3.md` at revision `20f247b`: SD19 digits and their
images in one causal context, the canvas, the snake of tiles and the positions of v2. Layout adds
EOS to v2's vocabulary, 272 tokens, and defines `target` by one rule: row `t` predicts the first
token of row `t + 1`, a tile row the pixel the next tile starts with, its own last pixel, the
last tile row END_IMAGE, and the last row EOS (`target_tile`, `target_last`). Targets counts them
for an SD19 example: 295 rows, all with a target, one a text token; and the pixel targets of an
image: in its tile every pixel once, and the last pixel of every tile but the last once more,
copied by the row of the last pixel of its branch: 23,697, of which 18,769 are fresh and 4,928
repeats. Block is v2's block for any shape and pass 1, in which every tile is read alone (`enc`);
since LeRoPE scores see only differences of positions, of its place a lone tile knows only the
parities of its strip and its column, which set its walk: tiles with those parities and the same
bytes in their windows have the same row (`enc_tileOf_eq`). Model runs pass 2, the stream and the
branches, each over the stream rows before its tile and all 81 pixels, and, in the three-pass
model, pass 3 over the clean rows of the branches (`Passes`); a main row reads only the rows up to
it (`mainHidden_congr`), so `recognize` reads the TEXT row of an example in either model. Loss
scores every target over the whole vocabulary, the row of a branch's last pixel what its tile row
predicts, and splits the terms into `L_text` and `L_img`; at the zero checkpoint an SD19 example
costs `ln 272` of text and `23,703 ln 272` of image. Training is v2's update for either model;
Derivative shows both objectives differentiable.
-/
