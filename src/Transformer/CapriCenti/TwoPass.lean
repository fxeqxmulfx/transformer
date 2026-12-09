module

public import Transformer.CapriCenti.TwoPass.Training

/-!
# Two-pass Capri-Centi

Source: the capri_centi notes, `model_en.md`, and the `centi-two-pass` trainer
(`experiments/capri_centi_image_recognize/two_pass_*.cpp`). The image is padded to `8n + 1` and
cut into `n × n` overlapping tiles of `9 × 9` pixels, both read in a snake (`Tiles`). The main
stream holds one row per token and one per tile, in recognition or drawing order (`Layout`).
Pass 1 reads each tile alone; pass 2 runs the main stream and a fork per tile over the main rows
before it (`Model`). The update adds the unit gradients of the digit and image objectives and
takes one shared AdamW step (`Training`).
-/
