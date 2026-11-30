module

public import Transformer.Capri.Grid.Training
public import Transformer.Capri.Grid.Inference

/-!
# Blockwise Capri for images and numeric tables

`Grid.generate` is the entry point for a rectangular grid of vocabulary
tokens. Local calls and the upper patch grid share the same decoder and
use full axial YaRN. `Grid.train` trains that token-grid layout.
-/
