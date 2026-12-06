module

public import Transformer.CapriCenti.DigitRecognition
public import Transformer.CapriCenti.Division97.Stream
public import Transformer.CapriCenti.Division97.Training
public import Transformer.CapriCenti.ImageEdit.Reply.Generation
public import Transformer.CapriCenti.ImageEdit.Reply.Training
public import Transformer.CapriCenti.ImageEdit.Stream
public import Transformer.CapriCenti.KVCache
public import Transformer.CapriCenti.Ring
public import Transformer.CapriCenti.Inference
public import Transformer.CapriCenti.Stream
public import Transformer.CapriCenti.Training

/-!
# Capri-Centi

Ring composes the first block, a positive number of turns through the shared middle blocks,
and the last block. Each visit reads the preceding residual matrix. Stream formalizes
the typed causal sequence with a 1D ordinal for every global row, 2D pixel offsets
anchored at the next global index and a shared RMSNorm epsilon of 10⁻⁵.
Planes proves byte reconstruction and teacher-forced replay for a complete coarse pass
followed by a fine pass. Raster supplies both fixed border planes. KVCache models incremental writes at every visit
and the return to the global cursor when a tile closes.
DigitRecognition, ImageEdit.Stream and Division97.Stream specialize its normalized feedback,
predecessor losses and image boundaries. The earlier isolated SUMMARY encoder,
regional planner, mixed-reply grammar and their proofs remain available for
the single-traversal ND, ImageEdit and Division97 profiles.
-/
