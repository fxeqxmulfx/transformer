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
public import Transformer.CapriCenti.TwoPass

/-!
# Capri-Centi

Ring composes the first block, a positive number of turns through the shared middle blocks,
and the last block. Each visit reads the preceding residual matrix. Stream formalizes
a typed causal sequence. Tile summaries add 2D window-grid offsets to the prefix length captured at IMAGE. Global
text and controls use their ordinal on both axes. Local pixel offsets are anchored
at the prefix length. All RMSNorm operations use epsilon 10⁻⁵.
RGB and grayscale use one tied 256-row table and one visit per channel byte.
Stream proves teacher-forced replay for this byte schedule. Raster supplies the fixed border. KVCache models incremental writes at every visit
and the return to the global cursor when a tile closes.
DigitRecognition, ImageEdit.Stream and Division97.Stream specialize its normalized feedback,
predecessor losses and image boundaries. The earlier isolated SUMMARY encoder,
regional planner, mixed-reply grammar and their proofs remain available for
the single-traversal ND, ImageEdit and Division97 profiles.
TwoPass formalizes the later two-pass model: overlapping 9 × 9 tiles, each read alone and then
again in a fork after the main-stream rows before it.
-/
