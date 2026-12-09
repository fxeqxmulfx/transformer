module

public import Transformer.CapriCenti.Division97.Stream
public import Transformer.CapriCenti.Division97.Training
public import Transformer.CapriCenti.ImageEdit.Stream
public import Transformer.CapriCenti.Ring
public import Transformer.CapriCenti.Inference
public import Transformer.CapriCenti.Stream
public import Transformer.CapriCenti.Training
public import Transformer.CapriCenti.TwoPass

/-!
# Capri-Centi

Ring composes the first block, a positive number of turns through the shared middle blocks,
and the last block. Each visit reads the preceding residual matrix. All RMSNorm operations use
epsilon 10⁻⁵.

TwoPass formalizes the two-pass model of `experiments/capri_centi_image_recognize`: overlapping
9 × 9 tiles, each read alone and then again in a fork after the main-stream rows before it. It
places its rows with the positions of Stream and updates its weights with `trainWith` of
Training, which also differentiates the prefix-stream loop.

Stream formalizes the typed causal sequence of the earlier prefix-stream program, whose code is
in Git history at `598a48881`. Tile summaries add 2D window-grid offsets to the prefix length
captured at IMAGE; global text and controls use their ordinal on both axes; local pixel offsets
are anchored at the prefix length. RGB and grayscale use one tied 256-row table and one visit
per channel byte. Stream proves teacher-forced replay for this byte schedule, and Raster supplies
the fixed border. ImageEdit.Stream and Division97.Stream specialize its normalized feedback,
predecessor losses and image boundaries, and the isolated ImageEdit decoder with its proofs
remains for the Division97 profile.
-/
