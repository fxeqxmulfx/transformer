module

public import Transformer.Capri.Training
public import Transformer.Capri.Primal
public import Transformer.Capri.Image
public import Transformer.Capri.AxialND
public import Transformer.Capri.Grid
public import Transformer.Capri.Audio
public import Transformer.Capri.VolumeChoice

/-!
# Capri

The real-arithmetic causal decoder from `experiments/capri`. The
specification combines Q/K RMSNorm, LeRoPE and SSMax, mask-92 ReLU with
an optional projected width, configurable additive middle-layer replay,
tied logits, directional gradients and AdamW WSD. It includes axial LeRoPE for video,
full YaRN, blockwise generation for rectangular token grids, and PCM16
audio blocks in the shared mixed input stream. It also includes a 4D
volume-and-audio query with a frozen closed-choice readout.
-/
