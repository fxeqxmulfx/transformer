module

public import Transformer.Capri.Training
public import Transformer.Capri.Primal
public import Transformer.Capri.Image
public import Transformer.Capri.AxialND
public import Transformer.Capri.Grid

/-!
# Capri

The real-arithmetic causal decoder from `experiments/capri`. The
specification combines Q/K RMSNorm, LeRoPE and SSMax, mask-92 ReLU with
an optional projected width, configurable additive middle-layer replay,
tied logits, directional gradients and AdamW WSD. It includes axial LeRoPE for video,
full YaRN and shared-weight blockwise generation for rectangular token grids.
-/
