module

public import Transformer.Capri.Training
public import Transformer.Capri.Primal
public import Transformer.Capri.Image
public import Transformer.Capri.AxialND
public import Transformer.Capri.Grid
public import Transformer.Capri.ND.Audio
public import Transformer.Capri.DiffCapri.Forecast
public import Transformer.Capri.VolumeChoice.Training

/-!
# Capri

The real-arithmetic causal decoder from `experiments/capri`. The
specification combines Q/K RMSNorm, LeRoPE and SSMax, mask-92 ReLU with
an optional projected width, configurable additive middle-layer replay,
tied logits, directional gradients and AdamW WSD. It includes axial LeRoPE for video,
full YaRN, blockwise generation for rectangular tensors, and PCM16
audio blocks in the shared mixed input stream. DiffCapri forecasts raw
scalar series through the blockwise path. The 4D volume-and-audio query
includes shared training and a frozen closed-choice readout.
-/
