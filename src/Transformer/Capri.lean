module

public import Transformer.Capri.Training
public import Transformer.Capri.Primal

/-!
# Capri

The real-arithmetic causal decoder from `experiments/capri`. The
specification combines Q/K RMSNorm, LeRoPE and SSMax, square mask-92
ReLU, the additive middle-layer replay, tied logits, directional
gradients and AdamW WSD. Its positional modes include the Inkling
relative bias used in the NIAH comparison.
-/
