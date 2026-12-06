module

public import Transformer.LFM3.Family
public import Transformer.LFM3.BackboneCausal

/-!
# Liquid Foundation Models 3

`Checkpoint.forward` specifies the seven models in Liquid AI's LFM3 release.
The equations follow the technical report (arXiv:2612.00514) and the released
configurations and implementation files at these Hugging Face revisions.

| Checkpoint in `LiquidAI/` | Revision |
| --- | --- |
| LFM3-1.7B-Base | 52affabf8b04f9e77dda82287582feff984472a0 |
| LFM3-1.7B | f382538cba9c99c6706a608e91c567c7b530b751 |
| LFM3-VL-2B | 2c4698d322e04fd09df81e41d9a21dbe88b438ea |
| LFM3-Audio-2B | 58b8831d765fdb2e68e67595b0ff638616c7f8ce |
| LFM3-Omni-2B | 8a1db8d1217a2d50931d2b2e65038c9b362e2a83 |
| d1-2B | 8d1a2371d74692795ed438fef5c425f2978c80f0 |
| d1-Omni-2B | a0b7ef8eb06a45718a171cf08ac774a5d34432b8 |

The specification evaluates one prepared sequence in real arithmetic.
The weight tensors, processor output, sampling policy and d1 calibration
are inputs. Video frames are resized and paired by the processor. Speech
waveforms can be converted to log-mel features or LiquidCodec codes using the
frontends here. Quantized runtime weights, cache layouts and floating-point
execution are outside the real-arithmetic model.
-/
