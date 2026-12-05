module

public import Transformer.MosaicNVFP4.Section4_Gradients
public import Transformer.MosaicNVFP4.AppendixA_Scores

/-!
# What Matters for NVFP4 Training?

Agrusa et al., arXiv:2610.24343v1. The §3–4 modules check the mixed operand
arithmetic of Table 1, a finite-dimensional bias witness and a covering-scale
repair. Appendix A formalizes the score aggregation used for the experiments.
The 8B and 30B-A3B loss gaps are empirical measurements.
-/
