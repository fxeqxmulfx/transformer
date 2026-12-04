module

public import Transformer.CapriInitialization.Rescaling
public import Transformer.CapriInitialization.V1

/-!
# Capri-Initialization

The fan-in Gaussian initializer from “Can we drop the √2 from Capri-Norm’s
embeddings?” applied to Capri-Milli. The same draw couples it to Capri's He
initializer. Rescaling the tied table, Up and Down changes the effective
epsilon of Capri-Norm. At zero epsilon the corresponding AdamW trajectory
uses rescaled settings on those coordinates.

The division sweep extends the fan-in draw to Q, K, V and the output
projection. Its coordinate variances are given by `attentionFanIn_variance`.
-/
