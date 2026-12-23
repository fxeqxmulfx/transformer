module

public import Transformer.CapriCenti.V5.Activation
public import Transformer.CapriCenti.V5.Model

/-!
# Capri-Centi v5

The model of the capri_centi notes, `model_v5.md`: v4 with the activation `bounded-silu` of
Capri-Milli v3, `f(x) = 6·tanh(x/6)·σ(x)`, in place of SiLU, and with one loss, `L_text + L_img`,
in place of `modalityNorm`. Activation defines `f`, bounds it by `6` and differentiates it. Model
takes v4's block, passes, losses and training at `f` and states which parameters weight decay
spares: LeRoPE's `δ` and the SSMax gains `κ`, as in v4. The norms are v4's, each with `ε = 10⁻⁵`.
Capri-Milli v3 has them at the same places, with `ε = 2⁻²³` for the heads of `Q` and `K`.
-/
