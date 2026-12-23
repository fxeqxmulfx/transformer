module

public import Transformer.CapriCenti.NormFloor
public import Transformer.CapriCenti.Ring
public import Transformer.CapriCenti.Stream
public import Transformer.CapriCenti.Training
public import Transformer.CapriCenti.TwoPass
public import Transformer.CapriCenti.V2
public import Transformer.CapriCenti.V3
public import Transformer.CapriCenti.V4
public import Transformer.CapriCenti.V5

/-!
# Capri-Centi

Ring composes the first block, a positive number of turns through the shared middle blocks,
and the last block. Each visit reads the preceding residual matrix. All RMSNorm operations use
epsilon 10⁻⁵.

TwoPass formalizes the two-pass model of `experiments/capri_centi_image_recognize`: overlapping
9 × 9 tiles, each read alone and then again in a fork after the main-stream rows before it. It
places its rows with the positions of Stream and updates its weights with `trainWith` of
Training, which also differentiates the prefix-stream loop.

NormFloor proves that an RMSNorm in front of a normalized linear map only moves the outer
epsilon, from `ε` to `ε·(ε + mean(a²))`, and does nothing at `ε = 0`: the argument for dropping
the RMSNorm between SiLU and `W_down`.

V2 formalizes `model_v2.md` of the capri_centi notes at revision `7c546c2`: one continuous snake
of tiles over a padded canvas, positions placed by a cursor, the 271-token vocabulary with a size
token, a feed-forward without the RMSNorm after SiLU, cross-entropy over the whole vocabulary
split into text and image parts, and AdamW without decay on δ and κ.

V3 formalizes `model_v3.md` at revision `20f247b`: v2's canvas and positions with EOS, `target`
by one rule, every tile read alone in pass 1, the branch of a tile reading all its pixels, its last
row predicting what the tile row predicts, and the two-pass and three-pass models.

V4 formalizes `model_v4.md` at revision `fca8582`: v3 without the loop, every block run once, and
the attention of Capri-Milli v2, a separate RMSNorm for the queries and the keys of each head and
SSMax over the raw scores.

V5 formalizes `model_v5.md`: v4 with `6·tanh(x/6)·σ(x)` in place of SiLU.

Stream formalizes the typed causal sequence of the earlier prefix-stream program, whose code is
in Git history at `598a48881`. Tile summaries add 2D window-grid offsets to the prefix length
captured at IMAGE; global text and controls use their ordinal on both axes; local pixel offsets
are anchored at the prefix length. Stream proves teacher-forced replay for this byte schedule.
-/
