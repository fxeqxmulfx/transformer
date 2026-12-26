module

public import Transformer.TwoBases.TablePrice.Splits.Seeds0And1
public import Transformer.TwoBases.TablePrice.Splits.Seeds2And3
public import Transformer.TwoBases.TablePrice.Splits.Seeds4And5
public import Transformer.TwoBases.TablePrice.Splits.Seeds6And7
public import Transformer.TwoBases.TablePrice.Splits.Seeds8And9

/-!
# The hidden pairs of the ten recorded splits

Source: `experiments/capri_milli_convergence/task.md`, *What is known*: the runs of the seeds 0 to 9
with 500 of the 9,409 pairs `(x, c)`, `x = a / b`, hidden whole. Each file holds the hidden pairs of
two seeds as masks and the kernel's proof that they are spread out (`IsSpread`), which
`Recorded.lean` turns into prices. `scripts/table_price_hidden_masks.rs` prints the masks from the
seed.
-/
