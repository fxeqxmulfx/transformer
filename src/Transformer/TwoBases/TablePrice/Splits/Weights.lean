module

public import Transformer.TwoBases.TablePrice.Splits.Weights0
public import Transformer.TwoBases.TablePrice.Splits.Weights1
public import Transformer.TwoBases.TablePrice.Splits.Weights2
public import Transformer.TwoBases.TablePrice.Splits.Weights3
public import Transformer.TwoBases.TablePrice.Splits.Weights4
public import Transformer.TwoBases.TablePrice.Splits.Weights5
public import Transformer.TwoBases.TablePrice.Splits.Weights6
public import Transformer.TwoBases.TablePrice.Splits.Weights7
public import Transformer.TwoBases.TablePrice.Splits.Weights8
public import Transformer.TwoBases.TablePrice.Splits.Weights9

/-!
# The weights of the pairs of the ten recorded splits

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. For each seed `0` to `9` six
lists of numbers give every pair a weight, and the kernel has checked them (`Certified` in
`SplitWeights.lean`). `scripts/real_price_weights.rs` prints the ten files. `RecordedReal.lean` uses
them.
-/
