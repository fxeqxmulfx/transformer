module

public import Transformer.Rotate90.CapriMini.Grid.Assemble
public import Transformer.Rotate90.CapriMini.Grid.SmallVectors
public import Transformer.Rotate90.CapriMini.Grid.SmallScalars
public import Transformer.Rotate90.CapriMini.Grid.SmallStart
public import Transformer.Rotate90.CapriMini.Grid.SmallStep
public import Transformer.Rotate90.CapriMini.Grid.SmallBack

/-!
# The exact AdamW run of capri-mini, checked on a grid

The modules prove sound a program that Lean's kernel runs on natural numbers.
It follows the exact-real trajectory of `fast 4 421` on division modulo 97
with one integer for each weight, moment and root, and one integer radius for
each vector of channels or matrix. The digits, the radii and the precision of
each state are data from `experiments/capri_short_run`; the program checks
them, and the proofs assume nothing about where they come from.

* `Force` to `Dense`: lists of digits, packed products and matrices.
* `Norm`, `Adjoint`, `Softmax`: Euclidean error bounds over the reals. An
  error radius passes RMSNorm with the factor `1 / r` only.
* `Root` to `Row`: one training row forward and backward.
* `Select` to `ChunkSound`: the gradient of a chunk of rows.
* `Operator` to `Packed`: the certificates of a state and its packed weights.
* `Adam` to `UpdateNear`: one AdamW update.
* `Shuffle`, `Batch`, `Slots`: the sampler's orders and the two halves.
* `Angle` to `Initial`: the seeded initial weights.
* `Reached`, `Finish`, `Assemble`: the states of the run, and its end.

`Reached.zero`, `Reached.step`, `Reached.not_perfect`, `Reached.perfect`,
`NonePerfect.succ` and `firstPerfect_of` speak of the run itself. Their
instances are the modules of the certificate, which
`scripts/CapriMiniGridModules.lean` writes; its last module states
`FirstPerfect (fast 4 421) 467`. The other theorems have closed instances in
the `Small` modules.
-/
