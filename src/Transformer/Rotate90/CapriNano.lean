module

public import Transformer.Rotate90.CapriNano.Assemble
public import Transformer.Rotate90.CapriNano.SmallVectors
public import Transformer.Rotate90.CapriNano.SmallScalars
public import Transformer.Rotate90.CapriNano.SmallStart
public import Transformer.Rotate90.CapriNano.SmallStep
public import Transformer.Rotate90.CapriNano.SmallBack

/-!
# The exact AdamW run of capri-nano, checked on a grid

Capri-nano is the cheapest run of capri-mini that the search found: the
original square model at W32 × 4, with 7,200 weights, the Fast profile and
seed 421, `CapriMini.fast 4 421`. The modules prove sound a program that
Lean's kernel runs on natural numbers. It follows the exact-real trajectory
on division modulo 97 with one integer for each weight, moment and root, and
one integer radius for each vector of channels or matrix. The digits, the
radii and the precision of each state are data from `experiments/capri_nano`;
the program checks them, and the proofs assume nothing about where they come
from.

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
`scripts/CapriNanoGridModules.lean` writes; its last module states
`FirstPerfect (fast 4 421) 467`. The other theorems have closed instances in
the `Small` modules.
-/
