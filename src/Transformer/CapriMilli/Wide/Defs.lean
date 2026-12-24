module

public import Transformer.Landscape.Neural.Loss
public import Transformer.Landscape.Neural.Residual
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# A much wider Capri-Milli: one stage of the training

Target T9 trains Capri-Milli v3 on `q = (a / b + c) mod 97` block by block. In the stage of a block
only its last matrix `Down` is trained: the units of its feed-forward layer are fixed features, the
stream before the block is fixed, and the block adds the normalized product of the features with
`Down` to the row of the question. These definitions describe that stage for any finite sets of
questions, units, channels and classes:

* `written`, the write of the block, RMSNorm of the product of the features with the matrix;
* `scoresAfter`, the scores of the classes against the rows of the table after a write;
* `stageLoss`, the mean cross-entropy over all questions with weight decay on the matrix.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`. The training of a stage is chosen here and is not the recorded one:

* one matrix `Down` is trained at a time, where the program trains all numbers at once;
* a stage adds one write to the stream, and no other write comes between two stages. A block of the
  network adds two, of attention and of the feed-forward layer (`V3.visit`). So the matrix `Out` is
  set to zero in every block after the first and kept there, and `Down` is zero until the stage of
  its block, which begins with a random start of it. The program draws `Out` and `Down` of every
  block at random at once and trains them;
* the step is plain gradient descent at a constant rate, and the weight decay is a term of the loss,
  where the program runs AdamW, with the decay outside of the gradient, and with a warmup and a
  cooldown of the rate;
* each step reads all questions, `903264` for `q = (a / b + c) mod 97`, where an update of the
  program draws `2048` of the `451632` questions of its training half;
* the theorems on a stage ask for features that are independent over the questions, so for at least
  as many units as questions. The recorded network has `128` units;
* the number of blocks has to be large. It is `27` in the case with numbers (`GrowthStart.lean`),
  and the recorded network has `4`.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy dense meanCrossEntropy meanSquare rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]

/-- The normalized write of one matrix `down` on fixed features. -/
noncomputable def written (eps : ℝ) (features : question → unit → ℝ)
    (down : EuclideanSpace ℝ (unit × channel)) (item : question) : channel → ℝ :=
  rmsNorm eps (dense (fun input output => down (input, output)) (features item))

/-- The scores of the classes once `write` is added to the row of a question. -/
def scoresAfter (scale : ℝ) (rows : category → channel → ℝ) (base write : channel → ℝ)
    (answer : category) : ℝ :=
  ∑ index, (base index + scale * write index) * rows answer index

/-- The mean cross-entropy of a stage with weight decay on the matrix that is trained. -/
noncomputable def stageLoss (eps scale decay : ℝ) (features : question → unit → ℝ)
    (base : question → channel → ℝ) (rows : category → channel → ℝ) (target : question → category)
    (down : EuclideanSpace ℝ (unit × channel)) : ℝ :=
  meanCrossEntropy Finset.univ
    (fun item => scoresAfter scale rows (base item) (written eps features down item)) target +
    decay / 2 * ‖down‖ ^ 2

end Transformer.CapriMilli.Wide
