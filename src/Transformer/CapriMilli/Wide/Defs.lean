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
of `CapriMilli.V3.Defs`; the training in stages is chosen here and is not the recorded one, which
trains all numbers at once.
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
