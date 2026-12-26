module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Division
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Examples

/-!
# Free logits and the cross-entropy on `a / b + c` modulo `97`

`AdamRecorded` and `RealFactors` give the loss a wave `ψ(a / b + c)` as the target. Here no wave is
given: the outputs are `97` logits, the readout is trained with the rest, the loss is the mean
cross-entropy of the seen questions, and all numbers are real.

In short: if every summand has its own row for each residue, the model is a product of two matrices,
and for a real width of at least `98` and a very small decay, `10¹³ · decay ≤ count · ε`, almost every
start of a box has a run that ends at right answers to all seen questions
(`Division.exists_rateBound_free_division`). The recorded decays are larger by a factor above `10¹¹`.

* `LineForm`, `LimitRow`, `Minimizer`: the second-order form from bounds along a line, a row of weights
  at a limit, and the least point of the penalized loss.
* `Bilinear`, `Rows`, `SameCodes`, `Entry`, `Answers`, `Division`: the model, its gradient, one code
  for the pairs that are asked the same, and the direction of one question and one residue.
* `Examples`: weights that satisfy the hypotheses.
-/
