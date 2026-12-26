module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Examples
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Recorded
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.TwoUnits

/-!
# Real factors of width `128` on the table of `a / b + c` modulo `97`

`AdamRecorded` shows that full-batch AdamW on a product of two complex matrices of width `128` comes to
answer every seen question. This folder takes the complex numbers away: the model is a product of two
matrices of real numbers, with one row for a pair `(a, b)` and two rows for a summand.

In short: at `ε = 10⁻⁸` and the decay `10⁻⁴`, with the mean loss over all triples of at least `8855`
of the `9409` pairs `(a / b, c)`, almost every start of a box has a run that ends at right answers to
all seen questions, for every rate below a bound that is not computed
(`Recorded.realRunAnswers_recorded`). At the real width `2`, which holds the whole table, this is false
for some of these sets: an open set of starts ends at weights that answer a seen question wrongly
(`TwoUnits.exists_starts_never_right`).

* `Restrict`, `Model`, `Wave`, `Runs`: the real model as a part of a complex one, and its runs.
* `Frame`, `Turn`, `Form`, `Cost`, `Readings`, `PairErrors`: the second-order form along vectors that
  all codes send to zero. Two real directions do the work of one complex one, with half of the gain.
* `RowsFit`, `Fits`, `FitsRecorded`, `Errors`, `Answers`: the numbers, and the errors of a limit.
* `Rank`: pairs that are asked the same have the same code at a limit, so the codes span at most `97`
  dimensions of the `128`.
* `Quotients`, `Recorded`: the theorems about runs, and what they leave open: the decay `0.01`, the widths
  between `2` and `128`, and a random half of the triples at `128`.
* `Orientation`, `Barrier`, `Reflected`, `TurnedRegion`, `TwoUnits`: the width `2`. The two rows of a summand
  have a determinant there. Where the signs of two summands differ, a seen question is wrong, and a run
  with a small rate cannot change a sign.
* `Examples`: weights that satisfy the hypotheses.
-/
