module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Division
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Examples
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.OneUnitLimit

/-!
# Free logits and the cross-entropy on `a / b + c` modulo `97`

`AdamRecorded` and `RealFactors` give the loss a wave `ψ(a / b + c)` as the target. Here no wave is
given: the outputs are `97` logits, the readout is trained with the rest, the loss is the mean
cross-entropy of the seen questions, and all numbers are real. The question is the same: does every
second-order point, where full-batch AdamW ends from almost every start, answer the seen questions?

In short: yes for a product of two matrices at a very small decay, no for a sum of three-fold products.

* Two factors. Every summand has its own row of the readout for each residue. The answer is yes for a real
  width of at least `98` and a very small decay, if a question is seen or not according to `a / b` and
  `c` (`Division.exists_rateBound_free_division`): `10¹³ · decay ≤ count · ε`. The recorded decays are
  larger by a factor above `10¹¹`, and nothing is proved there.
* Three factors. A unit has one number for each pair, one for each summand and one for each residue, and
  its logits are the products. The answer is no at every width and for every `ε`. The empty network is a
  second-order limit with a ball of starts that run into it (`EmptyNetwork.exists_ball_division`), and for
  a small decay there is one that is not empty and answers at most `2 / 97` of all questions
  (`OneUnitLimit.exists_one_unit_limit`). No width removes the second-order limits of a narrower network
  (`Padding.padded_second_order`).

The two models differ in two things: in the number of the factors, and in whether the summands share a
readout. So nothing is said here about a shared readout in general, or about the recorded networks. For
the sums of three-fold products the convergence to second-order points cannot be the reason that training
ends at right answers; a reason has to use where the runs start. A numerical search is in
`experiments/capri_milli_convergence/tracks/real-factors.md`.

* `LineForm`, `LimitRow`, `Minimizer`, `Flat`: the second-order form from bounds along a line, a row of
  weights at a limit, the least point of the penalized loss, and losses that are flat at `0`.
* `Bilinear`, `Rows`, `SameCodes`, `Entry`, `Answers`, `Division`: two factors.
* `SharedReadout`, `EmptyNetwork`, `Padding`, `OneUnit`, `LowerLoss`, `OneUnitLimit`: three factors.
* `Examples`: weights that satisfy the hypotheses.
-/
