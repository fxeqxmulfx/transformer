module

public import Transformer.CapriMilli.V3.SpreadExists
public import Transformer.CapriMilli.V3.SpreadLoss
public import Transformer.CapriMilli.V3.SpreadReread
public import Transformer.CapriMilli.V3.SpreadSplit

/-!
# Capri-Milli v3: right answers pass from seen to unseen triples of a cell

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97` and *Pairs never met
in training*, and `experiments/capri_milli_v3/capri_milli_v3.cu`. A cell is a pair `(a / b, c)`; its
96 triples have one answer. The theorems are not in the source.

* `SpreadDefs`: the logit is the inner product of the row that the readout sees with a row of the
  table; the margins of two triples of a cell differ by `⟨h - h', e_answer - e_wrong⟩`.
* `SpreadCells`: so a right answer passes on when the distance `‖h - h'‖` is below the margin over
  the length of the gap; the exact criterion for all `903264` triples.
* `SpreadConverse`: a wrong triple next to a right one is at least that far from it; the bound by
  norms is best possible.
* `SpreadAll`, `SpreadLimit`, `SpreadExists`: the condition on all cells, and hand-written weights
  at the shape of the recorded runs that satisfy it.
* `SpreadLoss`: the same from the training loss and one number for the spread.
* `SpreadSplit`: all but a share of `10 ^ (-24)` of the half splits have a seen triple in each cell.
* `SpreadNorm`, `SpreadActivation`, `SpreadBlock`, `SpreadVisit`, `SpreadLater`: how a spread grows
  through the later blocks, and what their attention adds by reading `a` and `b` again.
* `SpreadRadius`, `SpreadEarly`: the condition asked after the first blocks, for any weights.
* `SpreadReread`: a spread of zero before the last block may still end in a wrong answer.
* `SpreadWitness`, `SpreadWitnessRows`: hand-written weights for the examples.
-/
