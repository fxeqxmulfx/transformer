module

public import Transformer.CapriMilli.V3.SpreadConverse
public import Transformer.CapriMilli.V3.SpreadEarly

/-!
# The later blocks can undo a small spread by reading `a` and `b` again

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at the shape of the
recorded runs. The weights are written down by hand; no run ends at them.

One might expect: if the row at the position of `c` depends on `(a, b)` only through `a / b` after
the first blocks, the later blocks multiply the spread by at most a Lipschitz constant, so a spread
of zero stays zero. **This is false** (`exists_spread_from_nothing`). The attention of a later block
at the position of `c` sees the rows of `a` and `b` as well, and two triples of a cell differ there.
In the counterexample the two rows at the position of `c` are equal before the last block; the last
block reads the token `2` at the position of `b`, and the network answers `(0, 1, 5)` right and
`(0, 2, 5)` wrong.

`rowDistance_later_le` is the corrected statement: the bound has a second term for what the later
blocks read again. The term is small when the attention of the later blocks at the position of `c`
gives the earlier positions little weight, and `answersRight_of_early_spread` uses it.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Layer Row)
open Grokking.FlatSpectrum.DivisionSum (Question)

/-- **A spread of zero before the last block does not stay zero.** There are weights at the shape of
the recorded runs and two triples of a cell whose rows at the position of `c` are equal after the
blocks `0, 1, 2`, while the rows that the readout sees differ, and the first triple is answered
right and the second wrong. So no constant bounds the last spread by the spread before the last
block. -/
theorem exists_spread_from_nothing (activationBound : ℝ) :
    ∃ (weights : Weights trainedShape) (first second : Question), cell first = cell second ∧
      rowDistance (questionStream (shape := trainedShape) activationBound weights [0, 1, 2] first 2)
        (questionStream (shape := trainedShape) activationBound weights [0, 1, 2] second 2) = 0 ∧
      0 < ‖readoutRow (shape := trainedShape) activationBound weights first -
        readoutRow (shape := trainedShape) activationBound weights second‖ ∧
      AnswersRight (shape := trainedShape) activationBound weights first ∧
      ¬ AnswersRight (shape := trainedShape) activationBound weights second := by
  have same := cell_zero_eq 5 1 unitTwo
  have right := answersRight_rereading activationBound
  have wrong := not_answersRight_rereading activationBound
  refine ⟨rereadingWeights, ((0, 1), 5), ((0, unitTwo), 5), same, ?_, ?_, right, wrong⟩
  · rw [rereadingWeights, questionStream_probe, questionStream_probe]
    exact rowDistance_self _
  · obtain ⟨_, _, positive, _, below⟩ := exists_margin_le_spread same right wrong
    exact (div_nonneg positive.le (by positivity)).trans_lt below

end Transformer.CapriMilli.V3
