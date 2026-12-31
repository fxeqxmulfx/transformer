# Can removing a distinction bring back an earlier mistake?

On [seed 202 with 48 names shuffled](quartet-power.md#from-four-answers-to-two-on-seed-202),
the model often gave the four highest scores to the four answers for q, 22q, −q and −22q.
By 40,000 updates it usually put q and −q first. By 50,000 it usually chose q.
Did the changing character powers at the denominator contribute to these choices?

## Intervention fixed before replay

Take a unit after SiLU and before the down projection at the denominator. For each
nonzero quotient q, average that unit's activation on the clean network over all 96
denominators, setting the numerator equal to q times the denominator modulo 97.
Call that average f(q). We can split the within-quartet variation in two.

* Subtracting the value at −q from the value at q and halving gives
  **O(q) = (f(q) − f(−q)) / 2**. This part changes sign on replacing q by −q,
  so it contains exactly the odd characters.
* Average the opposite pair to get A(q) = (f(q) + f(−q)) / 2. Then
  **P(q) = (A(q) − A(22q)) / 2** distinguishes this pair from the other pair.
  On even characters a quarter turn multiplies the phase by +1 for multiples of
  four and −1 for indices with remainder two. The subtraction selects the latter.

Removing both from f(q) leaves (A(q) + A(22q)) / 2, the quartet mean. In the
experiment subtract O, P or their sum from the individual activations in blocks
1–3, using the clean tables throughout. Compute all later attention, activations
and normalizations again. The fourth feed-forward block at the denominator cannot
affect a later position. Leave the numerator and shift computations unedited.

The distinction here matters. We remove the component of the **clean mean**,
leaving variation with the denominator in place. Earlier edits can change what a
later block computes. No constraint forces the final scores to coincide. A known
quotient selects the correction, so this is an intervention on frozen models.
It cannot establish why a circuit arose in training.

For each subtraction also subtract the same vectors after permuting the 96 quotients,
using SplitMix64 shuffles with seeds 1, 2 and 3. Use the same permutation for all
units and layers in one control. Across the full grid this preserves the multiset of
corrections and hence their total squared length in each layer, including after its
linear down projection. It need not preserve the length for an individual example
or after normalization. Include the untouched network.

Use the [composition](composition.md) samples of 16,384 ordinary and 16,384 hidden
division triples, both with familiar additions. Compute all comparisons in the
same FP32 reference model. The older BF16 counts give a numerical cross-check.
Count a top pair or quartet only when its lowest score strictly beats every outside
score. Map each quotient through the actual naming and add the shift before scoring.

## Predictions

The primary comparisons use seed 202, shuffle 48. The choice of checkpoints and
error types uses the earlier observational study. Check each sample separately.
Use ten percentage points as a deliberately large effect, 1,639 of 16,384 triples.

1. At 40,000 removing P should reduce the exact top-pair count by at least 1,639,
   increase wins by the other pair (22q or −22q) by at least 1,639, and keep over
   80% of winners inside the quartet. Expect a larger increase in other-pair wins
   than for O alone and each of the three permuted P controls.
2. At 50,000 removing O should increase opposite wins by at least 1,639, more
   than P alone and each permuted O control. Among examples that were correct
   before the edit and wrong afterwards, expect more than half to switch to −q.

Also inspect 30,000 and 120,000 on this run, both shuffles 48 and 72 at 120,000
on seeds 200–202 and shuffle 72 at 40,000 and 50,000 on seed 202. These are
comparisons across stages and tasks. The central two predictions concern a single
trajectory. Neither split supplies a new independently trained model.
