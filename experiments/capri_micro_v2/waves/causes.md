# What decides which waves win: the start, the half that is trained on, or the batch order

Track *causes* of S16. Everything above the line "Results" was written and committed before any run of the
designs below was read. Networks: width 128, one block, 128 units, bounded-silu with c = 6, AdamW
(0.9, 0.98), rate 0.001, decay 0.01, epsilon 1e-8, minibatches of 512, unless a recipe says otherwise.

## Measures

- The *winners* of a run: the frequencies that hold at least 5% of the units' strength
  (`explain::main_frequencies`) after 3000 updates (300 epochs).
- *Overlap* of two runs: the correlation, over the 48 frequencies, of the two indicators of winning. It is 0 on
  average for sets drawn at random and 1 for equal sets, whatever the sizes.
- *Agreement of strengths*: the correlation over the 48 frequencies of the shares of the rows' power
  (`table_share`).
- Read before the predictions, to fix the time of reading: in the ten long runs of `runs/bounded` (seeds 11..53) the
  winners at epoch 250 are 5 to 8, 60 of these 62 are still winners at the end (epochs 1340 to 9569; the two lost are both 48), and 0 to 5
  more join later. So epoch 300 reads the first and larger part of the final set.

## Designs (`causes train DESIGN OUT`)

1. `crossed`: 8 starts (1001..1008) x 4 halves (101..104) x 2 batch orders (201, 202), 64 networks. The batch seed
   orders places in the list of trained cells, so on two halves the same batch seed gives different cells: batch
   order can only have an effect of its own within a half.
2. `parts`: the number table of start i with the `Up` and `Down` of start i+1, and the same for `Up` and for `Down`
   alone, 24 networks, half 101, batches 201. Which part of the start carries the choice?
3. `recipes`: the 8 starts, half 101, batches 201, one change each: rate x 1.001 (does a tiny push change the winners?), rate
   x 1/2 and x 2 with as much rate x updates, decay 0, SiLU, the whole half in every update (no batch noise), the
   whole table instead of a half, and gradient descent with momentum (epsilon 1, decay x rate kept).

Tests: the label of the factor (start, half or batch order) is permuted within each combination of the other two, which
is exact if the factor does nothing. Ranges are over the starts.

What the numbers of the crossed design give, derived: let y be the outcome of one frequency, seen as a random function of independent
start S, half H, batches B. The covariance of two runs that share exactly the factors in a set F is the sum of the
variances of the effects (main and joint) of the factors inside F, plus the variance of the frequency's own mean. So
the overlaps by class are the shares of the variance. And no predictor that sees the start alone can correlate with
the outcome better than sqrt(overlap of runs that share the start alone), because its best guess is the mean over H and B.

## Predictions

The hypothesis to break says that the start decides: sharing the start alone gives an overlap of at least 0.75.
My own guess is lower, because the half enters every gradient with a noise that is about as large as the start's own small differences:

| shared | overlap foretold |
|---|---|
| nothing | 0.00 +- 0.05 |
| batches alone | 0.00 +- 0.05 |
| half alone | 0.10 (0.03 to 0.20) |
| start alone | 0.35 (0.2 to 0.5) |
| start and half | 0.65 (0.5 to 0.8) |

- Parts: two parts of three from the same start, 0.25 to 0.35 of overlap with that start's run; one part alone, 0.10. No part
  decides by itself. (The full start at the same half and batches is 1 by definition, so the control is another start: 0.10, the half's own.)
- Recipes, overlap with the plain run of the same start, half and batches: rate x 1.001, 0.9; decay 0, 0.9;
  whole half in every update, 0.65; SiLU, 0.6; rate x 1/2, 0.55; rate x 2, 0.5; whole table, 0.35; gradient
  descent, 0.3. Every one above the plain runs of other starts.

Added before any result was read, when the first runs were still training (the engines are equal enough to mix: seed 1001 trained on the
processor and on the card differs by 2e-7 of the rows' shares after 450 updates, 1.5e-6 after 1500, 2e-2 after 3000,
and has the same winners):

4. `orders`: the whole table with a second batch order, 8 more networks. If the choice of a half is the noise that the
   start has to beat, then without it the start decides: two batch orders on the whole table agree by 0.75 or more,
   more than two orders on one half (0.65).
5. `switch`: the same start, trained on half 101 for the first 450, 900 or 1500 updates and on half 102 after that, 24 networks. Which half's
   winners does it end with? Foretold: switched at 450, 0.45 with the first half's run and 0.45 with the second's; at 900,
   0.65 and 0.35; at 1500, 0.85 and 0.35.
