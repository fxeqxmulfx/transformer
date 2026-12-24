# Why about eight waves

Track `count` of S16. Question: a network of width 128 and hidden width 128 ends with 7 to 11 of the 48
frequencies. Why not 1, and why not 48? What moves the number?

## Written before any network of this track was read (2026-12-24, 13:05)

Measures, fixed here. `S_k` is the amplitude of `cos(2πk(log a − log b − log q)/96)` in the logits, over all
cells. The first count is the **effective number** `N = (Σ S)² / Σ S²` of the 48 clock amplitudes: no
threshold, `m` for `m` equal waves, near 48 for an even spread. The second is the number of waves with 5% of
`Σ S`. `main` (units' strength, 5%) is kept for comparison; it cannot exceed 20.

What the arithmetic of `Z/96` gives (`count-theory`): `m` equal waves of random frequencies, median least
gap, and the sum of amplitudes `Σ S` needed for a loss of 0.1 and 0.01.

| m | least gap | Σ S for 0.1 | Σ S for 0.01 |
|---|---|---|---|
| 1 | 0.0000 | never | never |
| 2 | 0.021 | 138 | 248 |
| 3 | 0.123 | 25 | 43 |
| 4 | 0.250 | 13.3 | 21.6 |
| 5 | 0.361 | 10.4 | 15.9 |
| 6 | 0.406 | 9.4 | 14.3 |
| 8 | 0.488 | 8.5 | 12.4 |
| 12 | 0.611 | 7.6 | 10.7 |
| 16 | 0.672 | 7.3 | 10.1 |
| 24 | 0.773 | 7.0 | 9.5 |

So the loss forbids fewer than about 4 or 5 and is nearly indifferent among 8 and more: 24 waves in
place of 8 save 18% of the scale. 48 is the best in every norm that is symmetric among the waves, so whatever
stops at 8 is the dynamics, not the loss.

First model, `Race`, with no fitted constant: one number `y_k` for each frequency, `d ln y / dt = y^(2/3) ·
push`, from the spread of the random start. It foretells **43 waves** at W = H = 128 (29 at H = 32, 46 at H = 512).
It is known to be wrong before any run, since the answer is 7 to 11: the head starts of 48 sums over all
units are too even to thin the field so far before the loss has fallen. What the model lacks is that the phases of
the units are random at the start, so that the sums `Σ ABC cos` start at a tenth of what they would be in line, half
of them negative, and that each unit chooses for itself.
