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

## The base networks, read next (12 seeds, 1001..1012, before any other size)

`count 128 1 128 OUT.csv FILES --bound 6`; means over the seeds.

| epoch | N of the clock | Σ S | loss of the clock alone |
|---|---|---|---|
| 0 | 16.2 (half of the amplitudes are negative) | 0.08 | 4.55 |
| 12 | 39.1 | 0.46 | 4.10 |
| 45 | 39.5 | 0.60 | 3.96 |
| 70 | 33.2 | 1.12 | 3.46 |
| 100 | 17.0 | 2.73 | 2.27 |
| 150 | 5.95 | 10.8 | 0.081 |
| 200 | 5.97 | 19.7 | 0.001 |
| 300 | 6.82 (5.5 to 8.9) | 28.6 | 3e-6 |

All 48 waves first grow together; then the field falls from 40 to 6 while `Σ S` goes from 0.6 to 10; and it
stops falling when the loss has fallen, at the `Σ S` of 8.5 to 12 that the first table asks for.

The race run on from the clocks of epoch 45 (`count-race`, twelve seeds, nothing fitted): with the exponent 2/3,
derived above for six factors, it ends with 6.0 waves at a loss of 0.1 over the first six seeds and 4.9 over all
twelve (measured at epoch 150: 5.97, median of the twelve). With 1/3 it ends with 24, and with 1 or 4/3 with fewer
than 2. The four exponents were tried together; 2/3 is the one derived before.

## Predictions for other networks, written before any of them was trained (13:14)

The race with its start and spread set at W = H = 128 (`Race::calibrated`: two numbers, 0.60 and 0.43), and
`start ∝ √(W H)`, `spread² ∝ 2.25/W + 1.06/H`, `B = g W`. `N` at a loss of 0.01, median of 51 draws. In
training this is to be read as the median `N` of eight seeds at epoch 300, and as a ratio to the base's 6.8.

| network | race, N | other idea it is set against |
|---|---|---|
| H = 32, 64, 128, 256, 512 (W = 128) | 2.8, 3.5, 5.1, 7.5, 11.1 | 16 units a wave: 2, 4, 8, 16, 32 |
| W = 32, 64, 128, 256, 512 (H = 128) | 2.9, 3.3, 5.1, 8.9, 16.6 | the fewest waves the loss needs falls with W |
| all start weights × 0.25, 0.5, 2, 4 | 2.5, 3.2, 9.9, 15 or more | no change |
| `Up` × 0.5, 2 | 3.2, 9.9 | no change |
| rate 0.0003, 0.003 (same rate × epochs) | no change, within 1 (a flow) | |
| decay 0, 0.1; decay 1 | no change, within 1; fewer by at least 1 | |
| cells 3500, 2600 of 4656 | no change, within 1, in networks that answer the held-out half | |

And the intervention that decides whether the falling loss is what stops the race: cross-entropy of `T` times the logits
(`:sharpness=T`; AdamW does not see the factor in the gradient). The table's symmetry, the start and the network stay the
same; only the scale at which the loss has fallen moves, by `1/T`.

| T | race, N | |
|---|---|---|
| 0 (linear loss, never satisfied) | 1 to 2 | the race alone, with nothing to stop it |
| 0.1 | 3, and the loss stays high | |
| 0.3 | 3.1 | |
| 1 | 4.9 | |
| 3 | 13 | |
| 10 | 25 or more | |

Added at 13:24, still before any of these networks was trained: the race run on from the twelve clocks of epoch 45 at
other sharpnesses gives, at a sharpened loss of 0.1 and 0.01, `T = 0.25`: 2.6 and 3.3 (8 and 5 races of 12 get
there), `0.5`: 2.9 and 3.0, `2`: 12.6 and 10.3, `4`: 25.8 and 21.1, `10`: 38.9 and 36.2. So the entries of the table for
`T = 3` and `T = 10`, which were guesses, become 17 and 36.

## What the race says at one size (13:45, on the shared seeds, before the other networks)

Forty networks, seeds 1001 to 1040. The first number of each triple is the 10% point, then the median, then 90%.

| | N at a loss of 0.1 | N at 0.01 |
|---|---|---|
| race, exponent 2/3, from the clocks of epoch 45 | 2.4 / 4.6 / 7.6 | 2.7 / 4.4 / 7.6 |
| race, 1/3 | 14.9 / 22.9 / 28.0 | 14.9 / 21.7 / 26.7 |
| race, 1 | 1.4 in the 27 that get there | 1.3 |
| race, 2/3, the same push on every wave | 17 of 40 get there, with 1 or 2 waves | |
| trained networks, epoch 150 (median loss of the clock 0.05) | 3.6 / 5.5 / 8.1 | |
| trained networks, epoch 200, 300 | | 4.6 / 5.8 / 6.8 and 5.3 / 6.2 / 7.6 |

Network by network the foretold count at 0.1 and the count at epoch 150 correlate at 0.55 (40 networks; the first twelve alone
gave less).

The exponent, measured apart from any count: over the frequencies of one network, the growth of `ln(drive)` from
epoch 70 to 100 fitted as `c · drive^θ`, forty other networks (1013 to 1052): median θ = 0.70, quartiles 0.70 and 0.85. With
the growths dealt at random among the waves: 0.00 (10% −0.20, 90% 0.25). From epoch 45 to 70 it is 0.20 (−0.05, 0.40):
the race proper begins at about epoch 70.

`count-standing`, the model's waves that can stand side by side for ever at a fixed `Σ S`, exponent 2/3, medians of 15
draws: 1.0 at Σ S = 2, 2.0 at 4, 3.0 at 6, 3.7 at 8, 3.8 at 10, 4.0 at 14, 4.8 at 20, 5.5 at 30.
